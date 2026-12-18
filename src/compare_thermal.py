"""Compare GPU/NPU timings measured cold (after idle) and hot (after CPU stress).
    python src\\compare_thermal.py --dir results/thermal
"""
import argparse
import glob
import json
import os
import re


def parse_temps_from_log(log_path):
    """Extract thermal-zone temperatures (C) from thermal_log.txt lines like:
    [cold_1 before] ... | thermal zones: 45C 52C
    Returns dict: label -> [temps].
    """
    temps = {}
    if not os.path.exists(log_path):
        return temps
    pat = re.compile(r"^\[(?P<label>[^\]]+)\].*thermal zones:\s*(?P<vals>.*)$")
    for line in open(log_path, "r", encoding="utf-8", errors="ignore"):
        m = pat.match(line.strip())
        if not m:
            continue
        label = m.group("label").strip()
        vals = []
        for tok in m.group("vals").split():
            tok = tok.strip()
            if tok.endswith("C"):
                try:
                    vals.append(float(tok[:-1]))
                except ValueError:
                    pass
        if vals:
            temps.setdefault(label, []).append(vals)
    return {k: [max(v) for v in vs] for k, vs in temps.items()}  # max zone per snapshot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join("results", "thermal"))
    ap.add_argument("--out", default=None, help="Optional JSON summary output path")
    ap.add_argument("--hot_ratio_threshold", type=float, default=1.05,
                    help="hot/cold ratio above this is treated as heat-affected")
    ap.add_argument("--cold_ratio_threshold", type=float, default=0.95,
                    help="hot/cold ratio below this is treated as anomalously faster when hot")
    a = ap.parse_args()

    runs, peaks = {}, {}
    for p in sorted(glob.glob(os.path.join(a.dir, "bench_*.json"))):
        name = os.path.basename(p)[len("bench_"):-len(".json")]
        runs[name] = json.load(open(p))["devices"]
        pk = os.path.join(a.dir, f"peak_{name}.json")
        if os.path.exists(pk):
            peaks[name] = json.load(open(pk))["peak_gflops"]

    log_temps = parse_temps_from_log(os.path.join(a.dir, "thermal_log.txt"))
    order = sorted(runs, key=lambda n: (int(n.split("_")[1]), n.startswith("hot")))
    print("CPU matmul peak measured right after each run (GFLOP/s):")
    print("  " + "   ".join(f"{n}: {peaks.get(n, float('nan')):.0f}" for n in order))

    summary = {"dir": a.dir, "order": order, "peaks_gflops": {n: peaks.get(n) for n in order},
               "temperatures_c_max_zone": log_temps, "devices": {}, "verdicts": []}

    for dev in ("GPU", "NPU"):
        if not any(dev in runs[n] for n in order):
            continue
        batches = sorted({int(b) for n in order for b in runs[n].get(dev, {}).get("batches", {})})
        print(f"\n{dev}: p50 latency (us)")
        print(f"{'B':>5}" + "".join(f"{n:>10}" for n in order) + f"{'hot/cold':>11}")
        dev_rows = {}
        for B in batches:
            vals = {n: runs[n][dev]["batches"][str(B)]["p50_us"] for n in order
                    if str(B) in runs[n].get(dev, {}).get("batches", {})}
            cold = [v for n, v in vals.items() if n.startswith("cold")]
            hot = [v for n, v in vals.items() if n.startswith("hot")]
            ratio = (sum(hot) / len(hot)) / (sum(cold) / len(cold)) if cold and hot else float("nan")
            print(f"{B:>5}" + "".join(f"{vals.get(n, float('nan')):>10.1f}" for n in order) + f"{ratio:>10.2f}x")
            dev_rows[str(B)] = {"p50_us": vals, "hot_over_cold_ratio": ratio}
        summary["devices"][dev] = dev_rows

    # Verdict from measured data (temperatures when available, else timing ratios).
    cold_temps = [t for k, vs in log_temps.items() if k.startswith("cold") for t in vs]
    hot_temps = [t for k, vs in log_temps.items() if k.startswith("hot") for t in vs]
    temp_delta = (sum(hot_temps) / len(hot_temps) - sum(cold_temps) / len(cold_temps)) if cold_temps and hot_temps else None
    print("\nMeasured temperature context (max thermal zone per snapshot, C):")
    if cold_temps or hot_temps:
        if cold_temps:
            print(f"  cold: mean={sum(cold_temps)/len(cold_temps):.1f}C min={min(cold_temps):.1f}C max={max(cold_temps):.1f}C n={len(cold_temps)}")
        if hot_temps:
            print(f"  hot:  mean={sum(hot_temps)/len(hot_temps):.1f}C min={min(hot_temps):.1f}C max={max(hot_temps):.1f}C n={len(hot_temps)}")
        if temp_delta is not None:
            print(f"  delta (hot-cold): {temp_delta:+.1f}C")
    else:
        print("  no thermal-zone temperatures found in thermal_log.txt; verdict uses timing ratios only")

    for dev, rows in summary["devices"].items():
        # Ignore very small batches for stability-sensitive devices; use batch >= 64 when present.
        stable = [(int(b), r["hot_over_cold_ratio"]) for b, r in rows.items()
                  if int(b) >= 64 and r["hot_over_cold_ratio"] == r["hot_over_cold_ratio"]]
        basis = stable or [(int(b), r["hot_over_cold_ratio"]) for b, r in rows.items()
                           if r["hot_over_cold_ratio"] == r["hot_over_cold_ratio"]]
        if not basis:
            continue
        avg_ratio = sum(r for _, r in basis) / len(basis)
        if avg_ratio > a.hot_ratio_threshold:
            verdict = "heat-affected (hot slower)"
        elif avg_ratio < a.cold_ratio_threshold:
            verdict = "anomalous (hot faster)"
        else:
            verdict = "no visible heat effect"
        line = (f"{dev}: {verdict} (mean hot/cold ratio {avg_ratio:.3f}x over "
                f"{len(basis)} batch sizes{' >=64' if stable else ''})")
        print(line)
        summary["verdicts"].append({"device": dev, "verdict": verdict, "mean_hot_over_cold_ratio": avg_ratio,
                                    "n_batches": len(basis), "used_batches_ge_64": bool(stable)})
    if temp_delta is not None:
        if temp_delta < 1.0:
            summary["verdicts"].append({"device": "thermal", "verdict": "temperature delta too small for a strong thermal claim",
                                        "hot_minus_cold_c": temp_delta})
        else:
            summary["verdicts"].append({"device": "thermal", "verdict": "hot run was thermally hotter than cold run",
                                        "hot_minus_cold_c": temp_delta})

    out = a.out or os.path.join(a.dir, "thermal_compare.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
