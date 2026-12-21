"""Build summary tables (Markdown) and comparison plots from the final benchmark JSON files.
    python src\\make_report.py --dir results\\final
Needs in --dir: pytorch.json, ort.json, ov.json (and peaks_cpu.json for % of peak).
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flops import layer_table, totals


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def runs_of(d):                      # {threads: {B: stats}} from bench_cpu / bench_ort json
    return {t: {int(b): v for b, v in r.items() if "p50_us" in v} for t, r in d["runs"].items()}


def best_series(runs):               # best (lowest p50) thread setting per batch
    out = {}
    for t, r in runs.items():
        for B, s in r.items():
            if B not in out or s["p50_us"] < out[B][0]["p50_us"]:
                out[B] = (s, t)
    return out


def table(title, series, fmt, batches, note=""):
    names = list(series)
    lines = [f"### {title}", "", "| Batch | " + " | ".join(names) + " |",
             "|---|" + "---|" * len(names)]
    for B in batches:
        cells = []
        for n in names:
            v = series[n].get(B)
            cells.append(fmt(v) if v else "-")
        lines.append(f"| {B} | " + " | ".join(cells) + " |")
    if note:
        lines += ["", note]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join("results", "final"))
    ap.add_argument("--peaks", default=None)
    a = ap.parse_args()

    pt, ort, ovj = (load(os.path.join(a.dir, n)) for n in ("pytorch.json", "ort.json", "ov.json"))
    peaks = load(a.peaks or os.path.join(a.dir, "peaks_cpu.json"))
    fpb = totals(layer_table(1, False))[0]             # analytic FLOPs per beat
    peak = peaks["peak_gflops"] if peaks else None

    S = {}                                              # name -> {B: stats}
    tag = {}                                            # name -> {B: thread label}
    if pt:
        b = best_series(runs_of(pt)); S["PyTorch CPU"] = {k: v[0] for k, v in b.items()}
        tag["PyTorch CPU"] = {k: v[1] for k, v in b.items()}
    if ort:
        b = best_series(runs_of(ort)); S["ONNX Runtime CPU"] = {k: v[0] for k, v in b.items()}
        tag["ONNX Runtime CPU"] = {k: v[1] for k, v in b.items()}
    ovdev = ovj["devices"] if ovj else {}
    if ovj and ovj.get("cpu_threads"):
        r = {t: {int(b): v for b, v in bb.items() if "p50_us" in v} for t, bb in ovj["cpu_threads"].items()}
        b = best_series(r); S["OpenVINO CPU"] = {k: v[0] for k, v in b.items()}
        tag["OpenVINO CPU"] = {k: v[1] for k, v in b.items()}
    elif "CPU" in ovdev:
        S["OpenVINO CPU"] = {int(k): v for k, v in ovdev["CPU"]["batches"].items() if "p50_us" in v}
    for dev in ("GPU", "NPU"):
        if dev in ovdev and ovdev[dev].get("batches"):
            S[f"OpenVINO {dev}"] = {int(k): v for k, v in ovdev[dev]["batches"].items() if "p50_us" in v}

    batches = sorted({B for s in S.values() for B in s})
    p50 = lambda s: f"{s['p50_us']:,.1f}"
    p99 = lambda s: f"{s['p99_us']:,.1f}"
    thr = lambda s: f"{s['beats_per_s']:,.0f}"

    def gflops(s):
        g = fpb * (s["beats_per_s"]) / 1e9
        return f"{g:,.1f}" + (f" ({g / peak * 100:.0f}%)" if peak else "")

    def pct(v):
        return f"{v * 100:.2f}%" if isinstance(v, (int, float)) else "-"

    cpu_name = (pt or {}).get("env", {}).get("cpu") or "CPU"
    pt_acc = (pt or {}).get("test_acc")
    prec = (ovj or {}).get("precision") or (ovj or {}).get("methodology", {}).get("precision_requested")
    md = ["# ECG benchmark summary", "",
          "Dataset split (evaluation): Kaggle MIT-BIH CSV (beat-wise, patient-mixed; no patient IDs in CSV). NOT patient-independent.",
          "",
          f"CPU (reported): {cpu_name}", "",
          f"FLOPs per beat used for GFLOP/s: {fpb:,} (analytic, unfused). "
          + (f"CPU matmul peak: {peak:,.0f} GFLOP/s." if peak else ""), ""]
    if pt_acc is not None:
        md.append(f"PyTorch reference test accuracy (same patient-mixed split): {pt_acc * 100:.2f}%.")
    if prec:
        md.append(f"OpenVINO benchmark precision requested (this summary file): {prec} (INFERENCE_PRECISION_HINT at compile time; applied/fallback details are in the agreement/precision table below).")
    md.append("")
    md += ["CPU runtimes show the best thread setting for each batch size. "
           "Thread count chosen at each batch size (batch: threads):", ""]
    for n, t in tag.items():
        md.append(f"- {n}: " + ", ".join(f"{B}: {t[B]}" for B in sorted(t)))
    md.append("")
    md.append(table("Median latency per call, p50 (us)", S, p50, batches))
    md.append(table("Tail latency, p99 (us)", S, p99, batches))
    md.append(table("Throughput (beats/s)", S, thr, batches))
    md.append(table("Effective GFLOP/s (share of measured CPU matmul peak)", S, gflops, batches,
                    "GPU and NPU percentages are against the CPU peak and are only for scale."))

    # spread table (min..max over round p50s) when available
    spread = lambda s: (f"{s['p50_round_spread_pct']:.1f}%" if 'p50_round_spread_pct' in s else "-")
    if any('p50_round_spread_pct' in v for ser in S.values() for v in ser.values()):
        md.append(table("Run-to-run p50 spread (max-min over median p50, %)", S, spread, batches,
                        "Lower is better; large spread indicates timer/scheduler noise or DVFS/boost effects."))

    # precision / accuracy context
    acc = load(os.path.join(a.dir, "accuracy_devices.json"))
    int8 = load(os.path.join(a.dir, "int8_accuracy.json"))
    if acc:
        ref_name = (acc.get('_meta') or {}).get('reference', 'reference')
        md.append(f"### Accuracy / agreement (full test set, from accuracy_devices.json; reference={ref_name})\n")
        md.append("| Engine/device | Accuracy | Macro F1 | N F1 | S F1 | V F1 | F F1 | Q F1 | Max |logit diff| vs ref |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name, row in acc.items():
            if name.startswith('_') or not isinstance(row, dict):
                continue
            f1 = row.get('per_class_f1', {})
            md.append(f"| {name} | {pct(row.get('accuracy'))} | {row.get('macro_f1', float('nan')):.4f} | "
                      + " | ".join(f"{f1.get(c, float('nan')):.3f}" for c in ["N","S","V","F","Q"]) + " | "
                      + f"{row.get('max_logit_diff', float('nan')):.2e} |")
        md.append("")

    if int8 and isinstance(int8.get('fp32'), dict):
        md.append("### INT8 accuracy (from int8_accuracy.json)\n")
        md.append("| Model | Accuracy | Macro F1 | N F1 | S F1 | V F1 | F F1 | Q F1 | Changed preds vs FP32 |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for name, row in int8.items():
            if name.startswith('_') or not isinstance(row, dict) or 'f1' not in row:
                continue
            f1 = row.get('f1', {})
            md.append(f"| {name} | {pct(row.get('accuracy'))} | {row.get('macro_f1', float('nan')):.4f} | "
                      + " | ".join(f"{f1.get(c, float('nan')):.3f}" for c in ["N","S","V","F","Q"]) + " | "
                      + f"{row.get('changed_vs_fp32', 0)} |")
        md.append("")
        md.append("Note: S (supraventricular) and F (fusion) remain the weakest classes despite ~96.6% overall accuracy; this is expected with the class-imbalanced MIT-BIH ECG dataset and this beat-wise, patient-mixed split (not a patient-independent/generalization claim).")
        md.append("")

    # thread sweeps
    sweeps = {}
    if pt: sweeps["PyTorch"] = runs_of(pt)
    if ort: sweeps["ONNX Runtime"] = runs_of(ort)
    if ovj and ovj.get("cpu_threads"):
        sweeps["OpenVINO"] = {t: {int(b): v for b, v in bb.items() if "p50_us" in v}
                              for t, bb in ovj["cpu_threads"].items()}
    for Bq in (1, 256):
        names = list(sweeps)
        threads = sorted({int(t) for r in sweeps.values() for t in r})
        lines = [f"### CPU thread sweep, batch {Bq}, p50 (us)", "",
                 "| Threads | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for t in threads:
            cells = []
            for n in names:
                v = sweeps[n].get(str(t), {}).get(Bq)
                cells.append(f"{v['p50_us']:,.1f}" if v else "-")
            lines.append(f"| {t} | " + " | ".join(cells) + " |")
        md.append("\n".join(lines) + "\n")

    # agreement
    if ovdev:
        md.append("### Output agreement / precision (OpenVINO, first 1,984 test beats)\n\n"
                  "| Device | Precision requested | Hint applied (compiled) | Device default hint | Max logit diff | Argmax agreement |\n"
                  "|---|---|---|---|---:|---:|")
        for dev, d in ovdev.items():
            if "max_logit_diff" in d:
                applied = d.get('precision_hint_applied', d.get('precision_actual', '-'))
                fb = d.get('precision_hint_fallback')
                if fb:
                    applied = f"{applied} (fallback: hint refused, device default ran)"
                md.append(f"| {dev} | {d.get('precision_requested', prec or '-')} | {applied} | "
                          f"{d.get('device_default_precision_hint', '-')} | {d['max_logit_diff']:.2e} | {d['argmax_agreement'] * 100:.2f}% |")
        md.append("")
        md.append("Semantics: 'Hint applied' is the INFERENCE_PRECISION_HINT on the compiled model; "
                  "'Device default hint' is the OpenVINO device property before compile. Actual per-op "
                  "runtime precision is not directly exposed by OpenVINO; rows with large max-logit-diff "
                  "or low argmax agreement indicate the requested hint did not execute cleanly.")
        md.append("")
        for dev, d in ovdev.items():
            if d.get("precision_numeric_warning"):
                md.append(f"WARNING ({dev}): {d['precision_numeric_warning']}")
        md.append("")
        req_vs_applied = [(dev, d.get('precision_requested', prec),
                           d.get('precision_hint_applied', d.get('precision_actual'))) for dev, d in ovdev.items()]
        mismatches = [(dev, r, ap) for dev, r, ap in req_vs_applied
                      if r and ap and str(r).lower() not in str(ap).lower() and "fallback" not in str(ap)]
        if mismatches:
            md.append("Precision note: the requested hint was not the hint reported on the compiled model for: "
                      + ", ".join(f"{dev} ({r} -> {ap})" for dev, r, ap in mismatches) + ".")
            md.append("")

    # FP16 separate run (if present)
    ov16 = load(os.path.join(a.dir, "ov_fp16.json"))
    if ov16 and ov16.get('devices'):
        md.append("### OpenVINO FP16-requested run (separate artifact: ov_fp16.json; GPU/NPU)\n")
        md.append("| Device | Precision requested | Hint applied (compiled) | B=1 p50 us | B=64 p50 us | B=256 p50 us | B=64 p50 spread % |")
        md.append("|---|---|---|---:|---:|---:|---:|")
        for dev, d in ov16['devices'].items():
            b = d.get('batches', {})
            def g(B): 
                s=b.get(str(B),{}); return s.get('p50_us')
            def f(v): return f"{v:,.1f}" if isinstance(v,(int,float)) else "-"
            s64=b.get('64',{})
            applied = d.get('precision_hint_applied', d.get('precision_actual', '-'))
            md.append(f"| {dev} | {ov16.get('precision','float16')} | {applied} | {f(g(1))} | {f(g(64))} | {f(g(256))} | {f(s64.get('p50_round_spread_pct'))} |")
        md.append("")
        md.append("Note: ov_fp16.json is a separate FP16-requested benchmark artifact; it is not the same as ov_fp32.json (FP32-requested run).")
        md.append("")

    # core pin summary if present
    cp = load(os.path.join(a.dir, "core_pin.json"))
    if cp and isinstance(cp.get('summary'), dict):
        md.append("### Core-pinning sanity check (median p50 us, min..max across reps)\n")
        md.append("| Batch | Config | Median p50 us | Min..Max p50 us | Median p99 us |")
        md.append("|---:|---|---:|---:|---:|")
        for B in sorted(cp['summary'].keys(), key=lambda x:int(x)):
            for cfg, stats in cp['summary'][B].items():
                p50=stats['p50']; p99=stats['p99']
                md.append(f"| {B} | {cfg} | {p50['median']:.1f} | {p50['min']:.1f}..{p50['max']:.1f} | {p99['median']:.1f} |")
        md.append("")

    md += [
        "## Caveats / methodology notes",
        "",
        "- **Patient-mixed MIT-BIH split (beat-wise, NOT patient-independent):** uses the standard Kaggle MIT-BIH CSV train/test split. The Kaggle CSVs do not contain patient/record IDs, so unseen-patient generalization cannot be claimed from this artifact.",
        "- **Minority-class weakness:** overall accuracy is ~96.6%, but S and F F1 are materially lower than N/V/Q (see per-class table).",
        "- **Future work (not done here):** patient-wise evaluation using the original MIT-BIH/WFDB record split (e.g., DS1/DS2-style inter-patient protocol) is required for clinical-generalization claims.",
        "- **FLOPs are analytic/unfused** (from model structure), not measured hardware FLOPs; useful for relative compute intensity only.",
        "- **Width sweep uses synthetic/random weights** for speed-shape/latency scaling only (not trained accuracy).",
        "- **Precision matters:** CPU/GPU/NPU comparisons should be read with requested vs applied hint (see agreement table); devices can refuse a hint (fallback) or deviate numerically (see precision warnings). FP16-requested runs are reported separately (ov_fp16.json).",
        "- **Standalone / Windows-specific measurements:** `bench_energy.py` is a coarse whole-system Windows battery-discharge estimate (not isolated per-rail power). `core_pin.py` is a standalone sanity check (Windows-first). `thermal_test.ps1`/`compare_thermal.py` are standalone thermal checks.",
        "- **check_pt1.json is historical:** it records an earlier checkpoint sanity check and is not the regenerated Phase 3 benchmark output.",
        "- **Not clinical:** benchmark/research artifact only; not for diagnosis, triage, or patient care.",
        "",
    ]

    path = os.path.join(a.dir, "summary.md")
    open(path, "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md))
    print("saved", path)

    # plots
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    def lines(axis, key, ylabel, title):
        for n, s in S.items():
            xs = sorted(s)
            axis.plot(xs, [s[B][key] for B in xs], marker="o", ms=3, label=n)
        axis.set_xscale("log", base=2); axis.set_yscale("log")
        axis.set_xlabel("batch size"); axis.set_ylabel(ylabel); axis.set_title(title)
        axis.grid(True, which="both", alpha=0.3)
    lines(ax[0, 0], "p50_us", "us per call", "Median latency (p50)")
    lines(ax[0, 1], "p99_us", "us per call", "Tail latency (p99)")
    lines(ax[0, 2], "beats_per_s", "beats per second", "Throughput")
    ax[0, 0].legend(fontsize=8)
    for k, Bq in enumerate((1, 256)):
        axis = ax[1, k]
        plotted = False
        for n, r in sweeps.items():
            ts = sorted(int(t) for t in r if Bq in r[t])
            if not ts:
                continue
            axis.plot(ts, [r[str(t)][Bq]["p50_us"] for t in ts], marker="o", label=n)
            plotted = True
        if plotted:
            axis.set_xscale("log", base=2); axis.set_yscale("log")
        axis.set_xlabel("CPU threads"); axis.set_ylabel("p50 us")
        axis.set_title(f"CPU thread sweep, batch {Bq}"); axis.grid(True, which="both", alpha=0.3)
    ax[1, 0].legend(fontsize=8)
    for n, s in S.items():
        xs = sorted(s)
        ax[1, 2].plot(xs, [fpb * s[B]["beats_per_s"] / 1e9 for B in xs], marker="o", ms=3, label=n)
    if peak:
        ax[1, 2].axhline(peak, color="k", ls="--", label="CPU matmul peak")
    ax[1, 2].set_xscale("log", base=2); ax[1, 2].set_yscale("log")
    ax[1, 2].set_xlabel("batch size"); ax[1, 2].set_ylabel("GFLOP/s")
    ax[1, 2].set_title("Effective compute rate"); ax[1, 2].grid(True, which="both", alpha=0.3)
    ax[1, 2].legend(fontsize=7)
    fig.suptitle(f"ECG 1D-CNN (9.5k parameters) on {cpu_name}: CPU, OpenVINO GPU, OpenVINO NPU", y=0.995)
    fig.tight_layout()
    png = os.path.join(a.dir, "comparison.png")
    fig.savefig(png, dpi=140)
    print("saved", png)


if __name__ == "__main__":
    main()
