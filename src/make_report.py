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

    cpu_name = (pt or {}).get("env", {}).get("cpu") or "CPU"
    pt_acc = (pt or {}).get("test_acc")
    md = ["# ECG benchmark summary", "",
          f"CPU (reported): {cpu_name}", "",
          f"FLOPs per beat used for GFLOP/s: {fpb:,} (analytic, unfused). "
          + (f"CPU matmul peak: {peak:,.0f} GFLOP/s." if peak else ""), ""]
    if pt_acc is not None:
        md.append(f"PyTorch reference test accuracy: {pt_acc * 100:.2f}%.")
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
        md.append("### Output agreement with PyTorch (first 1,984 test beats)\n\n"
                  "| Device | Max logit diff | Argmax agreement |\n|---|---|---|")
        for dev, d in ovdev.items():
            if "max_logit_diff" in d:
                md.append(f"| {dev} | {d['max_logit_diff']:.2e} | {d['argmax_agreement'] * 100:.2f}% |")
        md.append("")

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
