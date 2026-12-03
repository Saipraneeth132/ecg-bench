"""Roofline prediction vs measurement (no torch needed).
Predicted time per layer = max(FLOPs / peak, bytes / bandwidth) + per-op overhead.
Example:
  python src\\roofline.py --peaks results\\peaks_cpu.json --measured_ms_bs1 0.45
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from flops import layer_table, totals


def predict(batch, peaks, fused, overhead=True):
    rows = layer_table(batch, fused)
    pk, bw = peaks["peak_gflops"] * 1e9, peaks["bw_gbs"] * 1e9
    ovh = peaks["op_overhead_us"] * 1e-6 if overhead else 0.0
    t_total, per_layer = 0.0, []
    for r in rows:
        tc, tm = r["flops"] / pk, r["bytes"] / bw
        t = max(tc, tm) + ovh
        per_layer.append((r["name"], r["flops"], r["bytes"],
                          "compute" if tc >= tm else "memory", t))
        t_total += t
    f, b = totals(rows)
    return {"batch": batch, "flops": f, "bytes": b, "ai": f / b,
            "t_s": t_total, "layers": per_layer, "n_ops": len(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--peaks", default="results/peaks_cpu.json")
    ap.add_argument("--fused", action="store_true")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 64, 256])
    ap.add_argument("--measured_ms_bs1", type=float, default=None)
    ap.add_argument("--measured_beats_per_s_bs256", type=float, default=None)
    ap.add_argument("--out_png", default="results/roofline_cpu.png")
    a = ap.parse_args()

    peaks = json.load(open(a.peaks))
    pk, bw = peaks["peak_gflops"], peaks["bw_gbs"]
    print(f"peaks: {pk:.1f} GFLOP/s, {bw:.1f} GB/s, ridge point = {pk / bw:.2f} FLOP/byte, "
          f"op overhead {peaks['op_overhead_us']:.2f} us, threads {peaks['threads']}\n")

    measured = {}
    if a.measured_ms_bs1:
        measured[1] = a.measured_ms_bs1 / 1e3
    if a.measured_beats_per_s_bs256:
        measured[256] = 256 / a.measured_beats_per_s_bs256

    preds = []
    for B in a.batches:
        p = predict(B, peaks, a.fused)
        p_no = predict(B, peaks, a.fused, overhead=False)
        preds.append(p)
        print(f"batch {B:>4}: {p['flops'] / 1e6:8.2f} MFLOP, {p['bytes'] / 1e6:7.2f} MB, "
              f"AI {p['ai']:.2f} FLOP/B | roofline-only {p_no['t_s'] * 1e6:9.1f} us"
              f" | + overhead ({p['n_ops']} ops) {p['t_s'] * 1e6:9.1f} us"
              f" = {p['t_s'] / B * 1e6:.2f} us/beat")
        if B in measured:
            print(f"           measured {measured[B] * 1e6:9.1f} us -> "
                  f"measured/predicted = {measured[B] / p['t_s']:.2f}x")

    print("\nper-layer breakdown (batch 1):")
    p1 = predict(1, peaks, a.fused)
    print(f"{'layer':<16}{'FLOPs':>10}{'bytes':>10}{'bound':>9}{'time us':>10}")
    for name, f, b, bound, t in p1["layers"]:
        print(f"{name:<16}{f:>10,}{b:>10,}{bound:>9}{t * 1e6:>10.2f}")

    xs = np.logspace(-2, 3, 200)
    plt.figure(figsize=(7, 5))
    plt.loglog(xs, np.minimum(pk, xs * bw), "k-", label="roofline")
    for p in preds:
        y_pred = min(pk, p["ai"] * bw)
        plt.plot(p["ai"], y_pred, "o", label=f"predicted roof, B={p['batch']}")
        if p["batch"] in measured:
            y_m = p["flops"] / measured[p["batch"]] / 1e9
            plt.plot(p["ai"], y_m, "x", ms=10, label=f"measured, B={p['batch']}")
    plt.xlabel("arithmetic intensity (FLOP/byte)")
    plt.ylabel("GFLOP/s")
    plt.title("Roofline: ECG 1D-CNN on CPU")
    plt.legend(fontsize=8)
    plt.grid(True, which="both", alpha=0.3)
    os.makedirs(os.path.dirname(a.out_png) or ".", exist_ok=True)
    plt.savefig(a.out_png, dpi=150, bbox_inches="tight")
    print("\nsaved", a.out_png)


if __name__ == "__main__":
    main()