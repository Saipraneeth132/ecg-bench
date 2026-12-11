"""Model-size (width) sweep: where do the GPU and NPU overtake the CPU?
Builds the ECG CNN at several width multipliers with random weights (speed does not depend on the
weights), runs each through OpenVINO on CPU / GPU / NPU at several batch sizes, and writes a
crossover map (width x batch size -> fastest device).
    python src\\sweep_width.py --widths 1 2 4 8 --batches 1 4 16 64 256 512 --cpu_threads 1 4 16
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import openvino as ov
import pandas as pd
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

from config import CONV_BLOCKS, INPUT_LEN, N_CLASSES


def flops_per_beat(k):      # analytic count, same method as flops.py (unfused)
    return 1041408 * k * k + 84144 * k + 5


def n_params(k):
    return 8704 * k * k + 768 * k + 5


def build_onnx(k, path, seed=0):
    rng = np.random.default_rng(seed)
    nodes, inits = [], []

    def init(name, arr):
        inits.append(nh.from_array(arr.astype(np.float32), name))
        return name

    cur, cin = "beat", 1
    for i, (_, cout0, ks) in enumerate(CONV_BLOCKS, 1):
        cout = cout0 * k
        w = rng.normal(0, np.sqrt(2.0 / (cin * ks)), (cout, cin, ks))
        nodes += [
            h.make_node("Conv", [cur, init(f"w{i}", w), init(f"b{i}", np.zeros(cout))], [f"c{i}"],
                        pads=[ks // 2, ks // 2], kernel_shape=[ks]),
            h.make_node("BatchNormalization",
                        [f"c{i}", init(f"g{i}", np.ones(cout)), init(f"be{i}", np.zeros(cout)),
                         init(f"m{i}", np.zeros(cout)), init(f"v{i}", np.ones(cout))], [f"n{i}"]),
            h.make_node("Relu", [f"n{i}"], [f"r{i}"]),
            h.make_node("MaxPool", [f"r{i}"], [f"p{i}"], kernel_shape=[2], strides=[2]),
        ]
        cur, cin = f"p{i}", cout
    fw = rng.normal(0, np.sqrt(1.0 / cin), (N_CLASSES, cin))
    nodes += [h.make_node("GlobalAveragePool", [cur], ["gap"]),
              h.make_node("Flatten", ["gap"], ["fl"], axis=1),
              h.make_node("Gemm", ["fl", init("fw", fw), init("fb", np.zeros(N_CLASSES))],
                          ["logits"], transB=1)]
    g = h.make_graph(nodes, f"ecg_w{k}",
                     [h.make_tensor_value_info("beat", T.FLOAT, ["batch", 1, INPUT_LEN])],
                     [h.make_tensor_value_info("logits", T.FLOAT, ["batch", N_CLASSES])], inits)
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 17)])
    m.ir_version = 9
    onnx.checker.check_model(m)
    onnx.save(m, path)


def compile_for(core, path, dev, B, cpu_threads=0):
    model = core.read_model(path)
    model.reshape([B, 1, INPUT_LEN])
    props = {"PERFORMANCE_HINT": "LATENCY"}
    if dev == "CPU" and cpu_threads > 0:
        props["INFERENCE_NUM_THREADS"] = cpu_threads
    return core.compile_model(model, dev, props)


def measure(core, path, dev, B, x, rounds, target_s, cpu_threads=0):
    req = compile_for(core, path, dev, B, cpu_threads).create_infer_request()
    nb = max(1, min(32, len(x) // B))
    batches = [np.ascontiguousarray(x[j * B:(j + 1) * B]) for j in range(nb)]
    for i in range(10):
        req.infer({0: batches[i % nb]})
    t0 = time.perf_counter()
    for i in range(5):
        req.infer({0: batches[i % nb]})
    est = (time.perf_counter() - t0) / 5
    iters = int(min(max(target_s / est, 5), 2000))
    rounds = rounds if est < 0.3 else min(rounds, 3)
    allts = []
    for _ in range(rounds):
        ts = np.empty(iters)
        for i in range(iters):
            b = batches[i % nb]
            t1 = time.perf_counter_ns()
            req.infer({0: b})
            ts[i] = (time.perf_counter_ns() - t1) / 1e3
        allts.append(ts)
    allts = np.concatenate(allts)
    p50, p95, p99 = (float(v) for v in np.percentile(allts, [50, 95, 99]))
    return {"p50_us": p50, "p95_us": p95, "p99_us": p99, "samples": int(len(allts))}


def logits(core, path, dev, x, B=64, n=640):
    req = compile_for(core, path, dev, B).create_infer_request()
    out = []
    for i in range(0, n, B):
        req.infer({0: np.ascontiguousarray(x[i:i + B])})
        out.append(req.get_output_tensor(0).data.copy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--widths", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 4, 16, 64, 256, 512])
    ap.add_argument("--devices", nargs="+", default=["CPU", "GPU", "NPU"])
    ap.add_argument("--cpu_threads", type=int, nargs="*", default=[1, 4, 16])
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--target_s", type=float, default=0.4, help="aim for about this many seconds per round")
    ap.add_argument("--out_dir", default="results/widths")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    df = pd.read_csv(os.path.join(a.data_dir, "mitbih_test.csv"), header=None)
    x = np.ascontiguousarray(df.iloc[:, :-1].values.astype(np.float32)[:, None, :])
    core = ov.Core()
    print("OpenVINO", ov.__version__, "| available:", core.available_devices)
    devs = [d for d in a.devices if d in core.available_devices]
    res = {"widths": {}, "meta": {"rounds": a.rounds, "devices": devs, "cpu_threads": a.cpu_threads}}

    for k in a.widths:
        path = os.path.join(a.out_dir, f"ecg_w{k}.onnx")
        build_onnx(k, path)
        fpb = flops_per_beat(k)
        print(f"\n##### width {k}x: {n_params(k):,} parameters, {fpb / 1e6:.2f} MFLOPs per beat")
        R = {"params": n_params(k), "flops_per_beat": fpb, "cells": {}, "agreement": {}}
        res["widths"][str(k)] = R

        try:                                   # do all devices compute the same thing?
            ref = logits(core, path, "CPU", x)
            scale = float(np.abs(ref).max())
            for d in devs:
                if d != "CPU":
                    try:
                        lg = logits(core, path, d, x)
                        R["agreement"][d] = {"max_abs_diff": float(np.abs(lg - ref).max()),
                                             "ref_max_abs": scale}
                        print(f"  [{d}] max |logit diff| vs CPU FP32: {np.abs(lg - ref).max():.2e} "
                              f"(logit scale {scale:.2f})")
                    except Exception as e:
                        print(f"  [{d}] agreement check failed: {str(e)[:100]}")
        except Exception as e:
            print("  agreement check skipped:", str(e)[:100])

        print(f"{'B':>5}{'CPU best':>11}{'(thr)':>7}{'CPU def':>10}{'GPU':>10}{'NPU':>10}{'winner':>8}")
        for B in a.batches:
            cell = {}
            configs = [("CPU", 0)] + [("CPU", t) for t in a.cpu_threads] if "CPU" in devs else []
            configs += [(d, 0) for d in devs if d != "CPU"]
            for dev, t in configs:
                key = dev if (dev != "CPU" or t == 0) else f"CPU_t{t}"
                try:
                    cell[key] = measure(core, path, dev, B, x, a.rounds, a.target_s, t)
                except Exception as e:
                    cell[key] = {"error": str(e)[:120]}
            R["cells"][str(B)] = cell
            cpu_opts = {kk: v["p50_us"] for kk, v in cell.items() if kk.startswith("CPU") and "p50_us" in v}
            best_cpu_key = min(cpu_opts, key=cpu_opts.get) if cpu_opts else None
            row = {"CPU": cpu_opts.get(best_cpu_key), "GPU": cell.get("GPU", {}).get("p50_us"),
                   "NPU": cell.get("NPU", {}).get("p50_us")}
            ok = {d: v for d, v in row.items() if v}
            winner = min(ok, key=ok.get) if ok else "-"
            thr = best_cpu_key.replace("CPU_t", "") if best_cpu_key and best_cpu_key != "CPU" else "def"
            cell["_summary"] = {"best_cpu_setting": best_cpu_key, "winner": winner, **{f"p50_{d}": v for d, v in row.items()}}

            def f(v):
                return f"{v:,.0f}" if v else "-"
            print(f"{B:>5}{f(row['CPU']):>11}{thr:>7}{f(cell.get('CPU', {}).get('p50_us')):>10}"
                  f"{f(row['GPU']):>10}{f(row['NPU']):>10}{winner:>8}")
        with open(os.path.join(a.out_dir, "sweep.json"), "w") as fo:
            json.dump(res, fo, indent=2)

    with open(os.path.join(a.out_dir, "sweep.json"), "w") as fo:
        json.dump(res, fo, indent=2)

    # ---- summary tables and crossover map ----
    widths = [int(k) for k in res["widths"]]
    md = ["# Model-size sweep: fastest device by width and batch size", "",
          "p50 latency in microseconds per call. CPU best = lowest of OpenVINO default and fixed thread settings.",
          "Winner = lowest p50 among CPU best, GPU and NPU.", ""]
    for k in widths:
        R = res["widths"][str(k)]
        md += [f"## Width {k}x ({R['params']:,} parameters, {R['flops_per_beat'] / 1e6:.2f} MFLOPs per beat)", "",
               "| Batch | CPU best | GPU | NPU | Winner | Winner us per beat | Winner GFLOP/s |", "|---|---|---|---|---|---|---|"]
        for B in a.batches:
            s = R["cells"][str(B)]["_summary"]
            w = s["winner"]
            wv = s.get(f"p50_{w}") if w != "-" else None
            fm = lambda v: f"{v:,.0f}" if v else "-"
            md.append(f"| {B} | {fm(s.get('p50_CPU'))} | {fm(s.get('p50_GPU'))} | {fm(s.get('p50_NPU'))} | {w} | "
                      + (f"{wv / B:,.1f} | {R['flops_per_beat'] * B / (wv * 1e3):,.0f} |" if wv else "- | - |"))
        md.append("")
    with open(os.path.join(a.out_dir, "summary.md"), "w", encoding="utf-8") as fo:
        fo.write("\n".join(md))

    colors = {"CPU": "#4c78a8", "GPU": "#f58518", "NPU": "#54a24b", "-": "#cccccc"}
    fig, ax = plt.subplots(1, 2, figsize=(16, 5.5))
    for yi, k in enumerate(widths):
        for xi, B in enumerate(a.batches):
            s = res["widths"][str(k)]["cells"][str(B)]["_summary"]
            w = s["winner"]
            ax[0].add_patch(plt.Rectangle((xi, yi), 1, 1, color=colors[w]))
            vals = sorted(v for v in (s.get("p50_CPU"), s.get("p50_GPU"), s.get("p50_NPU")) if v)
            margin = f"\n{vals[1] / vals[0]:.1f}x" if len(vals) > 1 else ""
            ax[0].text(xi + 0.5, yi + 0.5, f"{w}{margin}", ha="center", va="center", color="white", fontsize=10)
    ax[0].set_xlim(0, len(a.batches)); ax[0].set_ylim(0, len(widths))
    ax[0].set_xticks(np.arange(len(a.batches)) + 0.5); ax[0].set_xticklabels(a.batches)
    ax[0].set_yticks(np.arange(len(widths)) + 0.5); ax[0].set_yticklabels([f"{k}x" for k in widths])
    ax[0].set_xlabel("batch size"); ax[0].set_ylabel("model width")
    ax[0].set_title("Fastest device (number = lead over the runner-up)")
    for dname in ("CPU", "GPU", "NPU"):
        ax[0].add_patch(plt.Rectangle((0, 0), 0, 0, color=colors[dname], label=dname))
    ax[0].legend(loc="upper right", bbox_to_anchor=(1.0, -0.12), ncol=3)
    cmap = plt.get_cmap("viridis")
    for i, k in enumerate(widths):
        for dname, ls in (("CPU", "-"), ("GPU", "--"), ("NPU", ":")):
            ys = [res["widths"][str(k)]["cells"][str(B)]["_summary"].get(f"p50_{dname}") for B in a.batches]
            pts = [(B, y / B) for B, y in zip(a.batches, ys) if y]
            if pts:
                ax[1].plot(*zip(*pts), ls, color=cmap(i / max(1, len(widths) - 1)), marker="o", ms=3,
                           label=f"{dname} {k}x")
    ax[1].set_xscale("log", base=2); ax[1].set_yscale("log")
    ax[1].set_xlabel("batch size"); ax[1].set_ylabel("microseconds per beat")
    ax[1].set_title("Latency per beat (colour = width, line style = device)")
    ax[1].legend(fontsize=6, ncol=3); ax[1].grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, "crossover.png"), dpi=140)
    print(f"\nsaved {a.out_dir}\\sweep.json, summary.md, crossover.png")


if __name__ == "__main__":
    main()