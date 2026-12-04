"""ONNX Runtime CPU benchmark (fused graph) vs the PyTorch baseline.
    python src\\bench_ort.py
    python src\\bench_ort.py --threads 1 4 8 16 --out results\\bench_ort_threads.json
"""
import argparse
import json
import os
import time

import numpy as np
import onnxruntime as ort
import pandas as pd

ITERS = {1: 2000, 16: 800, 64: 400, 256: 200}


def make_session(path, threads, optimized_out=None):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads > 0:
        so.intra_op_num_threads = threads
    if optimized_out:
        so.optimized_model_filepath = optimized_out
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def time_batches(sess, batches, iters, warmup):
    for i in range(warmup):
        sess.run(None, {"beat": batches[i % len(batches)]})
    ts = np.empty(iters)
    for i in range(iters):
        b = batches[i % len(batches)]
        t0 = time.perf_counter_ns()
        sess.run(None, {"beat": b})
        ts[i] = (time.perf_counter_ns() - t0) / 1e3
    return ts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--model", default="results/ecg_dyn.onnx")
    ap.add_argument("--threads", type=int, nargs="+", default=[0], help="0 = ONNX Runtime default")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 16, 64, 256])
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--torch_json", default="results/bench_cpu.json")
    ap.add_argument("--out", default="results/bench_ort_cpu.json")
    a = ap.parse_args()

    df = pd.read_csv(os.path.join(a.data_dir, "mitbih_test.csv"), header=None)
    x = df.iloc[:, :-1].values.astype(np.float32)[:, None, :]
    y = df.iloc[:, -1].values.astype(np.int64)

    torch_runs, torch_default = {}, None
    if os.path.exists(a.torch_json):
        tj = json.load(open(a.torch_json))
        torch_runs, torch_default = tj["runs"], tj["env"]["default_threads"]

    results = {"onnxruntime": ort.__version__, "model": a.model, "runs": {}}
    print("onnxruntime", ort.__version__)
    for k, t in enumerate(a.threads):
        opt_out = "results/ecg_dyn_optimized.onnx" if k == 0 else None
        sess = make_session(a.model, t, opt_out)
        label = str(t) if t > 0 else "default"
        if k == 0:
            pred = np.concatenate([sess.run(None, {"beat": x[i:i + 512]})[0].argmax(1)
                                   for i in range(0, len(x), 512)])
            print(f"test accuracy (quality gate): {(pred == y).mean():.4f}  (PyTorch: 0.9663)")
            print("fused graph saved to results/ecg_dyn_optimized.onnx (open it at netron.app)")
        print(f"\n=== ONNX Runtime CPU | threads = {label} | {a.rounds} rounds ===")
        print(f"{'B':>4}{'p50 us':>10}{'p95':>10}{'p99':>10}{'us/beat':>10}"
              f"{'beats/s':>12}{'torch p50':>11}{'speedup':>9}")
        results["runs"][label] = {}
        for B in a.batches:
            batches = [np.ascontiguousarray(x[j * B:(j + 1) * B]) for j in range(min(32, len(x) // B))]
            iters = ITERS.get(B, 300)
            allts = np.concatenate([time_batches(sess, batches, iters, 50 if r == 0 else 10)
                                    for r in range(a.rounds)])
            p50, p95, p99 = (float(v) for v in np.percentile(allts, [50, 95, 99]))
            tkey = str(t) if t > 0 else str(torch_default)
            tp50 = torch_runs.get(tkey, {}).get(str(B), {}).get("p50_us")
            sp = f"{tp50 / p50:>8.1f}x" if tp50 else f"{'n/a':>9}"
            print(f"{B:>4}{p50:>10.1f}{p95:>10.1f}{p99:>10.1f}{p50 / B:>10.2f}"
                  f"{B / p50 * 1e6:>12,.0f}{(tp50 or float('nan')):>11.1f}{sp}")
            results["runs"][label][str(B)] = {"p50_us": p50, "p95_us": p95, "p99_us": p99,
                                              "us_per_beat": p50 / B, "beats_per_s": B / p50 * 1e6,
                                              "torch_p50_us": tp50}
    with open(a.out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nsaved", a.out)


if __name__ == "__main__":
    main()