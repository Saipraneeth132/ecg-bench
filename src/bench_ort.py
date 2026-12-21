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


def time_batches(sess, batches, iters, warmup_ms):
    i = 0
    t_end = time.perf_counter() + warmup_ms / 1000.0
    while time.perf_counter() < t_end:           # time-based warmup, not a fixed iteration count
        sess.run(None, {"beat": batches[i % len(batches)]})
        i += 1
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
    ap.add_argument("--warmup_ms", type=float, default=200.0,
                    help="time-based warmup before each timed round")
    ap.add_argument("--seed", type=int, default=0, help="seed for randomizing config order")
    ap.add_argument("--torch_json", default="results/bench_cpu.json")
    ap.add_argument("--out", default="results/bench_ort_cpu.json")
    a = ap.parse_args()

    df = pd.read_csv(os.path.join(a.data_dir, "mitbih_test.csv"), header=None)
    x = df.iloc[:, :-1].values.astype(np.float32)[:, None, :]
    y = df.iloc[:, -1].values.astype(np.int64)

    torch_runs, torch_default, torch_acc = {}, None, None
    if os.path.exists(a.torch_json):
        tj = json.load(open(a.torch_json))
        torch_runs, torch_default = tj["runs"], tj["env"]["default_threads"]
        torch_acc = tj.get("test_acc")            # no hardcoded PyTorch number

    out_dir = os.path.dirname(a.out) or "."
    os.makedirs(out_dir, exist_ok=True)
    opt_out = os.path.join(out_dir, "ecg_dyn_optimized.onnx")
    sessions = {t: make_session(a.model, t, opt_out if k == 0 else None)
                for k, t in enumerate(a.threads)}
    configs = [(t, B) for t in a.threads for B in a.batches]
    if not configs:
        raise SystemExit("--threads and --batches must both be non-empty")
    rng = np.random.default_rng(a.seed)
    rng.shuffle(configs)
    discarded = configs[0]
    timed_configs = configs[1:] if len(configs) > 1 else configs
    results = {"onnxruntime": ort.__version__, "model": a.model,
               "pytorch_test_acc": torch_acc, "runs": {},
               "dataset_split": "Kaggle MIT-BIH CSV (beat-wise, patient-mixed; no patient IDs in CSV)",
               "methodology": {"warmup_ms": a.warmup_ms, "seed": a.seed,
                               "config_order_all": [list(c) for c in configs],
                               "timed_config_order": [list(c) for c in timed_configs],
                               "discarded_first_config": {"threads": discarded[0], "batch": discarded[1]},
                               "note": "configs timed in seeded random order; first config discarded "
                                       "to absorb cold-start/transition bias; samples_us are raw "
                                       "per-iteration timings for every round"}}
    print("onnxruntime", ort.__version__)

    sess0 = sessions[a.threads[0]]
    pred = np.concatenate([sess0.run(None, {"beat": x[i:i + 512]})[0].argmax(1)
                           for i in range(0, len(x), 512)])
    acc_txt = f"  (PyTorch: {torch_acc:.4f})" if torch_acc is not None else ""
    print(f"test accuracy (quality gate): {(pred == y).mean():.4f}{acc_txt}")
    print(f"fused graph saved to {opt_out} (open it at netron.app)")

    # warm up the discarded config once (not recorded)
    _b = [np.ascontiguousarray(x[j * discarded[1]:(j + 1) * discarded[1]])
          for j in range(min(32, len(x) // discarded[1]))]
    time_batches(sessions[discarded[0]], _b, min(ITERS.get(discarded[1], 300), 50), a.warmup_ms)

    print(f"\n=== {len(timed_configs)} timed configs, {a.rounds} rounds each "
          f"(discarded warmup config: {discarded[0]} threads, batch {discarded[1]}) ===")
    print(f"{'thr':>4}{'B':>5}{'p50 us':>10}{'p95':>10}{'p99':>10}{'us/beat':>10}"
          f"{'beats/s':>12}{'torch p50':>11}{'speedup':>9}{'p50 spread':>12}")
    for t, B in timed_configs:
        label = str(t) if t > 0 else "default"
        batches = [np.ascontiguousarray(x[j * B:(j + 1) * B]) for j in range(min(32, len(x) // B))]
        iters = ITERS.get(B, 300)
        allts, p50s = [], []
        for _ in range(a.rounds):
            ts = time_batches(sessions[t], batches, iters, a.warmup_ms)
            allts.append(ts)
            p50s.append(float(np.median(ts)))
        allts = np.concatenate(allts)
        p50, p95, p99 = (float(v) for v in np.percentile(allts, [50, 95, 99]))
        spread = (max(p50s) - min(p50s)) / np.median(p50s) * 100
        tkey = str(t) if t > 0 else str(torch_default)
        tp50 = torch_runs.get(tkey, {}).get(str(B), {}).get("p50_us")
        sp = f"{tp50 / p50:>8.1f}x" if tp50 else f"{'n/a':>9}"
        print(f"{t:>4}{B:>5}{p50:>10.1f}{p95:>10.1f}{p99:>10.1f}{p50 / B:>10.2f}"
              f"{B / p50 * 1e6:>12,.0f}{(tp50 or float('nan')):>11.1f}{sp}{spread:>10.1f}%")
        results["runs"].setdefault(label, {})[str(B)] = {
            "p50_us": p50, "p95_us": p95, "p99_us": p99, "us_per_beat": p50 / B,
            "beats_per_s": B / p50 * 1e6, "torch_p50_us": tp50,
            "p50_round_spread_pct": spread,
            "p50s_per_round_us": [round(v, 3) for v in p50s],
            "samples_us": [round(float(v), 3) for v in allts]}
    with open(a.out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nsaved", a.out)


if __name__ == "__main__":
    main()