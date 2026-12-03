"""CPU latency benchmark + profiler for the trained baseline.
    python src\\bench_cpu.py
    python src\\bench_cpu.py --threads 1 4 8 16
"""
import argparse
import datetime
import json
import os
import platform
import time

import numpy as np
import pandas as pd
import torch
from torch.profiler import ProfilerActivity, profile, record_function

from model import ECGNet
from roofline import predict

ITERS = {1: 2000, 16: 800, 64: 400, 256: 200}


@torch.inference_mode()
def time_batches(model, batches, iters, warmup):
    for i in range(warmup):
        model(batches[i % len(batches)])
    ts = np.empty(iters)
    for i in range(iters):
        b = batches[i % len(batches)]
        t0 = time.perf_counter_ns()
        model(b)
        ts[i] = (time.perf_counter_ns() - t0) / 1e3      # microseconds
    return ts


def run_profile(model, x, B, iters=200):
    b = x[:B].contiguous()
    with torch.inference_mode():
        for _ in range(30):
            model(b)
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            for _ in range(iters):
                with record_function("forward"):
                    model(b)
    return prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=18)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--weights", default="results/ecg_baseline.pt")
    ap.add_argument("--peaks", default="results/peaks_cpu.json")
    ap.add_argument("--threads", type=int, nargs="+", default=[0], help="0 = PyTorch default")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 16, 64, 256])
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--out", default="results/bench_cpu.json")
    ap.add_argument("--no_profile", action="store_true")
    a = ap.parse_args()

    df = pd.read_csv(os.path.join(a.data_dir, "mitbih_test.csv"), header=None)
    x = torch.from_numpy(df.iloc[:, :-1].values.astype(np.float32)).unsqueeze(1)
    y = df.iloc[:, -1].values.astype(np.int64)

    model = ECGNet()
    model.load_state_dict(torch.load(a.weights, map_location="cpu"))
    model.eval()
    default_threads = torch.get_num_threads()

    # quality gate: accuracy must match the training run
    with torch.inference_mode():
        pred = torch.cat([model(x[i:i + 512]).argmax(1) for i in range(0, len(x), 512)]).numpy()
        ref_logits = model(x[:2000]).numpy()
    acc = float((pred == y).mean())
    print(f"test accuracy (quality gate): {acc:.4f}")
    mpath = os.path.join(os.path.dirname(a.weights), "baseline_metrics.json")
    if os.path.exists(mpath):
        print(f"  training run reported:      {json.load(open(mpath))['test_acc']:.4f}")
    np.save("results/ref_logits_2000.npy", ref_logits)      # for GPU/NPU agreement checks
    np.save("results/ref_labels_2000.npy", y[:2000])

    peaks = json.load(open(a.peaks)) if os.path.exists(a.peaks) else None
    env = {"time": datetime.datetime.now().isoformat(timespec="seconds"),
           "cpu": platform.processor(), "os": platform.platform(),
           "python": platform.python_version(), "torch": torch.__version__,
           "default_threads": default_threads, "rounds": a.rounds}
    results = {"env": env, "test_acc": acc, "runs": {}}

    for t in a.threads:
        n = t if t > 0 else default_threads
        torch.set_num_threads(n)
        print(f"\n=== threads = {n} | {a.rounds} rounds per batch size ===")
        print(f"{'B':>4}{'p50 us':>10}{'p95':>10}{'p99':>10}{'us/beat':>10}"
              f"{'beats/s':>12}{'pred us':>10}{'meas/pred':>11}{'p50 spread':>12}")
        results["runs"][str(n)] = {}
        for B in a.batches:
            batches = [x[j * B:(j + 1) * B].contiguous() for j in range(min(32, len(x) // B))]
            iters = ITERS.get(B, 300)
            allts, p50s = [], []
            for r in range(a.rounds):
                ts = time_batches(model, batches, iters, 50 if r == 0 else 10)
                allts.append(ts)
                p50s.append(float(np.median(ts)))
            allts = np.concatenate(allts)
            p50, p95, p99 = (float(v) for v in np.percentile(allts, [50, 95, 99]))
            spread = (max(p50s) - min(p50s)) / np.median(p50s) * 100
            pred_us = None
            if peaks and n == peaks["threads"]:
                pred_us = predict(B, peaks, fused=False)["t_s"] * 1e6
            ratio = f"{p50 / pred_us:>10.2f}x" if pred_us else f"{'n/a':>11}"
            print(f"{B:>4}{p50:>10.1f}{p95:>10.1f}{p99:>10.1f}{p50 / B:>10.2f}"
                  f"{B / p50 * 1e6:>12,.0f}{(pred_us or float('nan')):>10.1f}{ratio}{spread:>11.1f}%")
            results["runs"][str(n)][str(B)] = {
                "p50_us": p50, "p95_us": p95, "p99_us": p99, "mean_us": float(allts.mean()),
                "std_us": float(allts.std()), "us_per_beat": p50 / B,
                "beats_per_s": B / p50 * 1e6, "pred_us": pred_us, "p50_round_spread_pct": spread}

    if not a.no_profile:
        torch.set_num_threads(default_threads)
        for B in (1, 256):
            if B in a.batches:
                text = run_profile(model, x, B)
                print(f"\n=== PyTorch profiler, batch {B} (200 iterations) ===\n{text}")
                with open(f"results/profile_cpu_bs{B}.txt", "w") as f:
                    f.write(text)

    with open(a.out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nsaved", a.out)


if __name__ == "__main__":
    main()