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
def time_batches(model, batches, iters, warmup_ms):
    i = 0
    t_end = time.perf_counter() + warmup_ms / 1000.0
    while time.perf_counter() < t_end:           # time-based warmup, not a fixed iteration count
        model(batches[i % len(batches)])
        i += 1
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
    ap.add_argument("--warmup_ms", type=float, default=200.0,
                    help="time-based warmup before each timed round")
    ap.add_argument("--seed", type=int, default=0, help="seed for randomizing config order")
    ap.add_argument("--ref_dir", default="results",
                    help="directory holding ref_logits_2000.npy / ref_labels_2000.npy")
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
    os.makedirs(a.ref_dir, exist_ok=True)
    np.save(os.path.join(a.ref_dir, "ref_logits_2000.npy"), ref_logits)   # for GPU/NPU agreement checks
    np.save(os.path.join(a.ref_dir, "ref_labels_2000.npy"), y[:2000])

    peaks = json.load(open(a.peaks)) if os.path.exists(a.peaks) else None
    env = {"time": datetime.datetime.now().isoformat(timespec="seconds"),
           "cpu": platform.processor(), "os": platform.platform(),
           "python": platform.python_version(), "torch": torch.__version__,
           "default_threads": default_threads, "rounds": a.rounds}
    thread_counts = [t if t > 0 else default_threads for t in a.threads]
    configs = [(n, B) for n in thread_counts for B in a.batches]
    if not configs:
        raise SystemExit("--threads and --batches must both be non-empty")
    rng = np.random.default_rng(a.seed)
    rng.shuffle(configs)
    discarded = configs[0]                       # absorb first-config startup transients
    timed_configs = configs[1:] if len(configs) > 1 else configs
    results = {"env": env, "test_acc": acc, "runs": {},
               "dataset_split": "Kaggle MIT-BIH CSV (beat-wise, patient-mixed; no patient IDs in CSV)",
               "methodology": {"warmup_ms": a.warmup_ms, "seed": a.seed,
                               "config_order_all": [list(c) for c in configs],
                               "timed_config_order": [list(c) for c in timed_configs],
                               "discarded_first_config": {"threads": discarded[0], "batch": discarded[1]},
                               "note": "configs timed in seeded random order; first config discarded "
                                       "to absorb cold-start/transition bias; samples_us are raw "
                                       "per-iteration timings for every round"}}

    # warm up the discarded config once (not recorded) to absorb startup transients
    torch.set_num_threads(discarded[0])
    _batches = [x[j * discarded[1]:(j + 1) * discarded[1]].contiguous()
                for j in range(min(32, len(x) // discarded[1]))]
    time_batches(model, _batches, min(ITERS.get(discarded[1], 300), 50), a.warmup_ms)

    print(f"\n=== {len(timed_configs)} timed configs, {a.rounds} rounds each "
          f"(discarded warmup config: {discarded[0]} threads, batch {discarded[1]}) ===")
    print(f"{'thr':>4}{'B':>5}{'p50 us':>10}{'p95':>10}{'p99':>10}{'us/beat':>10}"
          f"{'beats/s':>12}{'pred us':>10}{'meas/pred':>11}{'p50 spread':>12}")
    for n, B in timed_configs:
        torch.set_num_threads(n)
        results["runs"].setdefault(str(n), {})
        batches = [x[j * B:(j + 1) * B].contiguous() for j in range(min(32, len(x) // B))]
        iters = ITERS.get(B, 300)
        allts, p50s = [], []
        for _ in range(a.rounds):
            ts = time_batches(model, batches, iters, a.warmup_ms)
            allts.append(ts)
            p50s.append(float(np.median(ts)))
        allts = np.concatenate(allts)
        p50, p95, p99 = (float(v) for v in np.percentile(allts, [50, 95, 99]))
        spread = (max(p50s) - min(p50s)) / np.median(p50s) * 100
        pred_us = None
        if peaks and n == peaks["threads"]:
            pred_us = predict(B, peaks, fused=False)["t_s"] * 1e6
        ratio = f"{p50 / pred_us:>10.2f}x" if pred_us else f"{'n/a':>11}"
        print(f"{n:>4}{B:>5}{p50:>10.1f}{p95:>10.1f}{p99:>10.1f}{p50 / B:>10.2f}"
              f"{B / p50 * 1e6:>12,.0f}{(pred_us or float('nan')):>10.1f}{ratio}{spread:>11.1f}%")
        results["runs"][str(n)][str(B)] = {
            "p50_us": p50, "p95_us": p95, "p99_us": p99, "mean_us": float(allts.mean()),
            "std_us": float(allts.std()), "us_per_beat": p50 / B,
            "beats_per_s": B / p50 * 1e6, "pred_us": pred_us, "p50_round_spread_pct": spread,
            "samples_us": [round(float(v), 3) for v in allts]}

    if not a.no_profile:
        torch.set_num_threads(default_threads)
        for B in (1, 256):
            if B in a.batches:
                text = run_profile(model, x, B)
                print(f"\n=== PyTorch profiler, batch {B} (200 iterations) ===\n{text}")
                with open(os.path.join(os.path.dirname(a.out) or ".", f"profile_cpu_bs{B}.txt"), "w") as f:
                    f.write(text)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nsaved", a.out)


if __name__ == "__main__":
    main()