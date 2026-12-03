"""Measure this machine's achievable CPU peaks for the roofline model.
    python src\\measure_peaks.py --out results\\peaks_cpu.json
Plug in the laptop, use the best-performance power mode, close other apps.
"""
import argparse
import json
import time

import torch


def best_of(fn, reps=10, warmup=3):
    for _ in range(warmup):
        fn()
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", default="results/peaks_cpu.json")
    a = ap.parse_args()
    if a.threads > 0:
        torch.set_num_threads(a.threads)

    # 1) compute peak: big fp32 matmul (best case for the CPU's math units)
    n = 2048
    A, B = torch.randn(n, n), torch.randn(n, n)
    t = best_of(lambda: A @ B)
    peak_gflops = 2 * n ** 3 / t / 1e9

    # 2) memory bandwidth: copy 256 MB (read + write = 2x bytes)
    size = 64 * 1024 * 1024                       # floats -> 256 MB
    src, dst = torch.empty(size), torch.empty(size)
    src.normal_()
    t = best_of(lambda: dst.copy_(src), reps=10)
    bw_gbs = 2 * size * 4 / t / 1e9

    # 3) per-op dispatch overhead in PyTorch eager mode (tiny op, many calls)
    x = torch.randn(1)
    reps = 20000
    t0 = time.perf_counter()
    for _ in range(reps):
        torch.relu(x)
    overhead_us = (time.perf_counter() - t0) / reps * 1e6

    res = {"device": "cpu", "threads": torch.get_num_threads(),
           "peak_gflops": peak_gflops, "bw_gbs": bw_gbs,
           "op_overhead_us": overhead_us, "torch": torch.__version__}
    print(json.dumps(res, indent=2))
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    print("saved", a.out)


if __name__ == "__main__":
    main()