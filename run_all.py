"""One-command pipeline for the ECG benchmark project.

Runs: train -> export_onnx -> bench_cpu -> bench_ort -> bench_ov -> eval_devices -> quantize_int8 -> make_report

Examples:
  python run_all.py --data-dir data --out results/final --skip-train
  python run_all.py --data-dir data --out results/final --threads 1 2 4 8 16 --rounds 5 --seed 0
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"


def run(cmd: list[str]) -> None:
    printable = " ".join(cmd)
    print(f"\n$ {printable}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default=os.path.join("results", "final"))
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-train", action="store_true", help="reuse existing weights in --out")
    ap.add_argument("--python", default=sys.executable, help="Python executable to use for child steps")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    py = args.python
    data_dir = args.data_dir
    threads = [str(t) for t in args.threads]
    rounds = str(args.rounds)
    seed = str(args.seed)

    weights = out / "ecg_baseline.pt"
    metrics = out / "baseline_metrics.json"
    peaks = out / "peaks_cpu.json"
    pytorch_json = out / "pytorch.json"
    ort_json = out / "ort.json"
    ov_json = out / "ov.json"
    dyn_onnx = out / "ecg_dyn.onnx"
    int8_json = out / "int8_accuracy.json"

    if not args.skip_train:
        run([py, str(SRC / "train.py"), "--data_dir", data_dir, "--out_dir", str(out), "--seed", seed])
    else:
        if not weights.exists():
            raise SystemExit(f"--skip-train set but weights not found: {weights}")
        print(f"Skipping training; using existing weights: {weights}")

    run([py, str(SRC / "export_onnx.py"), "--data_dir", data_dir, "--weights", str(weights), "--out_dir", str(out)])
    run([py, str(SRC / "measure_peaks.py"), "--out", str(peaks)])
    run([py, str(SRC / "bench_cpu.py"), "--data_dir", data_dir, "--weights", str(weights),
         "--peaks", str(peaks), "--threads", *threads, "--rounds", rounds, "--seed", seed,
         "--ref_dir", str(out), "--out", str(pytorch_json), "--no_profile"])
    run([py, str(SRC / "bench_ort.py"), "--data_dir", data_dir, "--model", str(dyn_onnx),
         "--threads", *threads, "--rounds", rounds, "--seed", seed,
         "--torch_json", str(pytorch_json), "--out", str(ort_json)])
    run([py, str(SRC / "bench_ov.py"), "--data_dir", data_dir, "--model", str(dyn_onnx),
         "--ref_dir", str(out), "--rounds", rounds, "--seed", seed,
         "--cpu_threads", *threads, "--out", str(ov_json)])
    run([py, str(SRC / "eval_devices.py"), "--data_dir", data_dir, "--model", str(dyn_onnx),
         "--weights", str(weights), "--out", str(out / "accuracy_devices.json")])
    run([py, str(SRC / "quantize_int8.py"), "--data_dir", data_dir, "--fp32", str(dyn_onnx),
         "--out", str(int8_json)])
    run([py, str(SRC / "make_report.py"), "--dir", str(out), "--peaks", str(peaks)])

    print("\nPipeline complete.")
    print(f"Outputs: {out}")
    if metrics.exists():
        print(f"Training metrics: {metrics}")


if __name__ == "__main__":
    main()
