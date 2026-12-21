"""One-command pipeline for the ECG benchmark project.

Runs: train -> export_onnx -> bench_cpu -> bench_ort -> bench_ov -> eval_devices -> quantize_int8 -> make_report

Examples:
  python run_all.py --data-dir data --out results/final --skip-train
  python run_all.py --data-dir data --out results/final --threads 1 2 4 8 16 --rounds 5 --seed 0
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"


def run(cmd: list[str]) -> None:
    printable = " ".join(cmd)
    print(f"\n$ {printable}", flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def _pkg_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except Exception:
        return None


def _git_commit() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
        if r.returncode == 0:
            return r.stdout.strip()
    except Exception:
        return None
    return None


def _openvino_devices() -> dict:
    try:
        import openvino as ov  # type: ignore

        core = ov.Core()
        devices = {}
        for dev in core.available_devices:
            info = {"name": str(core.get_property(dev, "FULL_DEVICE_NAME"))}
            for prop in ("INFERENCE_PRECISION_HINT", "EXECUTION_MODE_HINT"):
                try:
                    info[prop] = str(core.get_property(dev, prop))
                except Exception:
                    pass
            devices[str(dev)] = info
        return {"version": getattr(ov, "__version__", None), "devices": devices}
    except Exception as e:
        return {"error": str(e)}


def collect_environment_manifest() -> dict:
    packages = {}
    for name in ["torch", "onnxruntime", "openvino", "numpy", "pandas", "scikit-learn", "onnx", "onnxscript", "matplotlib", "pytest"]:
        packages[name] = _pkg_version(name)
    manifest = {
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "os": {
            "platform": platform.platform(),
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
        },
        "hardware": {
            "processor": platform.processor(),
            "cpu_count_logical": os.cpu_count(),
        },
        "packages": packages,
        "openvino_runtime": _openvino_devices(),
        "git_commit": _git_commit(),
    }
    try:
        import torch  # type: ignore

        manifest["torch_runtime"] = {
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "num_threads": int(torch.get_num_threads()),
        }
    except Exception as e:
        manifest["torch_runtime"] = {"error": str(e)}
    return manifest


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
    manifest_path = out / "environment_manifest.json"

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

    manifest = collect_environment_manifest()
    manifest["pipeline"] = {
        "data_dir": str(data_dir),
        "out_dir": str(out),
        "threads": [int(t) for t in threads],
        "rounds": int(rounds),
        "seed": int(seed),
        "skip_train": bool(args.skip_train),
        "steps": [
            "train (unless --skip-train)",
            "export_onnx",
            "measure_peaks",
            "bench_cpu",
            "bench_ort",
            "bench_ov",
            "eval_devices",
            "quantize_int8",
            "make_report",
        ],
        "not_run_by_pipeline": ["bench_int8.py", "bench_energy.py (Windows-only, standalone)", "core_pin.py (standalone)", "thermal scripts (standalone)"],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved environment manifest: {manifest_path}")

    print("\nPipeline complete.")
    print(f"Outputs: {out}")
    if metrics.exists():
        print(f"Training metrics: {metrics}")


if __name__ == "__main__":
    main()
