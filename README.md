# ecg-bench

![Python](https://img.shields.io/badge/Python-3.14.2-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15.0%2Bcpu-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.32.0-005CED?logo=onnx&logoColor=white)
![OpenVINO](https://img.shields.io/badge/OpenVINO-2026.5.0-0071C5?logo=intel&logoColor=white)
![Target](https://img.shields.io/badge/Target-Intel%20Core%20Ultra%207%20155H-0071C5?logo=intel&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-pytest-2ea44f)

Benchmarks a 9,477-parameter 1D CNN for single-beat MIT-BIH ECG classification across Intel Core Ultra 7 155H CPU, Arc iGPU, and AI Boost NPU.
Main takeaway (verified, Kaggle beat-wise/patient-mixed split; single seed 0): **macro F1 0.8511 / accuracy 96.63%**; per-class F1 N 0.982 / S 0.653 / V 0.914 / F 0.731 / Q 0.975 (S and F are weakest). Best B=1 latency is **74.0 us** (ORT CPU, 1t). iGPU/NPU headline numbers below use the stable FP16-requested run (`results/final/ov_fp16.json`); the FP32-hint iGPU figure is numerically unstable and is footnoted, not headlined.

## FP32 → FP16 → INT8 Pareto Summary (measured)

All latency/throughput values read directly from committed benchmark JSONs; accuracy/Macro F1 from `results/final/accuracy_devices.json` (full 21,892-beat test set, Kaggle patient-mixed split). `ΔF1` is vs. the FP32 PyTorch baseline (macro F1 0.8511). Model sizes: FP32 PyTorch checkpoint `ecg_baseline.pt` = 45.73 KB; FP32/FP16 ONNX `ecg_dyn.onnx` = 38.38 KB; INT8 `ecg_int8_minmax_uint8_per_channel.onnx` = 21.35 KB.

| Runtime / Device & Precision | Params | Model size (MB) | Accuracy (%) | Macro F1 | ΔF1 vs FP32 | p50 (ms) B=1 | p95 (ms) B=1 | Throughput @ B=256 (beats/s) | Speedup vs FP32 PyTorch | Size reduction vs FP32 PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU / PyTorch FP32 (baseline) | 9,477 | 0.045 | 96.63 | 0.8511 | 0.0000 | 0.230 | 0.470 | 47,449 | 1.00x | 1.00x |
| CPU / ONNX Runtime FP32 | 9,477 | 0.037 | 96.63 | 0.8511 | 0.0000 | 0.074 | 0.126 | 39,938 | 3.11x | 1.19x |
| CPU / OpenVINO FP32 | 9,477 | 0.037 | 96.63 | 0.8511 | 0.0000 | 0.250 | 0.443 | 118,379 | 0.92x | 1.19x |
| Arc iGPU / OpenVINO FP16 (stable) | 9,477 | 0.037 | 96.64 | 0.8514 | +0.0003 | 1.007 | 3.277 | 86,752 | 0.23x | 1.19x |
| AI Boost NPU / OpenVINO FP16 (stable) | 9,477 | 0.037 | 96.63 | 0.8511 | -0.0001 | 0.787 | 1.034 | 50,755 | 0.29x | 1.19x |
| CPU / ONNX Runtime INT8 | 9,477 | 0.021 | 96.60 | 0.8503 | -0.0008 | 0.060 | 0.099 | 68,686* | 3.87x | 2.14x |

\* INT8 B=256 throughput from `results/final/int8_bench.json` (ORT CPU, 1 thread); the INT8 speed grid uses seeded synthetic inputs for latency scaling only — accuracy is measured on real `mitbih_test.csv` beats. Peak throughput may be higher at larger batches; see `results/final/summary.md` for full sweeps and spread tables.

![Pareto: latency vs. Macro F1](docs/pareto_latency_f1.png)
*Single-stream p50 latency (ms) vs. Macro F1, colored by precision and shaped by device. Points read directly from `results/final/*.json` (no hardcoded numbers).*

## Hero Visual

![ECG benchmark comparison](results/final/comparison.png)
*Regenerated Phase 3 benchmark comparison (p50/p99 latency, throughput, thread sweep, effective compute rate) on Intel Core Ultra 7 155H.*

## Key Results (At a Glance)

Full sweeps, spread tables, FP16-requested run, and caveats: [`results/final/summary.md`](results/final/summary.md).

| Device / Runtime | Precision requested | B=1 p50 | B=64 p50 | Throughput @ B=256 (measured) | Accuracy / Macro F1 |
|---|---|---|---|---|---|
| CPU / PyTorch (`torch 2.15.0+cpu`) | FP32 | 230.3 us (1t) | 1,853.7 us (16t) | 47,449 beats/s (8t, p50 5,395.3 us) | 96.63% / 0.8511 |
| CPU / ONNX Runtime 1.32.0 | FP32 | 74.0 us (1t) | 1,977.4 us (8t) | 39,938 beats/s (8t, p50 6,409.9 us) | 96.63% / 0.8511 |
| CPU / OpenVINO 2026.5.0 | FP32 | 250.1 us | 1,078.5 us | 118,379 beats/s (p50 2,162.6 us) | 96.63% / 0.8511 |
| Arc iGPU / OpenVINO 2026.5.0 | FP16 (stable run) | 1,007.2 us | 1,403.9 us | 86,752 beats/s (p50 2,951.0 us) | 96.64% / 0.8514 |
| AI Boost NPU / OpenVINO 2026.5.0 | FP16 (stable run) | 787.0 us | 2,142.0 us | 50,755 beats/s (p50 5,043.9 us) | 96.63% / 0.8511 |

*Notes:* "Precision requested" is the INFERENCE_PRECISION_HINT passed at compile time. Latency/throughput cells are measured at B=256 from committed artifacts (`results/final/pytorch.json`, `results/final/ort.json`, `results/final/ov.json` for CPU; `results/final/ov_fp16.json` for iGPU/NPU); accuracy cells are full-test-set values from `results/final/accuracy_devices.json`. Peak throughput may be higher at larger batches. The FP32-hint iGPU figure of **288,776 beats/s** at B=256 (p50 886.5 us) in `results/final/ov.json` is **numerically unstable** — the FP32 `INFERENCE_PRECISION_HINT` did not execute cleanly on iGPU (max|logit diff| 12.13, argmax agreement 92.64% vs FP32 reference). It is retained only as a historical caveat and is **not** used as the headline iGPU number; the stable iGPU/NPU comparison above is the FP16-requested run in `results/final/ov_fp16.json`.

## Efficiency & Thermal Profile

- **Roofline (measured, `results/final/peaks_cpu.json`):** CPU matmul peak 483.07 GFLOP/s at 16 threads; memory bandwidth 42.47 GB/s; PyTorch eager op-dispatch overhead ~4.52 us. Ridge point = peak/bandwidth ≈ 11.38 FLOP/byte.
- **Model compute intensity (analytic, `src/flops.py`):** 1,125,557 FLOPs/beat (unfused) / 1,107,733 (fused); bytes/beat 289,428 (unfused) / 145,044 (fused); operational intensity 3.89 (unfused) / 7.64 (fused) FLOP/byte — both below the ridge, so batch-1 inference is **memory/dispatch-bound, not compute-bound** on this CPU.
- **Energy (`src/bench_energy.py`):** standalone, Windows-only; requires the laptop to be on battery (AC unplugged) to read live Windows battery-discharge counters. Not run on this plugged-in machine, so **no system/battery-level telemetry is reported here**. When run, it reports whole-system battery discharge (gross/net W, µJ/beat) via idle-baseline subtraction — explicitly *not* isolated SoC/per-rail accelerator power.
- **Planned next step:** direct watt-level rail profiling on dedicated edge hardware (FPGA / Jetson Orin Nano / Hailo-8).
- **Thermal:** cold-vs-hot checks live in `src/thermal_test.ps1`, `src/compare_thermal.py`, `src/stress_cpu.py` (standalone); no per-rail power or throttling variance is logged in `results/final`.

## Verified Environment (this workspace)

| Component | Verified value |
|---|---|
| OS | Windows 11 (`Windows-11-10.0.26300-SP0`) |
| CPU | Intel(R) Core(TM) Ultra 7 155H (`Intel64 Family 6 Model 170 Stepping 4, GenuineIntel`) |
| Python | 3.14.2 |
| PyTorch | 2.15.0+cpu |
| ONNX Runtime | 1.32.0 |
| OpenVINO | 2026.5.0 |
| NumPy / pandas / scikit-learn | 2.5.5 / 3.1.2 / 1.9.1 |
| onnx / onnxscript | 1.23.2 / 0.7.2 |
| pytest | 8.3.5 |

Environment source of truth: `requirements.txt` and `run_all.py` (which now writes `results/<out>/environment_manifest.json`). Use the same venv/interpreter for all commands.

## Hardware & Runtimes Tested

| Component | Details |
|---|---|
| CPU | Intel Core Ultra 7 155H (P/E/LP hybrid) |
| GPU | Intel(R) Arc(TM) Graphics (iGPU) via OpenVINO GPU plugin |
| NPU | Intel(R) AI Boost via OpenVINO NPU plugin |
| Model | 9,477 params, 1,125,557 unfused FLOPs/beat (analytic) |

## Core Pinning & INT8 Quantization

**Core pinning** (`results/final/core_pin.json`, 5 reps, randomized order, ORT CPU, standalone script):

| Batch | Config | Median p50 (us) | Min..Max p50 (us) | Median p99 (us) |
|---:|---|---:|---:|---:|
| 1 | 1t on one P core | 75.5 | 67.1..114.5 | 170.6 |
| 1 | 1t on one E core | 124.9 | 65.2..236.4 | 278.3 |
| 1 | 1t unpinned | 82.9 | 42.8..280.9 | 256.2 |
| 64 | 4t on 4 P cores | 1,311.6 | 1,249.6..1,402.6 | 2,918.2 |
| 64 | 4t on 4 E cores | 1,887.6 | 1,292.0..4,071.1 | 4,538.2 |
| 64 | 4t unpinned | 1,626.4 | 1,460.9..1,728.7 | 2,802.4 |

**INT8 quantization** (`results/final/int8_accuracy.json`, explicit variant `results/final/ecg_int8_minmax_uint8_per_channel.onnx`):

| Model | Accuracy | Macro F1 | S F1 | F F1 | Changed preds vs FP32 |
|---|---:|---:|---:|---:|---:|
| FP32 reference | 96.63% | 0.8511 | 0.653 | 0.731 | 0 |
| INT8 minmax (uint8, per-channel) | 96.60% | 0.8503 | 0.653 | 0.730 | 58 |
| INT8 percentile (uint8, per-channel) | 96.40% | 0.8434 | 0.638 | 0.714 | 86 |

INT8 latency/speedup is mixed by backend/batch (`results/final/int8_bench.json`).

## Quickstart (Reproducible Commands)

### Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Smoke tests

```powershell
pytest -v
```

### Full pipeline (one command)

```powershell
# Train -> export -> bench -> eval -> quantize -> report (+ environment_manifest.json)
python run_all.py --data-dir data --out results/final --threads 1 2 4 8 16 --rounds 5 --seed 0

# Reuse existing weights (bench/eval/report only; still writes manifest)
python run_all.py --data-dir data --out results/final --threads 1 2 4 8 16 --rounds 5 --seed 0 --skip-train
```

### Pipeline coverage / standalone scripts

`run_all.py` executes (in order): `src/train.py` (unless `--skip-train`), `src/export_onnx.py`, `src/measure_peaks.py`, `src/bench_cpu.py`, `src/bench_ort.py`, `src/bench_ov.py`, `src/eval_devices.py`, `src/quantize_int8.py`, `src/make_report.py`, then writes `environment_manifest.json`.

Standalone (not run by `run_all.py`):
- `src/bench_int8.py` (INT8 latency/accuracy benchmark; use after quantization)
- `src/core_pin.py` (CPU core-pinning sanity check)
- `src/bench_energy.py` (Windows-only, coarse whole-system battery discharge estimate)
- `src/sweep_width.py` / `src/merge_sweeps.py` (width scaling; synthetic/random weights for latency/shape only)
- `thermal_test.ps1` / `src/stress_cpu.py` / `src/compare_thermal.py` (standalone thermal checks)

Windows-specific notes: `bench_energy.py` reads Windows battery discharge counters and must run on battery (AC unplugged) to get a discharge rate; `core_pin.py` uses Windows affinity APIs for full hybrid-core labeling.

### Regenerate specific artifacts

```powershell
# Baseline metrics JSON from raw CSVs (same split logic as training script; uses saved best-epoch selection by val macro-F1)
python src/train.py --data_dir data --out_dir results/final --seed 0

# Environment/accuracy/benchmark artifacts individually
python src/eval_devices.py --data_dir data --model results/final/ecg_dyn.onnx --weights results/final/ecg_baseline.pt --out results/final/accuracy_devices.json
python src/bench_ov.py --data_dir data --model results/final/ecg_dyn.onnx --ref_dir results/final --rounds 5 --seed 0 --cpu_threads 1 2 4 8 16 --out results/final/ov.json
python src/make_report.py --dir results/final --peaks results/final/peaks_cpu.json
```

## Dataset

- Kaggle: [ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) (MIT-BIH-derived CSVs).
- Expected files: `data/mitbih_train.csv`, `data/mitbih_test.csv` (gitignored; `data/` is not committed).
- CSV format: **188 columns per row** = 187 ECG sample features + 1 label.
- Classes (5): `N` (0), `S` (1), `V` (2), `F` (3), `Q` (4).
- **Split used in this repo:** the provided Kaggle CSV train/test split (beat-wise, patient-mixed). The CSVs contain no patient/record IDs, so this repo does **not** claim unseen-patient generalization.

## Methodology & Honest Limitations

- **Patient-mixed split (NOT patient-independent):** Uses the standard Kaggle MIT-BIH CSV train/test split. Because patient IDs are not present in the Kaggle CSVs, unseen-patient generalization is not claimed.
- **Minority-class weakness:** Overall accuracy is 96.63%, but minority classes are weaker (per-class F1: N 0.982, S 0.653, V 0.914, F 0.731, Q 0.975). S/F are materially below N/V/Q.
- **Multi-seed variance (3 seeds):** macro F1 0.8495 ± 0.0070, accuracy 96.60% ± 0.27% (single-seed headline above uses seed 0). Per-class mean ± std: N 0.9816 ± 0.0016, S 0.6506 ± 0.0198, V 0.9121 ± 0.0093, F 0.7306 ± 0.0007, Q 0.9727 ± 0.0040. Full records: `results/final/baseline_metrics_seed_sweep.json`.
- **Future work (not done):** Patient-wise evaluation on original MIT-BIH/WFDB records (e.g., DS1/DS2 inter-patient protocol) is required for clinical-generalization claims.
- **Precision is explicit:** FP32 was requested for the main OV benchmark; device-reported actual precision was CPU FP32, GPU FP16, NPU FP16 (`results/final/ov_fp32.json` / `results/final/accuracy_devices.json`). A separate FP16-requested GPU/NPU run is recorded in `results/final/ov_fp16.json`.
- **FLOPs/scope:** 1,125,557 FLOPs/beat is an analytic/unfused model-structure count (not measured hardware FLOPs). Width-sweep benchmarking uses synthetic/random weights for shape/latency scaling only, not trained accuracy.
- **Energy measurement scope:** `bench_energy.py` measures coarse whole-system Windows battery discharge (plus idle baseline subtraction), not isolated SoC/per-rail power.
- **Historical artifact:** `results/final/check_pt1.json` is an earlier checkpoint sanity check and is not a regenerated Phase 3 benchmark output.
- **Non-clinical:** Benchmark/research artifact only. Not for diagnosis, triage, or patient care.

## Project Structure

```text
ecg-bench/
├── .gitignore
├── README.md
├── requirements.txt
├── run_all.py
├── run_final.ps1
├── run_session.ps1
├── thermal_test.ps1
├── src/
│   ├── bench_cpu.py
│   ├── bench_energy.py      (standalone, Windows battery discharge)
│   ├── bench_int8.py        (standalone INT8 speed/accuracy)
│   ├── bench_ort.py
│   ├── bench_ov.py
│   ├── compare_thermal.py   (standalone thermal compare)
│   ├── config.py
│   ├── core_pin.py          (standalone, Windows-first)
│   ├── eval_devices.py
│   ├── export_onnx.py
│   ├── flops.py
│   ├── make_report.py
│   ├── measure_peaks.py
│   ├── merge_sweeps.py      (standalone)
│   ├── model.py
│   ├── quantize_int8.py
│   ├── roofline.py
│   ├── stats.py
│   ├── stress_cpu.py        (standalone thermal helper)
│   ├── sweep_width.py       (standalone, synthetic/random weights)
│   └── train.py
├── tests/
│   └── test_smoke.py
└── results/
    └── final/               (generated artifacts; includes metrics/bench JSON, plots, logs)
```

## Hardware Selection Guide (from measured data)

- **Lowest single-beat latency (real-time wearable triage):** CPU / ONNX Runtime FP32 — B=1 p50 **0.074 ms**, p95 **0.171 ms** (`results/final/ort.json`).
- **Highest batch throughput (offline screening):** CPU / OpenVINO FP32 — B=256 **118,379 beats/s** (p50 2.16 ms) (`results/final/ov.json`).
- **Smallest storage footprint / quantization trade-off:** INT8 **21.35 KB** vs FP32 PyTorch **45.73 KB** (2.14x smaller); Macro F1 0.8511 → 0.8503 (ΔF1 -0.0008) (`results/final/int8_accuracy.json`).
- **Roofline bottleneck (batch size 1):** operational intensity 7.64 FLOP/byte (fused) is below the 11.38 FLOP/byte ridge → **memory/dispatch-bound, not compute-bound** (`results/final/peaks_cpu.json`, `src/flops.py`).
