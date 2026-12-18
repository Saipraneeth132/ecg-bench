# ecg-bench

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15.0%2Bcpu-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.24.4-005CED?logo=onnx&logoColor=white)
![OpenVINO](https://img.shields.io/badge/OpenVINO-2026.0.0-0071C5?logo=intel&logoColor=white)
![Target](https://img.shields.io/badge/Target-Intel%20Core%20Ultra%207%20155H-0071C5?logo=intel&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-8%20passing-2ea44f)

Benchmarks a 9,477-parameter 1D CNN for single-beat MIT-BIH ECG classification across Intel Core Ultra 7 155H CPU, Arc iGPU, and AI Boost NPU.
Main takeaway (verified, FP32-requested Phase 3 rerun): **96.63% accuracy / 0.8511 macro F1**; best B=1 latency is **74.0 us** (ORT CPU, 1t) and peak measured throughput is **800,431 beats/s** (OpenVINO GPU, B=256, p50 320.0 us).

## Hero Visual

![ECG benchmark comparison](results/final/comparison.png)
*Regenerated Phase 3 benchmark comparison (p50/p99 latency, throughput, thread sweep, effective compute rate) on Intel Core Ultra 7 155H.*

## Key Results (At a Glance)

Full sweeps, spread tables, FP16-requested run, and caveats: [`results/final/summary.md`](results/final/summary.md).

| Device / Runtime | Precision (Req / Actual) | B=1 p50 | B=64 p50 | Peak Throughput (measured) | Accuracy / Macro F1 |
|---|---|---:|---:|---:|---:|
| CPU / PyTorch (`torch 2.15.0+cpu`) | FP32 / FP32 | 230.3 us (1t) | 1,853.7 us (16t) | 208,649 beats/s @ B=256 (8t, p50 1,227.1 us) | 96.63% / 0.8511 |
| CPU / ONNX Runtime 1.24.4 | FP32 / FP32 | 74.0 us (1t) | 1,969.6 us (16t) | 175,566 beats/s @ B=256 (8t, p50 1,458.1 us) | 96.63% / 0.8511 |
| CPU / OpenVINO 2026.0.0 | FP32 / FP32 | 75.6 us (1t, CPU thread setting) | 980.3 us (16t) | 254,139 beats/s @ B=512 (16t, p50 2,014.6 us) | 96.63% / 0.8511 |
| Arc iGPU / OpenVINO 2026.0.0 | FP32 / FP16 (device-reported) | 327.9 us | 315.0 us | 800,431 beats/s @ B=256 (p50 319.8 us) | 96.64% / 0.8514 |
| AI Boost NPU / OpenVINO 2026.0.0 | FP32 / FP16 (device-reported) | 417.2 us | 791.2 us | 320,900 beats/s @ B=256 (p50 797.8 us) | 96.63% / 0.8511 |

*Notes:* "Req / Actual" reflects benchmark request vs device-reported precision in JSON (`results/final/ov_fp32.json`, `results/final/accuracy_devices.json`). A separate FP16-requested GPU/NPU run is recorded in `results/final/ov_fp16.json`.

## Hardware & Runtimes Tested

| Component | Details |
|---|---|
| CPU | Intel Core Ultra 7 155H (`Intel64 Family 6 Model 170 Stepping 4, GenuineIntel`) |
| GPU | Intel(R) Arc(TM) Graphics (iGPU) via OpenVINO GPU plugin |
| NPU | Intel(R) AI Boost via OpenVINO NPU plugin |
| OS | Windows 11 (`Windows-11-10.0.26300-SP0`) |
| Python | 3.14.2 (benchmark env metadata) |
| Model | 9,477 params, 1,125,557 unfused FLOPs/beat (analytic) |
| Key packages | `torch==2.15.0+cpu`, `onnxruntime==1.24.4`, `openvino==2026.0.0`, `onnx==1.21.0`, `numpy==2.4.4`, `pandas==3.0.2` |

## Core Pinning & INT8 Quantization

**Core pinning** (`results/final/core_pin.json`, 5 reps, randomized order, ORT CPU):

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

INT8 latency/speedup is mixed by backend/batch (see `results/final/int8_bench.json` and summary).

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

### Full pipeline

```powershell
# Train -> export -> bench -> eval -> quantize -> report
python run_all.py --data-dir data --out results/final --threads 1 2 4 8 16 --rounds 5 --seed 0

# Reuse existing weights (bench/eval/report only)
python run_all.py --data-dir data --out results/final --threads 1 2 4 8 16 --rounds 5 --seed 0 --skip-train
```

## Dataset

- Kaggle: [ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) (MIT-BIH-derived CSVs).
- Expected files: `data/mitbih_train.csv`, `data/mitbih_test.csv` (gitignored; `data/` is not committed).
- CSV format: **188 columns per row** = 187 ECG sample features + 1 label.
- Classes (5): `N` (0), `S` (1), `V` (2), `F` (3), `Q` (4).

## Methodology & Honest Limitations

- **Patient-mixed split:** Uses the standard Kaggle MIT-BIH CSV train/test split (not inter-patient). Results can overestimate generalization to unseen patients.
- **Per-class imbalance:** Overall accuracy is 96.63%, but minority classes are weaker (per-class F1: N 0.982, S 0.653, V 0.914, F 0.731, Q 0.975).
- **Precision is explicit:** FP32 was requested for the main OV benchmark; device-reported actual precision was CPU FP32, GPU FP16, NPU FP16 (`results/final/ov_fp32.json` / `results/final/accuracy_devices.json`). A separate FP16-requested GPU/NPU run is recorded in `results/final/ov_fp16.json`.
- **FLOPs/scope:** 1,125,557 FLOPs/beat is an analytic/unfused model-structure count (not measured hardware FLOPs). Width-sweep benchmarking uses synthetic/random weights for shape/latency scaling, not trained accuracy.
- **Historical artifact:** `results/final/check_pt1.json` is an earlier checkpoint sanity check and is not a regenerated Phase 3 benchmark output.
- **Non-clinical:** Benchmark/research artifact only. Not for diagnosis, triage, or patient care.

## Project Structure

```text
ecg-bench/
??? .gitignore
??? README.md
??? requirements.txt
??? run_all.py
??? run_final.ps1
??? run_session.ps1
??? thermal_test.ps1
??? src/
?   ??? bench_cpu.py
?   ??? bench_energy.py
?   ??? bench_int8.py
?   ??? bench_ort.py
?   ??? bench_ov.py
?   ??? check_ptq.py
?   ??? compare_thermal.py
?   ??? config.py
?   ??? core_pin.py
?   ??? data.py
?   ??? eval_devices.py
?   ??? export_onnx.py
?   ??? flops.py
?   ??? make_report.py
?   ??? measure_peaks.py
?   ??? model.py
?   ??? quantize_int8.py
?   ??? roofline.py
?   ??? stats.py
?   ??? stress_cpu.py
?   ??? sweep_width.py
?   ??? train.py
??? tests/
?   ??? test_smoke.py
??? results/
    ??? final/
        ??? accuracy_devices.json
        ??? baseline_metrics.json
        ??? check_pt1.json
        ??? comparison.png
        ??? core_pin.json
        ??? int8_accuracy.json
        ??? int8_bench.json
        ??? ort.json
        ??? ov.json
        ??? ov_fp16.json
        ??? ov_fp32.json
        ??? peaks_cpu.json
        ??? pytorch.json
        ??? run_log.txt
        ??? summary.md
```
