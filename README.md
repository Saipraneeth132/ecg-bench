# ECG heartbeat classifier: cross-hardware benchmark

Goal: benchmark a small 1D-CNN (MIT-BIH arrhythmia beats) across CPU, GPU, NPU and other devices,
and explain the differences with FLOP counts, a roofline model and a profiler.

## Data
Kaggle "ECG Heartbeat Categorization Dataset" (MIT-BIH, real patient ECG). Not included in this repo.
Download `mitbih_train.csv` and `mitbih_test.csv` into `data/`.

## Run
    python src\train.py --data_dir data --epochs 10
    python src\flops.py
    python src\measure_peaks.py --out results\peaks_cpu.json
    python src\roofline.py --peaks results\peaks_cpu.json

## Status
Work in progress: CPU baseline first, then GPU, NPU, and other devices.
