# ECG benchmark summary

Dataset split (evaluation): Kaggle MIT-BIH CSV (beat-wise, patient-mixed; no patient IDs in CSV). NOT patient-independent.

CPU (reported): Intel64 Family 6 Model 170 Stepping 4, GenuineIntel

FLOPs per beat used for GFLOP/s: 1,125,557 (analytic, unfused). CPU matmul peak: 483 GFLOP/s.

PyTorch reference test accuracy (same patient-mixed split): 96.63%.
OpenVINO benchmark precision requested (this summary file): float32 (INFERENCE_PRECISION_HINT at compile time; applied/fallback details are in the agreement/precision table below).

CPU runtimes show the best thread setting for each batch size. Thread count chosen at each batch size (batch: threads):

- PyTorch CPU: 1: 1, 2: 4, 4: 2, 8: 4, 16: 4, 32: 8, 64: 16, 128: 8, 256: 8, 512: 16
- ONNX Runtime CPU: 1: 1, 2: 4, 4: 1, 8: 4, 16: 16, 32: 8, 64: 16, 128: 4, 256: 8, 512: 8
- OpenVINO CPU: 1: 1, 2: 4, 4: 1, 8: 2, 16: 16, 32: 4, 64: 16, 128: 8, 256: 16, 512: 16

### Median latency per call, p50 (us)

| Batch | PyTorch CPU | ONNX Runtime CPU | OpenVINO CPU | OpenVINO GPU | OpenVINO NPU |
|---|---|---|---|---|---|
| 1 | 230.3 | 74.0 | 94.2 | 183.1 | 516.1 |
| 2 | 575.3 | 128.8 | 116.0 | 173.4 | 494.8 |
| 4 | 675.9 | 193.3 | 189.6 | 167.9 | 488.3 |
| 8 | 826.4 | 274.8 | 252.2 | 255.2 | 463.2 |
| 16 | 1,090.2 | 548.0 | 395.4 | 278.1 | 627.0 |
| 32 | 1,591.3 | 876.5 | 498.6 | 228.1 | 626.8 |
| 64 | 1,853.7 | 1,969.6 | 980.2 | 315.0 | 791.2 |
| 128 | 3,789.2 | 3,012.6 | 1,205.4 | 434.4 | 1,127.3 |
| 256 | 5,395.3 | 6,409.9 | 2,130.7 | 886.5 | 1,748.1 |
| 512 | 12,976.5 | 14,905.7 | 7,144.8 | 1,988.7 | 7,353.8 |

### Tail latency, p99 (us)

| Batch | PyTorch CPU | ONNX Runtime CPU | OpenVINO CPU | OpenVINO GPU | OpenVINO NPU |
|---|---|---|---|---|---|
| 1 | 741.5 | 171.3 | 240.0 | 515.2 | 1,353.5 |
| 2 | 1,762.6 | 225.0 | 459.9 | 509.9 | 1,244.4 |
| 4 | 1,544.9 | 322.6 | 404.1 | 427.1 | 808.3 |
| 8 | 1,575.2 | 533.4 | 565.5 | 836.3 | 753.5 |
| 16 | 2,447.8 | 843.4 | 910.8 | 490.6 | 1,261.5 |
| 32 | 2,466.3 | 1,374.7 | 1,301.6 | 584.1 | 1,181.1 |
| 64 | 3,948.4 | 4,312.1 | 1,618.3 | 612.2 | 1,414.6 |
| 128 | 4,784.3 | 6,051.7 | 1,901.1 | 722.7 | 1,408.7 |
| 256 | 8,998.6 | 9,786.6 | 2,832.7 | 7,715.1 | 2,121.8 |
| 512 | 16,924.6 | 23,669.0 | 10,781.5 | 6,038.1 | 8,573.1 |

### Throughput (beats/s)

| Batch | PyTorch CPU | ONNX Runtime CPU | OpenVINO CPU | OpenVINO GPU | OpenVINO NPU |
|---|---|---|---|---|---|
| 1 | 4,342 | 13,514 | 10,616 | 5,461 | 1,938 |
| 2 | 3,476 | 15,528 | 17,234 | 11,534 | 4,042 |
| 4 | 5,918 | 20,693 | 21,103 | 23,831 | 8,192 |
| 8 | 9,681 | 29,112 | 31,715 | 31,348 | 17,269 |
| 16 | 14,676 | 29,200 | 40,460 | 57,533 | 25,520 |
| 32 | 20,109 | 36,507 | 64,186 | 140,320 | 51,049 |
| 64 | 34,526 | 32,495 | 65,289 | 203,175 | 80,895 |
| 128 | 33,780 | 42,489 | 106,184 | 294,625 | 113,541 |
| 256 | 47,449 | 39,938 | 120,151 | 288,776 | 146,445 |
| 512 | 39,456 | 34,349 | 71,661 | 257,455 | 69,624 |

### Effective GFLOP/s (share of measured CPU matmul peak)

| Batch | PyTorch CPU | ONNX Runtime CPU | OpenVINO CPU | OpenVINO GPU | OpenVINO NPU |
|---|---|---|---|---|---|
| 1 | 4.9 (1%) | 15.2 (3%) | 11.9 (2%) | 6.1 (1%) | 2.2 (0%) |
| 2 | 3.9 (1%) | 17.5 (4%) | 19.4 (4%) | 13.0 (3%) | 4.6 (1%) |
| 4 | 6.7 (1%) | 23.3 (5%) | 23.8 (5%) | 26.8 (6%) | 9.2 (2%) |
| 8 | 10.9 (2%) | 32.8 (7%) | 35.7 (7%) | 35.3 (7%) | 19.4 (4%) |
| 16 | 16.5 (3%) | 32.9 (7%) | 45.5 (9%) | 64.8 (13%) | 28.7 (6%) |
| 32 | 22.6 (5%) | 41.1 (9%) | 72.2 (15%) | 157.9 (33%) | 57.5 (12%) |
| 64 | 38.9 (8%) | 36.6 (8%) | 73.5 (15%) | 228.7 (47%) | 91.1 (19%) |
| 128 | 38.0 (8%) | 47.8 (10%) | 119.5 (25%) | 331.6 (69%) | 127.8 (26%) |
| 256 | 53.4 (11%) | 45.0 (9%) | 135.2 (28%) | 325.0 (67%) | 164.8 (34%) |
| 512 | 44.4 (9%) | 38.7 (8%) | 80.7 (17%) | 289.8 (60%) | 78.4 (16%) |

GPU and NPU percentages are against the CPU peak and are only for scale.

### Run-to-run p50 spread (max-min over median p50, %)

| Batch | PyTorch CPU | ONNX Runtime CPU | OpenVINO CPU | OpenVINO GPU | OpenVINO NPU |
|---|---|---|---|---|---|
| 1 | 34.5% | 60.2% | 41.8% | 12.4% | 24.0% |
| 2 | 24.9% | 8.8% | 66.8% | 55.2% | 25.1% |
| 4 | 24.1% | 67.6% | 67.7% | 11.9% | 15.1% |
| 8 | 16.4% | 37.3% | 38.2% | 7.5% | 7.7% |
| 16 | 34.4% | 16.7% | 43.5% | 14.9% | 7.7% |
| 32 | 19.2% | 20.1% | 11.6% | 40.9% | 29.3% |
| 64 | 62.0% | 18.0% | 39.0% | 27.8% | 12.9% |
| 128 | 8.7% | 69.3% | 15.6% | 10.7% | 3.3% |
| 256 | 51.9% | 14.7% | 8.0% | 21.1% | 5.1% |
| 512 | 9.2% | 31.2% | 15.8% | 27.9% | 39.5% |

Lower is better; large spread indicates timer/scheduler noise or DVFS/boost effects.

### Accuracy / agreement (full test set, from accuracy_devices.json; reference=PyTorch FP32)

| Engine/device | Accuracy | Macro F1 | N F1 | S F1 | V F1 | F F1 | Q F1 | Max |logit diff| vs ref |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch FP32 | 96.63% | 0.8511 | 0.982 | 0.653 | 0.914 | 0.731 | 0.975 | 0.00e+00 |
| ONNX Runtime CPU | 96.63% | 0.8511 | 0.982 | 0.653 | 0.914 | 0.731 | 0.975 | 2.19e-05 |
| OpenVINO CPU | 96.63% | 0.8511 | 0.982 | 0.653 | 0.914 | 0.731 | 0.975 | 2.19e-05 |
| OpenVINO GPU | 96.64% | 0.8514 | 0.982 | 0.655 | 0.915 | 0.731 | 0.975 | 6.37e-02 |
| OpenVINO NPU | 96.63% | 0.8511 | 0.982 | 0.653 | 0.914 | 0.731 | 0.975 | 4.74e-02 |

### INT8 accuracy (from int8_accuracy.json)

| Model | Accuracy | Macro F1 | N F1 | S F1 | V F1 | F F1 | Q F1 | Changed preds vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fp32 | 96.63% | 0.8511 | 0.982 | 0.653 | 0.914 | 0.731 | 0.975 | 0 |
| int8_minmax | 96.60% | 0.8503 | 0.982 | 0.653 | 0.915 | 0.730 | 0.973 | 58 |
| int8_percentile | 96.40% | 0.8434 | 0.980 | 0.638 | 0.912 | 0.714 | 0.974 | 86 |

Note: S (supraventricular) and F (fusion) remain the weakest classes despite ~96.6% overall accuracy; this is expected with the class-imbalanced MIT-BIH ECG dataset and this beat-wise, patient-mixed split (not a patient-independent/generalization claim).

### CPU thread sweep, batch 1, p50 (us)

| Threads | PyTorch | ONNX Runtime | OpenVINO |
|---|---|---|---|
| 1 | 230.3 | 74.0 | 94.2 |
| 2 | 385.3 | 79.6 | 125.4 |
| 4 | 287.8 | 107.6 | - |
| 8 | 459.9 | 101.7 | 166.2 |
| 16 | 349.5 | 162.2 | 352.9 |

### CPU thread sweep, batch 256, p50 (us)

| Threads | PyTorch | ONNX Runtime | OpenVINO |
|---|---|---|---|
| 1 | 18,190.1 | 10,044.3 | 5,591.4 |
| 2 | - | - | 4,380.4 |
| 4 | 9,545.2 | 6,858.2 | 2,556.2 |
| 8 | 5,395.3 | 6,409.9 | 2,228.0 |
| 16 | 6,520.0 | 7,298.4 | 2,130.7 |

### Output agreement / precision (OpenVINO, first 1,984 test beats)

| Device | Precision requested | Hint applied (compiled) | Device default hint | Max logit diff | Argmax agreement |
|---|---|---|---|---:|---:|
| CPU | float32 | - | <Type: 'float32'> | 2.05e-05 | 100.00% |
| GPU | float32 | - | <Type: 'float16'> | 1.21e+01 | 92.64% |
| NPU | float32 | - | <Type: 'float16'> | 2.89e-02 | 100.00% |

Semantics: 'Hint applied' is the INFERENCE_PRECISION_HINT on the compiled model; 'Device default hint' is the OpenVINO device property before compile. Actual per-op runtime precision is not directly exposed by OpenVINO; rows with large max-logit-diff or low argmax agreement indicate the requested hint did not execute cleanly.

WARNING (GPU): max|logit diff| 1.21e+01 / argmax agreement 92.64% vs FP32 reference despite FP32 request; requested hint did not execute cleanly on this device (device-default hint reported FP16)

### OpenVINO FP16-requested run (separate artifact: ov_fp16.json; GPU/NPU)

| Device | Precision requested | Hint applied (compiled) | B=1 p50 us | B=64 p50 us | B=256 p50 us | B=64 p50 spread % |
|---|---|---|---:|---:|---:|---:|
| GPU | float16 | - | 1,007.2 | 1,403.8 | 2,950.9 | 44.6 |
| NPU | float16 | - | 787.0 | 2,141.9 | 5,043.9 | 43.8 |

Note: ov_fp16.json is a separate FP16-requested benchmark artifact; it is not the same as ov_fp32.json (FP32-requested run).

### Core-pinning sanity check (median p50 us, min..max across reps)

| Batch | Config | Median p50 us | Min..Max p50 us | Median p99 us |
|---:|---|---:|---:|---:|
| 1 | 1t on one P core | 75.5 | 67.1..114.5 | 170.6 |
| 1 | 1t on one E core | 124.8 | 65.2..236.4 | 278.3 |
| 1 | 1t unpinned | 82.9 | 42.8..280.9 | 256.2 |
| 1 | 4t on 4 P cores | 73.5 | 60.8..145.5 | 334.5 |
| 1 | 4t on 4 E cores | 155.4 | 68.1..354.1 | 268.6 |
| 1 | 4t unpinned | 100.4 | 82.0..274.9 | 254.4 |
| 1 | 16t unpinned | 149.3 | 140.7..318.5 | 337.4 |
| 64 | 1t on one P core | 2139.9 | 1858.8..2772.6 | 3864.7 |
| 64 | 1t on one E core | 3227.6 | 2533.4..4533.4 | 5112.4 |
| 64 | 1t unpinned | 2402.7 | 1983.2..2677.7 | 4198.9 |
| 64 | 4t on 4 P cores | 1311.6 | 1249.6..1402.6 | 2918.2 |
| 64 | 4t on 4 E cores | 1887.6 | 1292.0..4071.1 | 4538.2 |
| 64 | 4t unpinned | 1626.4 | 1460.8..1728.7 | 2802.4 |
| 64 | 16t unpinned | 1964.2 | 1908.1..2399.0 | 4650.9 |

## Caveats / methodology notes

- **Patient-mixed MIT-BIH split (beat-wise, NOT patient-independent):** uses the standard Kaggle MIT-BIH CSV train/test split. The Kaggle CSVs do not contain patient/record IDs, so unseen-patient generalization cannot be claimed from this artifact.
- **Minority-class weakness:** overall accuracy is ~96.6%, but S and F F1 are materially lower than N/V/Q (see per-class table).
- **Future work (not done here):** patient-wise evaluation using the original MIT-BIH/WFDB record split (e.g., DS1/DS2-style inter-patient protocol) is required for clinical-generalization claims.
- **FLOPs are analytic/unfused** (from model structure), not measured hardware FLOPs; useful for relative compute intensity only.
- **Width sweep uses synthetic/random weights** for speed-shape/latency scaling only (not trained accuracy).
- **Precision matters:** CPU/GPU/NPU comparisons should be read with requested vs applied hint (see agreement table); devices can refuse a hint (fallback) or deviate numerically (see precision warnings). FP16-requested runs are reported separately (ov_fp16.json).
- **Standalone / Windows-specific measurements:** `bench_energy.py` is a coarse whole-system Windows battery-discharge estimate (not isolated per-rail power). `core_pin.py` is a standalone sanity check (Windows-first). `thermal_test.ps1`/`compare_thermal.py` are standalone thermal checks.
- **check_pt1.json is historical:** it records an earlier checkpoint sanity check and is not the regenerated Phase 3 benchmark output.
- **Not clinical:** benchmark/research artifact only; not for diagnosis, triage, or patient care.
