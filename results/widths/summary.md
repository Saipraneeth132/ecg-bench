# Model-size sweep: fastest device by width and batch size

p50 latency in microseconds per call. CPU best = lowest of OpenVINO default and fixed thread settings.
Winner = lowest p50 among CPU best, GPU and NPU.

## Width 1x (9,477 parameters, 1.13 MFLOPs per beat)

| Batch | CPU best | GPU | NPU | Winner | Winner us per beat | Winner GFLOP/s |
|---|---|---|---|---|---|---|
| 1 | 106 | 327 | 466 | CPU | 105.8 | 11 |
| 4 | 127 | 266 | 485 | CPU | 31.9 | 35 |
| 16 | 258 | 283 | 497 | CPU | 16.1 | 70 |
| 64 | 620 | 802 | 858 | CPU | 9.7 | 116 |
| 256 | 1,653 | 2,017 | 1,934 | CPU | 6.5 | 174 |
| 512 | 2,482 | 3,743 | 2,976 | CPU | 4.8 | 232 |

## Width 2x (36,357 parameters, 4.33 MFLOPs per beat)

| Batch | CPU best | GPU | NPU | Winner | Winner us per beat | Winner GFLOP/s |
|---|---|---|---|---|---|---|
| 1 | 123 | 210 | 423 | CPU | 122.8 | 35 |
| 4 | 221 | 240 | 483 | CPU | 55.3 | 78 |
| 16 | 519 | 411 | 589 | GPU | 25.7 | 169 |
| 64 | 1,572 | 1,557 | 1,467 | NPU | 22.9 | 189 |
| 256 | 3,456 | 3,813 | 2,924 | NPU | 11.4 | 379 |
| 512 | 6,219 | 7,727 | 5,440 | NPU | 10.6 | 408 |

## Width 4x (142,341 parameters, 17.00 MFLOPs per beat)

| Batch | CPU best | GPU | NPU | Winner | Winner us per beat | Winner GFLOP/s |
|---|---|---|---|---|---|---|
| 1 | 256 | 235 | 456 | GPU | 234.9 | 72 |
| 4 | 528 | 320 | 519 | GPU | 80.0 | 213 |
| 16 | 1,581 | 704 | 804 | GPU | 44.0 | 387 |
| 64 | 4,059 | 3,280 | 2,383 | NPU | 37.2 | 456 |
| 256 | 15,318 | 8,209 | 5,635 | NPU | 22.0 | 772 |
| 512 | 23,490 | 19,620 | 20,614 | GPU | 38.3 | 444 |

## Width 8x (563,205 parameters, 67.32 MFLOPs per beat)

| Batch | CPU best | GPU | NPU | Winner | Winner us per beat | Winner GFLOP/s |
|---|---|---|---|---|---|---|
| 1 | 477 | 307 | 491 | GPU | 306.6 | 220 |
| 4 | 1,540 | 478 | 574 | GPU | 119.4 | 564 |
| 16 | 2,914 | 1,205 | 1,250 | GPU | 75.3 | 894 |
| 64 | 10,996 | 5,137 | 3,535 | NPU | 55.2 | 1,219 |
| 256 | 44,156 | 14,443 | 12,352 | NPU | 48.3 | 1,395 |
| 512 | 125,375 | 36,900 | 24,138 | NPU | 47.1 | 1,428 |
