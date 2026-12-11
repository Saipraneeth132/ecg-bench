# Model-size sweep: fastest device by width and batch size

p50 latency in microseconds per call. CPU best = lowest of OpenVINO default and fixed thread settings.
Winner = lowest p50 among CPU best, GPU and NPU.

## Width 1x (9,477 parameters, 1.13 MFLOPs per beat)

| Batch | CPU best | GPU | NPU | Winner | Winner us per beat | Winner GFLOP/s |
|---|---|---|---|---|---|---|
| 1 | 63 | 118 | 392 | CPU | 63.2 | 18 |
| 4 | 116 | 219 | 403 | CPU | 28.9 | 39 |
| 16 | 189 | 285 | 496 | CPU | 11.8 | 95 |
| 64 | 417 | 646 | 708 | CPU | 6.5 | 173 |
| 256 | 1,393 | 2,357 | 1,832 | CPU | 5.4 | 207 |
| 512 | 2,228 | 4,506 | 2,913 | CPU | 4.4 | 259 |

## Width 2x (36,357 parameters, 4.33 MFLOPs per beat)

| Batch | CPU best | GPU | NPU | Winner | Winner us per beat | Winner GFLOP/s |
|---|---|---|---|---|---|---|
| 1 | 107 | 211 | 400 | CPU | 107.1 | 40 |
| 4 | 180 | 241 | 436 | CPU | 45.0 | 96 |
| 16 | 379 | 414 | 553 | CPU | 23.7 | 183 |
| 64 | 998 | 1,322 | 1,148 | CPU | 15.6 | 278 |
| 256 | 3,627 | 4,270 | 2,882 | NPU | 11.3 | 385 |
| 512 | 5,376 | 8,538 | 5,194 | NPU | 10.1 | 427 |

## Width 4x (142,341 parameters, 17.00 MFLOPs per beat)

| Batch | CPU best | GPU | NPU | Winner | Winner us per beat | Winner GFLOP/s |
|---|---|---|---|---|---|---|
| 1 | 158 | 250 | 411 | CPU | 158.4 | 107 |
| 4 | 405 | 357 | 490 | GPU | 89.2 | 190 |
| 16 | 1,457 | 608 | 712 | GPU | 38.0 | 448 |
| 64 | 3,410 | 1,999 | 1,901 | NPU | 29.7 | 572 |
| 256 | 12,581 | 9,619 | 5,630 | NPU | 22.0 | 773 |
| 512 | 27,147 | 17,010 | 12,273 | NPU | 24.0 | 709 |

## Width 8x (563,205 parameters, 67.32 MFLOPs per beat)

| Batch | CPU best | GPU | NPU | Winner | Winner us per beat | Winner GFLOP/s |
|---|---|---|---|---|---|---|
| 1 | 645 | 504 | 537 | GPU | 504.4 | 133 |
| 4 | 1,508 | 540 | 578 | GPU | 134.9 | 499 |
| 16 | 2,946 | 1,814 | 1,314 | NPU | 82.1 | 820 |
| 64 | 10,826 | 5,491 | 3,481 | NPU | 54.4 | 1,238 |
| 256 | 38,825 | 20,041 | 12,270 | NPU | 47.9 | 1,405 |
| 512 | 132,353 | 35,489 | 23,958 | NPU | 46.8 | 1,439 |
