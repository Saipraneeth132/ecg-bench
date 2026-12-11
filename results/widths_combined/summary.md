# Combined model-size sweep (2 runs)

Winner = lowest mean p50 over runs (CPU = best of its thread settings); the number is its lead over the runner-up. 'split' = the runs disagreed, so treat the cell as a tie.

| Width | B=1 | B=4 | B=16 | B=64 | B=256 | B=512 |
|---|---|---|---|---|---|---|
| 1x (1.1 MFLOPs) | CPU (2.6x) | CPU (2.0x) | CPU (1.3x) | CPU (1.4x) | CPU (1.2x) | CPU (1.3x) |
| 2x (4.3 MFLOPs) | CPU (1.8x) | CPU (1.2x) | split: GPU/CPU | split: NPU/CPU | NPU (1.2x) | NPU (1.1x) |
| 4x (17.0 MFLOPs) | split: GPU/CPU | GPU (1.4x) | GPU (1.2x) | NPU (1.2x) | NPU (1.6x) | split: GPU/NPU |
| 8x (67.3 MFLOPs) | GPU (1.3x) | GPU (1.1x) | split: GPU/NPU | NPU (1.5x) | NPU (1.4x) | NPU (1.5x) |

Mean p50 latency (microseconds) behind each cell:

| Width | Batch | CPU best | GPU | NPU | Runs agree |
|---|---|---|---|---|---|
| 1x | 1 | 84 | 223 | 429 | yes |
| 1x | 4 | 122 | 242 | 444 | yes |
| 1x | 16 | 223 | 284 | 496 | yes |
| 1x | 64 | 518 | 724 | 783 | yes |
| 1x | 256 | 1,523 | 2,187 | 1,883 | yes |
| 1x | 512 | 2,355 | 4,124 | 2,944 | yes |
| 2x | 1 | 115 | 211 | 412 | yes |
| 2x | 4 | 201 | 241 | 460 | yes |
| 2x | 16 | 449 | 413 | 571 | NO |
| 2x | 64 | 1,285 | 1,439 | 1,307 | NO |
| 2x | 256 | 3,542 | 4,041 | 2,903 | yes |
| 2x | 512 | 5,798 | 8,133 | 5,317 | yes |
| 4x | 1 | 207 | 242 | 433 | NO |
| 4x | 4 | 467 | 338 | 505 | yes |
| 4x | 16 | 1,519 | 656 | 758 | yes |
| 4x | 64 | 3,734 | 2,639 | 2,142 | yes |
| 4x | 256 | 13,950 | 8,914 | 5,632 | yes |
| 4x | 512 | 25,319 | 18,315 | 16,444 | NO |
| 8x | 1 | 561 | 406 | 514 | yes |
| 8x | 4 | 1,524 | 509 | 576 | yes |
| 8x | 16 | 2,930 | 1,510 | 1,282 | NO |
| 8x | 64 | 10,911 | 5,314 | 3,508 | yes |
| 8x | 256 | 41,491 | 17,242 | 12,311 | yes |
| 8x | 512 | 128,864 | 36,195 | 24,048 | yes |