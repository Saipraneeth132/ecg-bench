"""Single source of truth for the model shape (no torch needed here).
model.py builds the network from it; flops.py counts FLOPs/bytes from it."""

INPUT_LEN = 187          # samples per heartbeat (Kaggle MIT-BIH CSV)
N_CLASSES = 5            # N, S, V, F, Q
CLASSES = ["N", "S", "V", "F", "Q"]

# (in_channels, out_channels, kernel_size) -- each block is
# Conv1d(padding=k//2) -> BatchNorm1d -> ReLU -> MaxPool1d(2)
CONV_BLOCKS = [(1, 16, 7), (16, 32, 5), (32, 64, 3)]
POOL = 2