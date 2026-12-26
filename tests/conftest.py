"""Deterministic synthetic ECG beat fixtures for tests only.

Generates tiny 187-sample, 5-class CSV beats matching the Kaggle MIT-BIH CSV
schema (187 features + 1 label, no header). Never reads or writes data/.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import INPUT_LEN, N_CLASSES  # noqa: E402


def write_synthetic_beat_csv(path, n=40, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, INPUT_LEN), dtype=np.float32)
    # ensure all 5 classes appear at least once
    y = np.arange(n, dtype=np.int64) % N_CLASSES
    pd.DataFrame(np.concatenate([x, y[:, None]], axis=1)).to_csv(path, header=False, index=False)
    return path


@pytest.fixture
def synthetic_csv(tmp_path):
    return write_synthetic_beat_csv(tmp_path / "synthetic_test.csv", n=20, seed=0)
