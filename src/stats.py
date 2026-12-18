"""Small stats helpers used by benchmarks."""
import numpy as np


def percentile_summary(samples, qs=(50, 95, 99)):
    vals = np.percentile(samples, qs)
    return {f"p{int(q)}": float(v) for q, v in zip(qs, vals)}
