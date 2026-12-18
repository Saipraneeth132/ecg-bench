import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Make src importable
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from config import CLASSES, INPUT_LEN, N_CLASSES
from flops import layer_table, totals
from model import ECGNet
from quantize_int8 import quant_variant_name, quantized_model_path
from stats import percentile_summary


def _write_synthetic_csv(path: Path, n: int = 40, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, INPUT_LEN), dtype=np.float32)
    # ensure all 5 classes appear at least once
    y = np.arange(n, dtype=np.int64) % N_CLASSES
    df = pd.DataFrame(np.concatenate([x, y[:, None]], axis=1))
    df.to_csv(path, header=False, index=False)
    return path


def test_synthetic_csv_fixture_and_model_forward(tmp_path: Path):
    csv_path = _write_synthetic_csv(tmp_path / "synthetic_test.csv", n=20)
    df = pd.read_csv(csv_path, header=None)
    assert df.shape == (20, INPUT_LEN + 1)
    x = torch.from_numpy(df.iloc[:, :-1].values.astype(np.float32)).unsqueeze(1)
    y = df.iloc[:, -1].values.astype(np.int64)
    assert set(np.unique(y).tolist()) == {0, 1, 2, 3, 4}

    model = ECGNet()
    model.eval()
    with torch.no_grad():
        out = model(x[:4])
    assert out.shape == (4, N_CLASSES)


def test_forward_output_shape():
    model = ECGNet()
    model.eval()
    x = torch.randn(4, 1, INPUT_LEN)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (4, 5)


def test_parameter_count():
    model = ECGNet()
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 9477


def test_unfused_flop_count():
    flops, _ = totals(layer_table(batch=1, fused=False))
    assert flops == 1125557


def test_onnx_export_and_ort_parity(tmp_path: Path):
    import onnxruntime as ort

    model = ECGNet()
    model.eval()
    torch.manual_seed(0)
    # deterministic weights for parity check
    for p in model.parameters():
        torch.nn.init.constant_(p, 0.01)

    onnx_path = tmp_path / "ecg_test.onnx"
    dummy = torch.randn(2, 1, INPUT_LEN)
    export_kwargs = dict(
        input_names=["beat"], output_names=["logits"], opset_version=17,
        dynamic_axes={"beat": {0: "batch"}, "logits": {0: "batch"}},
    )
    try:
        torch.onnx.export(model, dummy, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(onnx_path), **export_kwargs)

    x = torch.randn(3, 1, INPUT_LEN)
    with torch.no_grad():
        ref = model(x).numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"beat": x.numpy().astype(np.float32)})[0]
    max_diff = float(np.abs(ref - out).max())
    assert max_diff < 1e-4, f"max logit diff too large: {max_diff}"


def test_percentile_helper_correctness():
    samples = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    summary = percentile_summary(samples, qs=(50, 95, 99))
    assert set(summary.keys()) == {"p50", "p95", "p99"}
    assert np.isclose(summary["p50"], np.percentile(samples, 50))
    assert np.isclose(summary["p95"], np.percentile(samples, 95))
    assert np.isclose(summary["p99"], np.percentile(samples, 99))
    # basic ordering invariant
    assert summary["p50"] <= summary["p95"] <= summary["p99"]


def test_make_report_from_mock_json(tmp_path: Path):
    # minimal mock inputs that make_report.py expects
    pt = {
        "env": {"cpu": "TestCPU", "default_threads": 4, "torch": "2.0.0", "rounds": 2},
        "test_acc": 0.9663,
        "runs": {
            "4": {
                "1": {"p50_us": 100.0, "p95_us": 120.0, "p99_us": 150.0, "beats_per_s": 10000.0},
                "64": {"p50_us": 1000.0, "p95_us": 1200.0, "p99_us": 1500.0, "beats_per_s": 64000.0},
            }
        },
    }
    ort = {
        "runs": {
            "4": {
                "1": {"p50_us": 80.0, "p95_us": 90.0, "p99_us": 100.0, "beats_per_s": 12500.0},
                "64": {"p50_us": 800.0, "p95_us": 900.0, "p99_us": 1000.0, "beats_per_s": 80000.0},
            }
        }
    }
    ov = {
        "devices": {
            "CPU": {
                "name": "Test CPU",
                "batches": {
                    "1": {"p50_us": 70.0, "p95_us": 80.0, "p99_us": 90.0, "beats_per_s": 14285.0},
                    "64": {"p50_us": 700.0, "p95_us": 800.0, "p99_us": 900.0, "beats_per_s": 91428.0},
                },
                "max_logit_diff": 1e-6,
                "argmax_agreement": 1.0,
            }
        },
        "cpu_threads": {},
    }
    peaks = {"peak_gflops": 100.0, "threads": 4}
    (tmp_path / "pytorch.json").write_text(json.dumps(pt))
    (tmp_path / "ort.json").write_text(json.dumps(ort))
    (tmp_path / "ov.json").write_text(json.dumps(ov))
    (tmp_path / "peaks_cpu.json").write_text(json.dumps(peaks))

    cmd = [sys.executable, str(SRC / "make_report.py"), "--dir", str(tmp_path)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + "\n" + res.stderr

    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "Median latency per call, p50 (us)" in summary
    assert "PyTorch CPU" in summary
    assert "ONNX Runtime CPU" in summary
    assert "OpenVINO CPU" in summary
    assert "PyTorch reference test accuracy: 96.63%" in summary
    assert "TestCPU" in summary
    assert (tmp_path / "comparison.png").exists()
    assert (tmp_path / "comparison.png").stat().st_size > 0


def test_int8_quantization_filename_logic_distinct():
    names = {
        quantized_model_path("results", "minmax", "uint8", False),
        quantized_model_path("results", "minmax", "int8", False),
        quantized_model_path("results", "minmax", "uint8", True),
        quantized_model_path("results", "percentile", "uint8", False),
    }
    assert len(names) == 4
    assert quant_variant_name("uint8", False) == "uint8_per_channel"
    assert quant_variant_name("int8", True) == "int8_per_tensor"
    # ensure act_type and per_tensor both affect the name
    a = quantized_model_path("results", "minmax", "uint8", False)
    b = quantized_model_path("results", "minmax", "int8", False)
    c = quantized_model_path("results", "minmax", "uint8", True)
    assert a != b
    assert a != c
    assert b != c
    assert a.endswith("ecg_int8_minmax_uint8_per_channel.onnx")
    assert b.endswith("ecg_int8_minmax_int8_per_channel.onnx")
    assert c.endswith("ecg_int8_minmax_uint8_per_tensor.onnx")
