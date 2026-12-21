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
        "precision": "float32",
        "devices": {
            "CPU": {
                "name": "Test CPU",
                "precision_requested": "float32",
                "device_default_precision_hint": "<Type: 'float32'>",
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
    assert "PyTorch reference test accuracy (same patient-mixed split): 96.63%" in summary
    assert "beat-wise, patient-mixed" in summary
    assert "NOT patient-independent" in summary
    assert "Precision requested" in summary
    assert "Hint applied (compiled)" in summary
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


def test_results_artifact_schema_and_split_labeling():
    final = ROOT / "results" / "final"
    bm = json.loads((final / "baseline_metrics.json").read_text())
    for k in ["test_acc", "macro_f1", "per_class", "confusion_matrix", "params", "seed", "best_epoch"]:
        assert k in bm
    assert 0.0 <= float(bm["test_acc"]) <= 1.0
    assert 0.0 <= float(bm["macro_f1"]) <= 1.0
    assert bm["params"] == 9477
    assert set(bm["per_class"].keys()) == {"N", "S", "V", "F", "Q"}

    acc = json.loads((final / "accuracy_devices.json").read_text())
    meta = acc["_meta"]
    assert meta["reference"] in {"PyTorch FP32", "ONNX Runtime CPU"}
    assert meta["n_beats"] == 21892
    assert "patient-mixed" in meta["dataset_split"].lower()
    split_txt = meta["dataset_split"].lower()
    assert ("not patient-independent" in split_txt) or ("no patient ids" in split_txt) or ("unseen-patient" in split_txt)
    assert "precision_requested" in meta
    for dev in ("CPU", "GPU", "NPU"):
        info = meta["precision_info"][dev]
        assert "device_default_precision_hint" in info

    for dev_name in ("OpenVINO CPU", "OpenVINO GPU", "OpenVINO NPU"):
        row = acc[dev_name]
        assert 0.0 <= float(row["accuracy"]) <= 1.0
        assert 0.0 <= float(row["macro_f1"]) <= 1.0
        assert "per_class_f1" in row

    ov = json.loads((final / "ov_fp32.json").read_text())
    assert ov["precision"] == "float32"
    assert "dataset_split" in ov
    assert "patient-mixed" in ov["dataset_split"].lower()
    for dev in ("CPU", "GPU", "NPU"):
        d = ov["devices"][dev]
        assert d["precision_requested"] == "float32"
        assert "device_default_precision_hint" in d

    summary = (final / "summary.md").read_text(encoding="utf-8")
    assert "NOT patient-independent" in summary
    assert "patient-mixed" in summary.lower()
    assert "Hint applied (compiled)" in summary
    assert "S (supraventricular) and F (fusion)" in summary or "S/F" in summary
