"""Accuracy of the SAME model on every device, over the FULL test set (21,892 beats).
    python src\\eval_devices.py
Compares PyTorch FP32 (reference) with ONNX Runtime CPU and OpenVINO CPU / GPU / NPU:
overall accuracy, macro-F1, per-class F1, and how many predictions differ from PyTorch.

The dataset split is the standard Kaggle MIT-BIH CSV split (beat-wise, patient-mixed).
"""
import argparse
import json
import os
import time
from collections import Counter

import numpy as np
import openvino as ov
import pandas as pd
from sklearn.metrics import f1_score

from config import CLASSES


def pytorch_logits(x, weights):
    import torch
    from model import ECGNet
    m = ECGNet()
    m.load_state_dict(torch.load(weights, map_location="cpu"))
    m.eval()
    with torch.inference_mode():
        return torch.cat([m(torch.from_numpy(x[i:i + 512])) for i in range(0, len(x), 512)]).numpy()


def ort_logits(x, path):
    import onnxruntime as ort
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return np.concatenate([sess.run(None, {"beat": x[i:i + 512]})[0] for i in range(0, len(x), 512)])


def ov_logits(core, path, dev, x, precision="float32"):
    model = core.read_model(path)
    model.reshape([1, 1, 187])                     # one beat per call: the wearable case
    props = {"PERFORMANCE_HINT": "LATENCY"}
    hint = None
    if precision in ("float32", "float16"):
        hint = ov.Type.f32 if precision == "float32" else ov.Type.f16
        props["INFERENCE_PRECISION_HINT"] = hint
    fallback = False
    try:
        compiled = core.compile_model(model, dev, props)
    except Exception:
        if "INFERENCE_PRECISION_HINT" in props:
            props.pop("INFERENCE_PRECISION_HINT")
            compiled = core.compile_model(model, dev, props)
            fallback = True                  # hint refused: device default precision runs
        else:
            raise
    applied = "default(fallback)" if fallback else "n/a"
    if not fallback:
        try:
            applied = str(compiled.get_property("INFERENCE_PRECISION_HINT"))
        except Exception:
            applied = "unavailable(property)"
    req = compiled.create_infer_request()
    out = np.empty((len(x), 5), dtype=np.float32)
    for i in range(len(x)):
        req.infer({0: x[i:i + 1]})
        out[i] = req.get_output_tensor(0).data[0]
    return out, applied, fallback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--model", default="results/ecg_dyn.onnx")
    ap.add_argument("--weights", default=os.path.join("results", "ecg_baseline.pt"))
    ap.add_argument("--precision", choices=["float32", "float16"], default="float32",
                    help="Requested OpenVINO INFERENCE_PRECISION_HINT for CPU/GPU/NPU")
    ap.add_argument("--out", default="results/accuracy_devices.json")
    a = ap.parse_args()

    df = pd.read_csv(os.path.join(a.data_dir, "mitbih_test.csv"), header=None)
    x = np.ascontiguousarray(df.iloc[:, :-1].values.astype(np.float32)[:, None, :])
    y = df.iloc[:, -1].values.astype(np.int64)
    print(f"test beats: {len(y)}")

    L, notes = {}, {}
    ref_name = "PyTorch FP32"
    try:
        L[ref_name] = pytorch_logits(x, a.weights)
    except Exception as e:
        print("PyTorch reference unavailable (%s); using ONNX Runtime FP32 as reference" % e)
        ref_name = "ONNX Runtime CPU"
    if ref_name != "ONNX Runtime CPU":
        L["ONNX Runtime CPU"] = ort_logits(x, a.model)
    else:
        L[ref_name] = ort_logits(x, a.model)

    core = ov.Core()
    for dev in ("CPU", "GPU", "NPU"):
        if dev not in core.available_devices:
            print(f"[{dev}] not available, skipping")
            continue
        dev_info = notes.setdefault(dev, {})
        dev_info["precision_requested"] = a.precision
        for prop in ("INFERENCE_PRECISION_HINT", "EXECUTION_MODE_HINT"):
            try:
                dev_info[f"device_property_{prop}"] = str(core.get_property(dev, prop))
            except Exception:
                pass
        t0 = time.time()
        logits, applied, fallback = ov_logits(core, a.model, dev, x, precision=a.precision)
        dev_info["precision_hint_applied"] = applied
        dev_info["precision_hint_fallback"] = bool(fallback)
        L[f"OpenVINO {dev}"] = logits
        print(f"[{dev}] done in {time.time() - t0:.1f}s, requested={a.precision}, "
              f"hint_applied={applied}, fallback={fallback}, device_info={dev_info}")

    ref = L[ref_name]
    ref_pred = ref.argmax(1)
    rows, results = [], {}
    for name, lg in L.items():
        pred = lg.argmax(1)
        acc = float((pred == y).mean())
        mf1 = float(f1_score(y, pred, average="macro"))
        pcf1 = f1_score(y, pred, average=None, labels=range(5))
        changed = int((pred != ref_pred).sum())
        diff = float(np.abs(lg - ref).max())
        trans = Counter(f"{CLASSES[r]}->{CLASSES[p]}" for r, p in zip(ref_pred[pred != ref_pred], pred[pred != ref_pred]))
        results[name] = {"accuracy": acc, "macro_f1": mf1, "per_class_f1": dict(zip(CLASSES, map(float, pcf1))),
                         "predictions_changed_vs_reference": changed, "max_logit_diff": diff,
                         "changed_transitions": dict(trans)}
        rows.append((name, acc, mf1, pcf1, changed, diff, trans))

    print(f"\nReference = {ref_name}. 'changed' = predictions that differ from the reference.\n")
    print(f"{'engine/device':<20}{'acc':>8}{'macroF1':>9}" + "".join(f"{c:>7}" for c in CLASSES)
          + f"{'changed':>9}{'max |dlogit|':>14}")
    for name, acc, mf1, pc, ch, df_, tr in rows:
        print(f"{name:<20}{acc * 100:>7.2f}%{mf1:>9.4f}" + "".join(f"{v:>7.3f}" for v in pc)
              + f"{ch:>9}{df_:>14.2e}")
    for name, *_rest, tr in rows:
        if tr:
            print(f"changed predictions, {name}: {dict(tr)}")
    results["_meta"] = {
        "reference": ref_name,
        "n_beats": int(len(y)),
        "precision_requested": a.precision,
        "precision_info": notes,
        "dataset_split": "Kaggle MIT-BIH CSV (beat-wise, patient-mixed; no patient IDs in CSV)",
    }
    with open(a.out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nsaved", a.out)


if __name__ == "__main__":
    main()