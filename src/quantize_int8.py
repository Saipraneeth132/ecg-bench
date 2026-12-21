"""INT8 post-training quantization of the ECG model, with per-class accuracy against FP32.
    python src\\quantize_int8.py
Static quantization (QDQ format, per-channel INT8 weights) using real training beats for calibration.
Writes results/ecg_int8_<method>_<act_type>_<per_tensor|per_channel>.onnx
and results/int8_accuracy.json (unique per variant, with SHA256 recorded).
"""
import argparse
import hashlib
import json
import os
from collections import Counter

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from onnx import numpy_helper as nh
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                      QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process
from sklearn.metrics import f1_score, precision_recall_fscore_support

from config import CLASSES


class Reader(CalibrationDataReader):
    def __init__(self, x, name="beat", bs=50):
        n = len(x) - len(x) % bs                      # equal-sized batches (needed by the percentile method)
        self.it = iter([{name: x[i:i + bs]} for i in range(0, n, bs)])

    def get_next(self):
        return next(self.it, None)


def calibration_beats(path, n_random, n_per_rare, seed=0):
    df = pd.read_csv(path, header=None)
    rng = np.random.default_rng(seed)
    y = df.iloc[:, -1].values.astype(int)
    idx = set(rng.choice(len(df), n_random, replace=False).tolist())
    for c in range(1, 5):                                  # make sure rare classes are represented
        pool = np.where(y == c)[0]
        idx |= set(rng.choice(pool, min(n_per_rare, len(pool)), replace=False).tolist())
    idx = np.array(sorted(idx))
    rng.shuffle(idx)
    x = df.iloc[idx, :-1].values.astype(np.float32)[:, None, :]
    return np.ascontiguousarray(x), np.bincount(y[idx], minlength=5)


def ort_logits(path, x, bs=512):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return np.concatenate([sess.run(None, {"beat": x[i:i + bs]})[0] for i in range(0, len(x), bs)])


def param_bytes(path):
    m = onnx.load(path)
    return sum(nh.to_array(i).nbytes for i in m.graph.initializer)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()




def quant_variant_name(act_type, per_tensor):
    return f"{act_type}_{'per_tensor' if per_tensor else 'per_channel'}"


def quantized_model_path(model_dir, method, act_type, per_tensor):
    return os.path.join(model_dir, f"ecg_int8_{method}_{quant_variant_name(act_type, per_tensor)}.onnx")
def peak_activation_elements():
    """Analytic estimate for batch 1: largest (input + output) of any layer, in elements."""
    L, best, cin = 187, 0, 1
    for cout in (16, 32, 64):
        best = max(best, cin * L + cout * L)               # conv (BN and ReLU fused, in place)
        best = max(best, cout * L + cout * (L // 2))       # max-pool
        cin, L = cout, L // 2
    return best


def metrics(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=range(5), zero_division=0)
    return {"accuracy": float((pred == y).mean()), "macro_f1": float(f1_score(y, pred, average="macro")),
            "f1": dict(zip(CLASSES, map(float, f))), "precision": dict(zip(CLASSES, map(float, p))),
            "recall": dict(zip(CLASSES, map(float, r)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--fp32", default="results/ecg_dyn.onnx")
    ap.add_argument("--methods", nargs="+", default=["minmax", "percentile"],
                    choices=["minmax", "percentile", "entropy"])
    ap.add_argument("--n_random", type=int, default=400)
    ap.add_argument("--n_per_rare", type=int, default=25)
    ap.add_argument("--act_type", default="uint8", choices=["uint8", "int8"])
    ap.add_argument("--per_tensor", action="store_true", help="per-tensor weights instead of per-channel")
    ap.add_argument("--out", default="results/int8_accuracy.json")
    a = ap.parse_args()

    xc, counts = calibration_beats(os.path.join(a.data_dir, "mitbih_train.csv"), a.n_random, a.n_per_rare)
    print(f"calibration beats: {len(xc)} (class counts N,S,V,F,Q = {counts.tolist()})")
    dt = pd.read_csv(os.path.join(a.data_dir, "mitbih_test.csv"), header=None)
    x = np.ascontiguousarray(dt.iloc[:, :-1].values.astype(np.float32)[:, None, :])
    y = dt.iloc[:, -1].values.astype(int)

    model_dir = os.path.dirname(a.out) or "."
    os.makedirs(model_dir, exist_ok=True)
    pre = os.path.join(model_dir, "ecg_fp32_pre.onnx")
    try:
        quant_pre_process(a.fp32, pre, skip_symbolic_shape=True)
        print("pre-processed FP32 graph (fused layers) ->", pre)
    except Exception as e:
        print("pre-processing skipped:", str(e)[:120])
        pre = a.fp32

    ref = ort_logits(a.fp32, x)
    ref_pred = ref.argmax(1)
    results = {"fp32": metrics(y, ref_pred)}
    results["fp32"]["file_kb"] = os.path.getsize(a.fp32) / 1024
    results["fp32"]["param_kb"] = param_bytes(pre) / 1024
    results["fp32"]["sha256"] = sha256_file(a.fp32)
    allm = {"fp32": ref}
    methods = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
               "entropy": CalibrationMethod.Entropy}
    variant = quant_variant_name(a.act_type, a.per_tensor)
    outputs = {}
    for m in a.methods:
        out = quantized_model_path(model_dir, m, a.act_type, a.per_tensor)
        quantize_static(pre, out, Reader(xc), quant_format=QuantFormat.QDQ,
                        per_channel=not a.per_tensor, weight_type=QuantType.QInt8,
                        activation_type=QuantType.QUInt8 if a.act_type == "uint8" else QuantType.QInt8,
                        calibrate_method=methods[m])
        lg = ort_logits(out, x)
        pred = lg.argmax(1)
        r = metrics(y, pred)
        r.update(file_kb=os.path.getsize(out) / 1024, param_kb=param_bytes(out) / 1024, path=out,
                 sha256=sha256_file(out), variant=variant,
                 changed_vs_fp32=int((pred != ref_pred).sum()),
                 changed_transitions=dict(Counter(f"{CLASSES[p]}->{CLASSES[q]}"
                                                  for p, q in zip(ref_pred[pred != ref_pred], pred[pred != ref_pred]))))
        results[f"int8_{m}"] = r
        allm[f"int8_{m}"] = lg
        outputs[m] = out

    pk = peak_activation_elements()
    print(f"\nModel size (parameter bytes incl. scales): FP32 {results['fp32']['param_kb']:.1f} KB; " +
          "; ".join(f"INT8 {m} {results['int8_' + m]['param_kb']:.1f} KB" for m in a.methods))
    print(f"Peak working buffers at batch 1 (analytic estimate): FP32 {pk * 4 / 1024:.1f} KB, INT8 {pk / 1024:.1f} KB")
    print(f"Estimated total: FP32 about {results['fp32']['param_kb'] + pk * 4 / 1024:.0f} KB, "
          f"INT8 about {results['int8_' + a.methods[0]]['param_kb'] + pk / 1024:.0f} KB (estimates)\n")
    print(f"{'model':<18}{'acc':>8}{'macroF1':>9}" + "".join(f"{c:>7}" for c in CLASSES) + f"{'changed':>9}")
    for name, r in results.items():
        print(f"{name:<18}{r['accuracy'] * 100:>7.2f}%{r['macro_f1']:>9.4f}"
              + "".join(f"{r['f1'][c]:>7.3f}" for c in CLASSES) + f"{r.get('changed_vs_fp32', 0):>9}")
    for name, r in results.items():
        if r.get("changed_transitions"):
            print(f"changed predictions, {name}: {r['changed_transitions']}")
    results["_meta"] = {"n_test": int(len(y)), "calibration_counts": counts.tolist(),
                        "peak_activation_elements": pk, "act_type": a.act_type,
                        "per_channel": not a.per_tensor, "variant": variant,
                        "outputs": outputs,
                        "dataset_split": "Kaggle MIT-BIH CSV (beat-wise, patient-mixed; no patient IDs in CSV)"}
    with open(a.out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nsaved", a.out)


if __name__ == "__main__":
    main()