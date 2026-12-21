"""INT8 versus FP32: speed (p50 / p99) and accuracy on ONNX Runtime CPU and OpenVINO CPU / GPU / NPU.
    python src\\bench_int8.py --int8 results\\ecg_int8_minmax_uint8_per_channel.onnx
"""
import argparse
import json
import os
import time
from collections import Counter

import numpy as np
import onnxruntime as ort
import openvino as ov
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

from config import CLASSES


def time_calls(run, nb, target_s=0.4, rounds=3):
    for i in range(10):
        run(i % nb)
    t0 = time.perf_counter()
    for i in range(5):
        run(i % nb)
    est = (time.perf_counter() - t0) / 5
    iters = int(min(max(target_s / est, 20), 3000))
    ts = []
    for _ in range(rounds):
        for i in range(iters):
            t = time.perf_counter_ns()
            run(i % nb)
            ts.append((time.perf_counter_ns() - t) / 1e3)
    p50, p95, p99 = np.percentile(ts, [50, 95, 99])
    return {"p50": float(p50), "p95": float(p95), "p99": float(p99), "n": len(ts)}


def batches_for(B):
    rng = np.random.default_rng(0)
    return [rng.random((B, 1, 187), dtype=np.float32) for _ in range(16)]


def speed_ort(path, B, threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    bs = batches_for(B)
    return time_calls(lambda j: sess.run(None, {"beat": bs[j]}), len(bs))


def ov_request(core, path, dev, B, precision="float32"):
    model = core.read_model(path)
    model.reshape([B, 1, 187])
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
    return compiled.create_infer_request(), applied, fallback


def speed_ov(core, path, dev, B, precision="float32"):
    req, applied, fallback = ov_request(core, path, dev, B, precision)
    bs = batches_for(B)
    m = time_calls(lambda j: req.infer({0: bs[j]}), len(bs))
    m["precision_hint_applied"] = applied
    m["precision_hint_fallback"] = fallback
    return m


def ov_logits_b1(core, path, dev, x, precision="float32"):
    req, applied, fallback = ov_request(core, path, dev, 1, precision)
    out = np.empty((len(x), 5), dtype=np.float32)
    for i in range(len(x)):
        req.infer({0: x[i:i + 1]})
        out[i] = req.get_output_tensor(0).data[0]
    return out, applied, fallback


def metrics(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=range(5), zero_division=0)
    return {"accuracy": float((pred == y).mean()), "macro_f1": float(f1_score(y, pred, average="macro")),
            "f1": dict(zip(CLASSES, map(float, f)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--fp32", default=os.path.join("results", "ecg_dyn.onnx"))
    ap.add_argument("--int8", default=os.path.join("results", "ecg_int8_minmax_uint8_per_channel.onnx"))
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 64, 256])
    ap.add_argument("--devices", nargs="+", default=["CPU", "GPU", "NPU"])
    ap.add_argument("--precision", choices=["float32", "float16"], default="float32",
                    help="INFERENCE_PRECISION_HINT for OpenVINO devices")
    ap.add_argument("--out", default=os.path.join("results", "int8_bench.json"))
    a = ap.parse_args()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    res = {"speed": [], "accuracy": {}, "int8_model": a.int8, "precision_requested": a.precision,
           "dataset_split": "Kaggle MIT-BIH CSV (beat-wise, patient-mixed; no patient IDs in CSV)",
           "speed_inputs_note": "speed/latency rows use seeded random synthetic inputs "
                                "(latency scaling only, no accuracy claim); the accuracy "
                                "section uses the real mitbih_test.csv beats"}
    print(f"{'engine / device':<18}{'B':>5}{'FP32 p50':>10}{'INT8 p50':>10}{'speedup':>9}{'FP32 p99':>10}{'INT8 p99':>10}")

    def report(label, B, f, i, precision=None):
        print(f"{label:<18}{B:>5}{f['p50']:>10.1f}{i['p50']:>10.1f}{f['p50'] / i['p50']:>8.2f}x"
              f"{f['p99']:>10.1f}{i['p99']:>10.1f}")
        row = {"label": label, "batch": B, "fp32": f, "int8": i}
        if precision:
            row["precision_requested"] = precision
        res["speed"].append(row)

    for thr in (1, 4):
        for B in a.batches:
            try:
                report(f"ORT CPU {thr}t", B, speed_ort(a.fp32, B, thr), speed_ort(a.int8, B, thr))
            except Exception as e:
                print(f"ORT CPU {thr}t B={B} failed: {str(e)[:100]}")
    core = ov.Core()
    devs = [d for d in a.devices if d in core.available_devices]
    for dev in devs:
        for B in a.batches:
            try:
                report(f"OpenVINO {dev}", B,
                       speed_ov(core, a.fp32, dev, B, a.precision),
                       speed_ov(core, a.int8, dev, B, a.precision),
                       precision=a.precision)
            except Exception as e:
                print(f"OpenVINO {dev} B={B} failed (INT8 may be unsupported here): {str(e)[:120]}")
                res["speed"].append({"label": f"OpenVINO {dev}", "batch": B, "precision_requested": a.precision,
                                     "error": str(e)[:200]})

    print("\nAccuracy of the INT8 model on each engine/device (full test set, one beat per call)")
    dt = pd.read_csv(os.path.join(a.data_dir, "mitbih_test.csv"), header=None)
    x = np.ascontiguousarray(dt.iloc[:, :-1].values.astype(np.float32)[:, None, :])
    y = dt.iloc[:, -1].values.astype(int)
    sess = ort.InferenceSession(a.fp32, providers=["CPUExecutionProvider"])
    ref = np.concatenate([sess.run(None, {"beat": x[i:i + 512]})[0] for i in range(0, len(x), 512)])
    ref_pred = ref.argmax(1)
    outs = {"FP32 (reference)": ref}
    s8 = ort.InferenceSession(a.int8, providers=["CPUExecutionProvider"])
    outs["ORT CPU INT8"] = np.concatenate([s8.run(None, {"beat": x[i:i + 512]})[0] for i in range(0, len(x), 512)])
    for dev in devs:
        try:
            lg, applied, fallback = ov_logits_b1(core, a.int8, dev, x, a.precision)
            key = f"OpenVINO {dev} INT8 (hint {a.precision}; applied {applied}" + ("; fallback)" if fallback else ")")
            outs[key] = lg
        except Exception as e:
            print(f"OpenVINO {dev} INT8 accuracy failed: {str(e)[:120]}")
    print(f"{'model':<22}{'acc':>8}{'macroF1':>9}" + "".join(f"{c:>7}" for c in CLASSES) + f"{'changed':>9}")
    for name, lg in outs.items():
        pred = lg.argmax(1)
        m = metrics(y, pred)
        m["changed_vs_fp32"] = int((pred != ref_pred).sum())
        m["changed_transitions"] = dict(Counter(f"{CLASSES[p]}->{CLASSES[q]}" for p, q in
                                                zip(ref_pred[pred != ref_pred], pred[pred != ref_pred])))
        res["accuracy"][name] = m
        print(f"{name:<22}{m['accuracy'] * 100:>7.2f}%{m['macro_f1']:>9.4f}"
              + "".join(f"{m['f1'][c]:>7.3f}" for c in CLASSES) + f"{m['changed_vs_fp32']:>9}")
    for name, m in res["accuracy"].items():
        if m["changed_transitions"]:
            print(f"changed predictions, {name}: {m['changed_transitions']}")
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    print("\nsaved", a.out)


if __name__ == "__main__":
    main()
