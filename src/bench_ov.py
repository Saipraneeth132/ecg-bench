"""OpenVINO benchmark of the ONNX model on CPU / GPU / NPU.
    python src\\bench_ov.py
    python src\\bench_ov.py --devices CPU GPU --batches 1 64
"""
import argparse
import json
import os
import time

import numpy as np
import openvino as ov
import pandas as pd

ITERS = {1: 2000, 16: 800, 64: 400, 256: 200}


def compile_for(core, path, device, B):
    model = core.read_model(path)
    model.reshape([B, 1, 187])                     # static shape (NPU needs this)
    return core.compile_model(model, device, {"PERFORMANCE_HINT": "LATENCY"})


def time_requests(req, batches, iters, warmup):
    for i in range(warmup):
        req.infer({0: batches[i % len(batches)]})
    ts = np.empty(iters)
    for i in range(iters):
        b = batches[i % len(batches)]
        t0 = time.perf_counter_ns()
        req.infer({0: b})
        ts[i] = (time.perf_counter_ns() - t0) / 1e3
    return ts


def agreement(compiled, x, ref, labels, B=64):
    req = compiled.create_infer_request()
    n = (len(ref) // B) * B
    outs = []
    for i in range(0, n, B):
        req.infer({0: np.ascontiguousarray(x[i:i + B])})
        outs.append(req.get_output_tensor(0).data.copy())
    out = np.concatenate(outs)
    return (float(np.abs(out - ref[:n]).max()),
            float((out.argmax(1) == ref[:n].argmax(1)).mean()),
            float((out.argmax(1) == labels[:n]).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--model", default="results/ecg_dyn.onnx")
    ap.add_argument("--devices", nargs="+", default=["CPU", "GPU", "NPU"])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 16, 64, 256])
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--ort_json", default="results/bench_ort_cpu.json")
    ap.add_argument("--out", default="results/bench_ov.json")
    a = ap.parse_args()

    df = pd.read_csv(os.path.join(a.data_dir, "mitbih_test.csv"), header=None)
    x = np.ascontiguousarray(df.iloc[:, :-1].values.astype(np.float32)[:, None, :])
    ref = np.load("results/ref_logits_2000.npy")
    labels = np.load("results/ref_labels_2000.npy")

    ort_p50 = {}
    if os.path.exists(a.ort_json):
        ort_p50 = {int(b): v["p50_us"]
                   for b, v in json.load(open(a.ort_json))["runs"]["default"].items()}

    core = ov.Core()
    print("OpenVINO", ov.__version__, "| available:", core.available_devices)
    results = {"openvino": ov.__version__, "model": a.model, "devices": {}}

    for dev in a.devices:
        if dev not in core.available_devices:
            print(f"\n[{dev}] not available, skipping")
            continue
        name = core.get_property(dev, "FULL_DEVICE_NAME")
        print(f"\n=== {dev}: {name} ===")
        results["devices"][dev] = {"name": name, "batches": {}}
        try:
            c64 = compile_for(core, a.model, dev, 64)
            md, ag, acc = agreement(c64, x, ref, labels)
            print(f"agreement vs PyTorch (first {len(ref) // 64 * 64} beats): "
                  f"max|logit diff| {md:.2e}, argmax agreement {ag * 100:.2f}%, "
                  f"accuracy {acc * 100:.2f}%")
            results["devices"][dev].update(max_logit_diff=md, argmax_agreement=ag, accuracy=acc)
        except Exception as e:
            print(f"[{dev}] failed to compile/run the model: {e}")
            results["devices"][dev]["error"] = str(e)
            continue

        print(f"{'B':>4}{'p50 us':>10}{'p95':>10}{'p99':>10}{'us/beat':>10}"
              f"{'beats/s':>12}{'ORT-CPU p50':>13}{'vs ORT':>8}{'p50 spread':>12}")
        for B in a.batches:
            try:
                req = compile_for(core, a.model, dev, B).create_infer_request()
                batches = [np.ascontiguousarray(x[j * B:(j + 1) * B])
                           for j in range(min(32, len(x) // B))]
                iters = ITERS.get(B, 300)
                allts, p50s = [], []
                for r in range(a.rounds):
                    ts = time_requests(req, batches, iters, 50 if r == 0 else 10)
                    allts.append(ts)
                    p50s.append(float(np.median(ts)))
                allts = np.concatenate(allts)
                p50, p95, p99 = (float(v) for v in np.percentile(allts, [50, 95, 99]))
                spread = (max(p50s) - min(p50s)) / np.median(p50s) * 100
                o = ort_p50.get(B)
                sp = f"{o / p50:>7.2f}x" if o else f"{'n/a':>8}"
                print(f"{B:>4}{p50:>10.1f}{p95:>10.1f}{p99:>10.1f}{p50 / B:>10.2f}"
                      f"{B / p50 * 1e6:>12,.0f}{(o or float('nan')):>13.1f}{sp}{spread:>11.1f}%")
                results["devices"][dev]["batches"][str(B)] = {
                    "p50_us": p50, "p95_us": p95, "p99_us": p99, "us_per_beat": p50 / B,
                    "beats_per_s": B / p50 * 1e6, "ort_cpu_p50_us": o, "p50_round_spread_pct": spread}
            except Exception as e:
                print(f"{B:>4}  failed: {e}")
                results["devices"][dev]["batches"][str(B)] = {"error": str(e)}

    with open(a.out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nsaved", a.out)


if __name__ == "__main__":
    main()