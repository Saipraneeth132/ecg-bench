"""OpenVINO benchmark of the ONNX model on CPU / GPU / NPU, plus an OpenVINO CPU thread sweep.
    python src\\bench_ov.py --rounds 7 --cpu_threads 1 2 4 6 8 16 --out results\\final\\ov.json
"""
import argparse
import json
import os
import time

import numpy as np
import openvino as ov
import pandas as pd

ITERS = {1: 2000, 16: 800, 64: 400, 256: 200, 512: 150}


def compile_for(core, path, device, B, cpu_threads=0):
    model = core.read_model(path)
    model.reshape([B, 1, 187])                     # static shape (NPU needs this)
    props = {"PERFORMANCE_HINT": "LATENCY"}
    if device == "CPU" and cpu_threads > 0:
        props["INFERENCE_NUM_THREADS"] = cpu_threads
    return core.compile_model(model, device, props)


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


def measure(core, path, dev, B, x, rounds, cpu_threads=0):
    req = compile_for(core, path, dev, B, cpu_threads).create_infer_request()
    batches = [np.ascontiguousarray(x[j * B:(j + 1) * B]) for j in range(min(32, len(x) // B))]
    iters = ITERS.get(B, 300)
    allts, p50s = [], []
    for r in range(rounds):
        ts = time_requests(req, batches, iters, 50 if r == 0 else 10)
        allts.append(ts)
        p50s.append(float(np.median(ts)))
    allts = np.concatenate(allts)
    p50, p95, p99 = (float(v) for v in np.percentile(allts, [50, 95, 99]))
    spread = (max(p50s) - min(p50s)) / np.median(p50s) * 100
    return {"p50_us": p50, "p95_us": p95, "p99_us": p99, "us_per_beat": p50 / B,
            "beats_per_s": B / p50 * 1e6, "p50_round_spread_pct": spread}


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


def row(B, s):
    return (f"{B:>4}{s['p50_us']:>10.1f}{s['p95_us']:>10.1f}{s['p99_us']:>10.1f}"
            f"{s['us_per_beat']:>10.2f}{s['beats_per_s']:>12,.0f}{s['p50_round_spread_pct']:>11.1f}%")


HEADER = f"{'B':>4}{'p50 us':>10}{'p95':>10}{'p99':>10}{'us/beat':>10}{'beats/s':>12}{'p50 spread':>12}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--model", default="results/ecg_dyn.onnx")
    ap.add_argument("--devices", nargs="+", default=["CPU", "GPU", "NPU"])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512])
    ap.add_argument("--cpu_threads", type=int, nargs="*", default=[],
                    help="extra OpenVINO CPU runs with a fixed thread count, e.g. 1 2 4 6 8 16")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--out", default="results/bench_ov.json")
    a = ap.parse_args()

    df = pd.read_csv(os.path.join(a.data_dir, "mitbih_test.csv"), header=None)
    x = np.ascontiguousarray(df.iloc[:, :-1].values.astype(np.float32)[:, None, :])
    ref = np.load("results/ref_logits_2000.npy")
    labels = np.load("results/ref_labels_2000.npy")

    core = ov.Core()
    print("OpenVINO", ov.__version__, "| available:", core.available_devices)
    results = {"openvino": ov.__version__, "model": a.model, "rounds": a.rounds,
               "devices": {}, "cpu_threads": {}}

    for dev in a.devices:
        if dev not in core.available_devices:
            print(f"\n[{dev}] not available, skipping")
            continue
        name = core.get_property(dev, "FULL_DEVICE_NAME")
        print(f"\n=== {dev}: {name} (default settings, LATENCY hint) ===")
        results["devices"][dev] = {"name": name, "batches": {}}
        try:
            md, ag, acc = agreement(compile_for(core, a.model, dev, 64), x, ref, labels)
            print(f"agreement vs PyTorch (first {len(ref) // 64 * 64} beats): "
                  f"max|logit diff| {md:.2e}, argmax agreement {ag * 100:.2f}%, accuracy {acc * 100:.2f}%")
            results["devices"][dev].update(max_logit_diff=md, argmax_agreement=ag, accuracy=acc)
        except Exception as e:
            print(f"[{dev}] failed to compile/run the model: {e}")
            results["devices"][dev]["error"] = str(e)
            continue
        print(HEADER)
        for B in a.batches:
            try:
                s = measure(core, a.model, dev, B, x, a.rounds)
                print(row(B, s))
                results["devices"][dev]["batches"][str(B)] = s
            except Exception as e:
                print(f"{B:>4}  failed: {e}")
                results["devices"][dev]["batches"][str(B)] = {"error": str(e)}

    if a.cpu_threads and "CPU" in core.available_devices:
        for t in a.cpu_threads:
            print(f"\n=== OpenVINO CPU, INFERENCE_NUM_THREADS = {t} ===")
            print(HEADER)
            results["cpu_threads"][str(t)] = {}
            for B in a.batches:
                try:
                    s = measure(core, a.model, "CPU", B, x, a.rounds, cpu_threads=t)
                    print(row(B, s))
                    results["cpu_threads"][str(t)][str(B)] = s
                except Exception as e:
                    print(f"{B:>4}  failed: {e}")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nsaved", a.out)


if __name__ == "__main__":
    main()