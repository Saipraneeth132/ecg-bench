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


def compile_for(core, path, device, B, cpu_threads=0, precision="float32"):
    model = core.read_model(path)
    model.reshape([B, 1, 187])                     # static shape (NPU needs this)
    props = {"PERFORMANCE_HINT": "LATENCY"}
    hint = None
    if precision in ("float32", "float16"):
        hint = ov.Type.f32 if precision == "float32" else ov.Type.f16
        props["INFERENCE_PRECISION_HINT"] = hint
    if device == "CPU" and cpu_threads > 0:
        props["INFERENCE_NUM_THREADS"] = cpu_threads
    fallback = False
    try:
        compiled = core.compile_model(model, device, props)
    except Exception:
        if "INFERENCE_PRECISION_HINT" not in props:
            raise
        props.pop("INFERENCE_PRECISION_HINT")      # device refused the hint: fall back, but record it
        compiled = core.compile_model(model, device, props)
        fallback = True                            # hint was NOT applied: device default precision runs
    applied = "default(fallback)" if fallback else "n/a"
    if not fallback:
        try:
            applied = str(compiled.get_property("INFERENCE_PRECISION_HINT"))
        except Exception:
            applied = "unavailable(property)"
    return compiled, fallback, applied


def time_requests(req, batches, iters, warmup_ms):
    i = 0
    t_end = time.perf_counter() + warmup_ms / 1000.0
    while time.perf_counter() < t_end:             # time-based warmup, not a fixed iteration count
        req.infer({0: batches[i % len(batches)]})
        i += 1
    ts = np.empty(iters)
    for i in range(iters):
        b = batches[i % len(batches)]
        t0 = time.perf_counter_ns()
        req.infer({0: b})
        ts[i] = (time.perf_counter_ns() - t0) / 1e3
    return ts


def measure(core, path, dev, B, x, rounds, warmup_ms, cpu_threads=0, precision="float32"):
    compiled, _fb, _applied = compile_for(core, path, dev, B, cpu_threads, precision)
    req = compiled.create_infer_request()
    batches = [np.ascontiguousarray(x[j * B:(j + 1) * B]) for j in range(min(32, len(x) // B))]
    iters = ITERS.get(B, 300)
    allts, p50s = [], []
    for _ in range(rounds):
        ts = time_requests(req, batches, iters, warmup_ms)
        allts.append(ts)
        p50s.append(float(np.median(ts)))
    allts = np.concatenate(allts)
    p50, p95, p99 = (float(v) for v in np.percentile(allts, [50, 95, 99]))
    spread = (max(p50s) - min(p50s)) / np.median(p50s) * 100
    return {"p50_us": p50, "p95_us": p95, "p99_us": p99, "us_per_beat": p50 / B,
            "beats_per_s": B / p50 * 1e6, "p50_round_spread_pct": spread,
            "samples_us": [round(float(v), 3) for v in allts]}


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
HEADER2 = f"{'config':>18}" + HEADER


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--model", default="results/ecg_dyn.onnx")
    ap.add_argument("--ref_dir", default="results",
                    help="directory holding ref_logits_2000.npy / ref_labels_2000.npy")
    ap.add_argument("--devices", nargs="+", default=["CPU", "GPU", "NPU"])
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512])
    ap.add_argument("--cpu_threads", type=int, nargs="*", default=[],
                    help="extra OpenVINO CPU runs with a fixed thread count, e.g. 1 2 4 6 8 16")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--warmup_ms", type=float, default=200.0,
                    help="time-based warmup before each timed round")
    ap.add_argument("--seed", type=int, default=0, help="seed for randomizing config order")
    ap.add_argument("--precision", choices=["float32", "float16"], default="float32",
                    help="INFERENCE_PRECISION_HINT applied to every device (apples-to-apples)")
    ap.add_argument("--out", default="results/bench_ov.json")
    a = ap.parse_args()

    df = pd.read_csv(os.path.join(a.data_dir, "mitbih_test.csv"), header=None)
    x = np.ascontiguousarray(df.iloc[:, :-1].values.astype(np.float32)[:, None, :])
    ref = np.load(os.path.join(a.ref_dir, "ref_logits_2000.npy"))
    labels = np.load(os.path.join(a.ref_dir, "ref_labels_2000.npy"))

    core = ov.Core()
    available = [d for d in a.devices if d in core.available_devices]
    for d in a.devices:
        if d not in core.available_devices:
            print(f"[{d}] not available, skipping")
    print("OpenVINO", ov.__version__, "| available:", core.available_devices,
          f"| precision: {a.precision}")
    results = {"openvino": ov.__version__, "model": a.model, "rounds": a.rounds,
               "precision": a.precision, "devices": {}, "cpu_threads": {}}

    for dev in available:
        name = core.get_property(dev, "FULL_DEVICE_NAME")
        d = {"name": name, "precision_requested": a.precision, "batches": {}}
        try:
            d["device_default_precision_hint"] = str(core.get_property(dev, "INFERENCE_PRECISION_HINT"))
        except Exception:
            d["device_default_precision_hint"] = "n/a"
        results["devices"][dev] = d
        print(f"\n=== {dev}: {name} (LATENCY hint, precision {a.precision}) ===")
        try:
            compiled_probe, fb_probe, applied_probe = compile_for(core, a.model, dev, 64, precision=a.precision)
            d["precision_hint_applied"] = applied_probe
            d["precision_hint_fallback"] = bool(fb_probe)
            md, ag, acc = agreement(compiled_probe, x, ref, labels)
            if md > 0.5 or ag < 0.99:
                d["precision_numeric_warning"] = (
                    f"requested hint {a.precision} produced max|logit diff| {md:.2e} / argmax agreement {ag*100:.2f}% "
                    f"vs FP32 reference; device default precision may have executed instead")
            else:
                d.pop("precision_numeric_warning", None)
            print(f"agreement vs PyTorch (first {len(ref) // 64 * 64} beats): "
                  f"max|logit diff| {md:.2e}, argmax agreement {ag * 100:.2f}%, accuracy {acc * 100:.2f}%")
            d.update(max_logit_diff=md, argmax_agreement=ag, accuracy=acc)
        except Exception as e:
            print(f"[{dev}] failed to compile/run the model: {e}")
            d["error"] = str(e)

    configs = [("device", dev, 0, B) for dev in available for B in a.batches]
    if "CPU" in available:
        configs += [("threads", "CPU", t, B) for t in a.cpu_threads for B in a.batches]
    if not configs:
        raise SystemExit("no available device/batch configs to time")
    rng = np.random.default_rng(a.seed)
    rng.shuffle(configs)
    discarded = configs[0]                          # absorb first-config startup transients
    timed_configs = configs[1:] if len(configs) > 1 else configs
    results["methodology"] = {
        "warmup_ms": a.warmup_ms, "seed": a.seed, "precision_requested": a.precision,
        "config_order_all": [[kind, dev, t, B] for kind, dev, t, B in configs],
        "timed_config_order": [[kind, dev, t, B] for kind, dev, t, B in timed_configs],
        "discarded_first_config": {"kind": discarded[0], "device": discarded[1],
                                   "threads": discarded[2], "batch": discarded[3]},
        "note": "configs timed in seeded random order; first config discarded to absorb "
                "cold-start/transition bias; samples_us are raw per-iteration timings"}

    # warm up the discarded config once (not recorded)
    try:
        measure(core, a.model, discarded[1], discarded[3], x, 1, a.warmup_ms,
                cpu_threads=discarded[2], precision=a.precision)
    except Exception as e:
        print(f"[warmup discard] {discarded[1]} B={discarded[3]} failed: {e}")

    print(f"\n=== {len(timed_configs)} timed configs, {a.rounds} rounds each "
          f"(discarded warmup config: {discarded[1]}, B={discarded[3]}, thr={discarded[2]}) ===")
    print(HEADER2)
    for kind, dev, t, B in timed_configs:
        label = dev if kind == "device" else f"CPU_t{t}"
        try:
            s = measure(core, a.model, dev, B, x, a.rounds, a.warmup_ms,
                        cpu_threads=t, precision=a.precision)
        except Exception as e:
            print(f"{label:>18}{B:>4}  failed: {e}")
            target = results["devices"][dev]["batches"] if kind == "device" \
                else results["cpu_threads"].setdefault(str(t), {})
            target[str(B)] = {"error": str(e)}
            continue
        print(f"{label:>18}" + row(B, s))
        if kind == "device":
            results["devices"][dev]["batches"][str(B)] = s
        else:
            results["cpu_threads"].setdefault(str(t), {})[str(B)] = s

    results["dataset_split"] = "Kaggle MIT-BIH CSV (beat-wise, patient-mixed; no patient IDs in CSV)"
    results["model_artifact"] = os.path.basename(a.model)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(results, f, indent=2)
    print("\nsaved", a.out)


if __name__ == "__main__":
    main()