import argparse
import ctypes
import json
import os
import threading
import time

import numpy as np
import onnxruntime as ort
import openvino as ov
import pandas as pd


class SystemBatteryState(ctypes.Structure):
    _fields_ = [
        ("AcOnLine", ctypes.c_ubyte),
        ("BatteryPresent", ctypes.c_ubyte),
        ("Charging", ctypes.c_ubyte),
        ("Discharging", ctypes.c_ubyte),
        ("Spare1", ctypes.c_ubyte * 3),
        ("Tag", ctypes.c_ubyte),
        ("MaxCapacity", ctypes.c_uint32),
        ("RemainingCapacity", ctypes.c_uint32),
        ("Rate", ctypes.c_int32),
        ("EstimatedTime", ctypes.c_uint32),
        ("DefaultAlert1", ctypes.c_uint32),
        ("DefaultAlert2", ctypes.c_uint32),
    ]


def read_battery():
    sbs = SystemBatteryState()
    rc = ctypes.windll.powrprof.CallNtPowerInformation(
        5, None, 0, ctypes.byref(sbs), ctypes.sizeof(sbs)
    )
    if rc != 0:
        raise RuntimeError(f"CallNtPowerInformation failed: {rc}")
    watts = abs(sbs.Rate) / 1000.0 if sbs.Discharging else 0.0
    return {
        "ac_online": bool(sbs.AcOnLine),
        "discharging": bool(sbs.Discharging),
        "watts": watts,
        "remaining_mwh": int(sbs.RemainingCapacity),
    }


def sample_idle(seconds):
    samples = []
    t_end = time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        st = read_battery()
        if st["watts"] > 0:
            samples.append(st["watts"])
        time.sleep(0.25)
    return float(np.mean(samples)) if samples else 0.0, len(set(round(w, 3) for w in samples))


def measure_runner(name, step_fn, duration_s, warmup_s=2.0):
    t_warm = time.perf_counter() + warmup_s
    while time.perf_counter() < t_warm:
        step_fn()

    samples = []
    stop_evt = threading.Event()

    def poller():
        while not stop_evt.is_set():
            st = read_battery()
            if st["watts"] > 0:
                samples.append(st["watts"])
            time.sleep(0.25)

    th = threading.Thread(target=poller, daemon=True)
    th.start()

    count = 0
    t0 = time.perf_counter()
    t_end = t0 + duration_s
    while time.perf_counter() < t_end:
        for _ in range(32):
            step_fn()
        count += 32
    elapsed = time.perf_counter() - t0

    stop_evt.set()
    th.join()

    gross_w = float(np.mean(samples)) if samples else 0.0
    unique_ec = len(set(round(w, 3) for w in samples))
    beats_per_s = count / elapsed
    us_per_beat = (elapsed / count) * 1e6
    return {
        "name": name,
        "beats": count,
        "elapsed_s": elapsed,
        "beats_per_s": beats_per_s,
        "us_per_beat": us_per_beat,
        "gross_w": gross_w,
        "ec_updates": unique_ec,
    }


def make_ort_runner(path, threads, batches):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    n = len(batches)
    state = {"i": 0}

    def step():
        i = state["i"]
        sess.run(None, {"beat": batches[i % n]})
        state["i"] = i + 1

    return step


def make_ov_runner(core, path, dev, batches):
    model = core.read_model(path)
    model.reshape([1, 1, 187])
    req = core.compile_model(model, dev, {"PERFORMANCE_HINT": "LATENCY"}).create_infer_request()
    n = len(batches)
    state = {"i": 0}

    def step():
        i = state["i"]
        req.infer({0: batches[i % n]})
        state["i"] = i + 1

    return step


def load_beats(data_dir):
    df = pd.read_csv(os.path.join(data_dir, "mitbih_test.csv"), header=None)
    x = df.iloc[:, :-1].values.astype(np.float32)[:, None, :]
    return [np.ascontiguousarray(x[i:i + 1]) for i in range(min(512, len(x)))]


def summarize_row(r, idle_w):
    net_w = max(r["gross_w"] - idle_w, 0.0)
    gross_uj = r["gross_w"] * r["us_per_beat"]
    net_uj = net_w * r["us_per_beat"]
    return {
        **r,
        "idle_w": idle_w,
        "net_w": net_w,
        "gross_uj_per_beat": gross_uj,
        "net_uj_per_beat": net_uj,
        # Wearable duty-cycle model: 1 inference per second, device otherwise near-idle.
        # Units: mJ per beat-event at 1 Hz (mW * 1s = mJ, plus inference net energy).
        "wearable_1hz_mj_per_event": idle_w * 1000.0 + (net_uj / 1000.0),
        "wearable_1hz_mj_per_beat_event": idle_w * 1000.0 + (net_uj / 1000.0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--fp32", default=os.path.join("results", "ecg_dyn.onnx"))
    ap.add_argument("--int8", default=os.path.join("results", "ecg_int8_minmax_uint8_per_channel.onnx"))
    ap.add_argument("--idle_s", type=float, default=18.0)
    ap.add_argument("--run_s", type=float, default=24.0)
    ap.add_argument("--cooldown_s", type=float, default=5.0)
    ap.add_argument("--reps", type=int, default=3, help="measurement repetitions per backend")
    ap.add_argument("--out", default=os.path.join("results", "energy_bench.json"))
    a = ap.parse_args()

    st = read_battery()
    if st["ac_online"] or not st["discharging"]:
        print("ERROR: Unplug AC power first so Windows reports live battery discharge rate (mW).")
        return
    if st["watts"] <= 0:
        print("ERROR: Battery DischargeRate reported 0 W; wait a few seconds on battery and retry.")
        return

    batches = load_beats(a.data_dir)
    core = ov.Core()
    avail = set(core.available_devices)

    targets = [
        ("ORT CPU 1t FP32", lambda: make_ort_runner(a.fp32, 1, batches)),
        ("ORT CPU 1t INT8", lambda: make_ort_runner(a.int8, 1, batches)),
    ]
    for dev in ("CPU", "GPU", "NPU"):
        if dev in avail:
            targets.append((f"OpenVINO {dev} INT8", lambda d=dev: make_ov_runner(core, a.int8, d, batches)))

    print(f"Measuring idle baseline ({a.idle_s:.0f}s)...")
    idle_before, ec_idle1 = sample_idle(a.idle_s)
    print(f"Idle before: {idle_before:.2f} W (EC updates: {ec_idle1})")

    raw_rows = []
    for rep in range(1, a.reps + 1):
        print(f"\n=== repetition {rep}/{a.reps} ===")
        for label, factory in targets:
            time.sleep(a.cooldown_s)
            fn = factory()
            r = measure_runner(label, fn, a.run_s)
            r["rep"] = rep
            raw_rows.append(r)
            print(f"Done {label:<18} -> {r['gross_w']:.2f} W, {r['us_per_beat']:.1f} us/beat (EC updates: {r['ec_updates']})")

    time.sleep(a.cooldown_s)
    idle_after, ec_idle2 = sample_idle(a.idle_s)
    idle_w = 0.5 * (idle_before + idle_after)
    print(f"\nIdle after:  {idle_after:.2f} W (mean idle: {idle_w:.2f} W)\n")

    rows = []
    print(f"{'backend (B=1)':<20}{'us/beat':>10}{'±sd':>8}{'gross W':>10}{'net W':>9}{'gross uJ':>11}{'net uJ':>10}{'1Hz mJ/event':>14}")
    for label, _ in targets:
        reps = [r for r in raw_rows if r["name"] == label]
        if not reps:
            continue
        mean = {k: float(np.mean([r[k] for r in reps])) for k in ("us_per_beat", "gross_w", "beats_per_s", "elapsed_s")}
        sd = {k: float(np.std([r[k] for r in reps], ddof=1)) if len(reps) > 1 else 0.0
              for k in ("us_per_beat", "gross_w", "beats_per_s", "elapsed_s")}
        row = summarize_row({
            "name": label,
            "reps": len(reps),
            "beats_per_s": mean["beats_per_s"],
            "beats_per_s_sd": sd["beats_per_s"],
            "us_per_beat": mean["us_per_beat"],
            "us_per_beat_sd": sd["us_per_beat"],
            "gross_w": mean["gross_w"],
            "gross_w_sd": sd["gross_w"],
            "ec_updates": int(sum(r["ec_updates"] for r in reps)),
            "raw": reps,
        }, idle_w)
        rows.append(row)
        print(
            f"{row['name']:<20}{row['us_per_beat']:>10.1f}{row['us_per_beat_sd']:>8.2f}{row['gross_w']:>10.2f}"
            f"{row['net_w']:>9.2f}{row['gross_uj_per_beat']:>11.1f}{row['net_uj_per_beat']:>10.1f}{row['wearable_1hz_mj_per_event']:>14.2f}"
        )

    out_data = {
        "idle_before_w": idle_before,
        "idle_after_w": idle_after,
        "idle_mean_w": idle_w,
        "reps": a.reps,
        "methodology": {
            "input": "real ECG beats from mitbih_test.csv, cycled as batch-1 inputs",
            "battery_sampling_s": 0.25,
            "note": "gross/net are whole-system battery measurements; net subtracts mean idle. "
                    "wearable_1hz_mj_per_event models 1 inference per second plus idle for the rest of the second.",
        },
        "results": rows,
        "raw_results": raw_rows,
    }
    with open(a.out, "w") as f:
        json.dump(out_data, f, indent=2)
    print("\nsaved", a.out)


if __name__ == "__main__":
    main()
