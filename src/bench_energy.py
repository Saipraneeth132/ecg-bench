import argparse
import ctypes
import json
import threading
import time

import numpy as np
import onnxruntime as ort
import openvino as ov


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


def make_ort_runner(path, threads, x):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    return lambda: sess.run(None, {"beat": x})


def make_ov_runner(core, path, dev, x):
    model = core.read_model(path)
    model.reshape([1, 1, 187])
    req = core.compile_model(model, dev, {"PERFORMANCE_HINT": "LATENCY"}).create_infer_request()
    return lambda: req.infer({0: x})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32", default="results/ecg_dyn.onnx")
    ap.add_argument("--int8", default="results/ecg_int8_minmax.onnx")
    ap.add_argument("--idle_s", type=float, default=18.0)
    ap.add_argument("--run_s", type=float, default=24.0)
    ap.add_argument("--cooldown_s", type=float, default=5.0)
    ap.add_argument("--out", default="results/energy_bench.json")
    a = ap.parse_args()

    st = read_battery()
    if st["ac_online"] or not st["discharging"]:
        print("ERROR: Unplug AC power first so Windows reports live battery discharge rate (mW).")
        return
    if st["watts"] <= 0:
        print("ERROR: Battery DischargeRate reported 0 W; wait a few seconds on battery and retry.")
        return

    x = np.ascontiguousarray(np.random.default_rng(0).random((1, 1, 187), dtype=np.float32))
    core = ov.Core()
    avail = set(core.available_devices)

    targets = [
        ("ORT CPU 1t FP32", lambda: make_ort_runner(a.fp32, 1, x)),
        ("ORT CPU 1t INT8", lambda: make_ort_runner(a.int8, 1, x)),
    ]
    for dev in ("CPU", "GPU", "NPU"):
        if dev in avail:
            targets.append((f"OpenVINO {dev} INT8", lambda d=dev: make_ov_runner(core, a.int8, d, x)))

    print(f"Measuring idle baseline ({a.idle_s:.0f}s)...")
    idle_before, ec_idle1 = sample_idle(a.idle_s)
    print(f"Idle before: {idle_before:.2f} W (EC updates: {ec_idle1})")

    rows = []
    for label, factory in targets:
        time.sleep(a.cooldown_s)
        fn = factory()
        r = measure_runner(label, fn, a.run_s)
        rows.append(r)
        print(f"Done {label:<18} -> {r['gross_w']:.2f} W, {r['us_per_beat']:.1f} us/beat (EC updates: {r['ec_updates']})")

    time.sleep(a.cooldown_s)
    idle_after, ec_idle2 = sample_idle(a.idle_s)
    idle_w = 0.5 * (idle_before + idle_after)
    print(f"Idle after:  {idle_after:.2f} W (mean idle: {idle_w:.2f} W)\n")

    print(f"{'backend (B=1)':<20}{'us/beat':>10}{'gross W':>10}{'net W':>9}{'gross uJ':>11}{'net uJ':>10}{'1Hz mJ':>10}")
    for r in rows:
        net_w = max(r["gross_w"] - idle_w, 0.0)
        gross_uj = r["gross_w"] * r["us_per_beat"]
        net_uj = net_w * r["us_per_beat"]
        wearable_1hz_mj = idle_w * 1000.0 + (net_uj / 1000.0)
        r.update(
            idle_w=idle_w,
            net_w=net_w,
            gross_uj_per_beat=gross_uj,
            net_uj_per_beat=net_uj,
            wearable_1hz_mj_per_beat=wearable_1hz_mj,
        )
        print(
            f"{r['name']:<20}{r['us_per_beat']:>10.1f}{r['gross_w']:>10.2f}"
            f"{net_w:>9.2f}{gross_uj:>11.1f}{net_uj:>10.1f}{wearable_1hz_mj:>10.2f}"
        )

    out_data = {
        "idle_before_w": idle_before,
        "idle_after_w": idle_after,
        "idle_mean_w": idle_w,
        "results": rows,
    }
    with open(a.out, "w") as f:
        json.dump(out_data, f, indent=2)
    print("\nsaved", a.out)


if __name__ == "__main__":
    main()