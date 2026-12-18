"""Does core type explain the CPU's latency tail?  Pin ONNX Runtime to specific CPU cores and compare.
    python src\\core_pin.py
Runs each configuration in a fresh child process (clean thread state), several times, and reports
median / p95 / p99 / max latency plus which core type each call finished on.
Windows (hybrid Intel CPU) is the target; a Linux fallback is included so it also runs on ARM boards.
"""
import argparse
import json
import os
import struct
import subprocess
import sys
import time

import numpy as np

# ---------------------------------------------------------------- platform layer
if os.name == "nt":
    import ctypes
    k32 = ctypes.windll.kernel32
    k32.GetSystemCpuSetInformation.argtypes = [ctypes.c_void_p, ctypes.c_ulong,
                                               ctypes.POINTER(ctypes.c_ulong), ctypes.c_void_p, ctypes.c_ulong]
    k32.GetSystemCpuSetInformation.restype = ctypes.c_int
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    k32.SetProcessAffinityMask.restype = ctypes.c_int
    k32.GetCurrentProcessorNumber.restype = ctypes.c_ulong


def cpu_map():
    """logical processor -> (core index, efficiency class). Higher class = faster core type."""
    if os.name != "nt":
        return {i: (i, 0) for i in sorted(os.sched_getaffinity(0))}
    n = ctypes.c_ulong(0)
    k32.GetSystemCpuSetInformation(None, 0, ctypes.byref(n), None, 0)
    buf = ctypes.create_string_buffer(n.value)
    if not k32.GetSystemCpuSetInformation(buf, n.value, ctypes.byref(n), None, 0):
        raise OSError("GetSystemCpuSetInformation failed")
    raw, off, out = buf.raw[:n.value], 0, {}
    while off < len(raw):
        size, typ = struct.unpack_from("<II", raw, off)
        if typ == 0:                       # CpuSetInformation
            out[raw[off + 14]] = (raw[off + 15], raw[off + 18])
        off += size
    return out


def class_names(cmap):
    """Map efficiency class value -> P / E / LP (by rank)."""
    vals = sorted({c for _, c in cmap.values()}, reverse=True)
    names = {1: ["P"], 2: ["P", "E"], 3: ["P", "E", "LP"]}.get(len(vals), [f"C{i}" for i in range(len(vals))])
    return dict(zip(vals, names))


def set_affinity(mask):
    if os.name == "nt":
        if not k32.SetProcessAffinityMask(k32.GetCurrentProcess(), mask):
            raise OSError("SetProcessAffinityMask failed")
    else:
        os.sched_setaffinity(0, [i for i in range(mask.bit_length()) if mask >> i & 1])


if os.name != "nt":
    import ctypes
    _libc = ctypes.CDLL(None)


def current_cpu():
    return int(k32.GetCurrentProcessorNumber()) if os.name == "nt" else int(_libc.sched_getcpu())


# ---------------------------------------------------------------- child: one configuration
def child(a):
    import onnxruntime as ort
    cmap = cpu_map()
    names = class_names(cmap)
    mask = int(a.mask, 16)
    if mask:
        set_affinity(mask)
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    sess = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    batches = [rng.random((a.batch, 1, 187), dtype=np.float32) for _ in range(16)]
    for i in range(a.warmup):
        sess.run(None, {"beat": batches[i % 16]})
    ts = np.empty(a.n)
    cpus = np.empty(a.n, dtype=np.int16)
    for i in range(a.n):
        b = batches[i % 16]
        t0 = time.perf_counter_ns()
        sess.run(None, {"beat": b})
        t1 = time.perf_counter_ns()
        ts[i] = (t1 - t0) / 1e3
        cpus[i] = current_cpu()
    cls = np.array([names.get(cmap.get(int(c), (0, 0))[1], "?") for c in cpus])
    res = {"p50": float(np.percentile(ts, 50)), "p95": float(np.percentile(ts, 95)),
           "p99": float(np.percentile(ts, 99)), "max": float(ts.max()), "n": a.n,
           "distinct_cpus": int(len(set(cpus.tolist()))), "by_class": {}}
    for nm in sorted(set(cls.tolist())):
        sel = ts[cls == nm]
        res["by_class"][nm] = {"share": float(len(sel) / a.n), "p50": float(np.percentile(sel, 50)),
                               "p99": float(np.percentile(sel, 99)) if len(sel) >= 100 else None}
    print("RESULT " + json.dumps(res))


# ---------------------------------------------------------------- parent: run the matrix
def pick(cmap, names, cls_name, k):
    """mask of k distinct cores (first logical processor of each) in the given class."""
    val = next(v for v, nm in names.items() if nm == cls_name)
    cores = {}
    for lp, (core, c) in sorted(cmap.items()):
        if c == val:
            cores.setdefault(core, lp)
    chosen = list(cores.values())[:k]
    return sum(1 << lp for lp in chosen) if len(chosen) == k else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--mask", default="0")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--model", default="results/ecg_dyn.onnx")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 64])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0, help="seed for randomizing config order")
    ap.add_argument("--out", default="results/core_pin.json")
    a = ap.parse_args()
    if a.child:
        return child(a)

    cmap = cpu_map()
    names = class_names(cmap)
    print("CPU map: " + ", ".join(
        f"{nm}: {sum(1 for _, c in cmap.values() if c == v)} logical / "
        f"{len({co for co, c in cmap.values() if c == v})} cores" for v, nm in names.items()))
    print("(check: a Core Ultra 7 155H should show P: 12 logical / 6 cores, E: 8 / 8, LP: 2 / 2)\n")
    configs = [("1t on one P core", 1, pick(cmap, names, "P", 1))]
    if "E" in names.values():
        configs.append(("1t on one E core", 1, pick(cmap, names, "E", 1)))
    if "LP" in names.values():
        configs.append(("1t on one LP-E core", 1, pick(cmap, names, "LP", 1)))
    configs.append(("1t unpinned", 1, 0))
    configs.append(("4t on 4 P cores", 4, pick(cmap, names, "P", 4)))
    if "E" in names.values():
        configs.append(("4t on 4 E cores", 4, pick(cmap, names, "E", 4)))
    configs.append(("4t unpinned", 4, 0))
    configs.append(("16t unpinned", 16, 0))
    configs = [c for c in configs if c[2] is not None]

    rows = []
    rng = np.random.default_rng(a.seed)
    for B in a.batches:
        n = a.n if B == 1 else max(2000, a.n // 8)
        for rep in range(1, a.reps + 1):
            order = list(configs)
            rng.shuffle(order)
            for label, thr, mask in order:
                cmd = [sys.executable, os.path.abspath(__file__), "--child", "--threads", str(thr),
                       "--mask", hex(mask), "--batch", str(B), "--n", str(n), "--model", a.model]
                out = subprocess.run(cmd, capture_output=True, text=True)
                line = next((l for l in out.stdout.splitlines() if l.startswith("RESULT ")), None)
                if not line:
                    print(f"[failed] {label} B={B}: {out.stderr.strip()[-200:]}")
                    continue
                r = json.loads(line[7:])
                r.update(label=label, batch=B, rep=rep, threads=thr)
                rows.append(r)
                share = " ".join(f"{k}:{v['share'] * 100:.0f}%" for k, v in r["by_class"].items())
                print(f"B={B:<3} rep{rep} {label:<20} p50 {r['p50']:>8.1f}  p95 {r['p95']:>8.1f}  "
                      f"p99 {r['p99']:>8.1f}  max {r['max']:>9.1f}  p99/p50 {r['p99'] / r['p50']:>5.1f}x  "
                      f"cpus used {r['distinct_cpus']:>2}  [{share}]")

    print("\n===== median over repetitions (microseconds, min..max spread) =====")
    print(f"{'batch':>5}  {'configuration':<20}{'p50':>9}{'p95':>9}{'p99':>9}{'p99/p50':>9}{'max':>10}{'p50 spread':>14}")
    for B in a.batches:
        for label, *_ in configs:
            rs = [r for r in rows if r["batch"] == B and r["label"] == label]
            if rs:
                med = {k: float(np.median([r[k] for r in rs])) for k in ("p50", "p95", "p99", "max")}
                p50s = [r["p50"] for r in rs]
                spread = f"{min(p50s):.1f}..{max(p50s):.1f}"
                print(f"{B:>5}  {label:<20}{med['p50']:>9.1f}{med['p95']:>9.1f}{med['p99']:>9.1f}"
                      f"{med['p99'] / med['p50']:>8.1f}x{med['max']:>10.1f}{spread:>14}")
    print("\nFor the unpinned runs, 'by class' above shows how many calls finished on each core type "
          "and the median on each.")
    summary = {}
    for B in a.batches:
        for label, *_ in configs:
            rs = [r for r in rows if r["batch"] == B and r["label"] == label]
            if rs:
                summary.setdefault(str(B), {})[label] = {
                    k: {"median": float(np.median([r[k] for r in rs])),
                        "min": float(min(r[k] for r in rs)),
                        "max": float(max(r[k] for r in rs))}
                    for k in ("p50", "p95", "p99", "max")}
    with open(a.out, "w") as f:
        json.dump({"cpu_map": {str(k): v for k, v in cmap.items()}, "reps": a.reps, "seed": a.seed,
                   "rows": rows, "summary": summary}, f, indent=2)
    print("saved", a.out)


if __name__ == "__main__":
    main()
