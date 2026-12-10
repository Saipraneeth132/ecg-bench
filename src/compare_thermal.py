"""Compare GPU/NPU timings measured cold (after idle) and hot (after CPU stress).
    python src\\compare_thermal.py
"""
import glob
import json
import os

D = "results/thermal"
runs, peaks = {}, {}
for p in sorted(glob.glob(os.path.join(D, "bench_*.json"))):
    name = os.path.basename(p)[len("bench_"):-len(".json")]
    runs[name] = json.load(open(p))["devices"]
    pk = os.path.join(D, f"peak_{name}.json")
    if os.path.exists(pk):
        peaks[name] = json.load(open(pk))["peak_gflops"]

order = sorted(runs, key=lambda n: (int(n.split("_")[1]), n.startswith("hot")))
print("CPU matmul peak measured right after each run (GFLOP/s):")
print("  " + "   ".join(f"{n}: {peaks.get(n, float('nan')):.0f}" for n in order))
for dev in ("GPU", "NPU"):
    if not any(dev in runs[n] for n in order):
        continue
    batches = sorted({int(b) for n in order for b in runs[n].get(dev, {}).get("batches", {})})
    print(f"\n{dev}: p50 latency (us)")
    print(f"{'B':>5}" + "".join(f"{n:>10}" for n in order) + f"{'hot/cold':>11}")
    for B in batches:
        vals = {n: runs[n][dev]["batches"][str(B)]["p50_us"] for n in order
                if str(B) in runs[n].get(dev, {}).get("batches", {})}
        cold = [v for n, v in vals.items() if n.startswith("cold")]
        hot = [v for n, v in vals.items() if n.startswith("hot")]
        ratio = (sum(hot) / len(hot)) / (sum(cold) / len(cold)) if cold and hot else float("nan")
        print(f"{B:>5}" + "".join(f"{vals.get(n, float('nan')):>10.1f}" for n in order) + f"{ratio:>10.2f}x")
print("\nRule of thumb: for batch 64 and up, clean sessions repeated within about 5%, so a hot/cold ratio")
print("between 0.95 and 1.05 means no visible heat effect. Ignore the GPU batch-1 row; it is unstable anyway.")