"""Merge several width-sweep runs into one robust crossover map.
    python src\\merge_sweeps.py results\\widths results\\widths_run2
A cell is 'stable' if every run picks the same winner; otherwise it is flagged as split.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

dirs = sys.argv[1:] or ["results/widths", "results/widths_run2"]
runs = [json.load(open(os.path.join(d, "sweep.json")))["widths"] for d in dirs]
widths = sorted({int(k) for r in runs for k in r})
batches = sorted({int(b) for r in runs for k in r for b in r[k]["cells"]})
DEV = ("CPU", "GPU", "NPU")
colors = {"CPU": "#4c78a8", "GPU": "#f58518", "NPU": "#54a24b"}


def vals(run, k, B):
    s = run.get(str(k), {}).get("cells", {}).get(str(B), {}).get("_summary")
    return {d: s.get(f"p50_{d}") for d in DEV if s and s.get(f"p50_{d}")} if s else {}


cells = {}
for k in widths:
    for B in batches:
        per_run = [vals(r, k, B) for r in runs]
        per_run = [v for v in per_run if v]
        if not per_run:
            continue
        winners = [min(v, key=v.get) for v in per_run]
        mean = {d: float(np.mean([v[d] for v in per_run if d in v])) for d in DEV
                if any(d in v for v in per_run)}
        order = sorted(mean, key=mean.get)
        lead = mean[order[1]] / mean[order[0]] if len(order) > 1 else float("nan")
        cells[(k, B)] = {"winners": winners, "stable": len(set(winners)) == 1, "mean": mean,
                         "winner": order[0], "lead": lead}

fpb = {k: next(r[str(k)]["flops_per_beat"] for r in runs if str(k) in r) for k in widths}
md = [f"# Combined model-size sweep ({len(runs)} runs)", "",
      "Winner = lowest mean p50 over runs (CPU = best of its thread settings); the number is its lead over the "
      "runner-up. 'split' = the runs disagreed, so treat the cell as a tie.", "",
      "| Width | " + " | ".join(f"B={B}" for B in batches) + " |", "|---|" + "---|" * len(batches)]
for k in widths:
    row = []
    for B in batches:
        c = cells.get((k, B))
        if not c:
            row.append("-")
        elif c["stable"]:
            row.append(f"{c['winner']} ({c['lead']:.1f}x)")
        else:
            row.append("split: " + "/".join(c["winners"]))
    md.append(f"| {k}x ({fpb[k] / 1e6:.1f} MFLOPs) | " + " | ".join(row) + " |")
md += ["", "Mean p50 latency (microseconds) behind each cell:", "",
       "| Width | Batch | CPU best | GPU | NPU | Runs agree |", "|---|---|---|---|---|---|"]
for k in widths:
    for B in batches:
        c = cells.get((k, B))
        if c:
            m = c["mean"]
            f = lambda d: f"{m[d]:,.0f}" if d in m else "-"
            md.append(f"| {k}x | {B} | {f('CPU')} | {f('GPU')} | {f('NPU')} | {'yes' if c['stable'] else 'NO'} |")
out = os.path.join(os.path.dirname(dirs[0].rstrip("/\\")) or ".", "widths_combined")
os.makedirs(out, exist_ok=True)
open(os.path.join(out, "summary.md"), "w", encoding="utf-8").write("\n".join(md))
print("\n".join(md[:12]))

fig, ax = plt.subplots(figsize=(9.5, 5))
for yi, k in enumerate(widths):
    for xi, B in enumerate(batches):
        c = cells.get((k, B))
        if not c:
            continue
        if c["stable"]:
            ax.add_patch(plt.Rectangle((xi, yi), 1, 1, color=colors[c["winner"]]))
            ax.text(xi + .5, yi + .5, f"{c['winner']}\n{c['lead']:.1f}x", ha="center", va="center", color="white")
        else:
            w = c["winners"]
            ax.add_patch(plt.Rectangle((xi, yi), .5, 1, color=colors[w[0]]))
            ax.add_patch(plt.Rectangle((xi + .5, yi), .5, 1, color=colors[w[-1]]))
            ax.text(xi + .5, yi + .5, "split", ha="center", va="center", color="white", fontsize=9)
ax.set_xlim(0, len(batches)); ax.set_ylim(0, len(widths))
ax.set_xticks(np.arange(len(batches)) + .5); ax.set_xticklabels(batches)
ax.set_yticks(np.arange(len(widths)) + .5); ax.set_yticklabels([f"{k}x" for k in widths])
ax.set_xlabel("batch size"); ax.set_ylabel("model width")
ax.set_title(f"Fastest device, {len(runs)} runs combined (split = runs disagreed, halves show each run)")
for d in DEV:
    ax.add_patch(plt.Rectangle((0, 0), 0, 0, color=colors[d], label=d))
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
fig.tight_layout()
fig.savefig(os.path.join(out, "crossover_combined.png"), dpi=140)
print("saved", out)