"""Pareto scatter: p50 single-stream latency (ms) vs Macro F1.

Reads *only* from verified benchmark JSONs in results/final/ (no hardcoded
numbers). Colors by precision, marker shape by device.
Outputs docs/pareto_latency_f1.png at 200 DPI.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FINAL = Path("results/final")
DOCS = Path("docs")


def load(p):
    return json.loads((FINAL / p).read_text()) if (FINAL / p).exists() else None


def best_b1_p50(runs):
    """best (min p50_us) at B=1 across thread settings; returns (p50_us, p99_us)."""
    best = None
    for runs_b in runs.values():
        b1 = runs_b.get("1")
        if b1 and (best is None or b1["p50_us"] < best[0]):
            best = (b1["p50_us"], b1.get("p99_us"))
    return best


def ov_b1(dev):
    d = OV16["devices"][dev]
    b1 = d["batches"]["1"]
    return b1["p50_us"], b1.get("p99_us")


# ---- accuracy (Macro F1) from accuracy_devices.json (full test set) ----
ACC = load("accuracy_devices.json")
f1 = {k: v["macro_f1"] for k, v in ACC.items() if not k.startswith("_")}
# INT8 accuracy lives in int8_bench.json
INT8 = load("int8_bench.json")
INT8_ACC = {}
for name, m in (INT8.get("accuracy") or {}).items():
    if name.startswith("ORT CPU INT8"):
        INT8_ACC["ORT CPU INT8"] = m["macro_f1"]
f1.update(INT8_ACC)

# ---- latency (p50/p95 us at B=1) ----
PT = load("pytorch.json")
ORT = load("ort.json")
OV = load("ov.json")
OV16 = load("ov_fp16.json")
INT8 = load("int8_bench.json")

pt_p50, pt_p99 = best_b1_p50(PT["runs"])
ort_p50, ort_p99 = best_b1_p50(ORT["runs"])
ov_p50, ov_p99 = OV["devices"]["CPU"]["batches"]["1"]["p50_us"], OV["devices"]["CPU"]["batches"]["1"].get("p99_us")
igpu_p50, igpu_p99 = ov_b1("GPU")
npu_p50, npu_p99 = ov_b1("NPU")
int8_p50, int8_p99 = None, None
for row in INT8.get("speed", []):
    if row["label"] == "ORT CPU 1t" and row["batch"] == 1:
        int8_p50 = row["int8"]["p50"]
        int8_p99 = row["int8"]["p99"]

# Points: (label, p50_ms, f1, precision, device)
points = [
    ("CPU / PyTorch\nFP32", pt_p50 / 1000.0, f1["PyTorch FP32"], "FP32", "CPU"),
    ("CPU / ONNX RT\nFP32", ort_p50 / 1000.0, f1["ONNX Runtime CPU"], "FP32", "CPU"),
    ("CPU / OpenVINO\nFP32", ov_p50 / 1000.0, f1["OpenVINO CPU"], "FP32", "CPU"),
    ("Arc iGPU / OpenVINO\nFP16 (stable)", igpu_p50 / 1000.0, f1["OpenVINO GPU"], "FP16", "iGPU"),
    ("AI Boost NPU / OpenVINO\nFP16 (stable)", npu_p50 / 1000.0, f1["OpenVINO NPU"], "FP16", "NPU"),
    ("CPU / ONNX RT\nINT8", int8_p50 / 1000.0, f1["ORT CPU INT8"], "INT8", "CPU"),
]

PREC_COLOR = {"FP32": "#1f77b4", "FP16": "#ff7f0e", "INT8": "#2ca02c"}
DEV_MARKER = {"CPU": "o", "iGPU": "s", "NPU": "^"}

fig, ax = plt.subplots(figsize=(7.5, 5.0))
for label, x, y, prec, dev in points:
    ax.scatter(
        x, y,
        color=PREC_COLOR[prec],
        marker=DEV_MARKER[dev],
        s=120,
        edgecolor="black",
        linewidth=0.6,
        zorder=3,
    )
    ax.annotate(
        label, (x, y), textcoords="offset points", xytext=(6, 6),
        fontsize=8, ha="left",
    )

ax.set_xlabel("Single-stream p50 latency (ms), B=1", fontsize=11)
ax.set_ylabel("Macro F1 (full 21,892-beat test set)", fontsize=11)
ax.set_title("ECG 1D-CNN Pareto: latency vs. Macro F1\n"
             "Intel Core Ultra 7 155H — CPU / Arc iGPU / AI Boost NPU", fontsize=11)
ax.grid(True, which="both", alpha=0.3, linewidth=0.5)
ax.set_facecolor("white")
fig.patch.set_facecolor("white")

# legends
from matplotlib.lines import Line2D
prec_legs = [Line2D([0], [0], marker="o", color="w", markerfacecolor=c,
                    markersize=8, label=p) for p, c in PREC_COLOR.items()]
dev_legs = [Line2D([0], [0], marker=m, color="gray", markersize=8,
                   markerfacecolor="none", label=d) for d, m in DEV_MARKER.items()]
l1 = ax.legend(handles=prec_legs, title="Precision", loc="upper right", fontsize=8, title_fontsize=9)
l2 = ax.legend(handles=dev_legs, title="Device", loc="lower right", fontsize=8, title_fontsize=9)
ax.add_artist(l1)

ax.set_xlim(left=0)
ax.tick_params(labelsize=9)
fig.tight_layout()
DOCS.mkdir(parents=True, exist_ok=True)
out = DOCS / "pareto_latency_f1.png"
fig.savefig(out, dpi=200)
print("saved", out)
