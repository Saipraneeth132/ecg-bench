"""Analytic FLOP / byte counter for the baseline (no torch needed).

FLOPs: a multiply-add counts as 2 FLOPs.
Bytes: naive traffic = weights read once + every layer's input read and output
written (fp32 = 4 bytes). This ignores caches, so it is an UPPER bound on memory
traffic -- this model's activations are tiny and mostly live in cache.

fused=True merges Conv+BN+ReLU into one op (what ONNX Runtime / OpenVINO do):
BN is folded into the conv weights, ReLU happens in registers.
"""
import argparse

from config import CONV_BLOCKS, INPUT_LEN, N_CLASSES, POOL


def layer_table(batch=1, fused=False, dtype_bytes=4):
    rows = []

    def add(name, flops_ps, params, act_in, act_out):
        rows.append({
            "name": name,
            "flops": batch * flops_ps,
            "params": params,
            "bytes": params * dtype_bytes + batch * (act_in + act_out) * dtype_bytes,
        })

    L = INPUT_LEN
    for i, (cin, cout, k) in enumerate(CONV_BLOCKS, 1):
        conv_f = 2 * L * cout * cin * k + L * cout          # MACs*2 + bias add
        conv_p = cout * cin * k + cout
        if fused:
            add(f"conv{i}+bn+relu", conv_f + L * cout, conv_p, cin * L, cout * L)
        else:
            add(f"conv{i}", conv_f, conv_p, cin * L, cout * L)
            add(f"bn{i}", 2 * cout * L, 4 * cout, cout * L, cout * L)   # scale+shift
            add(f"relu{i}", cout * L, 0, cout * L, cout * L)
        L_out = L // POOL
        add(f"maxpool{i}", cout * L_out * (POOL - 1), 0, cout * L, cout * L_out)
        L = L_out

    c = CONV_BLOCKS[-1][1]
    add("avgpool", c * L + c, 0, c * L, c)
    add("linear", 2 * c * N_CLASSES + N_CLASSES, c * N_CLASSES + N_CLASSES, c, N_CLASSES)
    return rows


def totals(rows):
    f = sum(r["flops"] for r in rows)
    b = sum(r["bytes"] for r in rows)
    return f, b


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--fused", action="store_true")
    a = ap.parse_args()
    rows = layer_table(a.batch, a.fused)
    print(f"{'layer':<16}{'FLOPs':>12}{'params':>10}{'bytes':>12}{'FLOP/byte':>11}")
    for r in rows:
        print(f"{r['name']:<16}{r['flops']:>12,}{r['params']:>10,}{r['bytes']:>12,}"
              f"{r['flops'] / r['bytes']:>11.2f}")
    f, b = totals(rows)
    print(f"{'TOTAL':<16}{f:>12,}{sum(r['params'] for r in rows):>10,}{b:>12,}{f / b:>11.2f}")
    print(f"\nper beat: {f / a.batch / 1e6:.3f} MFLOPs | batch={a.batch} | fused={a.fused}")