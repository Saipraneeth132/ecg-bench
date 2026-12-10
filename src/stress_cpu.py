"""Keep all CPU cores busy for N seconds (heat generator for the thermal test).
    python src\\stress_cpu.py 300
"""
import sys
import time

import torch

dur = float(sys.argv[1]) if len(sys.argv) > 1 else 300.0
a, b = torch.randn(2048, 2048), torch.randn(2048, 2048)
end = time.time() + dur
n = 0
while time.time() < end:
    torch.mm(a, b)
    n += 1
print(f"stress done: {n} matrix multiplies in {dur:.0f}s")