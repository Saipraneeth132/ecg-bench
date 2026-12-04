"""Export the trained baseline to ONNX and check it matches PyTorch.
    python src\\export_onnx.py
"""
import os

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch

from model import ECGNet


def export(model, path, batch, dynamic):
    dummy = torch.randn(batch, 1, 187)
    kw = dict(input_names=["beat"], output_names=["logits"], opset_version=17)
    if dynamic:
        kw["dynamic_axes"] = {"beat": {0: "batch"}, "logits": {0: "batch"}}
    try:
        torch.onnx.export(model, dummy, path, dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(model, dummy, path, **kw)
    print(f"saved {path} ({os.path.getsize(path) / 1024:.1f} KB)")


def main():
    model = ECGNet()
    model.load_state_dict(torch.load("results/ecg_baseline.pt", map_location="cpu"))
    model.eval()
    export(model, "results/ecg_dyn.onnx", 1, dynamic=True)    # any batch size (CPU / GPU)
    export(model, "results/ecg_bs1.onnx", 1, dynamic=False)   # fixed shape (needed for NPU later)

    df = pd.read_csv("data/mitbih_test.csv", header=None, nrows=2000)
    x = df.iloc[:, :-1].values.astype(np.float32)[:, None, :]
    with torch.inference_mode():
        ref = model(torch.from_numpy(x)).numpy()
    sess = ort.InferenceSession("results/ecg_dyn.onnx", providers=["CPUExecutionProvider"])
    out = sess.run(None, {"beat": x})[0]
    print(f"max |PyTorch - ONNX| logit difference: {np.abs(ref - out).max():.2e}")
    print(f"argmax agreement on 2000 beats: {(ref.argmax(1) == out.argmax(1)).mean() * 100:.2f}%")


if __name__ == "__main__":
    main()