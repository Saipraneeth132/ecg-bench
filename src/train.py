"""Train the baseline on CPU and save weights + metrics.
    python src\\train.py --data_dir data --epochs 10
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

from config import CLASSES
from model import ECGNet


def load_csv(path):
    df = pd.read_csv(path, header=None)
    x = df.iloc[:, :-1].values.astype(np.float32)
    y = df.iloc[:, -1].values.astype(np.int64)
    return torch.from_numpy(x).unsqueeze(1), torch.from_numpy(y)


@torch.no_grad()
def predict(model, x, bs=512):
    model.eval()
    return torch.cat([model(x[i:i + bs]).argmax(1) for i in range(0, len(x), bs)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0, help="0 = PyTorch default")
    ap.add_argument("--out_dir", default="results")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if a.threads > 0:
        torch.set_num_threads(a.threads)
    os.makedirs(a.out_dir, exist_ok=True)
    print(f"CPU only | threads={torch.get_num_threads()} | torch {torch.__version__}")

    xtr, ytr = load_csv(os.path.join(a.data_dir, "mitbih_train.csv"))
    xte, yte = load_csv(os.path.join(a.data_dir, "mitbih_test.csv"))
    ctr = np.bincount(ytr.numpy(), minlength=5)
    cte = np.bincount(yte.numpy(), minlength=5)
    print("train", tuple(xtr.shape), "class counts", ctr.tolist(),
          f"(N = {100 * ctr[0] / ctr.sum():.1f}%)")
    print("test ", tuple(xte.shape), "class counts", cte.tolist())

    weights = torch.tensor(ctr.sum() / (5 * ctr), dtype=torch.float32)
    model = ECGNet()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params:,}")

    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    loader = DataLoader(TensorDataset(xtr, ytr), batch_size=a.batch, shuffle=True)

    t_start = time.perf_counter()
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, total = time.perf_counter(), 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        acc = (predict(model, xte) == yte).float().mean().item()
        print(f"epoch {ep:2d}/{a.epochs}  loss {total / len(xtr):.4f}  "
              f"test acc {acc:.4f}  ({time.perf_counter() - t0:.1f}s)")
    train_s = time.perf_counter() - t_start

    pred = predict(model, xte).numpy()
    y = yte.numpy()
    rep = classification_report(y, pred, target_names=CLASSES, digits=4, output_dict=True)
    print("\n" + classification_report(y, pred, target_names=CLASSES, digits=4))
    print("confusion matrix:\n", confusion_matrix(y, pred))

    torch.save(model.state_dict(), os.path.join(a.out_dir, "ecg_baseline.pt"))
    metrics = {
        "params": n_params, "epochs": a.epochs, "seed": a.seed,
        "threads": torch.get_num_threads(), "train_time_s": round(train_s, 1),
        "test_acc": float((pred == y).mean()),
        "macro_f1": rep["macro avg"]["f1-score"],
        "per_class": {c: rep[c] for c in CLASSES},
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
    }
    with open(os.path.join(a.out_dir, "baseline_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nsaved {a.out_dir}\\ecg_baseline.pt and baseline_metrics.json "
          f"(train time {train_s:.1f}s)")


if __name__ == "__main__":
    main()