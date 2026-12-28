
import argparse
import copy
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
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
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_power", type=float, default=0.5,
                    help="class weight = (N/(5*count))**power; 1.0 = full inverse frequency")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0, help="0 = PyTorch default")
    ap.add_argument("--out_dir", default="results")
    a = ap.parse_args()

    train_csv = os.path.join(a.data_dir, "mitbih_train.csv")
    test_csv = os.path.join(a.data_dir, "mitbih_test.csv")
    if not os.path.exists(train_csv) or not os.path.exists(test_csv):
        raise SystemExit(
            f"Missing dataset CSV(s) in {a.data_dir}/. Expected: "
            f"mitbih_train.csv and mitbih_test.csv. See DOWNLOAD.md for Kaggle "
            f"download instructions and the required directory layout."
        )

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if a.threads > 0:
        torch.set_num_threads(a.threads)
    os.makedirs(a.out_dir, exist_ok=True)
    print(f"CPU only | threads={torch.get_num_threads()} | torch {torch.__version__}")

    xtr, ytr = load_csv(os.path.join(a.data_dir, "mitbih_train.csv"))
    xte, yte = load_csv(os.path.join(a.data_dir, "mitbih_test.csv"))
    ctr_full = np.bincount(ytr.numpy(), minlength=5)
    print("train", tuple(xtr.shape), "class counts", ctr_full.tolist(),
          f"(N = {100 * ctr_full[0] / ctr_full.sum():.1f}%)")
    print("test ", tuple(xte.shape), "class counts",
          np.bincount(yte.numpy(), minlength=5).tolist())

    # hold out 10% of the training set for validation
    g = torch.Generator().manual_seed(a.seed)
    perm = torch.randperm(len(xtr), generator=g)
    n_val = len(xtr) // 10
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    xval, yval = xtr[val_idx], ytr[val_idx]
    xtr, ytr = xtr[tr_idx], ytr[tr_idx]
    print(f"split: train {len(xtr)} | val {len(xval)} | test {len(xte)}")

    ctr = np.bincount(ytr.numpy(), minlength=5)
    weights = torch.tensor((ctr.sum() / (5 * ctr)) ** a.weight_power, dtype=torch.float32)
    print("class weights:", [round(float(w), 2) for w in weights])

    model = ECGNet()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params:,}")

    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    loader = DataLoader(TensorDataset(xtr, ytr), batch_size=a.batch, shuffle=True)

    best_f1, best_ep, best_state = -1.0, 0, None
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
        sched.step()
        pv = predict(model, xval).numpy()
        val_acc = float((pv == yval.numpy()).mean())
        val_f1 = f1_score(yval.numpy(), pv, average="macro")
        mark = ""
        if val_f1 > best_f1:
            best_f1, best_ep, best_state = val_f1, ep, copy.deepcopy(model.state_dict())
            mark = "  <- best"
        print(f"epoch {ep:2d}/{a.epochs}  loss {total / len(xtr):.4f}  "
              f"val acc {val_acc:.4f}  val macroF1 {val_f1:.4f}  "
              f"({time.perf_counter() - t0:.1f}s){mark}")
    train_s = time.perf_counter() - t_start

    model.load_state_dict(best_state)
    print(f"\nusing best epoch {best_ep} (val macroF1 {best_f1:.4f})")

    pred = predict(model, xte).numpy()
    y = yte.numpy()
    rep = classification_report(y, pred, target_names=CLASSES, digits=4, output_dict=True)
    print("\n" + classification_report(y, pred, target_names=CLASSES, digits=4))
    print("confusion matrix:\n", confusion_matrix(y, pred))

    torch.save(model.state_dict(), os.path.join(a.out_dir, "ecg_baseline.pt"))
    metrics = {
        "params": n_params, "epochs": a.epochs, "best_epoch": best_ep,
        "weight_power": a.weight_power, "seed": a.seed,
        "threads": torch.get_num_threads(), "train_time_s": round(train_s, 1),
        "test_acc": float((pred == y).mean()),
        "macro_f1": rep["macro avg"]["f1-score"],
        "per_class": {c: rep[c] for c in CLASSES},
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
        "dataset_split": ("Kaggle MIT-BIH CSV train/test files used as provided "
                          "(beat-wise, patient-mixed; no patient IDs in CSV). "
                          "NOT patient-independent; unseen-patient generalization not claimed."),
        "note": ("minority classes S and F are expected to be weaker (class-imbalanced, "
                 "patient-mixed split); patient-wise DS1/DS2 WFDB evaluation is future work."),
    }
    with open(os.path.join(a.out_dir, "baseline_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nsaved {a.out_dir}\\ecg_baseline.pt and baseline_metrics.json "
          f"(train time {train_s:.1f}s)")


if __name__ == "__main__":
    main()
