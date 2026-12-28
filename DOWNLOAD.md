# Dataset setup (Kaggle MIT-BIH / ECG Heartbeat Categorization)

`ecg-bench` trains and evaluates on the Kaggle **ECG Heartbeat Categorization Dataset** (MIT-BIH-derived CSVs). Because `data/` is gitignored (see `.gitignore`), the CSV files are **not committed** and must be downloaded manually before running the pipeline.

## Required files

Place both files under `data/`:

```
ecg-bench/
  data/
    mitbih_train.csv   # MIT-BIH training beats (187 features + 1 label, no header)
    mitbih_test.csv    # MIT-BIH test beats   (187 features + 1 label, no header)
```

## How to obtain

1. Go to: https://www.kaggle.com/datasets/shayanfazeli/heartbeat
2. Sign in to Kaggle and accept the dataset license.
3. Download `mitbih_train.csv` and `mitbih_test.csv` (the "Download" button, or via the Kaggle CLI).
4. Extract/copy both CSVs into the local `data/` directory (create it if missing).

## Verify

Each CSV should have **188 columns per row** (187 ECG samples + 1 label) and no header row. Classes: `N`(0), `S`(1), `V`(2), `F`(3), `Q`(4).

```
ls data/
mitbih_test.csv  mitbih_train.csv
```

## Reproduce the benchmark

With the CSVs in place:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q
python run_all.py --data-dir data --out results/final --threads 1 2 4 8 16 --rounds 5 --seed 0
```

## Split honesty

This repo uses the provided Kaggle CSV train/test split as-is. The Kaggle CSVs contain **no patient/record IDs**, so the split is beat-wise and patient-mixed; unseen-patient generalization is **not claimed**. See `README.md` → "Dataset" and "Methodology & Honest Limitations".
