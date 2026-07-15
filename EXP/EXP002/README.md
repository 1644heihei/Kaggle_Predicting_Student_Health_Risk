# EXP002 - TabFM baseline

## What this experiment does

- Uses TabFM v1.0.1 (PyTorch backend) for multiclass classification.
- Trains on `data/train.csv` and predicts `data/test.csv`.
- Writes Kaggle submission to `EXP/EXP002/submission/submission_exp002_tabfm.csv`.

## Setup (Python 3.11 venv, recommended)

```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\Activate.ps1
pip install pandas safetensors scikit-learn
# GPU (RTX 3090 等)
pip install torch --index-url https://download.pytorch.org/whl/cu124
# CPU のみの場合
# pip install --index-url https://download.pytorch.org/whl/cpu torch==2.12.1+cpu
pip install git+https://github.com/google-research/tabfm.git
```

## Run

```powershell
$env:HF_HOME="EXP/EXP002/.hf_cache"
python EXP/EXP002/train_tabfm.py
```

### Smoke test (動作確認)

```powershell
$env:CONTEXT_ROWS="200"
$env:LIMIT_TEST_ROWS="50"
$env:BATCH_SIZE="10"
python EXP/EXP002/train_tabfm.py
```

### Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `CONTEXT_ROWS` | 1000 | TabFM context size |
| `BATCH_SIZE` | 5000 | Prediction batch size |
| `LIMIT_TEST_ROWS` | 0 | 0 = full test set |
| `HF_HOME` | - | Hugging Face cache directory |
| `DEVICE` | auto | `auto` / `cuda` / `cpu` |
