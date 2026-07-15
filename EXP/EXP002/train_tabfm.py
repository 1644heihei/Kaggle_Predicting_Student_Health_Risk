import os
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

_START = time.time()


def log(msg: str) -> None:
    """経過時間とメモリ使用量つきでログを出す（クラッシュ位置特定用）"""
    rss_gb = _read_rss_gb()
    elapsed = time.time() - _START
    print(f"[{elapsed:7.1f}s | RSS {rss_gb:5.2f} GB] {msg}", flush=True)


def _read_rss_gb() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / (1024**2)
    except OSError:
        pass
    return 0.0


def _resolve_device(torch) -> str:
    """DEVICE 環境変数または CUDA 有無から実行デバイスを決める"""
    requested = os.environ.get("DEVICE", "auto").lower()
    if requested == "cpu":
        return "cpu"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("DEVICE=cuda が指定されましたが CUDA が利用できません")
        return "cuda"
    return "cuda" if torch.cuda.is_available() else "cpu"


def main() -> None:
    # 環境変数で実行規模を調整できるようにする（原因切り分け用）
    context_rows = int(os.environ.get("CONTEXT_ROWS", "1000"))
    batch_size = int(os.environ.get("BATCH_SIZE", "5000"))
    limit_test_rows = int(os.environ.get("LIMIT_TEST_ROWS", "0"))  # 0 = 全件

    log(f"start: context_rows={context_rows}, batch_size={batch_size}, "
        f"limit_test_rows={limit_test_rows}")

    import torch
    device = _resolve_device(torch)
    if device == "cpu":
        torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))

    from tabfm import TabFMClassifier
    from tabfm import tabfm_v1_0_0_pytorch as tabfm_v1_0_0

    if device == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        log(f"imports done: device=cuda ({gpu_name}, {vram_gb:.1f} GB VRAM)")
    else:
        log("imports done: device=cpu")

    exp_dir = Path(__file__).resolve().parent
    root_dir = exp_dir.parent.parent
    data_dir = root_dir / "data"
    output_dir = exp_dir / "submission"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test.csv")
    sample_df = pd.read_csv(data_dir / "sample_submission.csv")
    log(f"data loaded: train={train_df.shape}, test={test_df.shape}")

    target_col = "health_condition"
    id_col = "id"

    X_train_full = train_df.drop(columns=[target_col, id_col], errors="ignore")
    y_train_full = train_df[target_col]
    X_test = test_df.drop(columns=[id_col], errors="ignore")

    if limit_test_rows > 0:
        X_test = X_test.iloc[:limit_test_rows]
        log(f"test limited to {len(X_test)} rows (smoke test)")

    if len(X_train_full) > context_rows:
        # train_test_splitは (train側, test側) の順で返すため、先頭がサンプリング結果
        X_train, _, y_train, _ = train_test_split(
            X_train_full,
            y_train_full,
            train_size=context_rows,
            stratify=y_train_full,
            random_state=42,
        )
    else:
        X_train, y_train = X_train_full, y_train_full
    log(f"context sampled: {len(X_train)} rows")

    model = tabfm_v1_0_0.load(model_type="classification", device=device)
    log(f"model loaded on {device}")

    clf = TabFMClassifier(model=model)
    clf.fit(X_train, y_train)
    log("fit done")

    pred_chunks = []
    for start in range(0, len(X_test), batch_size):
        end = min(start + batch_size, len(X_test))
        pred_chunks.append(pd.Series(clf.predict(X_test.iloc[start:end])))
        log(f"predicted rows: {end}/{len(X_test)}")
    preds = pd.concat(pred_chunks, ignore_index=True)

    if limit_test_rows > 0:
        out_path = output_dir / "smoke_test_preds.csv"
        preds.to_frame(target_col).to_csv(out_path, index=False)
        log(f"smoke test finished: {out_path}")
        return

    submission_df = sample_df.copy()
    submission_df[id_col] = test_df[id_col].values
    submission_df[target_col] = preds.values

    out_path = output_dir / "submission_exp002_tabfm.csv"
    submission_df.to_csv(out_path, index=False)
    log(f"saved: {out_path}")
    print(submission_df.head())


if __name__ == "__main__":
    sys.exit(main())
