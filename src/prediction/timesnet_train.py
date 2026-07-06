import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
from loguru import logger
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "src"))

from timesnet import TimesNetRegressor
from utils.data import PurgedCV, TimeSeriesDataset
from utils.utils import calculate_returns, load_data


TARGET_NAME = "abs_log_returns"
H = 1


def calc_metrics(y_true, y_pred):
    return {
        "rmse": mean_squared_error(y_true, y_pred) ** 0.5,
        "mae": mean_absolute_error(y_true, y_pred),
    }


def setup_logger(out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.remove()
    logger.add(
        sys.stderr,
        level="INFO",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
    )
    logger.add(
        out_dir / "timesnet_train.log",
        level="INFO",
        rotation="10 MB",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
    )


def train_one_fold(model, train_data, args, device):
    loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = torch.nn.MSELoss()

    model.train()
    for epoch in range(1, args.epochs + 1):
        losses = []

        for X, y in tqdm(loader):
            X = X.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            pred = model(X)
            loss = loss_fn(pred, y)
            loss.backward()
            optimizer.step()

            losses.append(loss.item())

        logger.info("epoch={} train_loss={:.8f}", epoch, float(np.mean(losses)))


def predict(model, test_data, args, device):
    loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False)
    preds = []
    y_true = []

    model.eval()
    with torch.no_grad():
        for X, y in loader:
            X = X.to(device)
            pred = model(X).detach().cpu().numpy()

            preds.append(pred)
            y_true.append(y.numpy())

    return np.concatenate(y_true), np.concatenate(preds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--df-index", type=int, default=0)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--k-folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--d-model", type=int, default=32) # hidden tim
    parser.add_argument("--d-ff", type=int, default=64) # hidden num channels
    parser.add_argument("--e-layers", type=int, default=2) # num time blocks
    parser.add_argument("--top-k", type=int, default=2) # number of periods
    parser.add_argument("--num-kernels", type=int, default=4) # number of inception convolutions
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    out_dir = Path(__file__).resolve().parent / "out"
    setup_logger(out_dir)

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    logger.info("Using device: {}", device)
    logger.info(
        "target_name={} h={} seq_len={} k_folds={}",
        TARGET_NAME,
        H,
        args.seq_len,
        args.k_folds,
    )

    dataframes = load_data()
    df = calculate_returns(dataframes[args.df_index])
    dataset = TimeSeriesDataset(
        df,
        seq_len=args.seq_len,
        target_name=TARGET_NAME,
        h=H,
    )

    rows = []

    for fold_id, (train_data, test_data) in enumerate(PurgedCV(args.k_folds, 0, dataset), start=1):
        logger.info("fold={} train_size={} test_size={}", fold_id, len(train_data), len(test_data))

        model = TimesNetRegressor(
            input_dim=len(dataset.available_features),
            seq_len=args.seq_len,
            d_model=args.d_model,
            d_ff=args.d_ff,
            e_layers=args.e_layers,
            top_k=args.top_k,
            num_kernels=args.num_kernels,
            dropout=args.dropout,
        ).to(device)

        train_one_fold(model, train_data, args, device)
        y_true, y_pred = predict(model, test_data, args, device)
        y_naive = dataset.naive_targets(test_data.indices)

        model_metrics = calc_metrics(y_true, y_pred)
        naive_metrics = calc_metrics(y_true, y_naive)

        rows.append({"fold": fold_id, "model": "timesnet", **model_metrics})
        rows.append({"fold": fold_id, "model": "naive", **naive_metrics})

        logger.info(
            "fold={} model=timesnet rmse={:.8f} mae={:.8f}",
            fold_id,
            model_metrics["rmse"],
            model_metrics["mae"],
        )
        logger.info(
            "fold={} model=naive rmse={:.8f} mae={:.8f}",
            fold_id,
            naive_metrics["rmse"],
            naive_metrics["mae"],
        )

    fold_metrics = pd.DataFrame(rows)
    result = fold_metrics.groupby("model")[["rmse", "mae"]].mean().reset_index()
    result = result.sort_values("rmse").reset_index(drop=True)

    result_path = out_dir / "timesnet_metrics.csv"
    result.to_csv(result_path, index=False)

    logger.info("Final metrics:\n{}", result)
    logger.info("Saved final table to {}", result_path)


if __name__ == "__main__":
    main()
