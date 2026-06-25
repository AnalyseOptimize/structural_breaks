from __future__ import annotations

import sys
from datetime import datetime
import os
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/change_points_matplotlib")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from arch import arch_model
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from utils.ann import ANN
from utils.garch_simulations import GARCHBounds, GARCHSimulator


PARAMETER_NAMES = ("omega", "alpha", "beta")


def create_run_dir(logs_dir: str | Path = "logs") -> Path:
    root = Path(logs_dir)
    root.mkdir(parents=True, exist_ok=True)
    run_dir = root / datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = 1
    while run_dir.exists():
        run_dir = root / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{suffix}"
        suffix += 1
    (run_dir / "figs").mkdir(parents=True)
    return run_dir


def setup_logger(run_dir: Path) -> None:
    logger.remove()
    logger.add(sys.stderr, level="INFO", format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}")
    logger.add(
        run_dir / "run.log",
        level="DEBUG",
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level} | {name}:{function}:{line} | {message}",
    )


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(cfg: DictConfig, run_dir: Path) -> Tuple[ANN, Dict[str, list]]:
    device = torch.device(cfg.train.device if torch.cuda.is_available() or cfg.train.device == "cpu" else "cpu")
    logger.info("Using device: {}", device)
    logger.info("Run config:\n{}", OmegaConf.to_yaml(cfg))

    simulator = build_simulator(cfg)
    model = build_model(cfg).to(device)
    optimizer = AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.train.steps, eta_min=cfg.train.min_lr)

    val_x, val_y = simulator.simulate(cfg.data.nsteps, cfg.validation.nsims)
    val_x = torch.as_tensor(val_x, device=device)
    val_y = torch.as_tensor(val_y, device=device)

    history: Dict[str, list] = {"train_loss": [], "val_loss": [], "lr": []}
    best_val = float("inf")
    best_path = run_dir / "best_model.pt"

    for step in range(1, cfg.train.steps + 1):
        model.train()
        x_np, y_np = simulator.simulate(cfg.data.nsteps, cfg.train.batch_size)
        x = torch.as_tensor(x_np, device=device)
        y = torch.as_tensor(y_np, device=device)

        optimizer.zero_grad(set_to_none=True)
        pred = model(x)
        loss = F.mse_loss(pred, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        optimizer.step()
        scheduler.step()

        history["train_loss"].append(float(loss.detach().cpu()))
        history["lr"].append(float(scheduler.get_last_lr()[0]))

        if step % cfg.validation.every == 0 or step == 1 or step == cfg.train.steps:
            val_loss, val_pred = validate(model, val_x, val_y, cfg.validation.batch_size)
            history["val_loss"].append((step, val_loss))
            logger.info(
                "step={:05d} train_loss={:.6f} val_loss={:.6f} lr={:.6g}",
                step,
                history["train_loss"][-1],
                val_loss,
                history["lr"][-1],
            )
            if val_loss < best_val:
                best_val = val_loss
                torch.save({"model_state_dict": model.state_dict(), "config": OmegaConf.to_container(cfg)}, best_path)
                plot_predictions(val_y.detach().cpu().numpy(), val_pred.detach().cpu().numpy(), run_dir / "figs" / "validation_scatter.png")

    plot_losses(history, run_dir / "figs" / "losses.png")
    logger.info("Best validation loss: {:.6f}", best_val)
    logger.info("Saved best checkpoint to {}", best_path)
    return model, history


@torch.no_grad()
def validate(model: ANN, x: torch.Tensor, y: torch.Tensor, batch_size: int = 256) -> Tuple[float, torch.Tensor]:
    model.eval()
    preds = []
    losses = []
    for start in range(0, x.size(0), batch_size):
        batch_x = x[start : start + batch_size]
        batch_y = y[start : start + batch_size]
        pred = model(batch_x)
        preds.append(pred)
        losses.append(F.mse_loss(pred, batch_y, reduction="sum"))
    total_loss = torch.stack(losses).sum() / y.numel()
    return float(total_loss.cpu()), torch.cat(preds, dim=0)


def run_final_tests(model: ANN, cfg: DictConfig, run_dir: Path) -> None:
    logger.info("Running final ANN vs MLE tests")
    device = next(model.parameters()).device
    figs_dir = run_dir / "figs"
    simulator = build_simulator(cfg, seed=cfg.seed + 17)

    compare_sets = [tuple(values) for values in cfg.final_tests.parameter_sets]
    for params in compare_sets:
        params_arr = np.repeat(np.asarray(params, dtype=float)[None, :], cfg.final_tests.nsims, axis=0)
        paths, true_params = simulator.simulate(cfg.final_tests.nsteps, cfg.final_tests.nsims, parameters=params_arr)
        ann_pred = predict_numpy(model, paths, device, cfg.validation.batch_size)
        mle_pred = estimate_mle_batch(paths) if cfg.final_tests.run_mle else None
        plot_estimation_distributions(
            true_params,
            ann_pred,
            mle_pred,
            figs_dir / f"distribution_omega{params[0]}_alpha{params[1]}_beta{params[2]}.png",
        )

    base_params = np.asarray(cfg.final_tests.length_test_params, dtype=float)
    length_rows = []
    for nsteps in cfg.final_tests.length_grid:
        params_arr = np.repeat(base_params[None, :], cfg.final_tests.nsims, axis=0)
        paths, _ = simulator.simulate(int(nsteps), cfg.final_tests.nsims, parameters=params_arr)
        ann_pred = predict_numpy(model, paths, device, cfg.validation.batch_size)
        mle_pred = estimate_mle_batch(paths) if cfg.final_tests.run_mle else None
        length_rows.append((int(nsteps), ann_pred, mle_pred))
    plot_length_sensitivity(base_params, length_rows, figs_dir / "length_sensitivity.png")


def build_model(cfg: DictConfig) -> ANN:
    return ANN(
        channels=tuple(cfg.model.channels),
        kernel_size=cfg.model.kernel_size,
        dropout=cfg.model.dropout,
        hidden_dim=cfg.model.hidden_dim,
        omega_bounds=cfg.params.omega,
        alpha_bounds=cfg.params.alpha,
        beta_bounds=cfg.params.beta,
        stationarity_margin=cfg.params.stationarity_margin,
    )


def build_simulator(cfg: DictConfig, seed: Optional[int] = None) -> GARCHSimulator:
    bounds = GARCHBounds(
        omega=tuple(cfg.params.omega),
        alpha=tuple(cfg.params.alpha),
        beta=tuple(cfg.params.beta),
        stationarity_margin=cfg.params.stationarity_margin,
    )
    return GARCHSimulator(bounds=bounds, seed=cfg.seed if seed is None else seed, burn_in=cfg.data.burn_in)


@torch.no_grad()
def predict_numpy(model: ANN, paths: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    model.eval()
    outputs = []
    tensor = torch.as_tensor(paths, dtype=torch.float32, device=device)
    for start in range(0, tensor.size(0), batch_size):
        outputs.append(model(tensor[start : start + batch_size]).cpu().numpy())
    return np.concatenate(outputs, axis=0)


def estimate_mle_batch(paths: np.ndarray) -> np.ndarray:
    estimates = []
    for path in paths:
        try:
            fit = arch_model(path, vol="GARCH", p=1, q=1, mean="Zero", dist="normal", rescale=False).fit(disp="off")
            estimates.append([fit.params["omega"], fit.params["alpha[1]"], fit.params["beta[1]"]])
        except Exception as exc:
            logger.warning("MLE failed: {}", exc)
            estimates.append([np.nan, np.nan, np.nan])
    return np.asarray(estimates, dtype=float)


def plot_losses(history: Dict[str, list], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(history["train_loss"], label="train")
    if history["val_loss"]:
        steps, values = zip(*history["val_loss"])
        ax.plot(steps, values, marker="o", label="validation")
    ax.set_xlabel("step")
    ax.set_ylabel("MSE")
    ax.set_yscale("log")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_predictions(y_true: np.ndarray, y_pred: np.ndarray, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for idx, name in enumerate(PARAMETER_NAMES):
        axes[idx].scatter(y_true[:, idx], y_pred[:, idx], s=12, alpha=0.55)
        low = min(y_true[:, idx].min(), y_pred[:, idx].min())
        high = max(y_true[:, idx].max(), y_pred[:, idx].max())
        axes[idx].plot([low, high], [low, high], color="black", linewidth=1)
        axes[idx].set_title(name)
        axes[idx].set_xlabel("true")
        axes[idx].set_ylabel("predicted")
        axes[idx].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_estimation_distributions(true_params: np.ndarray, ann_pred: np.ndarray, mle_pred: Optional[np.ndarray], path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for idx, name in enumerate(PARAMETER_NAMES):
        axes[idx].hist(ann_pred[:, idx], bins=24, alpha=0.6, label="ANN")
        if mle_pred is not None:
            axes[idx].hist(mle_pred[:, idx][~np.isnan(mle_pred[:, idx])], bins=24, alpha=0.45, label="MLE")
        axes[idx].axvline(true_params[0, idx], color="black", linewidth=1.4, label="true")
        axes[idx].set_title(name)
        axes[idx].grid(alpha=0.25)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_length_sensitivity(base_params: np.ndarray, rows: Iterable[tuple], path: Path) -> None:
    rows = list(rows)
    nsteps = np.asarray([row[0] for row in rows])
    ann_means = np.asarray([np.nanmean(row[1], axis=0) for row in rows])
    mle_available = rows[0][2] is not None
    mle_means = np.asarray([np.nanmean(row[2], axis=0) for row in rows]) if mle_available else None

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for idx, name in enumerate(PARAMETER_NAMES):
        axes[idx].plot(nsteps, ann_means[:, idx], marker="o", label="ANN mean")
        if mle_means is not None:
            axes[idx].plot(nsteps, mle_means[:, idx], marker="s", label="MLE mean")
        axes[idx].axhline(base_params[idx], color="black", linewidth=1.3, label="true")
        axes[idx].set_title(name)
        axes[idx].set_xlabel("nsteps")
        axes[idx].grid(alpha=0.25)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
