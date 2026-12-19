"""Regression metrics on pooled out-of-fold predictions and on individual folds."""

from __future__ import annotations

import numpy as np
import pandas as pd

METRIC_KEYS = ("sensor", "preprocessing", "protocol", "trait", "band_plan", "model")


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """R², RMSE, MAE and bias (predicted minus measured) for paired arrays."""
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if true.shape != pred.shape or true.ndim != 1 or true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty 1-D arrays of the same length")
    residual = pred - true
    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum((true - true.mean()) ** 2))
    r2 = float("nan") if true.size < 2 or ss_tot == 0.0 else 1.0 - ss_res / ss_tot
    return {
        "n_samples": int(true.size),
        "r2": r2,
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "mae": float(np.mean(np.abs(residual))),
        "bias": float(np.mean(residual)),
    }


def fold_metrics(predictions: pd.DataFrame, key_columns: list[str], r2_min_n: int) -> pd.DataFrame:
    """Per-fold metrics. R² is omitted for folds smaller than ``r2_min_n``."""
    records: list[dict[str, object]] = []
    for keys, group in predictions.groupby(key_columns, sort=True, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        scores = regression_metrics(
            group["y_true"].to_numpy(dtype=float), group["y_pred"].to_numpy(dtype=float)
        )
        score_record: dict[str, object] = dict(zip(key_columns, keys))
        score_record["n_samples"] = scores["n_samples"]
        score_record["rmse"] = scores["rmse"]
        score_record["mae"] = scores["mae"]
        score_record["bias"] = scores["bias"]
        score_record["r2"] = scores["r2"] if scores["n_samples"] >= r2_min_n else float("nan")
        records.append(score_record)
    return pd.DataFrame.from_records(records)


def summarize_metrics(
    predictions: pd.DataFrame, r2_min_n: int, key_columns: tuple[str, ...] = METRIC_KEYS
) -> pd.DataFrame:
    """Pooled metrics plus mean and SD across held-out folds for every model cell."""
    keys = list(key_columns)
    pooled_rows: list[dict[str, object]] = []
    for cell, group in predictions.groupby(keys, sort=True, dropna=False):
        if not isinstance(cell, tuple):
            cell = (cell,)
        scores = regression_metrics(
            group["y_true"].to_numpy(dtype=float), group["y_pred"].to_numpy(dtype=float)
        )
        pooled_rows.append({**dict(zip(keys, cell)), **scores})
    pooled = pd.DataFrame.from_records(pooled_rows)

    folds = fold_metrics(predictions, [*keys, "outer_fold"], r2_min_n)
    fold_rows: list[dict[str, object]] = []
    for cell, group in folds.groupby(keys, sort=True, dropna=False):
        if not isinstance(cell, tuple):
            cell = (cell,)
        record: dict[str, object] = dict(zip(keys, cell))
        record["n_folds"] = int(len(group))
        record["n_folds_with_r2"] = int(group["r2"].notna().sum())
        for metric in ("r2", "rmse", "mae", "bias"):
            record[f"fold_{metric}_mean"] = float(group[metric].mean())
            record[f"fold_{metric}_sd"] = float(group[metric].std(ddof=1))
        fold_rows.append(record)
    fold_summary = pd.DataFrame.from_records(fold_rows)

    summary = pooled.merge(fold_summary, on=keys, how="left", validate="one_to_one")
    ordered = [*keys, "n_samples", "r2", "rmse", "mae", "bias"]
    ordered += [
        "fold_r2_mean",
        "fold_r2_sd",
        "fold_rmse_mean",
        "fold_rmse_sd",
        "fold_mae_mean",
        "fold_mae_sd",
        "fold_bias_mean",
        "fold_bias_sd",
        "n_folds",
        "n_folds_with_r2",
    ]
    return summary[ordered].sort_values(keys).reset_index(drop=True)
