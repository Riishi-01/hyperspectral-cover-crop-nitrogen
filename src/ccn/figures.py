"""Figures built only from tracked result tables."""

from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ccn.bandplans import BAND_PLAN_NAMES
from ccn.config import Config
from ccn.data import DataValidationError
from ccn.models import MODEL_IDS

LOGGER = logging.getLogger(__name__)

MODEL_LABELS = {
    "plsr": "PLSR",
    "ridge_bands": "Ridge · bands",
    "ridge_indices": "Ridge · indices",
    "xgb_bands": "XGBoost · bands",
    "xgb_pca": "XGBoost · PCA",
}
MODEL_COLORS = {
    "plsr": "#1b9e77",
    "ridge_bands": "#d95f02",
    "ridge_indices": "#7570b3",
    "xgb_bands": "#e7298a",
    "xgb_pca": "#66a61e",
}
MODEL_MARKERS = {
    "plsr": "o",
    "ridge_bands": "s",
    "ridge_indices": "^",
    "xgb_bands": "D",
    "xgb_pca": "v",
}
PLAN_LABELS = {
    "full": "Full hyperspectral",
    "full135": "Full-range 135",
    "vnir135": "VNIR 135",
    "s2_10": "Sentinel-2 10",
}
SENSOR_LABELS = {"prisma": "PRISMA", "emit": "EMIT"}
PROTOCOL_LABELS = {"lofo": "LOFO · new field", "lodo": "LODO · new date"}
TRAIT_LABELS = {"nitrogen": "Tissue nitrogen (% DM)", "biomass": "Dry biomass (kg/ha)"}
TRAIT_SHORT = {"nitrogen": "Nitrogen", "biomass": "Biomass"}
METHOD_COLORS = {"vip_squared": "#1b9e77", "gain": "#e7298a"}
METHOD_LABELS = {"vip_squared": "PLSR VIP²", "gain": "XGBoost gain"}

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    }
)


def _read_table(cfg: Config, name: str) -> pd.DataFrame:
    path = cfg.tables_dir / name
    if not path.is_file():
        raise DataValidationError(f"Missing result table: {path}. Run 'ccn report' first.")
    return pd.read_csv(path)


def _save(fig: plt.Figure, cfg: Config, stem: str) -> None:
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)
    for suffix in (".png", ".svg"):
        path = cfg.figures_dir / f"{stem}{suffix}"
        fig.savefig(path, bbox_inches="tight")
        LOGGER.info("Wrote %s", path)
    plt.close(fig)


def _metric_lookup(metrics: pd.DataFrame) -> dict[tuple[str, ...], pd.Series]:
    return {
        (row["trait"], row["sensor"], row["protocol"], row["band_plan"], row["model"]): row
        for _, row in metrics.iterrows()
    }


def plot_measured_vs_predicted(cfg: Config) -> None:
    """Full-band PLSR predictions against laboratory measurements."""
    predictions = _read_table(cfg, "predictions.csv.gz")
    metrics = _read_table(cfg, "main_nitrogen_biomass.csv")
    lookup = _metric_lookup(metrics)
    subset = predictions[
        (predictions["model"] == "plsr")
        & (predictions["band_plan"] == "full")
        & (predictions["trait"].isin(cfg.headline_traits))
    ]
    columns = [(sensor, protocol) for sensor in cfg.sensors for protocol in cfg.protocols]
    rows = list(cfg.headline_traits)
    fig, axes = plt.subplots(
        len(rows), len(columns), figsize=(3.5 * len(columns), 3.4 * len(rows)), squeeze=False
    )

    for row_number, trait in enumerate(rows):
        for column_number, (sensor, protocol) in enumerate(columns):
            ax = axes[row_number, column_number]
            frame = subset[
                (subset["trait"] == trait)
                & (subset["sensor"] == sensor)
                & (subset["protocol"] == protocol)
            ]
            if frame.empty:
                ax.text(
                    0.5,
                    0.5,
                    "not run",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    color="#777",
                )
                ax.set_xticks([])
                ax.set_yticks([])
                continue
            true = frame["y_true"].to_numpy()
            pred = frame["y_pred"].to_numpy()
            low = float(min(true.min(), pred.min(), 0.0))
            high = float(max(true.max(), pred.max()))
            if high <= low:
                high = low + 1.0
            padding = 0.06 * (high - low)
            limits = (low - padding, high + padding)
            ax.scatter(true, pred, s=12, alpha=0.55, color="#276f9e", edgecolors="none")
            ax.plot(limits, limits, linestyle="--", linewidth=1.0, color="#444444")
            ax.set_xlim(limits)
            ax.set_ylim(limits)
            metric = lookup.get((trait, sensor, protocol, "full", "plsr"))
            if metric is not None and not pd.isna(metric["r2"]):
                ax.text(
                    0.04,
                    0.96,
                    f"R² = {metric['r2']:.2f}\nRMSE = {metric['rmse']:.2f}\nn = {len(frame)}",
                    transform=ax.transAxes,
                    va="top",
                    fontsize=8,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1.5},
                )
            if row_number == 0:
                ax.set_title(f"{SENSOR_LABELS[sensor]} · {PROTOCOL_LABELS[protocol]}")
            if column_number == 0:
                ax.set_ylabel(f"Predicted {TRAIT_LABELS[trait]}")
            if row_number == len(rows) - 1:
                ax.set_xlabel(f"Measured {TRAIT_LABELS[trait]}")

    fig.suptitle("Measured vs predicted · full-band PLSR, unsmoothed spectra", fontsize=13, y=1.01)
    fig.tight_layout()
    _save(fig, cfg, "fig01_measured_vs_predicted")


def plot_lofo_vs_lodo(cfg: Config) -> None:
    """Pooled R² under new-field validation against new-date validation."""
    metrics = _read_table(cfg, "main_nitrogen_biomass.csv")
    subset = metrics[metrics["band_plan"] == "full"]
    lookup = _metric_lookup(subset)
    panels = [(trait, sensor) for trait in cfg.headline_traits for sensor in cfg.sensors]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.1 * len(panels), 4.2), squeeze=False)
    for ax, (trait, sensor) in zip(axes[0], panels):
        values: list[float] = [0.0]
        for model_id in MODEL_IDS:
            lofo = lookup.get((trait, sensor, "lofo", "full", model_id))
            lodo = lookup.get((trait, sensor, "lodo", "full", model_id))
            if lofo is None or lodo is None or pd.isna(lofo["r2"]) or pd.isna(lodo["r2"]):
                continue
            x, y = float(lofo["r2"]), float(lodo["r2"])
            values.extend([x, y])
            ax.scatter(
                x,
                y,
                s=60,
                color=MODEL_COLORS[model_id],
                marker=MODEL_MARKERS[model_id],
                edgecolors="white",
                linewidths=0.6,
                zorder=3,
            )
        low, high = min(values) - 0.05, max(values) + 0.05
        low, high = min(low, 0.0), max(high, 0.1)
        ax.plot([low, high], [low, high], linestyle="--", linewidth=1.0, color="#555555")
        ax.axhline(0.0, color="#bbbbbb", linewidth=0.8, zorder=0)
        ax.axvline(0.0, color="#bbbbbb", linewidth=0.8, zorder=0)
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_aspect("equal")
        ax.set_title(f"{TRAIT_SHORT[trait]} · {SENSOR_LABELS[sensor]}")
        ax.set_xlabel("Pooled R² · LOFO")
        ax.set_ylabel("Pooled R² · LODO")
        ax.text(
            0.04,
            0.95,
            "above line = LODO higher",
            transform=ax.transAxes,
            fontsize=7.5,
            color="#555555",
            va="top",
        )
        ax.text(
            0.96,
            0.05,
            "below line = LOFO higher",
            transform=ax.transAxes,
            fontsize=7.5,
            color="#555555",
            ha="right",
        )

    handles = [
        Line2D(
            [0],
            [0],
            linestyle="none",
            marker=MODEL_MARKERS[model_id],
            color=MODEL_COLORS[model_id],
            markersize=7,
            label=MODEL_LABELS[model_id],
        )
        for model_id in MODEL_IDS
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        frameon=False,
        bbox_to_anchor=(0.5, -0.04),
    )
    fig.suptitle("Cross-field vs cross-date transfer · full-band models", fontsize=13, y=1.02)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, cfg, "fig02_lofo_vs_lodo")


def plot_wavelength_importance(cfg: Config) -> None:
    """Region shares of PLS VIP² and XGBoost gain under LOFO."""
    importance = _read_table(cfg, "importance_by_region.csv")
    subset = importance[
        (importance["protocol"] == "lofo") & (importance["trait"].isin(cfg.headline_traits))
    ]
    if subset.empty:
        LOGGER.warning("No full-band importance rows; skipping wavelength importance figure")
        return
    region_pairs = list(dict.fromkeys(zip(subset["region_low_nm"], subset["region_high_nm"])))
    region_labels = [f"{int(low)}–{int(high)}" for low, high in region_pairs]
    fig, axes = plt.subplots(
        len(cfg.headline_traits), len(cfg.sensors), figsize=(13.5, 6.2), squeeze=False
    )
    positions = np.arange(len(region_pairs))
    bar_width = 0.38
    for row_number, trait in enumerate(cfg.headline_traits):
        for column_number, sensor in enumerate(cfg.sensors):
            ax = axes[row_number, column_number]
            frame = subset[(subset["trait"] == trait) & (subset["sensor"] == sensor)]
            if frame.empty:
                ax.text(
                    0.5,
                    0.5,
                    "not run",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    color="#777",
                )
                ax.set_xticks([])
                ax.set_yticks([])
                continue
            for offset, (method, model_id) in zip(
                (-bar_width / 2, bar_width / 2), (("vip_squared", "plsr"), ("gain", "xgb_bands"))
            ):
                frame_method = frame[
                    (frame["method"] == method) & (frame["model"] == model_id)
                ].set_index(["region_low_nm", "region_high_nm"])
                means = [frame_method["mean_share"].get(pair, np.nan) for pair in region_pairs]
                errors = [frame_method["sd_share"].get(pair, np.nan) for pair in region_pairs]
                errors = [0.0 if pd.isna(value) else value for value in errors]
                ax.bar(
                    positions + offset,
                    np.nan_to_num(means, nan=0.0),
                    width=bar_width,
                    color=METHOD_COLORS[method],
                    alpha=0.85,
                    yerr=errors,
                    capsize=2,
                    error_kw={"elinewidth": 0.8, "ecolor": "#444444"},
                )
            ax.set_xticks(positions)
            ax.set_xticklabels(region_labels, rotation=40, ha="right")
            ax.set_ylabel("Share of total importance")
            ax.set_title(f"{TRAIT_SHORT[trait]} · {SENSOR_LABELS[sensor]}")
            ax.axhline(0, color="#999999", linewidth=0.6)
    handles = [
        Patch(color=METHOD_COLORS[key], label=METHOD_LABELS[key]) for key in ("vip_squared", "gain")
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02)
    )
    fig.suptitle(
        "Wavelength importance by region · LOFO, full-band models (mean ± fold SD)",
        fontsize=13,
        y=1.01,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _save(fig, cfg, "fig03_wavelength_importance")


def plot_band_plan_accuracy(cfg: Config) -> None:
    """Pooled R² for full, full-range control, VNIR135 and Sentinel-2 band plans."""
    metrics = _read_table(cfg, "main_nitrogen_biomass.csv")
    lookup = _metric_lookup(metrics)
    columns = [(sensor, protocol) for sensor in cfg.sensors for protocol in cfg.protocols]
    rows = list(cfg.headline_traits)
    fig, axes = plt.subplots(
        len(rows), len(columns), figsize=(3.6 * len(columns), 3.5 * len(rows)), squeeze=False
    )
    x_positions = np.arange(len(BAND_PLAN_NAMES))

    for row_number, trait in enumerate(rows):
        for column_number, (sensor, protocol) in enumerate(columns):
            ax = axes[row_number, column_number]
            plotted = 0
            for model_id in MODEL_IDS:
                y_values = []
                for band_plan in BAND_PLAN_NAMES:
                    row = lookup.get((trait, sensor, protocol, band_plan, model_id))
                    y_values.append(np.nan if row is None else float(row["r2"]))
                if np.all(np.isnan(y_values)):
                    continue
                plotted += 1
                ax.plot(
                    x_positions,
                    y_values,
                    marker=MODEL_MARKERS[model_id],
                    color=MODEL_COLORS[model_id],
                    linewidth=1.4,
                    markersize=5,
                )
            if plotted == 0:
                ax.text(
                    0.5,
                    0.5,
                    "not run",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    color="#777",
                )
            ax.axhline(0.0, color="#777777", linestyle="--", linewidth=0.8)
            ax.set_xticks(x_positions)
            ax.set_xticklabels(
                [PLAN_LABELS[name] for name in BAND_PLAN_NAMES], rotation=25, ha="right"
            )
            if row_number == 0:
                ax.set_title(f"{SENSOR_LABELS[sensor]} · {PROTOCOL_LABELS[protocol]}")
            if column_number == 0:
                ax.set_ylabel(f"Pooled R² · {TRAIT_SHORT[trait]}")
    handles = [
        Line2D(
            [0],
            [0],
            color=MODEL_COLORS[model_id],
            marker=MODEL_MARKERS[model_id],
            markersize=6,
            label=MODEL_LABELS[model_id],
        )
        for model_id in MODEL_IDS
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        frameon=False,
        bbox_to_anchor=(0.5, -0.03),
    )
    fig.suptitle(
        "How much accuracy survives band reduction? · unsmoothed spectra", fontsize=13, y=1.01
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _save(fig, cfg, "fig04_band_plan_accuracy")


def make_all_figures(cfg: Config) -> None:
    plot_measured_vs_predicted(cfg)
    plot_lofo_vs_lodo(cfg)
    plot_wavelength_importance(cfg)
    plot_band_plan_accuracy(cfg)
