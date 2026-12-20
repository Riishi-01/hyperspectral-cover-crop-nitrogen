"""Turn run checkpoints into tracked tables and the fact pack."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ccn.bandplans import BAND_PLAN_NAMES
from ccn.config import Config
from ccn.data import DATA_RELEASE_DOI, TARGET_COLUMNS, DataValidationError, sha256_file
from ccn.evaluation import IMPORTANCE_COLUMNS, PREDICTION_COLUMNS, TUNING_COLUMNS
from ccn.metrics import METRIC_KEYS, fold_metrics, summarize_metrics
from ccn.models import MODEL_IDS
from ccn.uncertainty import (
    BOOTSTRAP_RESAMPLES,
    CI_LEVEL,
    PERMUTATION_DRAWS,
    bootstrap_metric_table,
    paired_band_plan_tests,
)

LOGGER = logging.getLogger(__name__)

TITLE = (
    "Cover-Crop Nitrogen from Space: XGBoost, PLSR and Ridge on EMIT & PRISMA Hyperspectral Spectra"
)
BASE_KEYS = ["sensor", "preprocessing", "protocol", "trait", "band_plan", "model"]
FOLD_KEYS = [*METRIC_KEYS, "outer_fold"]


def _read_frame(path: Path, columns: list[str]) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if list(frame.columns) != columns:
        raise DataValidationError(f"Unexpected columns in {path}")
    return frame


def load_main_checkpoints(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read every completed main-run checkpoint and reject stale results."""
    if not cfg.manifest_path.is_file():
        raise DataValidationError("Sample manifest missing. Run 'ccn prepare' first.")
    manifest_checksum = sha256_file(cfg.manifest_path)
    runs_root = cfg.runs_dir / "main"
    predictions: list[pd.DataFrame] = []
    tuning: list[pd.DataFrame] = []
    importance: list[pd.DataFrame] = []

    preprocessings = list(dict.fromkeys(["unsmoothed", *cfg.robustness.preprocessings]))
    for preprocessing in preprocessings:
        preprocessing_dir = runs_root / preprocessing
        if not preprocessing_dir.is_dir():
            continue
        for checkpoint_dir in sorted(path for path in preprocessing_dir.iterdir() if path.is_dir()):
            meta_path = checkpoint_dir / "meta.json"
            if not meta_path.is_file():
                raise DataValidationError(f"Checkpoint has no meta.json: {checkpoint_dir}")
            meta = json.loads(meta_path.read_text())
            if meta.get("config_fingerprint") != cfg.fingerprint:
                raise DataValidationError(
                    f"Stale checkpoint {checkpoint_dir}: config changed. Rerun 'ccn evaluate'."
                )
            if meta.get("manifest_sha256") != manifest_checksum:
                raise DataValidationError(
                    f"Stale checkpoint {checkpoint_dir}: manifest changed. Rerun 'ccn evaluate'."
                )
            predictions.append(_read_frame(checkpoint_dir / "predictions.csv", PREDICTION_COLUMNS))
            tuning.append(_read_frame(checkpoint_dir / "tuning.csv", TUNING_COLUMNS))
            importance.append(_read_frame(checkpoint_dir / "importance.csv", IMPORTANCE_COLUMNS))

    if not predictions:
        raise DataValidationError("No main benchmark checkpoints found. Run 'ccn evaluate' first.")
    return (
        pd.concat(predictions, ignore_index=True),
        pd.concat(tuning, ignore_index=True),
        pd.concat(importance, ignore_index=True),
    )


def _band_plan_deltas(metrics: pd.DataFrame, folds: pd.DataFrame) -> pd.DataFrame:
    """Paired full-band versus reduced-plan differences on the same rows and folds."""
    primary = metrics[metrics["preprocessing"] == "unsmoothed"]
    # A plan is compared with the full-band model of the same sensor, protocol, trait and model.
    cell_keys = ["sensor", "protocol", "trait", "model"]
    output_keys = ["sensor", "protocol", "trait", "model", "band_plan"]
    full = primary[primary["band_plan"] == "full"][[*cell_keys, "r2", "rmse"]].rename(
        columns={"r2": "full_r2", "rmse": "full_rmse"}
    )
    reduced = primary[primary["band_plan"] != "full"]
    deltas = reduced.merge(full, on=cell_keys, how="inner", validate="many_to_one")
    deltas["delta_r2"] = deltas["r2"] - deltas["full_r2"]
    deltas["delta_rmse"] = deltas["rmse"] - deltas["full_rmse"]
    deltas["rmse_ratio"] = deltas["rmse"] / deltas["full_rmse"]

    fold_table = folds[folds["preprocessing"] == "unsmoothed"]
    fold_full = fold_table[fold_table["band_plan"] == "full"][
        [*cell_keys, "outer_fold", "rmse"]
    ].rename(columns={"rmse": "full_rmse"})
    fold_reduced = fold_table[fold_table["band_plan"] != "full"]
    paired = fold_reduced.merge(fold_full, on=[*cell_keys, "outer_fold"], how="inner")
    paired["fold_delta_rmse"] = paired["rmse"] - paired["full_rmse"]
    fold_summary = paired.groupby(output_keys, as_index=False).agg(
        fold_delta_rmse_mean=("fold_delta_rmse", "mean"),
        fold_delta_rmse_sd=("fold_delta_rmse", "std"),
        n_folds_paired=("outer_fold", "nunique"),
    )
    columns = [
        *output_keys,
        "full_r2",
        "r2",
        "delta_r2",
        "full_rmse",
        "rmse",
        "delta_rmse",
        "rmse_ratio",
        "fold_delta_rmse_mean",
        "fold_delta_rmse_sd",
        "n_folds_paired",
    ]
    merged = deltas.merge(fold_summary, on=output_keys, how="left")
    return merged.reindex(columns=columns).sort_values(output_keys).reset_index(drop=True)


def _importance_summary(importance: pd.DataFrame) -> pd.DataFrame:
    primary = importance[importance["preprocessing"] == "unsmoothed"]
    keys = [
        "sensor",
        "protocol",
        "trait",
        "model",
        "method",
        "region_low_nm",
        "region_high_nm",
    ]
    if primary.empty:
        return pd.DataFrame(columns=[*keys, "mean_share", "sd_share", "n_folds"])
    summary = (
        primary.groupby(keys, as_index=False)
        .agg(
            mean_share=("share", "mean"),
            sd_share=("share", "std"),
            n_folds=("outer_fold", "nunique"),
        )
        .sort_values(keys)
    )
    return summary


def _verdict(r2: float | None, cfg: Config) -> str | None:
    if r2 is None or (isinstance(r2, float) and np.isnan(r2)):
        return None
    if r2 <= cfg.no_skill_r2:
        return "no_skill"
    if r2 < cfg.useful_r2:
        return "weak"
    return "useful"


def _json_value(value: object) -> object:
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if np.isnan(value) else float(value)
    return value


def _metric_entry(row: pd.Series, cfg: Config) -> dict[str, object]:
    fields = [
        "n_samples",
        "r2",
        "rmse",
        "mae",
        "bias",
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
    entry = {field: _json_value(row[field]) for field in fields}
    r2_value = None if pd.isna(row["r2"]) else float(row["r2"])
    entry["verdict"] = _verdict(r2_value, cfg)
    return entry


def _nested_section(rows: pd.DataFrame, cfg: Config) -> dict[str, object]:
    """Arrange metric rows as trait -> sensor -> protocol -> band plan -> model."""
    lookup = {
        (row["trait"], row["sensor"], row["protocol"], row["band_plan"], row["model"]): row
        for _, row in rows.iterrows()
    }
    section: dict[str, object] = {}
    for trait in cfg.traits:
        trait_block: dict[str, object] = {}
        for sensor in cfg.sensors:
            sensor_block: dict[str, object] = {}
            for protocol in cfg.protocols:
                protocol_block: dict[str, object] = {}
                for band_plan in BAND_PLAN_NAMES:
                    plan_block = {
                        model: _metric_entry(
                            lookup[(trait, sensor, protocol, band_plan, model)], cfg
                        )
                        for model in MODEL_IDS
                        if (trait, sensor, protocol, band_plan, model) in lookup
                    }
                    if plan_block:
                        protocol_block[band_plan] = plan_block
                if protocol_block:
                    sensor_block[protocol] = protocol_block
            if sensor_block:
                trait_block[sensor] = sensor_block
        if trait_block:
            section[trait] = trait_block
    return section


def _dataset_summary(cfg: Config) -> dict[str, object]:
    manifest = pd.read_csv(cfg.manifest_path)
    summary: dict[str, object] = {}
    for sensor in cfg.sensors:
        rows = manifest[manifest["sensor"] == sensor]
        summary[sensor] = {
            "n_samples": int(len(rows)),
            "n_fields": int(rows["field_id"].nunique()),
            "n_overpass_dates": int(pd.to_datetime(rows["overpass_date"]).nunique()),
            "measured": {
                trait: int(rows[TARGET_COLUMNS[trait]].notna().sum()) for trait in cfg.traits
            },
        }
    return summary


def _best_full_band(metrics: pd.DataFrame, cfg: Config) -> dict[str, object]:
    """Highest pooled R² among full-band models for each headline trait and protocol."""
    primary = metrics[(metrics["preprocessing"] == "unsmoothed") & (metrics["band_plan"] == "full")]
    best: dict[str, object] = {}
    for trait in cfg.headline_traits:
        trait_block: dict[str, object] = {}
        for sensor in cfg.sensors:
            sensor_block: dict[str, object] = {}
            for protocol in cfg.protocols:
                candidates = primary[
                    (primary["trait"] == trait)
                    & (primary["sensor"] == sensor)
                    & (primary["protocol"] == protocol)
                ]
                if candidates.empty:
                    continue
                row = candidates.loc[candidates["r2"].idxmax()]
                sensor_block[protocol] = {
                    "model": row["model"],
                    "band_plan": "full",
                    "r2": _json_value(row["r2"]),
                    "rmse": _json_value(row["rmse"]),
                    "verdict": _verdict(None if pd.isna(row["r2"]) else float(row["r2"]), cfg),
                }
            if sensor_block:
                trait_block[sensor] = sensor_block
        if trait_block:
            best[trait] = trait_block
    return best


def _build_fact_pack(
    cfg: Config,
    metrics: pd.DataFrame,
    deltas: pd.DataFrame,
    importance_summary: pd.DataFrame,
    uncertainty: pd.DataFrame,
    paired_tests: pd.DataFrame,
) -> dict[str, object]:
    primary = metrics[metrics["preprocessing"] == "unsmoothed"]
    headline_rows = primary[primary["trait"].isin(cfg.headline_traits)]
    secondary_rows = primary[~primary["trait"].isin(cfg.headline_traits)]
    robustness_rows = metrics[metrics["preprocessing"] != "unsmoothed"]

    def records(frame: pd.DataFrame) -> list[dict[str, object]]:
        return [
            {key: _json_value(value) for key, value in record.items()}
            for record in frame.to_dict(orient="records")
        ]

    return {
        "title": TITLE,
        "data_release_doi": DATA_RELEASE_DOI,
        "generated_from": {
            "config_sha256": cfg.fingerprint,
            "manifest_sha256": sha256_file(cfg.manifest_path),
            "n_primary_predictions": int(len(primary)),
        },
        "dataset": _dataset_summary(cfg),
        "verdict_thresholds": {
            "no_skill_r2": cfg.no_skill_r2,
            "useful_r2": cfg.useful_r2,
        },
        "headline": _nested_section(headline_rows, cfg),
        "secondary": _nested_section(secondary_rows, cfg),
        "robustness": _nested_section(robustness_rows, cfg),
        "best_full_band": _best_full_band(metrics, cfg),
        "band_plan_deltas": records(deltas),
        "importance_by_region": records(importance_summary),
        "uncertainty_settings": {
            "ci_level": CI_LEVEL,
            "resample_unit": "outer_fold",
            "n_bootstrap": BOOTSTRAP_RESAMPLES,
            "n_permutations": PERMUTATION_DRAWS,
            "bootstrap_seed": cfg.seed,
            "permutation_seed": cfg.seed + 1,
        },
        "metric_uncertainty": records(uncertainty),
        "band_plan_paired_tests": records(paired_tests),
    }


def build_results(cfg: Config) -> dict[str, object]:
    """Write tracked metric tables, predictions and fact_pack.json."""
    predictions, tuning, importance = load_main_checkpoints(cfg)
    metrics = summarize_metrics(predictions, cfg.min_fold_r2_n)
    folds = fold_metrics(predictions, FOLD_KEYS, cfg.min_fold_r2_n)
    deltas = _band_plan_deltas(metrics, folds)
    importance_summary = _importance_summary(importance)
    unsmoothed_predictions = predictions[predictions["preprocessing"] == "unsmoothed"].sort_values(
        [*BASE_KEYS, "outer_fold", "sample_id"]
    )
    uncertainty = bootstrap_metric_table(
        unsmoothed_predictions, n_resamples=BOOTSTRAP_RESAMPLES, seed=cfg.seed, ci_level=CI_LEVEL
    )
    paired_tests = paired_band_plan_tests(
        unsmoothed_predictions,
        n_bootstrap=BOOTSTRAP_RESAMPLES,
        n_permutations=PERMUTATION_DRAWS,
        seed=cfg.seed + 1,
        ci_level=CI_LEVEL,
    )

    primary_mask = metrics["preprocessing"] == "unsmoothed"
    headline_mask = metrics["trait"].isin(cfg.headline_traits)
    tables = {
        "main_nitrogen_biomass.csv": metrics[primary_mask & headline_mask],
        "secondary_traits.csv": metrics[primary_mask & ~headline_mask],
        "fold_metrics.csv": folds[folds["preprocessing"] == "unsmoothed"],
        "bandplan_deltas.csv": deltas,
        "metric_uncertainty.csv": uncertainty,
        "bandplan_paired_tests.csv": paired_tests,
        "importance_by_region.csv": importance_summary,
    }
    robustness = metrics[~primary_mask]
    if not robustness.empty:
        tables["robustness.csv"] = robustness

    cfg.tables_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(cfg.tables_dir / name, index=False)
        LOGGER.info("Wrote %s (%d rows)", cfg.tables_dir / name, len(frame))

    unsmoothed_predictions.to_csv(
        cfg.tables_dir / "predictions.csv.gz", index=False, compression="gzip"
    )
    LOGGER.info(
        "Wrote %s (%d rows)", cfg.tables_dir / "predictions.csv.gz", len(unsmoothed_predictions)
    )

    fact_pack = _build_fact_pack(
        cfg, metrics, deltas, importance_summary, uncertainty, paired_tests
    )
    cfg.fact_pack_path.write_text(json.dumps(fact_pack, indent=2, sort_keys=False) + "\n")
    LOGGER.info("Wrote %s", cfg.fact_pack_path)
    return {
        "metrics": metrics,
        "folds": folds,
        "deltas": deltas,
        "importance": importance_summary,
        "uncertainty": uncertainty,
        "paired_tests": paired_tests,
        "predictions": predictions,
        "tuning": tuning,
        "fact_pack": fact_pack,
    }
