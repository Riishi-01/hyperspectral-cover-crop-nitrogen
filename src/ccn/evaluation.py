"""Nested grouped cross-validation and resumable checkpoint writing."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GridSearchCV

from ccn.bandplans import BAND_PLAN_NAMES, apply_band_plan, feature_matrix, get_band_plan
from ccn.config import Config
from ccn.data import Dataset, DataValidationError, Spectra, load_dataset, sha256_file
from ccn.importance import band_importance
from ccn.models import (
    IMPORTANCE_MODELS,
    MODEL_FEATURES,
    MODEL_IDS,
    build_model,
    limit_param_grid,
)
from ccn.splits import Fold, make_inner_folds, make_outer_folds

LOGGER = logging.getLogger(__name__)

PREDICTION_COLUMNS = [
    "sensor",
    "preprocessing",
    "protocol",
    "trait",
    "band_plan",
    "model",
    "outer_fold",
    "sample_id",
    "y_true",
    "y_pred",
]
TUNING_COLUMNS = [
    "sensor",
    "preprocessing",
    "protocol",
    "trait",
    "band_plan",
    "model",
    "outer_fold",
    "n_train",
    "n_test",
    "inner_folds",
    "inner_rmse",
    "best_params",
]
IMPORTANCE_COLUMNS = [
    "sensor",
    "preprocessing",
    "protocol",
    "trait",
    "band_plan",
    "model",
    "outer_fold",
    "method",
    "region_low_nm",
    "region_high_nm",
    "share",
]
PREDICTION_FLOOR = 0.0


@dataclass(frozen=True)
class RunSpec:
    sensor: str
    preprocessing: str
    protocol: str
    trait: str
    models: tuple[str, ...]
    band_plans: tuple[str, ...]
    max_outer_folds: int | None = None


def _manifest_checksum(cfg: Config) -> str:
    if not cfg.manifest_path.is_file():
        raise DataValidationError(
            f"Sample manifest not found: {cfg.manifest_path}. Run 'ccn prepare' first."
        )
    return sha256_file(cfg.manifest_path)


def _run_signature(cfg: Config, spec: RunSpec, manifest_checksum: str) -> str:
    payload = {
        "config": cfg.fingerprint,
        "manifest": manifest_checksum,
        "spec": asdict(spec),
    }
    encoded = json.dumps(payload, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def _checkpoint_is_current(checkpoint_dir: Path, signature: str) -> bool:
    meta_path = checkpoint_dir / "meta.json"
    required = ("predictions.csv", "tuning.csv", "importance.csv", "meta.json")
    if not meta_path.is_file() or not all((checkpoint_dir / name).is_file() for name in required):
        return False
    try:
        meta = json.loads(meta_path.read_text())
    except json.JSONDecodeError:
        return False
    return meta.get("signature") == signature


def _plan_spectra(cfg: Config, spectra: Spectra, band_plans: tuple[str, ...]) -> dict[str, Spectra]:
    plans: dict[str, Spectra] = {}
    for plan_name in band_plans:
        plan = get_band_plan(cfg, plan_name, spectra.wavelengths_nm)
        plans[plan_name] = apply_band_plan(spectra, plan)
    return plans


def _cell_keys(spec: RunSpec, band_plan: str, model_id: str) -> dict[str, str]:
    return {
        "sensor": spec.sensor,
        "preprocessing": spec.preprocessing,
        "protocol": spec.protocol,
        "trait": spec.trait,
        "band_plan": band_plan,
        "model": model_id,
    }


def _evaluate_fold(
    cfg: Config,
    spec: RunSpec,
    fold: Fold,
    meta: pd.DataFrame,
    y: np.ndarray,
    plan_spectra: dict[str, Spectra],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """Tune and refit every model-band-plan pair inside one outer training fold."""
    train_idx = fold.train_idx
    test_idx = fold.test_idx
    inner_folds = make_inner_folds(meta.iloc[train_idx], spec.protocol, cfg.inner_folds)
    cv = [(inner.train_idx, inner.test_idx) for inner in inner_folds]
    smallest_inner_train = min(len(inner.train_idx) for inner in inner_folds)

    prediction_rows: list[dict[str, object]] = []
    tuning_rows: list[dict[str, object]] = []
    importance_rows: list[dict[str, object]] = []
    feature_cache: dict[tuple[str, str], tuple[np.ndarray, tuple[str, ...]]] = {}

    for plan_name in spec.band_plans:
        spectra = plan_spectra[plan_name]
        for model_id in spec.models:
            feature_kind = MODEL_FEATURES[model_id]
            cache_key = (plan_name, feature_kind)
            if cache_key not in feature_cache:
                feature_cache[cache_key] = feature_matrix(spectra, feature_kind)
            features, _ = feature_cache[cache_key]

            pipeline, grid = build_model(model_id, cfg.seed)
            max_components = min(features.shape[1], smallest_inner_train - 1)
            grid = limit_param_grid(model_id, grid, max_components)
            search = GridSearchCV(
                pipeline,
                grid,
                scoring="neg_root_mean_squared_error",
                cv=cv,
                refit=True,
                n_jobs=1,
                error_score="raise",
            )
            search.fit(features[train_idx], y[train_idx])
            best_model = search.best_estimator_
            predictions = np.asarray(best_model.predict(features[test_idx]), dtype=float).reshape(
                -1
            )
            predictions = np.clip(predictions, PREDICTION_FLOOR, None)

            keys = _cell_keys(spec, plan_name, model_id)
            for row_position, prediction in zip(test_idx, predictions):
                prediction_rows.append(
                    {
                        **keys,
                        "outer_fold": fold.label,
                        "sample_id": meta.iloc[row_position]["sample_id"],
                        "y_true": float(y[row_position]),
                        "y_pred": float(prediction),
                    }
                )
            tuning_rows.append(
                {
                    **keys,
                    "outer_fold": fold.label,
                    "n_train": int(len(train_idx)),
                    "n_test": int(len(test_idx)),
                    "inner_folds": int(len(inner_folds)),
                    "inner_rmse": float(-search.best_score_),
                    "best_params": json.dumps(search.best_params_, sort_keys=True),
                }
            )

            # Only full-band fits expose per-wavelength importance.
            if plan_name == "full" and model_id in IMPORTANCE_MODELS:
                rows = band_importance(model_id, best_model, spectra.wavelengths_nm, cfg.regions_nm)
                for row in rows or []:
                    importance_rows.append(
                        {
                            **keys,
                            "outer_fold": fold.label,
                            "method": row["method"],
                            "region_low_nm": row["region_low_nm"],
                            "region_high_nm": row["region_high_nm"],
                            "share": row["share"],
                        }
                    )

    return prediction_rows, tuning_rows, importance_rows


def _write_checkpoint(
    checkpoint_dir: Path,
    cfg: Config,
    spec: RunSpec,
    signature: str,
    manifest_checksum: str,
    predictions: pd.DataFrame,
    tuning: pd.DataFrame,
    importance: pd.DataFrame,
) -> None:
    temporary = checkpoint_dir.with_name(checkpoint_dir.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    for name, frame, columns in (
        ("predictions.csv", predictions, PREDICTION_COLUMNS),
        ("tuning.csv", tuning, TUNING_COLUMNS),
        ("importance.csv", importance, IMPORTANCE_COLUMNS),
    ):
        temporary.joinpath(name).write_text(frame.reindex(columns=columns).to_csv(index=False))
    meta = {
        "signature": signature,
        "config_fingerprint": cfg.fingerprint,
        "manifest_sha256": manifest_checksum,
        "spec": asdict(spec),
        "n_predictions": int(len(predictions)),
        "n_tuning_rows": int(len(tuning)),
        "n_importance_rows": int(len(importance)),
        "completed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    temporary.joinpath("meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    if checkpoint_dir.exists():
        shutil.rmtree(checkpoint_dir)
    temporary.replace(checkpoint_dir)


def evaluate_combination(
    cfg: Config,
    spec: RunSpec,
    dataset: Dataset,
    manifest_checksum: str,
    runs_root: Path,
    n_jobs: int,
    force: bool,
) -> None:
    """Evaluate one sensor/preprocessing/protocol/trait cell and checkpoint it."""
    checkpoint_dir = runs_root / spec.preprocessing / f"{spec.sensor}_{spec.protocol}_{spec.trait}"
    signature = _run_signature(cfg, spec, manifest_checksum)
    if not force and _checkpoint_is_current(checkpoint_dir, signature):
        LOGGER.info("Skipping %s: checkpoint matches current config", checkpoint_dir.name)
        return

    meta, spectra_values, y = dataset.labeled_rows(spec.trait)
    if len(meta) == 0:
        raise DataValidationError(
            f"{spec.sensor}/{spec.preprocessing} has no rows for '{spec.trait}'"
        )
    spectra = Spectra(values=spectra_values, wavelengths_nm=dataset.spectra.wavelengths_nm)
    plan_spectra = _plan_spectra(cfg, spectra, spec.band_plans)
    outer_folds = make_outer_folds(meta, spec.protocol)
    if spec.max_outer_folds is not None:
        outer_folds = outer_folds[: spec.max_outer_folds]

    LOGGER.info(
        "Evaluating %s/%s/%s/%s (%s): %d outer folds, %d models x %d band plans",
        spec.sensor,
        spec.preprocessing,
        spec.protocol,
        spec.trait,
        dataset.preprocessing,
        len(outer_folds),
        len(spec.models),
        len(spec.band_plans),
    )
    started = time.perf_counter()
    fold_results = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_evaluate_fold)(cfg, spec, fold, meta, y, plan_spectra) for fold in outer_folds
    )
    prediction_rows = [row for result in fold_results for row in result[0]]
    tuning_rows = [row for result in fold_results for row in result[1]]
    importance_rows = [row for result in fold_results for row in result[2]]

    predictions = pd.DataFrame(prediction_rows, columns=PREDICTION_COLUMNS)
    tuning = pd.DataFrame(tuning_rows, columns=TUNING_COLUMNS)
    importance = pd.DataFrame(importance_rows, columns=IMPORTANCE_COLUMNS)
    _write_checkpoint(
        checkpoint_dir, cfg, spec, signature, manifest_checksum, predictions, tuning, importance
    )
    elapsed = time.perf_counter() - started
    LOGGER.info(
        "Finished %s/%s/%s/%s in %.1fs: %d predictions, %d tuning rows, %d importance rows",
        spec.sensor,
        spec.preprocessing,
        spec.protocol,
        spec.trait,
        elapsed,
        len(predictions),
        len(tuning),
        len(importance),
    )


def evaluate_benchmark(
    cfg: Config,
    *,
    sensors: tuple[str, ...],
    preprocessings: tuple[str, ...],
    protocols: tuple[str, ...],
    traits: tuple[str, ...],
    models: tuple[str, ...],
    band_plans: tuple[str, ...],
    n_jobs: int = 1,
    force: bool = False,
    smoke: bool = False,
    max_outer_folds: int | None = None,
) -> None:
    """Run every requested combination, reusing valid checkpoints."""
    unknown_models = set(models) - set(MODEL_IDS)
    unknown_plans = set(band_plans) - set(BAND_PLAN_NAMES)
    if unknown_models or unknown_plans:
        raise ValueError(
            f"Unknown models {sorted(unknown_models)} or band plans {sorted(unknown_plans)}"
        )
    manifest_checksum = _manifest_checksum(cfg)
    runs_root = cfg.runs_dir / ("smoke" if smoke else "main")

    combinations = [
        (preprocessing, sensor, protocol, trait)
        for preprocessing in preprocessings
        for sensor in sensors
        for protocol in protocols
        for trait in traits
    ]
    LOGGER.info(
        "Benchmark run: %d combinations, jobs=%d, output=%s", len(combinations), n_jobs, runs_root
    )

    dataset_cache: dict[tuple[str, str], Dataset] = {}
    for number, (preprocessing, sensor, protocol, trait) in enumerate(combinations, start=1):
        key = (sensor, preprocessing)
        if key not in dataset_cache:
            dataset_cache[key] = load_dataset(cfg, sensor, preprocessing)
        spec = RunSpec(
            sensor=sensor,
            preprocessing=preprocessing,
            protocol=protocol,
            trait=trait,
            models=tuple(models),
            band_plans=tuple(band_plans),
            max_outer_folds=max_outer_folds,
        )
        LOGGER.info(
            "[%d/%d] %s", number, len(combinations), f"{sensor}/{preprocessing}/{protocol}/{trait}"
        )
        evaluate_combination(
            cfg, spec, dataset_cache[key], manifest_checksum, runs_root, n_jobs=n_jobs, force=force
        )


def run_primary(cfg: Config, n_jobs: int = 1, force: bool = False) -> None:
    evaluate_benchmark(
        cfg,
        sensors=cfg.sensors,
        preprocessings=("unsmoothed",),
        protocols=cfg.protocols,
        traits=cfg.traits,
        models=MODEL_IDS,
        band_plans=BAND_PLAN_NAMES,
        n_jobs=n_jobs,
        force=force,
    )


def run_robustness(cfg: Config, n_jobs: int = 1, force: bool = False) -> None:
    settings = cfg.robustness
    evaluate_benchmark(
        cfg,
        sensors=cfg.sensors,
        preprocessings=settings.preprocessings,
        protocols=cfg.protocols,
        traits=settings.traits,
        models=settings.models,
        band_plans=settings.band_plans,
        n_jobs=n_jobs,
        force=force,
    )


def run_smoke(cfg: Config, n_jobs: int = 1, force: bool = False) -> None:
    """Small end-to-end run for checking the installation and data."""
    evaluate_benchmark(
        cfg,
        sensors=("prisma",),
        preprocessings=("unsmoothed",),
        protocols=("lofo",),
        traits=("nitrogen",),
        models=("plsr", "ridge_bands", "xgb_pca"),
        band_plans=("full",),
        n_jobs=n_jobs,
        force=force,
        smoke=True,
        max_outer_folds=3,
    )
