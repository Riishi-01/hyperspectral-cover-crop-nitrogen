"""Final refits on all labelled rows, saved with their input schema."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from joblib import Parallel, delayed
from sklearn.model_selection import GridSearchCV

from ccn.bandplans import (
    BAND_PLAN_NAMES,
    INDEX_CENTERS_NM,
    apply_band_plan,
    feature_matrix,
    get_band_plan,
    resample_spectra,
)
from ccn.config import Config
from ccn.data import (
    TARGET_COLUMNS,
    DataValidationError,
    Spectra,
    load_dataset,
    sha256_file,
)
from ccn.evaluation import PREDICTION_FLOOR
from ccn.models import MODEL_FEATURES, MODEL_IDS, build_model, limit_param_grid
from ccn.splits import make_inner_folds

LOGGER = logging.getLogger(__name__)
ARTIFACT_SCHEMA_VERSION = 1
SCALERS = {
    "plsr": "pls_internal",
    "ridge_bands": "standard",
    "ridge_indices": "standard",
    "xgb_bands": None,
    "xgb_pca": "standard",
}
MANIFEST_COLUMNS = [
    "sensor",
    "preprocessing",
    "band_plan",
    "trait",
    "model",
    "input_kind",
    "n_features",
    "scaler",
    "train_rows",
    "inner_rmse",
    "best_params",
    "artifact_path",
    "sha256",
]


def artifact_path(cfg: Config, sensor: str, band_plan: str, trait: str, model_id: str) -> Path:
    return cfg.artifacts_dir / sensor / band_plan / trait / f"{model_id}.joblib"


def _fit_one(
    cfg: Config,
    sensor: str,
    band_plan: str,
    trait: str,
    model_id: str,
    plan_spectra: Spectra,
    y: np.ndarray,
    meta: pd.DataFrame,
) -> dict[str, object]:
    feature_kind = MODEL_FEATURES[model_id]
    features, feature_names = feature_matrix(plan_spectra, feature_kind)
    inner_folds = make_inner_folds(meta, "lofo", cfg.inner_folds)
    cv = [(fold.train_idx, fold.test_idx) for fold in inner_folds]
    smallest_inner_train = min(len(fold.train_idx) for fold in inner_folds)

    pipeline, grid = build_model(model_id, cfg.seed)
    grid = limit_param_grid(model_id, grid, min(features.shape[1], smallest_inner_train - 1))
    search = GridSearchCV(
        pipeline,
        grid,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        refit=True,
        n_jobs=1,
        error_score="raise",
    )
    search.fit(features, y)
    best_params = json.dumps(search.best_params_, sort_keys=True)

    artifact = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "sensor": sensor,
        "preprocessing": "unsmoothed",
        "band_plan": band_plan,
        "trait": trait,
        "model": model_id,
        "input_kind": feature_kind,
        "wavelengths_nm": [float(value) for value in plan_spectra.wavelengths_nm],
        "index_centers_nm": [float(value) for value in INDEX_CENTERS_NM]
        if feature_kind == "indices"
        else None,
        "feature_names": list(feature_names),
        "n_features": int(features.shape[1]),
        "scaler": SCALERS[model_id],
        "clip_min": PREDICTION_FLOOR,
        "pipeline": search.best_estimator_,
        "train_rows": int(len(y)),
        "inner_rmse": float(-search.best_score_),
        "best_params": json.loads(best_params),
        "manifest_sha256": sha256_file(cfg.manifest_path),
        "library_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
    }
    path = artifact_path(cfg, sensor, band_plan, trait, model_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path, compress=3)
    return {
        "sensor": sensor,
        "preprocessing": "unsmoothed",
        "band_plan": band_plan,
        "trait": trait,
        "model": model_id,
        "input_kind": feature_kind,
        "n_features": int(features.shape[1]),
        "scaler": SCALERS[model_id] or "none",
        "train_rows": int(len(y)),
        "inner_rmse": float(-search.best_score_),
        "best_params": best_params,
        "artifact_path": str(path.relative_to(cfg.root)),
        "sha256": sha256_file(path),
    }


def fit_final_artifacts(cfg: Config, n_jobs: int = 1) -> pd.DataFrame:
    """Refit every sensor x band plan x trait x model on all labelled rows."""
    if not cfg.manifest_path.is_file():
        raise DataValidationError("Sample manifest missing. Run 'ccn prepare' first.")
    tasks: list[tuple[str, str, str, str, Spectra, np.ndarray, pd.DataFrame]] = []
    for sensor in cfg.sensors:
        dataset = load_dataset(cfg, sensor, "unsmoothed")
        for trait in cfg.traits:
            target_column = TARGET_COLUMNS[trait]
            y_all = dataset.meta[target_column].to_numpy(dtype=float)
            labeled = np.isfinite(y_all)
            meta = dataset.meta.loc[labeled].reset_index(drop=True)
            spectra = Spectra(
                values=dataset.spectra.values[labeled],
                wavelengths_nm=dataset.spectra.wavelengths_nm,
            )
            y = y_all[labeled]
            for band_plan in BAND_PLAN_NAMES:
                plan = get_band_plan(cfg, band_plan, spectra.wavelengths_nm)
                plan_spectra = apply_band_plan(spectra, plan)
                for model_id in MODEL_IDS:
                    tasks.append((sensor, band_plan, trait, model_id, plan_spectra, y, meta))

    LOGGER.info("Fitting %d final artifacts with jobs=%d", len(tasks), n_jobs)
    started = time.perf_counter()
    rows = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_fit_one)(cfg, sensor, band_plan, trait, model_id, spectra, y, meta)
        for sensor, band_plan, trait, model_id, spectra, y, meta in tasks
    )
    manifest = pd.DataFrame(rows, columns=MANIFEST_COLUMNS).sort_values(
        ["sensor", "band_plan", "trait", "model"]
    )
    cfg.tables_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(cfg.tables_dir / "artifacts.csv", index=False)
    LOGGER.info(
        "Saved %d artifacts under %s in %.1fs; manifest: %s",
        len(manifest),
        cfg.artifacts_dir,
        time.perf_counter() - started,
        cfg.tables_dir / "artifacts.csv",
    )
    return manifest


def build_artifact_input(artifact: dict[str, object], spectra: Spectra) -> np.ndarray:
    """Resample a source spectrum onto the artifact schema and build its model inputs."""
    if artifact.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
        raise DataValidationError("Unsupported artifact schema version")
    wavelengths = np.asarray(artifact["wavelengths_nm"], dtype=float)
    plan_spectra = resample_spectra(spectra, wavelengths)
    features, _ = feature_matrix(plan_spectra, str(artifact["input_kind"]))
    expected = int(artifact["n_features"])
    if features.shape[1] != expected:
        raise DataValidationError(
            f"Artifact expects {expected} model inputs, got {features.shape[1]}"
        )
    return features


def load_artifact(path: str | Path) -> dict[str, object]:
    artifact = joblib.load(Path(path))
    if not isinstance(artifact, dict) or artifact.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
        raise DataValidationError(f"Not a supported model artifact: {path}")
    return artifact


def predict_artifact(artifact: dict[str, object], spectra: Spectra) -> np.ndarray:
    """Predict one trait from brightness-normalised spectra at the artifact's sensor range."""
    features = build_artifact_input(artifact, spectra)
    pipeline = artifact["pipeline"]
    predictions = np.asarray(pipeline.predict(features), dtype=float).reshape(-1)
    return np.clip(predictions, float(artifact.get("clip_min", 0.0)), None)
