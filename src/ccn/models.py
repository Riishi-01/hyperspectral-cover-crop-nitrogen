"""Model definitions and their small, fixed hyperparameter grids."""

from __future__ import annotations

from typing import Any

from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

MODEL_IDS = ("plsr", "ridge_bands", "ridge_indices", "xgb_bands", "xgb_pca")
MODEL_FEATURES = {
    "plsr": "bands",
    "ridge_bands": "bands",
    "ridge_indices": "indices",
    "xgb_bands": "bands",
    "xgb_pca": "bands",
}
IMPORTANCE_MODELS = ("plsr", "xgb_bands")

PLSR_COMPONENTS = (1, 2, 3, 4, 5, 6, 8, 10, 12)
RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
XGB_BANDS_GRID: dict[str, list[Any]] = {
    "model__n_estimators": [300, 600],
    "model__max_depth": [2, 3],
}
XGB_PCA_GRID: dict[str, list[Any]] = {
    "pca__n_components": [10, 20],
    "model__n_estimators": [300, 600],
    "model__max_depth": [2, 3],
}


def _xgb_regressor(seed: int) -> XGBRegressor:
    # One thread per estimator: outer folds are parallelised instead.
    return XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        tree_method="hist",
        learning_rate=0.05,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.5,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=1,
        verbosity=0,
    )


def build_model(model_id: str, seed: int) -> tuple[Pipeline, dict[str, list[Any]]]:
    """Return an unfitted pipeline and the grid searched inside each training fold."""
    if model_id == "plsr":
        pipeline = Pipeline([("model", PLSRegression(scale=True))])
        grid: dict[str, list[Any]] = {"model__n_components": list(PLSR_COMPONENTS)}
    elif model_id in {"ridge_bands", "ridge_indices"}:
        pipeline = Pipeline([("scale", StandardScaler()), ("model", Ridge())])
        grid = {"model__alpha": list(RIDGE_ALPHAS)}
    elif model_id == "xgb_bands":
        pipeline = Pipeline([("model", _xgb_regressor(seed))])
        grid = {key: list(values) for key, values in XGB_BANDS_GRID.items()}
    elif model_id == "xgb_pca":
        pipeline = Pipeline(
            [
                ("scale", StandardScaler()),
                ("pca", PCA(random_state=seed)),
                ("model", _xgb_regressor(seed)),
            ]
        )
        grid = {key: list(values) for key, values in XGB_PCA_GRID.items()}
    else:
        raise ValueError(f"Unknown model: {model_id!r}")
    return pipeline, grid


def limit_param_grid(
    model_id: str, grid: dict[str, list[Any]], max_components: int
) -> dict[str, list[Any]]:
    """Drop component counts that exceed the smallest inner training set or band count."""
    if max_components < 1:
        raise ValueError("At least two training rows are needed to fit any model")
    limited = {key: list(values) for key, values in grid.items()}

    component_key = None
    if model_id == "plsr":
        component_key = "model__n_components"
    elif model_id == "xgb_pca":
        component_key = "pca__n_components"
    if component_key is not None:
        allowed = [value for value in limited[component_key] if value <= max_components]
        if not allowed:
            raise ValueError(f"No {model_id} candidates fit max_components={max_components}")
        limited[component_key] = allowed

    return limited
