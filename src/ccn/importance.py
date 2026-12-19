"""Wavelength importance: PLS VIP and XGBoost gain, aggregated by region."""

from __future__ import annotations

import numpy as np

from ccn.models import MODEL_FEATURES


def pls_vip_squared(pipeline) -> np.ndarray:
    """Squared variable-importance-in-projection scores for a fitted PLSR pipeline."""
    pls = pipeline.named_steps["model"]
    weights = np.asarray(pls.x_weights_, dtype=float)
    scores = np.asarray(pls.x_scores_, dtype=float)
    loadings = np.asarray(pls.y_loadings_, dtype=float)
    n_features = weights.shape[0]

    norms = np.linalg.norm(weights, axis=0, keepdims=True)
    unit_weights = weights / np.where(norms > 1e-12, norms, 1.0)
    strength = np.sum(scores**2, axis=0) * np.sum(loadings**2, axis=0)
    if float(strength.sum()) <= 1e-12:
        strength = np.ones_like(strength)
    vip = np.sqrt(n_features * (unit_weights**2 @ strength) / float(strength.sum()))
    return vip**2


def xgb_gain(pipeline, n_features: int) -> np.ndarray:
    """Total XGBoost gain per input feature, filled with zeros for unused features."""
    booster = pipeline.named_steps["model"].get_booster()
    raw_scores = booster.get_score(importance_type="gain")
    scores = np.zeros(n_features, dtype=float)
    for feature_name, value in raw_scores.items():
        if feature_name.startswith("f") and feature_name[1:].isdigit():
            index = int(feature_name[1:])
            if 0 <= index < n_features:
                scores[index] = float(value)
    return scores


def shares_by_region(
    weights: np.ndarray, wavelengths_nm: np.ndarray, regions_nm: tuple[tuple[float, float], ...]
) -> list[dict[str, float]]:
    """Express non-negative band weights as shares of each fixed wavelength region."""
    weights = np.clip(np.asarray(weights, dtype=float), 0.0, None)
    wavelengths = np.asarray(wavelengths_nm, dtype=float)
    if weights.shape != wavelengths.shape or weights.ndim != 1:
        raise ValueError("Importance weights and wavelengths must be matching 1-D arrays")
    covered = (wavelengths >= regions_nm[0][0]) & (wavelengths < regions_nm[-1][1])
    if not np.all(covered):
        raise ValueError("At least one wavelength lies outside the configured regions")
    total = float(weights.sum())
    rows: list[dict[str, float]] = []
    for low, high in regions_nm:
        in_region = (wavelengths >= low) & (wavelengths < high)
        rows.append(
            {
                "region_low_nm": float(low),
                "region_high_nm": float(high),
                "share": float(weights[in_region].sum() / total) if total > 0 else float("nan"),
            }
        )
    return rows


def band_importance(
    model_id: str,
    pipeline,
    wavelengths_nm: np.ndarray,
    regions_nm: tuple[tuple[float, float], ...],
) -> list[dict[str, float]] | None:
    """Region shares for the two models whose inputs are individual wavelengths."""
    feature_kind = MODEL_FEATURES[model_id]
    if feature_kind != "bands":
        return None
    if model_id == "plsr":
        weights = pls_vip_squared(pipeline)
        method = "vip_squared"
    elif model_id == "xgb_bands":
        weights = xgb_gain(pipeline, len(wavelengths_nm))
        method = "gain"
    else:
        return None
    rows = shares_by_region(weights, wavelengths_nm, regions_nm)
    for row in rows:
        row["method"] = method
    return rows
