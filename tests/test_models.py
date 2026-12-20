from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ccn.config import Config
from ccn.importance import band_importance, shares_by_region
from ccn.metrics import METRIC_KEYS, fold_metrics, regression_metrics, summarize_metrics
from ccn.models import MODEL_IDS, build_model, limit_param_grid
from ccn.uncertainty import bootstrap_metric_table, paired_band_plan_tests


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_each_model_builds_an_unfitted_pipeline_with_valid_grid(model_id: str) -> None:
    pipeline, grid = build_model(model_id, seed=42)
    assert grid
    assert hasattr(pipeline, "fit") and hasattr(pipeline, "predict")
    valid_parameters = set(pipeline.get_params())
    for key, values in grid.items():
        assert key in valid_parameters
        assert isinstance(values, list) and values


def test_component_grids_are_capped_by_the_smallest_training_fold() -> None:
    _, pls_grid = build_model("plsr", seed=42)
    assert limit_param_grid("plsr", pls_grid, max_components=2)["model__n_components"] == [1, 2]

    _, pca_grid = build_model("xgb_pca", seed=42)
    assert limit_param_grid("xgb_pca", pca_grid, max_components=12)["pca__n_components"] == [10]
    with pytest.raises(ValueError, match="No xgb_pca candidates"):
        limit_param_grid("xgb_pca", pca_grid, max_components=5)

    _, ridge_grid = build_model("ridge_bands", seed=42)
    assert limit_param_grid("ridge_bands", ridge_grid, max_components=1) == ridge_grid
    with pytest.raises(ValueError, match="At least two"):
        limit_param_grid("plsr", pls_grid, max_components=0)


def test_band_importance_shares_sum_to_one(temp_config: Config, small_grids, monkeypatch) -> None:
    rng = np.random.default_rng(3)
    n_samples = 30
    wavelengths = np.array(
        [450.0, 550.0, 650.0, 720.0, 800.0, 850.0, 950.0, 1200.0, 1600.0, 2200.0]
    )
    features = rng.uniform(0.05, 0.5, size=(n_samples, wavelengths.size))
    target = 1.0 + 4.0 * features[:, 4] - 2.0 * features[:, 2] + rng.normal(0, 0.05, n_samples)
    monkeypatch.setattr(
        "ccn.models.XGB_BANDS_GRID", {"model__n_estimators": [10], "model__max_depth": [2]}
    )

    pls_pipeline, _ = build_model("plsr", seed=42)
    pls_pipeline.set_params(model__n_components=2)
    pls_pipeline.fit(features, target)
    pls_rows = band_importance("plsr", pls_pipeline, wavelengths, temp_config.regions_nm)
    assert pls_rows is not None
    assert {row["method"] for row in pls_rows} == {"vip_squared"}
    assert sum(row["share"] for row in pls_rows) == pytest.approx(1.0)
    assert len(pls_rows) == len(temp_config.regions_nm)

    xgb_pipeline, _ = build_model("xgb_bands", seed=42)
    xgb_pipeline.set_params(model__n_estimators=10, model__max_depth=2)
    xgb_pipeline.fit(features, target)
    xgb_rows = band_importance("xgb_bands", xgb_pipeline, wavelengths, temp_config.regions_nm)
    assert xgb_rows is not None
    assert {row["method"] for row in xgb_rows} == {"gain"}
    assert sum(row["share"] for row in xgb_rows) == pytest.approx(1.0)
    assert all(row["share"] >= 0 for row in xgb_rows)

    ridge_pipeline, _ = build_model("ridge_bands", seed=42)
    ridge_pipeline.fit(features, target)
    assert (
        band_importance("ridge_bands", ridge_pipeline, wavelengths, temp_config.regions_nm) is None
    )

    with pytest.raises(ValueError, match="outside"):
        shares_by_region(np.ones(2), np.array([100.0, 3000.0]), temp_config.regions_nm)
    with pytest.raises(ValueError, match="matching"):
        shares_by_region(np.ones(2), np.array([500.0, 600.0, 700.0]), temp_config.regions_nm)


def test_regression_metrics_and_fold_summaries() -> None:
    scores = regression_metrics(np.array([1.0, 2.0, 3.0, 4.0]), np.array([2.0, 2.0, 3.0, 5.0]))
    assert scores["n_samples"] == 4
    assert scores["rmse"] == pytest.approx(np.sqrt(0.5))
    assert scores["mae"] == pytest.approx(0.5)
    assert scores["bias"] == pytest.approx(0.5)
    assert scores["r2"] == pytest.approx(0.6)

    perfect = regression_metrics(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))
    assert perfect["r2"] == pytest.approx(1.0)
    assert perfect["rmse"] == 0.0
    assert np.isnan(regression_metrics(np.array([2.0, 2.0]), np.array([1.0, 3.0]))["r2"])
    with pytest.raises(ValueError):
        regression_metrics(np.array([1.0, 2.0]), np.array([1.0]))

    records: list[dict[str, object]] = []
    fold_specs = {
        "fold_a": ([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 5.0]),
        "fold_b": ([10.0, 11.0, 12.0, 13.0, 14.0], [10.2, 10.8, 12.0, 13.2, 14.0]),
    }
    for fold, (true_values, pred_values) in fold_specs.items():
        for true_value, pred_value in zip(true_values, pred_values):
            records.append(
                {
                    "sensor": "prisma",
                    "preprocessing": "unsmoothed",
                    "protocol": "lofo",
                    "trait": "nitrogen",
                    "band_plan": "full",
                    "model": "plsr",
                    "outer_fold": fold,
                    "y_true": true_value,
                    "y_pred": pred_value,
                }
            )
    predictions = pd.DataFrame(records)
    folds = fold_metrics(predictions, [*METRIC_KEYS, "outer_fold"], r2_min_n=5)
    by_fold = folds.set_index("outer_fold")
    assert np.isnan(by_fold.loc["fold_a", "r2"])
    assert np.isfinite(by_fold.loc["fold_b", "r2"])
    assert by_fold.loc["fold_a", "rmse"] == pytest.approx(np.sqrt(0.25))

    summary = summarize_metrics(predictions, r2_min_n=5)
    assert len(summary) == 1
    row = summary.iloc[0]
    pooled = regression_metrics(predictions["y_true"], predictions["y_pred"])
    assert row["n_samples"] == 9
    assert row["r2"] == pytest.approx(pooled["r2"])
    assert row["rmse"] == pytest.approx(pooled["rmse"])
    assert row["n_folds"] == 2
    assert row["n_folds_with_r2"] == 1
    assert row["fold_rmse_mean"] == pytest.approx(by_fold["rmse"].mean())
    assert row["fold_rmse_sd"] == pytest.approx(by_fold["rmse"].std(ddof=1))
    assert row["fold_r2_mean"] == pytest.approx(by_fold.loc["fold_b", "r2"])
    assert np.isnan(row["fold_r2_sd"])


def test_grouped_bootstrap_and_paired_band_plan_tests() -> None:
    records: list[dict[str, object]] = []
    rng = np.random.default_rng(11)
    rows = [
        ("fold_a", [1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.1, 2.0, 2.9]),
        ("fold_b", [2.0, 3.0, 4.0], [2.0, 3.0, 4.0], [2.5, 3.2, 3.8]),
        ("fold_c", [3.0, 4.0, 5.0], [3.0, 4.0, 5.0], [3.2, 4.4, 4.6]),
        ("fold_d", [4.0, 5.0, 6.0], [4.0, 5.0, 6.0], [4.1, 5.3, 5.5]),
    ]
    for fold, true_values, full_pred, reduced_pred in rows:
        for index, (true, full, reduced) in enumerate(zip(true_values, full_pred, reduced_pred)):
            for plan, pred in (("full", full), ("vnir135", reduced)):
                records.append(
                    {
                        "sensor": "prisma",
                        "preprocessing": "unsmoothed",
                        "protocol": "lofo",
                        "trait": "nitrogen",
                        "band_plan": plan,
                        "model": "plsr",
                        "outer_fold": fold,
                        "sample_id": f"{fold}-{index}",
                        "y_true": true,
                        "y_pred": pred + rng.normal(0, 0.01),
                    }
                )
    predictions = pd.DataFrame(records)
    uncertainty = bootstrap_metric_table(predictions, n_resamples=200, seed=7)
    assert len(uncertainty) == 2
    assert (uncertainty["r2_ci_low"] <= uncertainty["r2_ci_high"]).all()
    assert (uncertainty["rmse_ci_low"] <= uncertainty["rmse_ci_high"]).all()
    for row in uncertainty.itertuples():
        cell = predictions[predictions["band_plan"] == row.band_plan]
        expected = regression_metrics(cell["y_true"].to_numpy(), cell["y_pred"].to_numpy())
        assert row.r2 == pytest.approx(expected["r2"])
        assert row.rmse == pytest.approx(expected["rmse"])
        assert row.n_folds == 4

    paired = paired_band_plan_tests(predictions, n_bootstrap=200, n_permutations=200, seed=8)
    assert len(paired) == 1
    row = paired.iloc[0]
    assert row["reference_plan"] == "full"
    assert row["band_plan"] == "vnir135"
    full = predictions[predictions["band_plan"] == "full"]
    reduced = predictions[predictions["band_plan"] == "vnir135"]
    full_scores = regression_metrics(full["y_true"].to_numpy(), full["y_pred"].to_numpy())
    reduced_scores = regression_metrics(reduced["y_true"].to_numpy(), reduced["y_pred"].to_numpy())
    assert row["delta_r2"] == pytest.approx(reduced_scores["r2"] - full_scores["r2"])
    assert row["delta_rmse"] == pytest.approx(reduced_scores["rmse"] - full_scores["rmse"])
    assert row["delta_r2_ci_low"] <= row["delta_r2_ci_high"]
    assert 0.0 < row["p_value_r2"] <= 1.0
    assert 0.0 < row["p_value_rmse"] <= 1.0

    identical = predictions.copy()
    full_predictions = full.set_index(["outer_fold", "sample_id"])["y_pred"]
    mask = identical["band_plan"] == "vnir135"
    keys = list(zip(identical.loc[mask, "outer_fold"], identical.loc[mask, "sample_id"]))
    identical.loc[mask, "y_pred"] = [full_predictions.loc[key] for key in keys]
    no_difference = paired_band_plan_tests(
        identical, n_bootstrap=100, n_permutations=100, seed=9
    ).iloc[0]
    assert no_difference["delta_r2"] == pytest.approx(0.0, abs=1e-12)
    assert no_difference["delta_rmse"] == pytest.approx(0.0, abs=1e-12)
    assert no_difference["p_value_r2"] == 1.0
    assert no_difference["p_value_rmse"] == 1.0
