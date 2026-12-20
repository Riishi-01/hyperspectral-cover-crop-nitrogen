from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ccn.artifacts import _fit_one, build_artifact_input, load_artifact, predict_artifact
from ccn.bandplans import apply_band_plan, get_band_plan
from ccn.config import Config
from ccn.data import Dataset, DataValidationError, Spectra, sha256_file
from ccn.evaluation import RunSpec, _evaluate_fold, _plan_spectra, evaluate_combination
from ccn.figures import make_all_figures
from ccn.results import build_results
from ccn.splits import make_outer_folds


def test_nested_cv_checkpoint_resume_and_report(
    temp_config: Config, tiny_manifest: Config, tiny_dataset: Dataset, small_grids
) -> None:
    cfg = tiny_manifest
    spec = RunSpec(
        sensor="prisma",
        preprocessing="unsmoothed",
        protocol="lofo",
        trait="nitrogen",
        models=("plsr", "xgb_pca"),
        band_plans=("full", "full135", "s2_10"),
    )
    checksum = sha256_file(cfg.manifest_path)
    runs_root = cfg.runs_dir / "main"
    evaluate_combination(cfg, spec, tiny_dataset, checksum, runs_root, n_jobs=1, force=False)

    checkpoint = runs_root / "unsmoothed" / "prisma_lofo_nitrogen"
    for name in ("predictions.csv", "tuning.csv", "importance.csv", "meta.json"):
        assert (checkpoint / name).is_file()
    predictions = pd.read_csv(checkpoint / "predictions.csv")
    tuning = pd.read_csv(checkpoint / "tuning.csv")
    n_samples = len(tiny_dataset.meta)
    assert len(predictions) == n_samples * 2 * 3
    assert set(predictions["sample_id"]) == set(tiny_dataset.meta["sample_id"])
    assert predictions.groupby("sample_id").size().eq(6).all()
    assert predictions["y_pred"].ge(0).all()
    assert len(tuning) == 5 * 2 * 3
    parsed_params = [json.loads(value) for value in tuning["best_params"]]
    assert all(isinstance(value, dict) and value for value in parsed_params)

    predictions_file = checkpoint / "predictions.csv"
    first_mtime = predictions_file.stat().st_mtime_ns
    evaluate_combination(cfg, spec, tiny_dataset, checksum, runs_root, n_jobs=1, force=False)
    assert predictions_file.stat().st_mtime_ns == first_mtime

    built = build_results(cfg)
    for name in (
        "main_nitrogen_biomass.csv",
        "secondary_traits.csv",
        "fold_metrics.csv",
        "bandplan_deltas.csv",
        "metric_uncertainty.csv",
        "bandplan_paired_tests.csv",
        "importance_by_region.csv",
        "predictions.csv.gz",
    ):
        assert (cfg.tables_dir / name).is_file()
    assert len(built["uncertainty"]) == 2 * 3
    assert len(built["paired_tests"]) == 2 * 3
    assert cfg.fact_pack_path.is_file()
    pack = json.loads(cfg.fact_pack_path.read_text())
    assert pack["uncertainty_settings"]["resample_unit"] == "outer_fold"
    assert len(pack["metric_uncertainty"]) == len(built["uncertainty"])
    assert len(pack["band_plan_paired_tests"]) == len(built["paired_tests"])
    metrics = built["metrics"]
    row = metrics[
        (metrics["trait"] == "nitrogen")
        & (metrics["sensor"] == "prisma")
        & (metrics["protocol"] == "lofo")
        & (metrics["band_plan"] == "full")
        & (metrics["model"] == "plsr")
    ].iloc[0]
    fact = pack["headline"]["nitrogen"]["prisma"]["lofo"]["full"]["plsr"]
    assert fact["r2"] == pytest.approx(row["r2"])
    assert fact["rmse"] == pytest.approx(row["rmse"])
    assert fact["n_samples"] == n_samples
    assert "xgb_pca" in pack["headline"]["nitrogen"]["prisma"]["lofo"]["s2_10"]
    assert "plsr" in pack["headline"]["nitrogen"]["prisma"]["lofo"]["full135"]
    assert pack["dataset"]["prisma"]["n_samples"] == n_samples
    assert pack["dataset"]["prisma"]["measured"]["nitrogen"] == n_samples

    make_all_figures(cfg)
    for stem in (
        "fig01_measured_vs_predicted",
        "fig02_lofo_vs_lodo",
        "fig03_wavelength_importance",
        "fig04_band_plan_accuracy",
    ):
        assert (cfg.figures_dir / f"{stem}.png").is_file()
        assert (cfg.figures_dir / f"{stem}.svg").is_file()


def test_tuning_and_fit_do_not_use_held_out_targets(
    temp_config: Config, tiny_manifest: Config, tiny_dataset: Dataset, small_grids
) -> None:
    cfg = tiny_manifest
    meta, values, target = tiny_dataset.labeled_rows("nitrogen")
    spectra = Spectra(values=values, wavelengths_nm=tiny_dataset.spectra.wavelengths_nm)
    plan_spectra = _plan_spectra(cfg, spectra, ("s2_10",))
    fold = make_outer_folds(meta, "lofo")[0]
    spec = RunSpec(
        sensor="prisma",
        preprocessing="unsmoothed",
        protocol="lofo",
        trait="nitrogen",
        models=("ridge_bands", "xgb_pca"),
        band_plans=("s2_10",),
    )

    first_predictions, first_tuning, _ = _evaluate_fold(cfg, spec, fold, meta, target, plan_spectra)
    changed_target = target.copy()
    changed_target[fold.test_idx] += 1000.0
    second_predictions, second_tuning, _ = _evaluate_fold(
        cfg, spec, fold, meta, changed_target, plan_spectra
    )

    assert [row["y_pred"] for row in first_predictions] == pytest.approx(
        [row["y_pred"] for row in second_predictions]
    )
    assert [row["best_params"] for row in first_tuning] == [
        row["best_params"] for row in second_tuning
    ]
    assert [row["y_true"] for row in first_predictions] != [
        row["y_true"] for row in second_predictions
    ]


def test_artifact_round_trip_and_schema_checks(
    temp_config: Config, tiny_manifest: Config, tiny_dataset: Dataset, small_grids
) -> None:
    cfg = tiny_manifest
    meta, values, target = tiny_dataset.labeled_rows("nitrogen")
    spectra = Spectra(values=values, wavelengths_nm=tiny_dataset.spectra.wavelengths_nm)

    sentinel_plan = get_band_plan(cfg, "s2_10", spectra.wavelengths_nm)
    sentinel_spectra = apply_band_plan(spectra, sentinel_plan)
    row = _fit_one(
        cfg, "prisma", "s2_10", "nitrogen", "ridge_bands", sentinel_spectra, target, meta
    )
    artifact_path = cfg.root / str(row["artifact_path"])
    assert artifact_path.is_file()
    assert row["sha256"] == sha256_file(artifact_path)

    artifact = load_artifact(artifact_path)
    assert artifact["wavelengths_nm"] == pytest.approx(list(cfg.s2_centers))
    assert artifact["input_kind"] == "bands"
    assert artifact["scaler"] == "standard"
    assert artifact["n_features"] == len(cfg.s2_centers)
    predictions = predict_artifact(artifact, spectra)
    expected = np.clip(artifact["pipeline"].predict(sentinel_spectra.values), 0.0, None)
    assert predictions == pytest.approx(expected)

    bad_schema = {**artifact, "schema_version": 999}
    with pytest.raises(DataValidationError, match="schema version"):
        build_artifact_input(bad_schema, spectra)

    index_row = _fit_one(cfg, "prisma", "full", "nitrogen", "ridge_indices", spectra, target, meta)
    index_artifact = load_artifact(cfg.root / str(index_row["artifact_path"]))
    assert index_artifact["input_kind"] == "indices"
    assert index_artifact["n_features"] == 7
    assert index_artifact["index_centers_nm"] == [560.0, 665.0, 705.0, 842.0]
    assert predict_artifact(index_artifact, spectra).shape == (len(target),)
