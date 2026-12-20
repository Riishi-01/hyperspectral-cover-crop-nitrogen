from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import write_synthetic_raw_csv

from ccn.bandplans import (
    INDEX_NAMES,
    BandPlan,
    apply_band_plan,
    compute_indices,
    get_band_plan,
    resample_spectra,
)
from ccn.config import Config
from ccn.data import (
    DataValidationError,
    Spectra,
    canonicalize_field,
    load_dataset,
    parse_us_dates,
)


def _raw_rows() -> list[dict[str, object]]:
    base: dict[str, object] = {
        "Location": "BARC",
        "Field_sampling_date": "2/11/2022",
        "Field": "2_32C",
        "Plot": "E6",
        "Species": "Wheat",
        "Planting_Date": "10/1/2021",
        "Termination_Date": "NA",
        "Biomass": 100.0,
        "Nitrogen": 2.1,
        "NSC": 55.0,
        "Holocellulose": 35.0,
        "Lignin": 5.0,
        "PRISMA_date": "2/6/2022",
        "500.0": 0.10,
        "600.0": 0.20,
        "700.0": 0.30,
    }
    second = {**base, "Plot": "E7", "Field": "2-32C", "Nitrogen": 2.4}
    third = {**base, "Plot": "E8", "NSC": "NA", "PRISMA_date": "3/30/2023"}
    return [base, second, third]


def _write_raw(cfg: Config, rows: list[dict[str, object]]) -> Path:
    path = cfg.raw_dir / cfg.raw_file("prisma", "unsmoothed").filename
    write_synthetic_raw_csv(path, rows)
    return path


def test_canonicalize_field_joins_label_variants() -> None:
    assert canonicalize_field("2-32A") == "232A"
    assert canonicalize_field("2_32A") == "232A"
    assert canonicalize_field("232A") == "232A"
    assert canonicalize_field("2_32C") == canonicalize_field("2-32C") == "232C"
    assert canonicalize_field("ND_5") == "ND5"
    assert canonicalize_field("SE-14") == "SE14"
    with pytest.raises(DataValidationError):
        canonicalize_field(" - ")


def test_parse_us_dates_accepts_us_format_and_optional_na() -> None:
    parsed = parse_us_dates(
        pd.Series(["2/14/2024", "12/27/2022", "NA"]), "date", allow_missing=True
    )
    assert parsed.iloc[0] == pd.Timestamp("2024-02-14")
    assert parsed.iloc[1] == pd.Timestamp("2022-12-27")
    assert pd.isna(parsed.iloc[2])
    with pytest.raises(DataValidationError):
        parse_us_dates(pd.Series(["2/14/2024", "NA"]), "date", allow_missing=False)
    with pytest.raises(DataValidationError):
        parse_us_dates(pd.Series(["14/2/2024"]), "date", allow_missing=False)
    with pytest.raises(DataValidationError):
        parse_us_dates(pd.Series(["2024-02-14"]), "date", allow_missing=False)


def test_load_dataset_builds_canonical_columns_and_allows_nsc_missing(temp_config: Config) -> None:
    _write_raw(temp_config, _raw_rows())
    dataset = load_dataset(temp_config, "prisma", "unsmoothed")

    assert dataset.spectra.values.shape == (3, 3)
    assert dataset.spectra.wavelengths_nm.tolist() == [500.0, 600.0, 700.0]
    meta = dataset.meta
    assert meta["field_id"].tolist() == ["232C", "232C", "232C"]
    assert meta["field_raw"].tolist() == ["2_32C", "2-32C", "2_32C"]
    assert meta["plot"].tolist() == ["E6", "E7", "E8"]
    assert meta["overpass_date"].iloc[0] == pd.Timestamp("2022-02-06")
    assert pd.isna(meta["termination_date"]).all()
    assert meta["nsc_pct"].isna().sum() == 1
    assert meta["nitrogen_pct"].tolist() == [2.1, 2.4, 2.1]

    labeled_meta, spectra_values, target = dataset.labeled_rows("nsc")
    assert len(labeled_meta) == 2
    assert spectra_values.shape == (2, 3)
    assert target.tolist() == [55.0, 55.0]


def test_load_dataset_rejects_bad_targets_dates_and_duplicates(temp_config: Config) -> None:
    rows = _raw_rows()
    rows[0]["Nitrogen"] = "NA"
    _write_raw(temp_config, rows)
    with pytest.raises(DataValidationError, match="missing values"):
        load_dataset(temp_config, "prisma", "unsmoothed")

    rows = _raw_rows()
    rows[0]["PRISMA_date"] = "2022-02-06"
    _write_raw(temp_config, rows)
    with pytest.raises(DataValidationError, match="M/D/YYYY"):
        load_dataset(temp_config, "prisma", "unsmoothed")

    rows = _raw_rows()
    rows[1]["Plot"] = rows[0]["Plot"]
    rows[1]["Field"] = "2_32C"
    rows[1]["PRISMA_date"] = rows[0]["PRISMA_date"]
    _write_raw(temp_config, rows)
    with pytest.raises(DataValidationError, match="duplicate"):
        load_dataset(temp_config, "prisma", "unsmoothed")


def test_band_plans_resample_at_expected_wavelengths(temp_config: Config) -> None:
    source_wavelengths = np.linspace(400.0, 2500.0, 60)
    full = get_band_plan(temp_config, "full", source_wavelengths)
    full135 = get_band_plan(temp_config, "full135", source_wavelengths)
    vnir = get_band_plan(temp_config, "vnir135", source_wavelengths)
    sentinel = get_band_plan(temp_config, "s2_10", source_wavelengths)

    assert np.array_equal(full.wavelengths_nm, source_wavelengths)
    assert full135.wavelengths_nm.size == 135
    assert full135.wavelengths_nm[0] == source_wavelengths[0]
    assert full135.wavelengths_nm[-1] == source_wavelengths[-1]
    assert np.all(np.diff(full135.wavelengths_nm) > 0)
    assert vnir.wavelengths_nm.size == 135
    assert vnir.wavelengths_nm[0] == 472.0
    assert vnir.wavelengths_nm[-1] == 890.0
    assert np.all(np.diff(vnir.wavelengths_nm) > 0)
    assert sentinel.wavelengths_nm.tolist() == list(temp_config.s2_centers)

    with pytest.raises(ValueError, match="outside"):
        get_band_plan(temp_config, "s2_10", np.linspace(500.0, 2100.0, 20))


def test_resample_and_indices_on_hand_built_spectra() -> None:
    constant = Spectra(
        values=np.full((2, 3), 0.25), wavelengths_nm=np.array([500.0, 800.0, 1100.0])
    )
    resampled = resample_spectra(constant, np.array([600.0, 700.0, 900.0]))
    assert np.allclose(resampled.values, 0.25)

    ramp = Spectra(
        values=np.array([[1.0, 2.0, 3.0]]), wavelengths_nm=np.array([500.0, 700.0, 900.0])
    )
    assert np.allclose(resample_spectra(ramp, np.array([600.0, 800.0])).values, [[1.5, 2.5]])
    with pytest.raises(ValueError, match="outside"):
        resample_spectra(ramp, np.array([400.0, 800.0]))
    with pytest.raises(ValueError, match="increasing"):
        resample_spectra(ramp, np.array([900.0, 800.0]))

    centres = Spectra(
        values=np.array([[0.1, 0.2, 0.3, 0.5]]),
        wavelengths_nm=np.array([560.0, 665.0, 705.0, 842.0]),
    )
    features, names = compute_indices(centres)
    expected = np.array(
        [
            (0.5 - 0.2) / (0.5 + 0.2),
            (0.5 - 0.1) / (0.5 + 0.1),
            (0.5 - 0.3) / (0.5 + 0.3),
            0.5 / 0.1 - 1.0,
            0.5 / 0.3 - 1.0,
            ((0.3 - 0.2) - 0.2 * (0.3 - 0.1)) * (0.3 / 0.2),
            1.16 * (0.5 - 0.2) / (0.5 + 0.2 + 0.16),
        ]
    )
    assert names == INDEX_NAMES
    assert np.allclose(features[0], expected)

    wide = Spectra(
        values=np.linspace(0.1, 1.0, 10)[None, :],
        wavelengths_nm=np.linspace(400.0, 2500.0, 10),
    )
    plan = BandPlan(name="custom", wavelengths_nm=np.array([560.0, 665.0, 705.0, 842.0]))
    applied = apply_band_plan(wide, plan)
    expected_values = np.interp(plan.wavelengths_nm, wide.wavelengths_nm, wide.values[0])
    assert np.allclose(applied.values[0], expected_values)

    zero = Spectra(values=np.zeros((1, 4)), wavelengths_nm=centres.wavelengths_nm)
    with pytest.raises(DataValidationError, match="undefined"):
        compute_indices(zero)
