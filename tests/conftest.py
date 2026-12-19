"""Shared synthetic data and a temporary copy of the real configuration."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ccn import models
from ccn.config import Config, load_config
from ccn.data import TARGET_COLUMNS, Dataset, Spectra

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_tiny_dataset(n_fields: int = 5, n_dates: int = 3, plots_per_cell: int = 2) -> Dataset:
    rng = np.random.default_rng(7)
    wavelengths = np.linspace(400.0, 2490.0, 24)
    rows = []
    spectra = []
    dates = [pd.Timestamp("2024-01-01") + pd.DateOffset(months=month) for month in range(n_dates)]
    sample = 0
    for field_number in range(1, n_fields + 1):
        for date_number, date in enumerate(dates):
            for plot_number in range(1, plots_per_cell + 1):
                sample += 1
                field_effect = 0.25 * field_number
                date_effect = 0.15 * date_number
                nitrogen = 2.0 + field_effect + date_effect + rng.normal(0, 0.12)
                biomass = 600.0 + 90.0 * field_number + 35.0 * date_number + rng.normal(0, 40)
                rows.append(
                    {
                        "sample_id": f"prisma-{sample:04d}",
                        "sensor": "prisma",
                        "preprocessing": "unsmoothed",
                        "source_row": sample,
                        "location": "BARC",
                        "field_raw": f"F{field_number}",
                        "field_id": f"F{field_number}",
                        "plot": str(plot_number),
                        "species": "CerealRye",
                        "sampling_date": date + pd.Timedelta(days=1),
                        "overpass_date": date,
                        "nitrogen_pct": max(nitrogen, 0.2),
                        "biomass_kg_ha": max(biomass, 10.0),
                        "nsc_pct": np.nan if sample % 7 == 0 else 55.0 + rng.normal(0, 2),
                        "holocellulose_pct": 35.0 + rng.normal(0, 2),
                        "lignin_pct": 5.0 + rng.normal(0, 0.5),
                    }
                )
                spectra.append(rng.uniform(0.05, 0.5, size=wavelengths.size))
    return Dataset(
        sensor="prisma",
        preprocessing="unsmoothed",
        meta=pd.DataFrame(rows),
        spectra=Spectra(values=np.vstack(spectra), wavelengths_nm=wavelengths),
    )


@pytest.fixture
def temp_config(tmp_path: Path) -> Config:
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    destination = config_dir / "benchmark.toml"
    shutil.copy(PROJECT_ROOT / "configs" / "benchmark.toml", destination)
    return load_config(destination)


@pytest.fixture
def tiny_dataset() -> Dataset:
    return make_tiny_dataset()


@pytest.fixture
def tiny_manifest(temp_config: Config, tiny_dataset: Dataset) -> Config:
    temp_config.manifest_path.parent.mkdir(parents=True, exist_ok=True)
    frame = tiny_dataset.meta.copy()
    for column in ("sampling_date", "overpass_date"):
        frame[column] = frame[column].dt.strftime("%Y-%m-%d")
    frame.to_csv(temp_config.manifest_path, index=False)
    return temp_config


@pytest.fixture
def small_grids(monkeypatch) -> None:
    """Shrink hyperparameter grids so nested-CV tests finish in seconds."""
    monkeypatch.setattr(models, "PLSR_COMPONENTS", (1, 2))
    monkeypatch.setattr(models, "RIDGE_ALPHAS", (0.1, 1.0))
    monkeypatch.setattr(
        models,
        "XGB_BANDS_GRID",
        {"model__n_estimators": [5], "model__max_depth": [1]},
    )
    monkeypatch.setattr(
        models,
        "XGB_PCA_GRID",
        {
            "pca__n_components": [2],
            "model__n_estimators": [5],
            "model__max_depth": [1],
        },
    )


def write_synthetic_raw_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write a small PRISMA-shaped raw CSV for loader tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


__all__ = ["TARGET_COLUMNS", "make_tiny_dataset", "write_synthetic_raw_csv"]
