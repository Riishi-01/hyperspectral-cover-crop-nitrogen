"""Load, validate and describe the USGS cover-crop spectral tables."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ccn.config import Config, RawFile

LOGGER = logging.getLogger(__name__)

DATA_RELEASE_DOI = "10.5066/P1NTVUN5"
PREPROCESSING_ORDER = ("unsmoothed", "smoothed", "continuum_removed")
TARGET_COLUMNS = {
    "nitrogen": "nitrogen_pct",
    "biomass": "biomass_kg_ha",
    "nsc": "nsc_pct",
    "holocellulose": "holocellulose_pct",
    "lignin": "lignin_pct",
}
TARGETS_WITH_MISSING = {"nsc"}
METADATA_COLUMNS = {
    "Location": "location",
    "Field_sampling_date": "sampling_date",
    "Field": "field_raw",
    "Plot": "plot",
    "Species": "species",
    "Planting_Date": "planting_date",
    "Termination_Date": "termination_date",
}


class DataValidationError(ValueError):
    """Raised when a raw file or prepared table breaks an expected data contract."""


@dataclass(frozen=True)
class Spectra:
    values: np.ndarray
    wavelengths_nm: np.ndarray

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=float)
        wavelengths = np.asarray(self.wavelengths_nm, dtype=float)
        if values.ndim != 2 or wavelengths.ndim != 1:
            raise DataValidationError("Spectra need a 2-D value matrix and a 1-D wavelength vector")
        if values.shape[1] != wavelengths.shape[0]:
            raise DataValidationError("Spectra column count does not match the wavelength vector")
        if not np.all(np.isfinite(values)):
            raise DataValidationError("Spectra contain missing or non-finite values")
        if not np.all(np.diff(wavelengths) > 0):
            raise DataValidationError("Wavelengths must be strictly increasing")
        object.__setattr__(self, "values", values)
        object.__setattr__(self, "wavelengths_nm", wavelengths)

    @property
    def n_samples(self) -> int:
        return int(self.values.shape[0])

    @property
    def n_bands(self) -> int:
        return int(self.values.shape[1])


@dataclass
class Dataset:
    sensor: str
    preprocessing: str
    meta: pd.DataFrame
    spectra: Spectra

    def labeled_rows(self, trait: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """Return metadata, spectra and target for rows where ``trait`` is measured."""
        target_column = TARGET_COLUMNS[trait]
        target = self.meta[target_column].to_numpy(dtype=float)
        mask = np.isfinite(target)
        return (
            self.meta.loc[mask].reset_index(drop=True),
            self.spectra.values[mask],
            target[mask],
        )


def canonicalize_field(label: str) -> str:
    """Join naming variants such as ``2-32A``, ``2_32A`` and ``232A``."""
    value = re.sub(r"[\s_-]+", "", str(label).strip()).upper()
    if not value:
        raise DataValidationError(f"Field label {label!r} is empty after canonicalisation")
    return value


def canonicalize_plot(label: object) -> str:
    value = str(label).strip().upper()
    if not value:
        raise DataValidationError("Plot label is empty")
    return value


def parse_us_dates(series: pd.Series, column: str, allow_missing: bool) -> pd.Series:
    """Parse ``M/D/YYYY`` strings, including NA placeholders when allowed."""
    text = series.astype("string").str.strip()
    missing = text.isna() | text.isin(["", "NA", "N/A", "NaN", "nan"])
    parsed = pd.to_datetime(text.mask(missing), format="%m/%d/%Y", errors="coerce")
    invalid = parsed.isna() & ~missing
    if invalid.any():
        examples = text[invalid].head(3).tolist()
        raise DataValidationError(
            f"Column '{column}' has dates that are not US M/D/YYYY: {examples}"
        )
    if missing.any() and not allow_missing:
        raise DataValidationError(f"Column '{column}' contains {int(missing.sum())} missing dates")
    return parsed


def _spectral_columns(columns: pd.Index) -> tuple[list[str], np.ndarray]:
    """Separate numeric wavelength headers from metadata headers."""
    wavelength_columns: list[str] = []
    wavelengths: list[float] = []
    for column in columns:
        try:
            wavelengths.append(float(column))
        except ValueError:
            continue
        else:
            wavelength_columns.append(str(column))
    vector = np.asarray(wavelengths, dtype=float)
    if vector.size == 0 or not np.all(np.diff(vector) > 0):
        raise DataValidationError("Spectral columns must be numeric and strictly increasing")
    return wavelength_columns, vector


def load_dataset(cfg: Config, sensor: str, preprocessing: str) -> Dataset:
    """Read one sensor/preprocessing CSV into canonical metadata and a Spectra block."""
    path = cfg.raw_dir / cfg.raw_file(sensor, preprocessing).filename
    if not path.is_file():
        raise DataValidationError(f"Raw file not found: {path}. Run 'ccn prepare' first.")
    frame = pd.read_csv(path, encoding="utf-8-sig")
    wavelength_columns, wavelengths = _spectral_columns(frame.columns)

    required = {"Location", "Field_sampling_date", "Field", "Plot", "Species"}
    date_column = cfg.date_columns[sensor]
    required.add(date_column)
    required.update(cfg.targets.values())
    missing_columns = sorted(required - set(frame.columns))
    if missing_columns:
        raise DataValidationError(f"{path.name} is missing columns: {missing_columns}")

    values = frame[wavelength_columns].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    source_rows = np.arange(1, len(frame) + 1)
    finite_rows = np.isfinite(values).all(axis=1)
    if not finite_rows.all():
        dropped = int((~finite_rows).sum())
        if preprocessing != "continuum_removed":
            raise DataValidationError(
                f"{path.name} contains missing or non-finite reflectance values"
            )
        # The released CR tables have isolated missing edge bands; CR is only a robustness check.
        LOGGER.warning(
            "%s: dropping %d rows with missing continuum-removed spectra", path.name, dropped
        )
        frame = frame.loc[finite_rows].reset_index(drop=True)
        values = values[finite_rows]
        source_rows = source_rows[finite_rows]
    spectra = Spectra(values=values, wavelengths_nm=wavelengths)

    meta = pd.DataFrame(index=pd.RangeIndex(len(frame)))
    meta["sample_id"] = [f"{sensor}-{row:04d}" for row in source_rows]
    meta["sensor"] = sensor
    meta["preprocessing"] = preprocessing
    meta["source_row"] = source_rows
    meta["location"] = frame["Location"].astype(str).str.strip()
    meta["field_raw"] = frame["Field"].astype(str).str.strip()
    meta["field_id"] = frame["Field"].map(canonicalize_field)
    meta["plot"] = frame["Plot"].map(canonicalize_plot)
    meta["species"] = frame["Species"].astype(str).str.strip()
    meta["sampling_date"] = parse_us_dates(
        frame["Field_sampling_date"], "Field_sampling_date", False
    )
    meta["overpass_date"] = parse_us_dates(frame[date_column], date_column, False)
    for source, target in (
        ("Planting_Date", "planting_date"),
        ("Termination_Date", "termination_date"),
    ):
        if source in frame.columns:
            meta[target] = parse_us_dates(frame[source], source, allow_missing=True)

    for trait, source_column in cfg.targets.items():
        target = pd.to_numeric(frame[source_column], errors="raise").astype(float)
        missing = target.isna()
        if missing.any() and trait not in TARGETS_WITH_MISSING:
            raise DataValidationError(
                f"{path.name}: target '{trait}' has {int(missing.sum())} missing values"
            )
        target_column = TARGET_COLUMNS[trait]
        if trait == "biomass" and (target.dropna() < 0).any():
            raise DataValidationError(f"{path.name}: biomass contains negative values")
        if trait != "biomass" and ((target.dropna() < 0) | (target.dropna() > 100)).any():
            raise DataValidationError(f"{path.name}: '{trait}' is outside 0-100% dry matter")
        meta[target_column] = target

    sample_key = meta[["field_id", "plot", "overpass_date"]]
    if sample_key.duplicated().any():
        duplicate_count = int(sample_key.duplicated().sum())
        raise DataValidationError(
            f"{path.name} has {duplicate_count} duplicate field/plot/date rows"
        )

    LOGGER.info(
        "Loaded %s %s: %d samples, %d bands (%.1f-%.1f nm), %d fields, %d dates",
        sensor,
        preprocessing,
        len(meta),
        spectra.n_bands,
        wavelengths[0],
        wavelengths[-1],
        meta["field_id"].nunique(),
        meta["overpass_date"].nunique(),
    )
    return Dataset(sensor=sensor, preprocessing=preprocessing, meta=meta, spectra=spectra)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(spec: RawFile, destination: Path) -> None:
    LOGGER.info("Downloading %s", spec.filename)
    partial = destination.with_suffix(destination.suffix + ".part")
    try:
        with urllib.request.urlopen(spec.url, timeout=60) as response, partial.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
    except (urllib.error.URLError, OSError) as exc:
        partial.unlink(missing_ok=True)
        raise DataValidationError(f"Could not download {spec.filename}: {exc}") from exc
    partial.replace(destination)


def fetch_raw_data(cfg: Config) -> None:
    """Download missing raw files and verify every checksum."""
    cfg.raw_dir.mkdir(parents=True, exist_ok=True)
    for sensor in cfg.sensors:
        for preprocessing, spec in cfg.files[sensor].items():
            destination = cfg.raw_dir / spec.filename
            if not destination.is_file():
                _download(spec, destination)
            checksum = sha256_file(destination)
            if checksum != spec.sha256:
                raise DataValidationError(
                    f"Checksum mismatch for {destination.name}: "
                    f"expected {spec.sha256}, got {checksum}"
                )
            LOGGER.info("Verified %s", destination.name)


def audit_dataset(dataset: Dataset) -> dict[str, object]:
    """Collect counts and label evidence used in the data section of the report."""
    meta = dataset.meta
    field_labels: dict[str, list[str]] = {}
    for field_id, group in meta.groupby("field_id", sort=True):
        field_labels[field_id] = sorted(group["field_raw"].unique().tolist())

    dates = sorted(meta["overpass_date"].dt.strftime("%Y-%m-%d").unique().tolist())
    targets: dict[str, dict[str, float | int]] = {}
    for trait, column in TARGET_COLUMNS.items():
        values = meta[column].dropna()
        targets[trait] = {
            "n": int(values.size),
            "missing": int(meta[column].isna().sum()),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    return {
        "sensor": dataset.sensor,
        "preprocessing": dataset.preprocessing,
        "n_samples": int(len(meta)),
        "n_bands": dataset.spectra.n_bands,
        "wavelength_min_nm": float(dataset.spectra.wavelengths_nm[0]),
        "wavelength_max_nm": float(dataset.spectra.wavelengths_nm[-1]),
        "n_fields": int(meta["field_id"].nunique()),
        "n_overpass_dates": len(dates),
        "overpass_dates": dates,
        "rows_per_date": {
            date: int(count)
            for date, count in meta["overpass_date"]
            .dt.strftime("%Y-%m-%d")
            .value_counts()
            .sort_index()
            .items()
        },
        "merged_field_labels": {
            field_id: labels for field_id, labels in field_labels.items() if len(labels) > 1
        },
        "targets": targets,
    }


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    temporary.replace(path)


def _manifest_frame(dataset: Dataset, cfg: Config) -> pd.DataFrame:
    columns = [
        "sample_id",
        "sensor",
        "source_row",
        "location",
        "field_raw",
        "field_id",
        "plot",
        "species",
        "sampling_date",
        "overpass_date",
    ]
    frame = dataset.meta[columns].copy()
    for column in ("sampling_date", "overpass_date"):
        frame[column] = frame[column].dt.strftime("%Y-%m-%d")
    target_columns = [TARGET_COLUMNS[trait] for trait in cfg.traits]
    for column in target_columns:
        frame[column] = dataset.meta[column]
    return frame


def prepare_data(cfg: Config) -> dict[str, object]:
    """Fetch and validate all raw files, then write the sample manifest and audit."""
    fetch_raw_data(cfg)
    preprocessings = list(dict.fromkeys(["unsmoothed", *cfg.robustness.preprocessings]))
    datasets: dict[str, dict[str, Dataset]] = {sensor: {} for sensor in cfg.sensors}
    audits: dict[str, dict[str, object]] = {}
    file_info: dict[str, dict[str, object]] = {}

    for sensor in cfg.sensors:
        for preprocessing in preprocessings:
            dataset = load_dataset(cfg, sensor, preprocessing)
            datasets[sensor][preprocessing] = dataset
            key = f"{sensor}:{preprocessing}"
            audits[key] = audit_dataset(dataset)
            spec = cfg.raw_file(sensor, preprocessing)
            path = cfg.raw_dir / spec.filename
            file_info[key] = {
                "filename": spec.filename,
                "sha256": spec.sha256,
                "size_bytes": path.stat().st_size,
            }

    manifest_frames = [
        _manifest_frame(datasets[sensor]["unsmoothed"], cfg) for sensor in cfg.sensors
    ]
    manifest = pd.concat(manifest_frames, ignore_index=True)
    _atomic_write_text(cfg.manifest_path, manifest.to_csv(index=False))
    manifest_checksum = sha256_file(cfg.manifest_path)

    audit = {
        "data_release_doi": DATA_RELEASE_DOI,
        "manifest": {
            "filename": cfg.manifest_path.name,
            "n_rows": int(len(manifest)),
            "sha256": manifest_checksum,
        },
        "files": file_info,
        "datasets": audits,
    }
    _atomic_write_text(cfg.audit_path, json.dumps(audit, indent=2, sort_keys=True) + "\n")

    for key, item in audits.items():
        LOGGER.info(
            "Audit %s: n=%d, fields=%d, dates=%d, bands=%d, merged labels=%s",
            key,
            item["n_samples"],
            item["n_fields"],
            item["n_overpass_dates"],
            item["n_bands"],
            item["merged_field_labels"] or "none",
        )
    LOGGER.info("Wrote %s (%d rows) and %s", cfg.manifest_path, len(manifest), cfg.audit_path)
    return audit
