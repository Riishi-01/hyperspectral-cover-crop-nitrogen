"""Sensor band plans, linear spectral resampling and fixed spectral indices."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ccn.config import Config
from ccn.data import DataValidationError, Spectra

BAND_PLAN_NAMES = ("full", "full135", "vnir135", "s2_10")
INDEX_CENTERS_NM = np.array([560.0, 665.0, 705.0, 842.0])
INDEX_NAMES = ("ndvi", "gndvi", "ndre", "cigreen", "ciredge", "mcari", "osavi")


@dataclass(frozen=True)
class BandPlan:
    name: str
    wavelengths_nm: np.ndarray

    def __post_init__(self) -> None:
        wavelengths = np.asarray(self.wavelengths_nm, dtype=float)
        if wavelengths.ndim != 1 or wavelengths.size == 0:
            raise ValueError("A band plan needs a non-empty 1-D wavelength vector")
        if not np.all(np.diff(wavelengths) > 0):
            raise ValueError("Band-plan wavelengths must be strictly increasing")
        object.__setattr__(self, "wavelengths_nm", wavelengths)


def get_band_plan(cfg: Config, name: str, sensor_wavelengths_nm: np.ndarray) -> BandPlan:
    """Return the bands sampled by one plan for a sensor's native wavelength range."""
    source = np.asarray(sensor_wavelengths_nm, dtype=float)
    if name == "full":
        return BandPlan(name=name, wavelengths_nm=source.copy())
    if name == "full135":
        target = np.linspace(source[0], source[-1], cfg.full135_count)
    elif name == "vnir135":
        start, end, count = cfg.vnir135
        target = np.linspace(start, end, count)
    elif name == "s2_10":
        target = np.asarray(cfg.s2_centers, dtype=float)
    else:
        raise ValueError(f"Unknown band plan: {name!r}")

    tolerance = 1e-6
    if target[0] < source[0] - tolerance or target[-1] > source[-1] + tolerance:
        raise ValueError(
            f"Band plan '{name}' ({target[0]:.1f}-{target[-1]:.1f} nm) is outside "
            f"the sensor range ({source[0]:.1f}-{source[-1]:.1f} nm)"
        )
    return BandPlan(name=name, wavelengths_nm=target)


def resample_spectra(spectra: Spectra, target_wavelengths_nm: np.ndarray) -> Spectra:
    """Linearly interpolate every pixel spectrum onto the target wavelengths."""
    target = np.asarray(target_wavelengths_nm, dtype=float)
    if target.ndim != 1 or target.size == 0 or not np.all(np.diff(target) > 0):
        raise ValueError("Target wavelengths must be a strictly increasing 1-D vector")
    tolerance = 1e-6
    if (
        target[0] < spectra.wavelengths_nm[0] - tolerance
        or target[-1] > spectra.wavelengths_nm[-1] + tolerance
    ):
        raise ValueError("Target wavelengths fall outside the measured spectral range")
    if target.shape == spectra.wavelengths_nm.shape and np.allclose(
        target, spectra.wavelengths_nm, rtol=0.0, atol=1e-9
    ):
        return spectra

    source = spectra.wavelengths_nm
    resampled = np.vstack([np.interp(target, source, row) for row in spectra.values])
    return Spectra(values=resampled, wavelengths_nm=target)


def apply_band_plan(spectra: Spectra, plan: BandPlan) -> Spectra:
    return resample_spectra(spectra, plan.wavelengths_nm)


def compute_indices(spectra: Spectra) -> tuple[np.ndarray, tuple[str, ...]]:
    """Compute seven VNIR indices at fixed centres shared by every band plan."""
    centres = resample_spectra(spectra, INDEX_CENTERS_NM)
    r560, r665, r705, r842 = (centres.values[:, i] for i in range(4))

    def divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
        # Leave undefined ratios as NaN so the caller can reject them explicitly.
        return numerator / np.where(np.abs(denominator) > 1e-9, denominator, np.nan)

    features = np.column_stack(
        [
            divide(r842 - r665, r842 + r665),
            divide(r842 - r560, r842 + r560),
            divide(r842 - r705, r842 + r705),
            divide(r842, r560) - 1.0,
            divide(r842, r705) - 1.0,
            ((r705 - r665) - 0.2 * (r705 - r560)) * divide(r705, r665),
            1.16 * divide(r842 - r665, r842 + r665 + 0.16),
        ]
    )
    if not np.all(np.isfinite(features)):
        raise DataValidationError("Spectral indices are undefined for at least one spectrum")
    return features, INDEX_NAMES


def feature_matrix(spectra: Spectra, feature_kind: str) -> tuple[np.ndarray, tuple[str, ...]]:
    """Turn a plan-resampled spectrum block into model inputs."""
    if feature_kind == "bands":
        names = tuple(f"{wavelength:.4f}" for wavelength in spectra.wavelengths_nm)
        return spectra.values, names
    if feature_kind == "indices":
        return compute_indices(spectra)
    raise ValueError(f"Unknown feature kind: {feature_kind!r}")
