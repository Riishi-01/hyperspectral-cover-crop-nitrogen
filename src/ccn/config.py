"""Load and validate the single benchmark configuration file."""

from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ConfigError(ValueError):
    """Raised when the configuration file is missing or inconsistent."""


@dataclass(frozen=True)
class RawFile:
    filename: str
    url: str
    sha256: str


@dataclass(frozen=True)
class RobustnessConfig:
    preprocessings: tuple[str, ...]
    traits: tuple[str, ...]
    models: tuple[str, ...]
    band_plans: tuple[str, ...]


@dataclass(frozen=True)
class Config:
    root: Path
    config_path: Path

    sensors: tuple[str, ...]
    traits: tuple[str, ...]
    headline_traits: tuple[str, ...]
    protocols: tuple[str, ...]
    inner_folds: int
    min_fold_r2_n: int
    seed: int

    robustness: RobustnessConfig
    targets: dict[str, str]
    date_columns: dict[str, str]
    files: dict[str, dict[str, RawFile]]
    full135_count: int
    vnir135: tuple[float, float, int]
    s2_centers: tuple[float, ...]
    regions_nm: tuple[tuple[float, float], ...]
    no_skill_r2: float
    useful_r2: float

    @property
    def raw_dir(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def manifest_path(self) -> Path:
        return self.root / "data" / "sample_manifest.csv"

    @property
    def audit_path(self) -> Path:
        return self.root / "data" / "audit.json"

    @property
    def runs_dir(self) -> Path:
        return self.root / "results" / "runs"

    @property
    def tables_dir(self) -> Path:
        return self.root / "results" / "tables"

    @property
    def figures_dir(self) -> Path:
        return self.root / "results" / "figures"

    @property
    def fact_pack_path(self) -> Path:
        return self.root / "results" / "fact_pack.json"

    @property
    def artifacts_dir(self) -> Path:
        return self.root / "artifacts"

    @property
    def log_file(self) -> Path:
        return self.root / "logs" / "ccn.log"

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.config_path.read_bytes()).hexdigest()

    def raw_file(self, sensor: str, preprocessing: str) -> RawFile:
        return self.files[sensor][preprocessing]


def _require(mapping: dict[str, Any], key: str, section: str) -> Any:
    if key not in mapping:
        raise ConfigError(f"Missing '{key}' in [{section}]")
    return mapping[key]


def load_config(path: str | Path = "configs/benchmark.toml") -> Config:
    config_path = Path(path).resolve()
    if not config_path.is_file():
        raise ConfigError(f"Config file not found: {config_path}")
    try:
        raw = tomllib.loads(config_path.read_text())
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in {config_path}: {exc}") from exc

    data = _require(raw, "data", "root")
    robustness = _require(raw, "robustness", "root")
    targets = _require(raw, "targets", "root")
    date_columns = _require(raw, "dates", "root")
    bands = _require(raw, "bands", "root")
    importance = _require(raw, "importance", "root")
    verdict = _require(raw, "verdict", "root")

    try:
        files = {
            sensor: {preprocessing: RawFile(**spec) for preprocessing, spec in sensor_files.items()}
            for sensor, sensor_files in data["files"].items()
        }
        full135_count = int(bands["full135"]["count"])
        vnir = bands["vnir135"]
        vnir135 = (float(vnir["start_nm"]), float(vnir["end_nm"]), int(vnir["count"]))
        s2_centers = tuple(float(value) for value in bands["s2_10"])
        regions_nm = tuple((float(low), float(high)) for low, high in importance["regions_nm"])
        config = Config(
            root=config_path.parent.parent,
            config_path=config_path,
            sensors=tuple(data["sensors"]),
            traits=tuple(data["traits"]),
            headline_traits=tuple(data["headline_traits"]),
            protocols=tuple(data["protocols"]),
            inner_folds=int(data["inner_folds"]),
            min_fold_r2_n=int(data["min_fold_r2_n"]),
            seed=int(data["seed"]),
            robustness=RobustnessConfig(
                preprocessings=tuple(robustness["preprocessings"]),
                traits=tuple(robustness["traits"]),
                models=tuple(robustness["models"]),
                band_plans=tuple(robustness["band_plans"]),
            ),
            targets={str(key): str(value) for key, value in targets.items()},
            date_columns={str(key): str(value) for key, value in date_columns.items()},
            files=files,
            full135_count=full135_count,
            vnir135=vnir135,
            s2_centers=s2_centers,
            regions_nm=regions_nm,
            no_skill_r2=float(verdict["no_skill_r2"]),
            useful_r2=float(verdict["useful_r2"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid config value in {config_path}: {exc}") from exc

    _validate(config)
    return config


def _validate(config: Config) -> None:
    if not {"prisma", "emit"} <= set(config.sensors):
        raise ConfigError("Both 'prisma' and 'emit' must be listed in data.sensors")
    if not set(config.headline_traits) <= set(config.traits):
        raise ConfigError("data.headline_traits must be a subset of data.traits")
    if not set(config.protocols) <= {"lofo", "lodo"} or not config.protocols:
        raise ConfigError("data.protocols must contain 'lofo' and/or 'lodo'")
    if config.inner_folds < 2:
        raise ConfigError("data.inner_folds must be at least 2")
    if set(config.targets) != set(config.traits):
        raise ConfigError("targets must define exactly the traits listed in data.traits")

    required_preprocessings = {"unsmoothed", *config.robustness.preprocessings}
    for sensor in config.sensors:
        if sensor not in config.files:
            raise ConfigError(f"No files configured for sensor '{sensor}'")
        missing = required_preprocessings - set(config.files[sensor])
        if missing:
            raise ConfigError(f"Sensor '{sensor}' is missing files for: {sorted(missing)}")

    if config.full135_count < 2:
        raise ConfigError("bands.full135 needs count > 1")
    start, end, count = config.vnir135
    if not (start < end and count > 1):
        raise ConfigError("bands.vnir135 needs start_nm < end_nm and count > 1")
    if list(config.s2_centers) != sorted(config.s2_centers):
        raise ConfigError("bands.s2_10 must be sorted by wavelength")
    regions = config.regions_nm
    if not regions or any(low >= high for low, high in regions):
        raise ConfigError("importance.regions_nm must contain increasing [low, high] pairs")
    if any(a[1] > b[0] for a, b in zip(regions, regions[1:])):
        raise ConfigError("importance.regions_nm must be sorted and non-overlapping")
    if config.no_skill_r2 >= config.useful_r2:
        raise ConfigError("verdict.no_skill_r2 must be below verdict.useful_r2")
