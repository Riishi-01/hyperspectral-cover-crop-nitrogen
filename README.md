# Hyperspectral Cover-Crop Nitrogen

*XGBoost, PLSR and Ridge on EMIT & PRISMA hyperspectral spectra — field- and date-held-out validation, wavelength interpretation, and a VNIR-only sensor stress test.*

One brightness-normalised hyperspectral pixel spectrum goes in; cover-crop tissue nitrogen, dry biomass and three supporting traits come out. The benchmark tests transfer to a new field (**LOFO**) and a new overpass date (**LODO**), then measures how much accuracy survives reduced band plans. Field, plot, species and date are never model inputs.

```mermaid
flowchart LR
  A[USGS EMIT + PRISMA CSVs] --> B[ccn prepare<br/>checksum, audit, manifest]
  B --> C[ccn evaluate<br/>LOFO/LODO nested CV]
  C --> D[ccn report<br/>tables, tests, figures]
  D --> E[ccn fit-final<br/>artifacts + artifacts.csv]
  C -. optional .-> F[robustness runs]
  F --> D
```

## Accuracy

Pooled out-of-fold metrics on the **unsmoothed** full-band models. Brackets are 95% group-bootstrap intervals. Verdicts: `no_skill` ≤ 0, `weak` (0, 0.5), `useful` ≥ 0.5.

| Sensor / validation | Trait | Model | R² [95% CI] | RMSE | Verdict |
|---|---|---|---:|---:|---|
| PRISMA LOFO | Tissue nitrogen | `ridge_bands` | 0.422 [0.309, 0.505] | 0.615 % DM | `weak` |
| PRISMA LODO | Tissue nitrogen | `xgb_pca` | −0.012 [−0.428, 0.179] | 0.814 % DM | `no_skill` |
| PRISMA LOFO | Dry biomass | `ridge_bands` | 0.802 [0.685, 0.859] | 842 kg/ha | `useful` |
| PRISMA LODO | Dry biomass | `plsr` | 0.750 [0.271, 0.795] | 946 kg/ha | `useful` |
| EMIT LOFO | Tissue nitrogen | `plsr` | 0.600 [0.101, 0.777] | 0.638 % DM | `useful` |
| EMIT LODO | Tissue nitrogen | `xgb_pca` | 0.013 [−1.602, 0.028] | 1.002 % DM | `weak` |

**Takeaways**

- **Biomass transfers better than tissue nitrogen.** PRISMA biomass stays useful across both fields and dates; nitrogen is weak across fields and loses skill across dates. EMIT (90 samples, 4 dates) is small-sample corroboration, not a sensor ranking.
- **Spectral range matters more than band density.** Reducing full spectra to 135 evenly spaced bands changes PRISMA LOFO R² little (nitrogen 0.422 → 0.435; biomass 0.802 → 0.801). Removing SWIR at fixed 135 bands lowers R² for linear and tree-on-bands models. No band plan rescues nitrogen under LODO.
- **Supporting traits are mixed.** PRISMA LOFO NSC (0.582) and holocellulose (0.554) are useful at full band but drop under VNIR-only/Sentinel-2 plans and LODO; lignin shows no useful skill.
- **Fold spread is large.** Pooled R² hides unstable small folds (some fields have 1–2 samples). Bootstrap intervals are wide and conditional on saved predictions.

## Implementation

- **Validation:** nested grouped cross-validation. LOFO holds out a canonical field; LODO holds out an overpass date. Inner tuning uses deterministic grouped folds on the same unit; all scaling, PCA and hyperparameters are fitted inside training folds.
- **Models:** `plsr` (1–12 components), `ridge_bands`, `ridge_indices` (7 VNIR indices), `xgb_bands` and `xgb_pca` (10/20 components), with fixed small grids in `src/ccn/models.py`.
- **Band plans:** `full` native bands; `full135` 135 evenly spaced bands across the sensor range; `vnir135` 135 bands from 472–890 nm; `s2_10` ten Sentinel-2-like wavelengths. Reduced plans are linear resamplings, not real sensor imagery.
- **Uncertainty:** 2000-draw grouped bootstrap for R²/RMSE intervals and paired band-plan differences, plus fold-label-swap permutation tests. Predictions are clipped only at zero.
- **Outputs:** tidy tables, figures, `fact_pack.json`, and sensor-specific fitted artifacts storing wavelengths, feature schema, estimator, package versions and manifest hash.

## Data

USGS release [10.5066/P1NTVUN5](https://doi.org/10.5066/P1NTVUN5) (CC0 1.0), supporting Jennewein et al. (2026), *Remote Sensing of Environment*, [10.1016/j.rse.2026.115759](https://doi.org/10.1016/j.rse.2026.115759). Only the unsmoothed brightness-normalised files feed the headline results.

| | PRISMA | EMIT |
|---|---|---|
| Samples | 442 | 90 |
| Bands (nm) | 230 (407–2497) | 285 (381–2493) |
| Fields / dates | 37 / 13 | 19 / 4 |

`ccn prepare` downloads, checksums, audits and canonicalises field labels. `data/sample_manifest.csv` fixes sample keys and groups; `data/audit.json` records checksums, counts and merged labels.

## Reproduce

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

ccn prepare                        # download, checksum, audit, manifest
ccn evaluate --jobs 6              # primary benchmark (resumable)
ccn evaluate --robustness --jobs 6 # smoothed / continuum-removed checks
ccn report                         # tables, tests, fact_pack.json, figures
ccn fit-final --jobs 6             # fitted artifacts; writes artifacts.csv
```

Tests and lint need no USGS data: `pytest` and `ruff check src tests`. `ccn evaluate --smoke` runs three PRISMA nitrogen LOFO folds as an install check. A full four-plan run takes roughly 45 minutes on eight CPU cores.

Example artifact use:

```python
from ccn.artifacts import load_artifact, predict_artifact
from ccn.data import Spectra

artifact = load_artifact("artifacts/prisma/s2_10/nitrogen/plsr.joblib")
spectra = Spectra(values=reflectance_rows, wavelengths_nm=source_wavelengths_nm)
nitrogen_pct = predict_artifact(artifact, spectra)
```

Supply spectra at native sensor wavelengths; reduced plans are resampled inside the artifact.

## Project layout

```text
configs/benchmark.toml   targets, band plans, regions, verdict thresholds
data/                    manifest + audit (tracked); raw USGS CSVs (ignored)
src/ccn/                 prepare, data, splits, band plans, models, evaluation,
                         metrics, importance, uncertainty, figures, artifacts
tests/                   synthetic tests for data, folds, models, evaluation
results/                 tracked tables, figures, fact_pack.json; runs/ ignored
artifacts/               fitted models (ignored); manifest tracked as artifacts.csv
docs/report.md           full method, results, limitations and verdict
```

## Limitations

- Band plans are idealised linear resamplings; no real Sentinel-2 or commercial VNIR imagery, sensor response functions or causal absorption claims are validated.
- EMIT LODO has four date folds; sensor comparisons are descriptive because sample sizes, years and field composition differ.
- Some held-out folds are tiny, so fold R² is undefined or unstable; pooled metrics are the headline.
- Bootstrap intervals resample saved outer folds, not refits; paired p-values are uncorrected for multiplicity.
- PLSR is a reimplementation, not an exact reproduction of the published cross-validation. This is tissue nitrogen, not soil nitrogen or a nitrogen-credit/yield claim.

## Citation and license

Jennewein, J., Hively, W.D., Lamb, B.T., Nicolette, J., and Mirsky, S., 2026, *Spaceborne hyperspectral imaging data from EMIT and PRISMA sensors supporting cover crop trait characterization in Maryland, United States, 2022–2025*: U.S. Geological Survey data release, https://doi.org/10.5066/P1NTVUN5.

Jennewein, J.S., Hively, W.D., Lamb, B.T., Reberg-Horton, S., and Mirsky, S.B., 2026, *Hyperspectral remote sensing of cover crop traits for decision support in precision nitrogen management*: Remote Sensing of Environment, v. 349, 115759, https://doi.org/10.1016/j.rse.2026.115759.

USGS data: CC0 1.0. Project code: [MIT License](LICENSE).
