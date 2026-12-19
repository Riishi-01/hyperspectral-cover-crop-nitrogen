# Cover-Crop Nitrogen from Space: XGBoost, PLSR and Ridge on EMIT & PRISMA Hyperspectral Spectra

*Field- and date-held-out validation, wavelength interpretation, and a VNIR-only sensor stress test.*

One brightness-normalised hyperspectral pixel spectrum goes in; cover-crop tissue nitrogen, dry biomass and three supporting composition traits come out. The benchmark asks two harder questions: does a model transfer to a new field and to a new satellite overpass, and how much accuracy survives when the spectrum is reduced to a 135-band VNIR-only plan or a 10-band Sentinel-2 view?

The pipeline uses only the spectrum. Field, plot, species and date are never model inputs.

## Headline findings

All scores below are pooled out-of-fold metrics on the **unsmoothed** primary files. Verdicts use the fixed reporting thresholds (`no_skill` ≤ 0, `weak` (0, 0.5), `useful` ≥ 0.5) and are descriptive, not operational claims.

| Sensor / validation | Trait | Best model (full band) | Pooled R² | RMSE | Verdict |
|---|---|---|---:|---:|---|
| PRISMA LOFO | Tissue nitrogen | `ridge_bands` | 0.422 | 0.615 % DM | `weak` |
| PRISMA LODO | Tissue nitrogen | `xgb_pca` | −0.012 | 0.814 % DM | `no_skill` |
| PRISMA LOFO | Dry biomass | `ridge_bands` | 0.802 | 842 kg/ha | `useful` |
| PRISMA LODO | Dry biomass | `plsr` | 0.750 | 946 kg/ha | `useful` |
| EMIT LOFO | Tissue nitrogen | `plsr` | 0.600 | 0.638 % DM | `useful` |
| EMIT LODO | Tissue nitrogen | `xgb_pca` | 0.013 | 1.002 % DM | `weak` |

- **Biomass transfers better than tissue nitrogen.** PRISMA biomass stays `useful` under both held-out-field and held-out-date validation. PRISMA nitrogen is `weak` across fields and collapses to `no_skill` across dates in the full-band benchmark; reduced plans reach only R² 0.127–0.130 under LODO.
- **Reduced plans preserve much of the pooled LOFO ranking signal but do not rescue cross-date nitrogen or prove a spectral cause.** PRISMA LOFO best pooled R² falls from 0.422 to 0.372–0.373 for nitrogen and from 0.802 to 0.735–0.754 for biomass. The reduced inputs are idealised linear resamplings of EMIT/PRISMA spectra; no real Sentinel-2 or commercial VNIR imagery was validated.
- **EMIT is small-sample corroboration, not a sensor ranking.** Its 90 samples over 4 dates give `useful` LOFO nitrogen and biomass (R² 0.600 and 0.747 full-band) but only four date folds; EMIT LODO nitrogen is `weak` (R² 0.013 full-band; reduced plans negative) and should not carry a cross-date conclusion.
- **Supporting traits are mixed.** PRISMA LOFO full-band NSC (R² 0.582, `xgb_pca`) and holocellulose (R² 0.554, `xgb_pca`) are `useful`, but drop to `weak` under reduced plans and LODO. Lignin shows no useful skill on either sensor (PRISMA LOFO R² 0.102; EMIT LOFO negative).
- **Pooled R² hides large fold-to-fold instability.** For example PRISMA LOFO nitrogen full-band `ridge_bands` has pooled R² 0.422 but mean held-out-field R² −0.35 ± 1.48; PRISMA LOFO biomass has pooled R² 0.802 but mean fold R² −0.80 ± 4.49. Only 15 of 37 PRISMA field folds have a defined fold R² (at least five samples and nonzero target variance). Cross-field and cross-date transfer is much less reliable than pooled numbers alone suggest.
- **Robustness checks do not change the story.** Smoothing gives nearly identical full-band scores. Continuum removal (413 PRISMA rows / 83 EMIT rows after dropping rows with missing spectra) is mixed and lower for biomass; EMIT nitrogen drops sharply after row loss, confirming its small-sample fragility. See `docs/report.md` and `results/tables/robustness.csv`.

## What is predicted

| Trait | Column | Unit | Role |
|---|---|---|---|
| Tissue nitrogen | `nitrogen_pct` | % of dry matter | Primary |
| Dry aboveground biomass | `biomass_kg_ha` | kg/ha | Companion |
| Non-structural carbohydrates | `nsc_pct` | % of dry matter | Supporting |
| Holocellulose | `holocellulose_pct` | % of dry matter | Supporting |
| Lignin | `lignin_pct` | % of dry matter | Supporting |

## Data

Source: USGS data release [10.5066/P1NTVUN5](https://doi.org/10.5066/P1NTVUN5), *Spaceborne hyperspectral imaging data from EMIT and PRISMA sensors supporting cover crop trait characterization in Maryland, United States, 2022–2025*, CC0 1.0. It supports Jennewein et al. (2026), *Remote Sensing of Environment*, [10.1016/j.rse.2026.115759](https://doi.org/10.1016/j.rse.2026.115759).

Only the **unsmoothed brightness-normalised** files feed the headline results.

| | PRISMA | EMIT |
|---|---|---|
| Primary samples | 442 | 90 |
| Bands (nm) | 230 (407–2497) | 285 (381–2493) |
| Canonical fields | 37 | 19 |
| Overpass dates | 13 | 4 |
| Period | Feb 2022 – Apr 2024 | Feb 2024 – Apr 2025 |

Data rules implemented in `src/ccn/data.py` and checked by `ccn prepare`:

- Field labels are canonicalised by removing spaces, `-` and `_` and upper-casing. This merges EMIT `2-32C` and `2_32C` into field `232C`, and aligns variants such as `2-32A` / `2_32A` / `232A`. EMIT therefore has 19 field folds from 20 raw labels; PRISMA has 37.
- All date columns are parsed as US `M/D/YYYY`. Missing planting/termination dates are allowed and never used as model inputs.
- PRISMA NSC has 116 missing values, so NSC models use 326 samples. Two PRISMA dates have no NSC samples, so NSC LODO has 11 folds.
- `nsc` is the only target allowed to be missing. Duplicate field/plot/date rows and non-finite primary spectra abort the run.
- The released continuum-removed files have isolated missing edge bands. Those rows (27 PRISMA, 7 EMIT) are dropped for the continuum-removed robustness check only; they are logged and recorded in `data/audit.json`. Smoothed and unsmoothed files are complete.

`data/sample_manifest.csv` is the fixed sample key/group manifest. `data/audit.json` records checksums, counts, dates, target ranges and merged labels.

## Evaluation design

- **LOFO** holds out every row of one canonical field.
- **LODO** holds out every row of one overpass date. EMIT has only four date folds and is treated as indicative evidence; PRISMA carries the main cross-date evidence.
- **Inner tuning** uses deterministic grouped folds on the same unit. Every scaler, PCA, component count and hyperparameter is fitted inside the outer training rows. Nothing is tuned or scaled outside a training fold.
- **Models** (small fixed grids in `src/ccn/models.py`):

| ID | Input | Estimator |
|---|---|---|
| `plsr` | All plan bands | PLSR with 1–12 components |
| `ridge_bands` | All plan bands | StandardScaler + Ridge |
| `ridge_indices` | 7 VNIR indices | StandardScaler + Ridge |
| `xgb_bands` | All plan bands | XGBoost, depth 2–3, 300/600 trees, learning rate 0.05 |
| `xgb_pca` | PCA scores from plan bands | StandardScaler + PCA (10/20) + XGBoost |

  PLSR is kept as the published baseline; our tuning and folds are not an exact reproduction of the paper's cross-validation.
- **Band plans** (`src/ccn/bandplans.py`):
  - `full`: native sensor bands.
  - `vnir135`: 135 evenly spaced wavelengths from 472 to 890 nm inclusive, linearly interpolated from the real spectrum.
  - `s2_10`: linear interpolation at 490, 560, 665, 705, 740, 783, 842, 865, 1610 and 2190 nm.
  - These are idealised spectral samplings, not real sensor imagery or sensor response functions. Sentinel-2 includes two SWIR bands, so it is not a pure VNIR comparison.
- **Indices:** NDVI, GNDVI, NDRE, CIgreen, CIredge, MCARI and OSAVI at 560/665/705/842 nm. All three plans can compute them, so `ridge_indices` is a low-dimensional reference rather than a test of spectral density.
- **Metrics:** pooled out-of-fold R², RMSE, MAE and bias (predicted minus measured) headline each table. Mean and SD across held-out folds are reported alongside. Fold R² is blank for folds smaller than five samples or with no target variance. Predictions are clipped only at zero.
- **Verdict labels:** descriptive, fixed before results: `no_skill` when pooled R² ≤ 0, `weak` when 0 < R² < 0.5, `useful` when R² ≥ 0.5. They are reporting conventions, not target thresholds.
- **Importance:** PLS VIP² and XGBoost gain from full-band models. Importances are computed on each outer training fit, converted to shares of fixed wavelength regions, and summarised across folds. They describe association, not causal absorption features.

Robustness checks repeat the full-band models on the smoothed and continuum-removed files for nitrogen and biomass only (PLSR, Ridge bands, XGBoost bands). They never replace primary results.

## Results

See [`results/tables/`](results/tables/) for the tidy tables, [`results/fact_pack.json`](results/fact_pack.json) for generated headline numbers, and [`docs/report.md`](docs/report.md) for the full discussion and verdict.

| Figure | File |
|---|---|
| Measured vs predicted, full-band PLSR | [`fig01_measured_vs_predicted.png`](results/figures/fig01_measured_vs_predicted.png) |
| LOFO vs LODO transfer | [`fig02_lofo_vs_lodo.png`](results/figures/fig02_lofo_vs_lodo.png) |
| Wavelength importance by region | [`fig03_wavelength_importance.png`](results/figures/fig03_wavelength_importance.png) |
| Full vs VNIR135 vs Sentinel-2 accuracy | [`fig04_band_plan_accuracy.png`](results/figures/fig04_band_plan_accuracy.png) |

Result files:

- `main_nitrogen_biomass.csv`: every model × protocol × band plan × sensor for the two headline traits.
- `secondary_traits.csv`: NSC, holocellulose and lignin.
- `robustness.csv`: smoothed and continuum-removed checks.
- `fold_metrics.csv`: every held-out fold.
- `bandplan_deltas.csv`: paired difference from the full-band result on the same rows and folds.
- `importance_by_region.csv`: fold mean and SD of VIP²/gain shares.
- `predictions.csv.gz`: out-of-fold predictions behind the figures.
- `artifacts.csv`: final artifact paths, schemas, selected parameters and SHA-256 hashes.

## Reproduce

Requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

ccn prepare                        # download, checksum, audit and write manifest
ccn evaluate --jobs 6              # primary benchmark; resumable
ccn evaluate --robustness --jobs 6 # optional smoothed / continuum-removed checks
ccn report                         # tables, fact_pack.json and figures
ccn fit-final --jobs 6             # final artifacts; writes results/tables/artifacts.csv
```

Tests and lint do not need the USGS data:

```bash
pytest
ruff check src tests
```

`ccn evaluate --smoke` runs three LOFO folds for PRISMA nitrogen into `results/runs/smoke/` and is a quick installation check. A full run on eight CPU cores takes roughly half an hour; completed combinations are checkpointed under `results/runs/main/`. A checkpoint is reused only when its configuration, manifest and requested model/band-plan signature still match. `ccn report` refuses stale checkpoints.

## Using a fitted artifact

```python
import numpy as np
from ccn.artifacts import load_artifact, predict_artifact
from ccn.data import Spectra

artifact = load_artifact("artifacts/prisma/s2_10/nitrogen/plsr.joblib")
# One or more brightness-normalised spectra at the source sensor wavelengths.
spectra = Spectra(
    values=np.asarray(reflectance_rows, dtype=float),   # shape: n_samples x n_source_bands
    wavelengths_nm=np.asarray(source_wavelengths_nm),   # strictly increasing
)
nitrogen_pct = predict_artifact(artifact, spectra)
```

Each artifact stores its accepted band-plan wavelengths, input kind (bands or indices), feature names, scaler/PCA (inside the fitted pipeline), estimator, training count, selected parameters, package versions and manifest hash. For `full` artifacts, supply spectra at the native sensor bands. For `vnir135` and `s2_10`, supply the native spectrum and the artifact resamples it internally. Artifacts are sensor-specific fits even where two sensors share a band-plan schema.

## Project layout

```text
configs/benchmark.toml   targets, dates, band plans, regions, verdict thresholds
data/raw/                downloaded USGS CSVs (ignored)
data/sample_manifest.csv fixed sample keys and groups
data/audit.json          checksums, counts, label and target audit
src/ccn/
  cli.py                 prepare | evaluate | report | fit-final
  config.py              TOML loading and validation
  data.py                loading, canonicalisation, audit, manifest
  splits.py              LOFO/LODO outer and grouped inner folds
  bandplans.py           resampling, feature matrices, seven indices
  models.py              pipelines and parameter grids
  evaluation.py          nested CV, checkpointing, resume
  metrics.py             pooled and fold metrics
  importance.py          PLS VIP² and XGBoost gain by region
  results.py             tables and fact_pack.json
  figures.py             four figures from saved tables
  artifacts.py           final refits, schema validation, prediction
tests/                   synthetic tests for data, folds, models and evaluation
results/                 tracked tables, figures and fact_pack.json
artifacts/               fitted models (ignored; manifest is tracked)
docs/report.md           method, results, limitations and verdict
```

## Limitations

- **Band-plan attribution is not causal.** Full → VNIR135 removes SWIR bands *and* reduces band density at the same time. Sentinel-2 uses ten bands including two SWIR bands. No control plan isolates spectral range from band count.
- **Sensor comparisons are descriptive.** EMIT and PRISMA differ in sample size (90 vs 442), years, dates and field composition. Neither a pooled model nor a sensor ranking is claimed.
- **EMIT LODO is small.** Four date folds cannot support a strong cross-date conclusion on their own.
- **Small held-out folds.** Some fields contain one or two samples, so fold-level R² is undefined or unstable. Pooled out-of-fold metrics are the headline; fold spread shows the instability.
- **PLSR numbers are not the published numbers.** Models, tuning and folds are reimplemented for a common benchmark. They do not reproduce the original paper's cross-validation exactly.
- **No real Sentinel-2 or commercial VNIR imagery is validated.** The reduced plans are resampled from EMIT and PRISMA spectra using ideal linear interpolation.
- **Importance is associative.** Correlated bands split VIP and gain; region shares can shift with model and fold composition and do not prove a nitrogen absorption mechanism.
- **Local scope only.** This is not soil nitrogen, a nitrogen-credit map, a yield claim, species classification or an operational deployment.

## Citation

Jennewein, J., Hively, W.D., Lamb, B.T., Nicolette, J., and Mirsky, S., 2026, Spaceborne hyperspectral imaging data from EMIT and PRISMA sensors supporting cover crop trait characterization in Maryland, United States, 2022–2025: U.S. Geological Survey data release, https://doi.org/10.5066/P1NTVUN5.

Jennewein, J.S., Hively, W.D., Lamb, B.T., Reberg-Horton, S., and Mirsky, S.B., 2026, Hyperspectral remote sensing of cover crop traits for decision support in precision nitrogen management: Remote Sensing of Environment, v. 349, 115759, https://doi.org/10.1016/j.rse.2026.115759.
