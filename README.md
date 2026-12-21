# Hyperspectral Cover-Crop Nitrogen

*XGBoost, PLSR and Ridge on EMIT & PRISMA hyperspectral spectra — field- and date-held-out validation, wavelength interpretation, and a VNIR-only sensor stress test.*

One brightness-normalised hyperspectral pixel spectrum goes in; cover-crop tissue nitrogen, dry biomass and three supporting composition traits come out. The benchmark asks two harder questions: does a model transfer to a new field and to a new satellite overpass, and how much accuracy survives when the spectrum is reduced to a full-range 135-band control, a 135-band VNIR-only plan or a 10-band Sentinel-2 view?

The pipeline uses only the spectrum. Field, plot, species and date are never model inputs.

```mermaid
flowchart LR
  A[USGS EMIT + PRISMA CSVs] --> B[ccn prepare<br/>checksum, audit, manifest]
  B --> C[ccn evaluate<br/>LOFO/LODO nested CV<br/>checkpoints: results/runs]
  C --> D[ccn report<br/>tables, tests, fact_pack, figures]
  D --> E[ccn fit-final<br/>fitted artifacts + artifacts.csv]
  C -. optional .-> F[robustness runs<br/>smoothed / continuum-removed]
  F --> D
```

## Headline findings

All scores below are pooled out-of-fold metrics on the **unsmoothed** primary files. Verdicts use the fixed reporting thresholds (`no_skill` ≤ 0, `weak` (0, 0.5), `useful` ≥ 0.5) and are descriptive, not operational claims. Brackets are 95% group-bootstrap intervals from `results/tables/metric_uncertainty.csv`.

| Sensor / validation | Trait | Best model (full band) | Pooled R² [95% CI] | RMSE | Verdict |
|---|---|---|---:|---:|---|
| PRISMA LOFO | Tissue nitrogen | `ridge_bands` | 0.422 [0.309, 0.505] | 0.615 % DM | `weak` |
| PRISMA LODO | Tissue nitrogen | `xgb_pca` | −0.012 [−0.428, 0.179] | 0.814 % DM | `no_skill` |
| PRISMA LOFO | Dry biomass | `ridge_bands` | 0.802 [0.685, 0.859] | 842 kg/ha | `useful` |
| PRISMA LODO | Dry biomass | `plsr` | 0.750 [0.271, 0.795] | 946 kg/ha | `useful` |
| EMIT LOFO | Tissue nitrogen | `plsr` | 0.600 [0.101, 0.777] | 0.638 % DM | `useful` |
| EMIT LODO | Tissue nitrogen | `xgb_pca` | 0.013 [−1.602, 0.028] | 1.002 % DM | `weak` |

- **Biomass transfers better than tissue nitrogen.** PRISMA biomass stays `useful` under both held-out-field and held-out-date validation. PRISMA nitrogen is `weak` across fields and collapses to `no_skill` across dates in the full-band benchmark; even the best reduced-plan LODO score is only 0.130 (`weak`, CI spans zero).
- **The full-range 135-band control shows that band density is not the main source of the LOFO loss; VNIR-only reduction is.** PRISMA LOFO full → `full135` changes linear-model pooled R² little (nitrogen `ridge_bands` 0.422 → 0.435, paired Δ +0.014, p=0.302; biomass `plsr` 0.802 → 0.801, Δ −0.001, p=0.611). Holding 135 bands fixed and removing SWIR (`full135` → `vnir135`) lowers pooled R² for PRISMA LOFO linear/tree-on-bands models: nitrogen `ridge_bands` Δ −0.122 (p=0.048), `xgb_bands` Δ −0.215 (p<0.001); biomass `plsr` Δ −0.088 (p=0.001), `ridge_bands` Δ −0.078 (p<0.001), `xgb_bands` Δ −0.146 (p=0.001). The PCA-tree model is the exception (Δ +0.007 nitrogen, +0.047 biomass; both p≥0.31), and these are idealised resamplings, not causal or real-sensor evidence. Under LODO, no plan rescues nitrogen.
- **EMIT is small-sample corroboration, not a sensor ranking.** Its 90 samples over 4 dates give `useful` LOFO nitrogen and biomass (R² 0.600 and 0.747 full-band; 0.624 and 0.738 `full135`) but only four date folds; EMIT LODO nitrogen is weak/no skill and intervals are very wide (full-band R² 0.013, CI −1.602 to 0.028; biomass 0.576, CI −0.514 to 0.790). It should not carry a cross-date conclusion.
- **Supporting traits are mixed.** PRISMA LOFO full-range NSC (R² 0.582 full, 0.588 `full135`, `xgb_pca`) and holocellulose (R² 0.554 full, 0.530 `full135`, `xgb_pca`) are `useful`, but drop to `weak` under VNIR-only/Sentinel-2 plans and LODO. Lignin shows no useful skill on either sensor (PRISMA LOFO R² 0.102; EMIT LOFO negative).
- **Pooled R² hides large fold-to-fold instability.** For example PRISMA LOFO nitrogen full-band `ridge_bands` has pooled R² 0.422 but mean held-out-field R² −0.35 ± 1.48; PRISMA LOFO biomass has pooled R² 0.802 but mean fold R² −0.80 ± 4.49. Only 15 of 37 PRISMA field folds have a defined fold R² (at least five samples and nonzero target variance). The bootstrap intervals are wide, especially under LODO; they resample whole outer folds conditional on fitted predictions and do not capture refitting uncertainty.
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
  - `full`: native sensor bands (230 PRISMA, 285 EMIT).
  - `full135`: 135 evenly spaced wavelengths across each sensor's full native range (about 407–2497 nm PRISMA, 381–2493 nm EMIT), linearly interpolated. This is the control for band density: `full` vs `full135` keeps spectral range but lowers density, while `full135` vs `vnir135` holds 135 bands fixed and removes everything above 890 nm.
  - `vnir135`: 135 evenly spaced wavelengths from 472 to 890 nm inclusive, linearly interpolated.
  - `s2_10`: linear interpolation at 490, 560, 665, 705, 740, 783, 842, 865, 1610 and 2190 nm.
  - These are idealised spectral samplings, not real sensor imagery or sensor response functions. Sentinel-2 includes two SWIR bands, so it is not a pure VNIR comparison.
- **Indices:** NDVI, GNDVI, NDRE, CIgreen, CIredge, MCARI and OSAVI at 560/665/705/842 nm. All plans can compute them, so `ridge_indices` is a low-dimensional reference rather than a test of spectral density.
- **Metrics:** pooled out-of-fold R², RMSE, MAE and bias (predicted minus measured) headline each table. Mean and SD across held-out folds are reported alongside. Fold R² is blank for folds smaller than five samples or with no target variance. Predictions are clipped only at zero.
- **Uncertainty and paired tests:** `metric_uncertainty.csv` gives 95% group-bootstrap intervals for pooled R² and RMSE, resampling whole outer folds with replacement (2000 draws, seeded from the config). `bandplan_paired_tests.csv` covers every plan pair, including the direct `full135` vs `vnir135` spectral-range contrast, with paired group-bootstrap CIs and two-sided fold-label-swap permutation p-values (2000 draws). Intervals are conditional on the saved out-of-fold predictions, not refits; p-values are uncorrected for multiplicity and coarse for EMIT LODO's four folds.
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
| Full vs full-range control vs VNIR135 vs Sentinel-2 accuracy | [`fig04_band_plan_accuracy.png`](results/figures/fig04_band_plan_accuracy.png) |

Result files:

- `main_nitrogen_biomass.csv`: every model × protocol × band plan × sensor for the two headline traits.
- `secondary_traits.csv`: NSC, holocellulose and lignin.
- `robustness.csv`: smoothed and continuum-removed checks.
- `fold_metrics.csv`: every held-out fold.
- `bandplan_deltas.csv`: paired difference from the full-band result on the same rows and folds.
- `metric_uncertainty.csv`: 95% group-bootstrap intervals for pooled R² and RMSE.
- `bandplan_paired_tests.csv`: pairwise band-plan bootstrap CIs and fold-swap permutation tests, including `full135` vs `vnir135`.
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
ccn report                         # tables, bootstrap/paired tests, fact_pack.json and figures
ccn fit-final --jobs 6             # final artifacts; writes results/tables/artifacts.csv
```

Tests and lint do not need the USGS data:

```bash
pytest
ruff check src tests
```

`ccn evaluate --smoke` runs three LOFO folds for PRISMA nitrogen into `results/runs/smoke/` and is a quick installation check. A full four-plan run on eight CPU cores takes roughly 45 minutes; completed combinations are checkpointed under `results/runs/main/`. A checkpoint is reused only when its configuration, manifest and requested model/band-plan signature still match. `ccn report` refuses stale checkpoints and also runs the grouped bootstrap and pairwise band-plan tests.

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

Each artifact stores its accepted band-plan wavelengths, input kind (bands or indices), feature names, scaler/PCA (inside the fitted pipeline), estimator, training count, selected parameters, package versions and manifest hash. For `full` artifacts, supply spectra at the native sensor bands. For `full135`, `vnir135` and `s2_10`, supply the native spectrum and the artifact resamples it internally. Artifacts are sensor-specific fits even where two sensors share a band-plan schema (`vnir135` and `s2_10`); `full135` wavelengths follow each sensor's native range.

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
  uncertainty.py         grouped bootstrap intervals and paired band-plan tests
  figures.py             four figures from saved tables
  artifacts.py           final refits, schema validation, prediction
tests/                   synthetic tests for data, folds, models and evaluation
results/                 tracked tables, figures and fact_pack.json
artifacts/               fitted models (ignored; manifest is tracked)
docs/report.md           method, results, limitations and verdict
```

## Limitations

- **Band-plan effects are interpreted cautiously.** The `full135` control separates spectral range from band count at 135 bands, but it is an idealised linear resampling at one density level and cannot validate sensor response functions, real Sentinel-2 imagery, or causal absorption mechanisms. Sentinel-2 uses ten bands including two SWIR bands, so it is not a pure VNIR plan.
- **Sensor comparisons are descriptive.** EMIT and PRISMA differ in sample size (90 vs 442), years, dates and field composition. Neither a pooled model nor a sensor ranking is claimed.
- **EMIT LODO is small.** Four date folds cannot support a strong cross-date conclusion on their own.
- **Small held-out folds.** Some fields contain one or two samples, so fold-level R² is undefined or unstable. Pooled out-of-fold metrics are the headline; fold spread and bootstrap intervals show the instability.
- **Uncertainty is conditional and uncorrected.** Bootstrap intervals resample whole outer folds conditional on the saved out-of-fold predictions, not refits; paired p-values are uncorrected for multiplicity and coarse for EMIT LODO's four folds.
- **PLSR numbers are not the published numbers.** Models, tuning and folds are reimplemented for a common benchmark. They do not reproduce the original paper's cross-validation exactly.
- **No real Sentinel-2 or commercial VNIR imagery is validated.** The reduced plans are resampled from EMIT and PRISMA spectra using ideal linear interpolation.
- **Importance is associative.** Correlated bands split VIP and gain; region shares can shift with model and fold composition and do not prove a nitrogen absorption mechanism.
- **Local scope only.** This is not soil nitrogen, a nitrogen-credit map, a yield claim, species classification or an operational deployment.

## Citation and license

Jennewein, J., Hively, W.D., Lamb, B.T., Nicolette, J., and Mirsky, S., 2026, Spaceborne hyperspectral imaging data from EMIT and PRISMA sensors supporting cover crop trait characterization in Maryland, United States, 2022–2025: U.S. Geological Survey data release, https://doi.org/10.5066/P1NTVUN5.

Jennewein, J.S., Hively, W.D., Lamb, B.T., Reberg-Horton, S., and Mirsky, S.B., 2026, Hyperspectral remote sensing of cover crop traits for decision support in precision nitrogen management: Remote Sensing of Environment, v. 349, 115759, https://doi.org/10.1016/j.rse.2026.115759.

The USGS data release is CC0 1.0. Project code is released under the [MIT License](LICENSE).
