# Cover-Crop Nitrogen from Space: XGBoost, PLSR and Ridge on EMIT & PRISMA Hyperspectral Spectra

*Field- and date-held-out validation, wavelength interpretation, and a VNIR-only sensor stress test.*

## Executive summary

This benchmark asks whether one brightness-normalised hyperspectral pixel spectrum can predict cover-crop tissue nitrogen and dry biomass on an unseen field or satellite overpass, and how much pooled accuracy survives spectral reduction. The primary evidence is PRISMA (442 samples, 37 canonical fields, 13 overpass dates); EMIT (90 samples, 19 fields, 4 dates) is small-sample corroboration only. No field, species, date or spatial metadata enters the models.

**Headline:** dry biomass transfers much better than tissue nitrogen. Under PRISMA leave-one-field-out (LOFO), full-band biomass reaches pooled out-of-fold R² 0.802 (RMSE 841.7 kg/ha, `useful`), while nitrogen reaches only 0.422 (RMSE 0.615 % DM, `weak`). Under leave-one-date-out (LODO), biomass remains `useful` (full-band R² 0.750, RMSE 946.2 kg/ha), but nitrogen collapses to `no_skill` (full-band R² −0.012; reduced plans ≤ 0.130). EMIT LOFO suggests useful nitrogen (0.600) and biomass (0.747) signal in its small sample, but EMIT LODO has only four date folds and is not a cross-date result to rely on.

Two caveats frame every number. First, **pooled R² and fold-level R² disagree sharply**: mean held-out-field R² is negative for the main PRISMA models because many fields are tiny or span a narrow target range, and predictions from a model fitted without that field vary substantially across folds. The pooled score is dominated by larger folds; fold mean/SDs expose that instability. Second, **the reduced band plans are idealised resamplings**, not real Sentinel-2 or commercial VNIR imagery, and the VNIR-only plan changes spectral range and band density together, so no causal wavelength or sensor claim is made. Lignin has no useful skill; NSC and holocellulose are useful only in PRISMA LOFO full-band fits and weaken under reduction or held-out dates. Robustness checks on smoothed and continuum-removed files broadly preserve the pattern, with lower accuracy and row loss in continuum-removed data.

## 1. Question

Can a single brightness-normalised spaceborne hyperspectral pixel spectrum estimate cover-crop tissue nitrogen and dry biomass on a field or satellite overpass the model has never seen? How much of that accuracy depends on full-range, densely sampled spectra when the same information is reduced to a 135-band VNIR-only plan or ten Sentinel-2 band centres?

The project reports a benchmark, not an operational product. Its success criterion is a defensible verdict on where predictions hold and where they collapse.

## 2. Data

The data come from the USGS data release *Spaceborne hyperspectral imaging data from EMIT and PRISMA sensors supporting cover crop trait characterization in Maryland, United States, 2022–2025* (DOI [10.5066/P1NTVUN5](https://doi.org/10.5066/P1NTVUN5), CC0 1.0), which supports Jennewein et al. (2026, *Remote Sensing of Environment* 349, 115759). Each row is one geolocated cover-crop plot sample with laboratory traits and a brightness-normalised pixel spectrum. No coordinates, imagery or auxiliary spatial data are used here.

| | PRISMA | EMIT |
|---|---|---|
| Primary file | `PRISMA_cover_crops_2022-2024_unsmoothed_brightness_normalized.csv` | `EMIT_cover_crops_2024-2025_unsmoothed_brightness_normalized.csv` |
| Samples | 442 | 90 |
| Spectral columns | 230 (406.99–2497.12 nm) | 285 (381.01–2492.92 nm) |
| Fields (canonical) | 37 | 19 |
| Overpass dates | 13 | 4 |
| Locations | BARC and Delmarva | BARC and Delmarva |

Targets are used in released units: nitrogen (% dry matter, derived in the release from crude protein / 6.25), dry aboveground biomass (kg/ha), NSC, holocellulose and lignin (% dry matter). NSC is missing for 116 of 442 PRISMA samples; the other four targets are complete. The two dates with no PRISMA NSC samples (30 March 2023 and 10 May 2023) are absent from NSC LODO, which therefore has 11 folds; NSC LOFO keeps all fields that contain a measured NSC sample.

### Data audit and decisions

The audit is reproducible with `ccn prepare`; checksums, counts and label evidence are written to `data/audit.json`.

- **Field labels are not consistently punctuated.** Removing spaces, hyphens and underscores and upper-casing maps `2-32C` and `2_32C` to `232C`, and aligns `2-32A` / `2_32A` / `232A`, `2-68B` / `268B`, `ND_5` / `ND5` and `SE-14` / `SE14`. In the primary EMIT file the only merged pair is `2-32C` / `2_32C`: the two labels cover the same two sampling campaigns (14 February and 7 October 2024), matching species per campaign, and adjacent plot blocks on the second date. Treating them as separate fields would put the same field on both sides of LOFO, so EMIT has 19 fields. In the smoothed EMIT file `2-32A` and `2_32A` also merge. No unintended collisions were found.
- **Dates are US format.** Every value parses as `M/D/YYYY`; the metadata claim of DD/MM/YYYY does not match the values. Planting and termination dates contain `NA` in PRISMA and are absent from EMIT; they are parsed where present but never used as model inputs.
- **Sample keys.** A sample is identified by sensor, canonical field, plot and overpass date; no duplicate keys occur. `sample_id` also carries the original source row, and the fixed manifest preserves row-level reproducibility.
- **Primary targets and spectra are complete and finite.** Biomass and percentages pass physical-range checks. Row order and band order are never shuffled.
- **Continuum-removed files have missing spectral cells.** The released continuum-removed tables contain 330 missing PRISMA cells in 27 rows and 28 missing EMIT cells in 7 rows, mostly at blue/edge bands. Those rows are dropped for the continuum-removed robustness check only. The primary (unsmoothed) and smoothed files have no missing spectra. CR row counts are therefore 413 (PRISMA) and 83 (EMIT).

## 3. Validation and models

### Splits and tuning

- **Outer validation.** Leave-one-field-out (LOFO) removes every row of a canonical field; leave-one-date-out (LODO) removes every row of an overpass date. There are no random splits.
- **Inner tuning.** Within each outer training set, deterministic grouped folds on the same unit (up to five) select hyperparameters by RMSE. Folds are balanced by group size. For EMIT LODO an outer training set has three dates, so inner tuning uses three folds.
- **No leakage.** Scaling, PCA, component counts and every hyperparameter live inside a training fold. Feature selectors are not supervised; indices and resampling are fixed formulas. Resampling uses no target. The tests check that changing held-out targets leaves held-out predictions and selected parameters unchanged.
- **Prediction clipping.** Predictions are clipped only at the physical floor of zero; no upper limit or target transformation is applied.

EMIT has four date folds with 13–45 held-out samples. Its LODO numbers are reported for completeness but are indicative only. PRISMA has 13 date folds and 37 field folds and is the main evidence for cross-date and cross-field claims.

### Models

All five models are run for every trait and band plan:

| Model | Input features | Estimator and grid |
|---|---|---|
| `plsr` | All plan bands | PLSR, `scale=True`, components ∈ {1, 2, 3, 4, 5, 6, 8, 10, 12} (capped at band count) |
| `ridge_bands` | All plan bands | StandardScaler + Ridge, α ∈ {0.01, 0.1, 1, 10, 100, 1000, 10000} |
| `ridge_indices` | Seven VNIR indices | StandardScaler + Ridge, same α grid |
| `xgb_bands` | All plan bands | XGBoost, 300/600 trees, depth 2/3, learning rate 0.05, min child weight 5, subsample 0.8, column sample 0.5, λ = 1 |
| `xgb_pca` | PCA scores of plan bands | StandardScaler + PCA (10 or 20 components, capped) + XGBoost with the same settings |

XGBoost uses one thread per estimator; outer folds are parallelised. PLSR is the published baseline, but our grids, inner tuning and folds are a new benchmark and do not reproduce the published paper's validation numbers. The XGBoost grid is deliberately small for n ≤ 442; it is not an exhaustive AutoML search.

### Band plans and indices

- `full`: all native sensor bands (230 PRISMA, 285 EMIT).
- `vnir135`: 135 evenly spaced wavelengths from 472 to 890 nm inclusive (3.10 nm spacing), obtained by linear interpolation of the real brightness-normalised spectrum.
- `s2_10`: linear interpolation at 490, 560, 665, 705, 740, 783, 842, 865, 1610 and 2190 nm: eight VNIR plus two SWIR centres.

These are idealised spectral samplings: no instrument response functions are applied and no real Sentinel-2 or commercial VNIR imagery is used. `vnir135` changes spectral range and band density at once relative to `full`; `s2_10` is not a pure VNIR plan because it keeps two SWIR bands.

Seven indices are computed at fixed centres shared by every plan: NDVI (842, 665), GNDVI (842, 560), NDRE (842, 705), CIgreen (842/560 − 1), CIredge (842/705 − 1), MCARI and OSAVI. As they depend only on VNIR wavelengths, `ridge_indices` is nearly plan-invariant by construction and serves as a low-dimensional reference rather than another test of band density.

### Metrics, verdict labels and importance

For each sensor × protocol × trait × band plan × model, pooled out-of-fold predictions give R², RMSE, MAE and bias (predicted − measured). Fold-level RMSE, MAE, bias and R² are computed on held-out groups; R² is left blank for folds with fewer than five samples or no target variance. Tables report fold means and sample SDs alongside pooled values. Small-field folds make fold R² unstable, so pooled out-of-fold metrics are the headline and fold spread is the stability check.

Verdict labels are generated in `fact_pack.json` from thresholds fixed in `configs/benchmark.toml`:

- `no_skill`: pooled R² ≤ 0 (no better than predicting the held-out mean);
- `weak`: 0 < pooled R² < 0.5;
- `useful`: pooled R² ≥ 0.5.

These are descriptive reporting bands, not success targets. Every verdict should be read with fold spread, sample size and the full-band comparison.

Wavelength importance is restricted to full-band fits of `plsr` (VIP² shares) and `xgb_bands` (gain shares), extracted from each outer training fit. Ten fixed regions keep the VNIR boundary and atmospheric water bands visible: 380–472, 472–700, 700–750, 750–890, 890–1350, 1350–1450, 1450–1800, 1800–1950, 1950–2450 and 2450–2500 nm. Shares sum to one per fit and are averaged across folds. VIP and gain describe model use of correlated bands, not causal absorption mechanisms.

### Robustness checks

The smoothed and continuum-removed tables repeat the full-band models (`plsr`, `ridge_bands`, `xgb_bands`) for nitrogen and biomass with the same protocols and tuning rules. Smoothed PRISMA has 440 rows (two fewer than primary) and CR has 413; rows are not paired with primary sample-by-sample. These checks are supporting evidence only.

## 4. Results

### 4.1 Primary targets: PRISMA

Every row reports the best pooled out-of-fold R² among the five models within a band plan. Fold R² is the mean ± sample SD across held-out-field or held-out-date folds, with folds of fewer than five samples or zero target variance left undefined (15/37 field folds and 12/13 date folds are defined on the full data). Bias is predicted minus measured.

| Trait | Protocol | Band plan | Best model | R² | RMSE | MAE | Bias | Fold R² mean ± SD | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---|
| Nitrogen (%) | LOFO | full | `ridge_bands` | 0.422 | 0.615 | 0.507 | +0.029 | −0.35 ± 1.48 | `weak` |
| Nitrogen (%) | LOFO | vnir135 | `xgb_pca` | 0.372 | 0.641 | 0.507 | +0.070 | −0.92 ± 3.25 | `weak` |
| Nitrogen (%) | LOFO | s2_10 | `xgb_pca` | 0.373 | 0.641 | 0.501 | +0.055 | −1.20 ± 4.22 | `weak` |
| Biomass (kg/ha) | LOFO | full | `ridge_bands` | 0.802 | 842 | 596 | −1.8 | −0.80 ± 4.49 | `useful` |
| Biomass (kg/ha) | LOFO | vnir135 | `xgb_pca` | 0.735 | 974 | 702 | −25.9 | −5.58 ± 17.73 | `useful` |
| Biomass (kg/ha) | LOFO | s2_10 | `ridge_bands` | 0.754 | 940 | 677 | +14.2 | −5.56 ± 21.30 | `useful` |
| Nitrogen (%) | LODO | full | `xgb_pca` | −0.012 | 0.814 | 0.655 | +0.148 | −2.39 ± 3.36 | `no_skill` |
| Nitrogen (%) | LODO | vnir135 | `ridge_bands` | 0.127 | 0.756 | 0.595 | +0.053 | −1.96 ± 3.02 | `weak` |
| Nitrogen (%) | LODO | s2_10 | `ridge_bands` | 0.130 | 0.755 | 0.607 | +0.079 | −1.76 ± 2.57 | `weak` |
| Biomass (kg/ha) | LODO | full | `plsr` | 0.750 | 946 | 684 | −30.1 | −7.92 ± 26.10 | `useful` |
| Biomass (kg/ha) | LODO | vnir135 | `ridge_bands` | 0.666 | 1,094 | 774 | −10.8 | −7.01 ± 19.53 | `useful` |
| Biomass (kg/ha) | LODO | s2_10 | `plsr` | 0.684 | 1,064 | 765 | −48.2 | −4.95 ± 13.30 | `useful` |

**Biomass vs nitrogen.** On PRISMA, pooled biomass accuracy is `useful` under both protocols, while tissue nitrogen is `weak` across fields and `no_skill` across dates in the full-band benchmark. The reduced plans raise PRISMA LODO nitrogen from the full-band negative score to 0.127–0.130 (`weak`), but this is still well below the 0.5 `useful` threshold and is not evidence that band reduction solves cross-date transfer.

**Pooled versus fold-level scores.** The gap is large and systematic. For PRISMA LOFO nitrogen, full-band `ridge_bands` pools to R² 0.422 while the mean defined field-fold R² is −0.35 ± 1.48; for biomass, full-band `ridge_bands` pools to 0.802 while the mean fold R² is −0.80 ± 4.49. LODO makes the spread larger still. Many held-out fields contain only one or two samples, and held-out dates can shift the target distribution, so the pooled value is dominated by larger folds. The pooled score describes these held-out rows collectively; the negative fold means show that transfer to an individual new field or date is often worse than a local mean baseline.

**Model comparison.** The differences among the better full-band models are small relative to that fold variability. For PRISMA LOFO nitrogen, full-band R² values are 0.422 (`ridge_bands`), 0.414 (`xgb_pca`), 0.409 (`plsr`), 0.288 (`xgb_bands`) and 0.021 (`ridge_indices`). For LOFO biomass they are 0.802 (`ridge_bands`), 0.802 (`plsr`), 0.738 (`xgb_bands`), 0.707 (`xgb_pca`) and 0.706 (`ridge_indices`). The seven-index model is a low-dimensional reference; all plans can compute the same seven indices, so its near-invariance across plans is expected. No family is uniformly best.

![Measured versus predicted for full-band PLSR](../results/figures/fig01_measured_vs_predicted.png)

*Figure 1. Full-band PLSR measured-versus-predicted scatter for nitrogen (top) and biomass (bottom) under PRISMA and EMIT LOFO/LODO. Values match the generated predictions; the PRISMA LODO nitrogen panel is the clearest visual failure.*

### 4.2 Primary targets: EMIT

EMIT has only 90 labelled rows, 19 field folds and four date folds. Its numbers are reported for corroboration, not as a sensor ranking.

| Trait | Protocol | Band plan | Best model | R² | RMSE | MAE | Bias | Fold R² mean ± SD | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---|
| Nitrogen (%) | LOFO | full | `plsr` | 0.600 | 0.638 | 0.491 | −0.009 | −1.51 ± 3.99 | `useful` |
| Nitrogen (%) | LOFO | vnir135 | `plsr` | 0.575 | 0.657 | 0.522 | −0.076 | −1.90 ± 4.42 | `useful` |
| Nitrogen (%) | LOFO | s2_10 | `plsr` | 0.586 | 0.649 | 0.493 | −0.031 | −1.49 ± 3.24 | `useful` |
| Biomass (kg/ha) | LOFO | full | `ridge_bands` | 0.747 | 727 | 529 | +11.2 | +0.23 ± 0.75 | `useful` |
| Biomass (kg/ha) | LOFO | vnir135 | `ridge_bands` | 0.755 | 715 | 514 | +42.4 | +0.08 ± 1.29 | `useful` |
| Biomass (kg/ha) | LOFO | s2_10 | `ridge_bands` | 0.725 | 759 | 561 | +5.0 | +0.11 ± 1.13 | `useful` |
| Nitrogen (%) | LODO | full | `xgb_pca` | 0.013 | 1.002 | 0.811 | −0.047 | −4.18 ± 6.89 | `weak` |
| Nitrogen (%) | LODO | vnir135 | `xgb_pca` | −0.309 | 1.154 | 0.951 | −0.016 | −6.00 ± 8.76 | `no_skill` |
| Nitrogen (%) | LODO | s2_10 | `xgb_pca` | −0.258 | 1.131 | 0.919 | −0.132 | −6.00 ± 8.85 | `no_skill` |
| Biomass (kg/ha) | LODO | full | `ridge_indices` | 0.576 | 941 | 693 | +35.2 | −0.65 ± 1.29 | `useful` |
| Biomass (kg/ha) | LODO | vnir135 | `ridge_indices` | 0.577 | 940 | 693 | +35.3 | −0.65 ± 1.28 | `useful` |
| Biomass (kg/ha) | LODO | s2_10 | `ridge_indices` | 0.576 | 941 | 693 | +35.2 | −0.65 ± 1.29 | `useful` |

EMIT LOFO supports the existence of a pooled signal under field holdout, but even there the nitrogen fold R² is negative on average and every biomass fold has large uncertainty. EMIT LODO uses just four held-out dates; its `ridge_indices` biomass score sits on a plan-invariant seven-index model, and the full-band PLSR score is only 0.350 (not the table's best row). The four-date protocol cannot establish general cross-date nitrogen transfer.

### 4.3 Secondary traits

The table gives the best full-band pooled R² (with its model), the best reduced-plan pooled R², and the full-band verdict. Values are R²; complete RMSE, MAE, bias and fold summaries are in `results/tables/secondary_traits.csv`.

| Sensor | Protocol | Trait | Full band (model) | Full R² | VNIR135 R² | Sentinel-2 R² | Full verdict |
|---|---|---|---|---|---:|---:|---:|---|
| PRISMA | LOFO | NSC | `xgb_pca` | 0.582 | 0.362 | 0.331 | `useful` |
| PRISMA | LOFO | Holocellulose | `xgb_pca` | 0.554 | 0.418 | 0.474 | `useful` |
| PRISMA | LOFO | Lignin | `xgb_pca` | 0.102 | 0.060 | 0.057 | `weak` |
| PRISMA | LODO | NSC | `plsr` | 0.494 | 0.289 | 0.027 | `weak` |
| PRISMA | LODO | Holocellulose | `ridge_bands` | 0.332 | 0.239 | 0.255 | `weak` |
| PRISMA | LODO | Lignin | `ridge_bands` | 0.114 | 0.026 | −0.095 | `weak` |
| EMIT | LOFO | NSC | `ridge_bands` | 0.714 | 0.739 | 0.693 | `useful` |
| EMIT | LOFO | Holocellulose | `ridge_bands` | 0.757 | 0.778 | 0.732 | `useful` |
| EMIT | LOFO | Lignin | `ridge_bands` | −0.094 | −0.014 | −0.115 | `no_skill` |
| EMIT | LODO | NSC | `ridge_bands` | 0.370 | 0.258 | 0.164 | `weak` |
| EMIT | LODO | Holocellulose | `ridge_bands` | 0.110 | 0.389 | 0.291 | `weak` |
| EMIT | LODO | Lignin | `ridge_indices` | −0.165 | −0.165 | −0.165 | `no_skill` |

NSC and holocellulose show useful full-band PRISMA LOFO signal (and EMIT LOFO signal in a small sample), but both fall to `weak` under every PRISMA LODO comparison and under reduced plans for most cells. Lignin has no useful pooled skill on either sensor. Recall that PRISMA NSC fits use only the 326 measured rows, its LOFO has 24 outer folds, and its LODO has 11 date folds.

### 4.4 How much accuracy survives band-plan reduction?

![Band-plan accuracy comparison](../results/figures/fig04_band_plan_accuracy.png)

*Figure 4. Pooled R² by band plan for each model, protocol and trait on unsmoothed spectra. The y-axes vary by panel.*

For the same model, reducing from full spectra on PRISMA LOFO lowers pooled R² for most models. Nitrogen loses about 0.04–0.11 R² for `plsr`, `ridge_bands` and `xgb_pca` when moving to either reduced plan, and 0.15–0.22 for `xgb_bands`; biomass loses 0.05–0.13 for full-band linear models and tree-on-bands, while `xgb_pca` is slightly higher on the reduced plans (+0.03 to +0.04). The best PRISMA LOFO result still drops from 0.422 (full `ridge_bands`) to 0.373 (Sentinel-2 `xgb_pca`) for nitrogen and from 0.802 (full `ridge_bands`) to 0.754 (Sentinel-2 `ridge_bands`) for biomass; the VNIR135 best biomass result, 0.735, comes from a different model (`xgb_pca`) than the full-band winner. Differences between VNIR135 and Sentinel-2 are small and not consistently ordered, and the plans are idealised linear resamplings rather than real sensor data. Since VNIR135 removes SWIR and lowers band count together, no causal attribution to a spectral region is possible.

For PRISMA LODO nitrogen, the reduced-plan `ridge_bands` result (0.127–0.130) is better than its full-band counterpart (−0.018), a paired gain of 0.14–0.15, while full-band `xgb_pca` remains the best full-band result at −0.012. Even the nominal improvement stays `weak`. For PRISMA LODO biomass, the best pooled score drops from 0.750 to 0.666–0.684. Full same-model paired differences and paired fold-RMSE summaries are in `results/tables/bandplan_deltas.csv`.

### 4.5 Wavelength importance

![Wavelength importance by region](../results/figures/fig03_wavelength_importance.png)

*Figure 3. Mean share of total PLSR VIP² and XGBoost gain by fixed wavelength region across PRISMA and EMIT LOFO folds, with fold-SD error bars.*

Importance is associative and broad, not a map of causal absorption bands. On PRISMA LOFO nitrogen, PLSR VIP² places its largest mean share in 890–1350 nm (0.26 ± 0.02), followed by 472–700 nm (0.13 ± 0.01) and 1950–2450 nm (0.13 ± 0.02); XGBoost gain places 0.30 ± 0.02 in 890–1350 nm, 0.19 ± 0.03 in 1450–1800 nm and 0.18 ± 0.02 in 1950–2450 nm. PRISMA LOFO biomass is even more concentrated in 890–1350 nm (VIP² 0.32 ± 0.00; gain 0.63 ± 0.05), with 1450–1800 and 1950–2450 nm the next most-used regions. PRISMA LODO shows the same broad 890–1350 nm dominance (nitrogen VIP² 0.32 ± 0.06; biomass gain 0.62 ± 0.06). EMIT LOFO importance is more spread out and less stable across its 19 fields, with gain peaks in 890–1350 nm and 1450–1800 nm for nitrogen/biomass and in 750–890 nm for NSC/holocellulose, and 2450–2500 nm for nitrogen gain at 0.16 ± 0.05.

Lignin importance is also broad: PRISMA LOFO VIP² shares its top regions nearly evenly among 890–1350 nm (0.18 ± 0.01), 472–700 nm (0.18 ± 0.01) and 1950–2450 nm (0.16 ± 0.00), while XGBoost gain peaks in 1950–2450 nm (0.22 ± 0.03). Correlated bands split both VIP and gain, broad regions contain more bands, and the shares shift between methods and folds. These results describe where the two model families put weight; they do not identify a physiological mechanism or justify dropping bands causally. Full region summaries are in `results/tables/importance_by_region.csv`.

### 4.6 Robustness checks

Robustness reruns only the three full-band models (`plsr`, `ridge_bands`, `xgb_bands`) and is not a replacement for the primary five-model benchmark. The table reports the best pooled R² among those three models for each preprocessing, with row count in parentheses; unsmoothed values can therefore differ from the five-model primary tables.

| Sensor / protocol | Trait | Unsmoothed (n) | Smoothed (n) | Continuum removed (n) |
|---|---|---|---|---|
| PRISMA LOFO | Nitrogen | 0.422 `ridge_bands` (442) | 0.422 `ridge_bands` (440) | 0.376 `xgb_bands` (413) |
| PRISMA LOFO | Biomass | 0.802 `ridge_bands` (442) | 0.802 `plsr` (440) | 0.774 `plsr` (413) |
| PRISMA LODO | Nitrogen | −0.018 `ridge_bands` (442) | −0.048 `ridge_bands` (440) | 0.100 `xgb_bands` (413) |
| PRISMA LODO | Biomass | 0.750 `plsr` (442) | 0.747 `plsr` (440) | 0.714 `plsr` (413) |
| EMIT LOFO | Nitrogen | 0.600 `plsr` (90) | 0.617 `plsr` (90) | 0.212 `ridge_bands` (83) |
| EMIT LOFO | Biomass | 0.747 `ridge_bands` (90) | 0.754 `ridge_bands` (90) | 0.753 `ridge_bands` (83) |
| EMIT LODO | Nitrogen | −0.541 `plsr` (90) | −0.310 `xgb_bands` (90) | −0.482 `ridge_bands` (83) |
| EMIT LODO | Biomass | 0.350 `plsr` (90) | 0.577 `plsr` (90) | 0.547 `ridge_bands` (83) |

Smoothing leaves PRISMA pooled R² within about 0.03 of unsmoothed values and leaves conclusions unchanged; on the small EMIT sample, smoothed pooled R² swings more (LODO nitrogen −0.541 to −0.310; LODO biomass 0.350 to 0.577), another sign of four-date fragility. Continuum-removed results are mixed and are not paired row-for-row with primary because 27 PRISMA rows and 7 EMIT rows with missing continuum-removed spectra were dropped. PRISMA LOFO nitrogen continuum-removed accuracy varies by model (`xgb_bands` 0.376, `ridge_bands` 0.327, `plsr` 0.197), and PRISMA LOFO biomass declines modestly to 0.774. The EMIT continuum-removed nitrogen drop to 0.212 after losing seven rows illustrates the instability of a 90-sample dataset; EMIT LODO remains too small to support a cross-date claim. Full metrics are in `results/tables/robustness.csv`.

![LOFO versus LODO transfer](../results/figures/fig02_lofo_vs_lodo.png)

*Figure 2. Pooled R² under LOFO versus LODO for every full-band model. Points below the diagonal transfer less well across dates than across fields.*

### 4.7 Final artifacts

`ccn fit-final --jobs 6` saved 150 artifacts: 2 sensors × 3 band plans × 5 traits × 5 models. All 150 paths exist, all hashes are unique, and `results/tables/artifacts.csv` records 150 rows (2 sensors × 3 band plans × 5 traits × 5 models). Within those artifacts there are four wavelength schemas (PRISMA full, EMIT full, VNIR135, Sentinel-2 10); `vnir135` and `s2_10` are fitted separately for each sensor even though two sensors share each schema. The feature-count breakdown is 20 models on 230 PRISMA bands and 20 on 285 EMIT bands for `full`; 40 on 135 bands and 40 on 10 bands for the two reduced plans; and 30 index-based models on 7 features across all plans. Artifacts are refitted on all labelled rows with inner grouped CV only; they do not contribute any reported cross-validation score. Each stores its plan wavelengths, input kind, feature names, fitted pipeline, training count, selected parameters, inner-CV RMSE, library versions and manifest hash. Their per-row metadata is in `results/tables/artifacts.csv`.

**Bottom line.** On this dataset, full-band hyperspectral spectra support useful pooled out-of-fold dry-biomass prediction under field and date holdout, but tissue nitrogen is only weakly predictable on new fields and does not transfer across PRISMA overpass dates. Reduced VNIR135 and Sentinel-2-centred plans retain much of the pooled LOFO ranking signal but do not establish real-sensor performance, causal band importance, sensor ranking, or operational nitrogen management. The project's most defensible contribution is the leak-free, reproducible benchmark and the explicit exposure of pooled-versus-fold instability and small-sample limits.

## Reproducibility and artifacts

Every reported number is produced by the commands in the README. `ccn prepare` verifies the six USGS checksums and writes `data/sample_manifest.csv` and `data/audit.json`. `ccn evaluate` stores one checkpoint per sensor × protocol × trait under `results/runs/main/<preprocessing>/`, containing out-of-fold predictions, selected parameters and fold importances, plus a signature over the configuration, manifest and requested model/band-plan set. A resumed run reuses a checkpoint only when that signature matches; `ccn report` rejects stale checkpoints.

`ccn report` reads those checkpoints and writes the tracked tables, a compressed out-of-fold prediction file for figures and `results/fact_pack.json`. Every number in the summary and result tables is generated from those evaluation outputs, not entered by hand. Figures read only files under `results/tables/`.

`ccn fit-final` refits one artifact per sensor × band plan × trait × model on all labelled rows, choosing hyperparameters by inner grouped CV on the full dataset. These final fits are independent of the nested-CV evaluation predictions and are not used to produce any reported score. The 150 artifacts (2 sensors × 3 band plans × 5 traits × 5 models) share four wavelength schemas:

| Schema | Sensor | Bands | Band plan |
|---|---|---|---|
| PRISMA full | PRISMA | 230 | Native PRISMA |
| EMIT full | EMIT | 285 | Native EMIT |
| VNIR-only | PRISMA or EMIT | 135 | 472–890 nm |
| Sentinel-2 | PRISMA or EMIT | 10 | 490/560/665/705/740/783/842/865/1610/2190 nm |

VNIR-only and Sentinel-2 artifacts are fitted separately for each source sensor, so they accept that sensor's brightness-normalised spectrum and resample it to the plan vector. Each artifact stores the plan wavelengths, input kind (bands or indices), feature names, fitted pipeline (scaler/PCA/estimator), training row count, selected parameters, inner-CV RMSE, library versions and manifest hash. XGBoost-on-bands artifacts have no scaler, recorded explicitly as `none`; `ridge_indices` artifacts also record the four index centres. `results/tables/artifacts.csv` lists paths, schemas and SHA-256 hashes.

## Limitations

1. **Band-plan effects are confounded by construction.** Full → VNIR135 removes all bands above 890 nm and reduces 230/285 bands to 135. Without a fourth full-range, 135-band control, the two effects cannot be separated. Sentinel-2 adds two SWIR bands, so VNIR135 vs Sentinel-2 is not a pure VNIR comparison either.
2. **Sensors are not ranked.** EMIT and PRISMA models use different samples, years, dates and field compositions. EMIT has 90 samples and four dates; PRISMA has 442 samples and 13 dates. No pooled model or formal sensor comparison is claimed.
3. **EMIT LODO is underpowered.** Four date folds, some with 13 samples, cannot establish cross-date transfer on their own.
4. **Small folds limit fold-level inference.** Several held-out fields contain one to five samples. Pooled R² pools across fields and dates and is dominated by larger folds; fold SD exposes the instability. No confidence intervals or significance tests are reported.
5. **Resampling is idealised.** Linear interpolation at nominal centres ignores instrument response, noise, calibration and atmospheric correction differences of real sensors. No real Sentinel-2 or commercial VNIR imagery was validated.
6. **Hyperparameter grids are modest.** XGBoost uses a small fixed grid; PLSR and Ridge use standard regularisation paths. An exhaustive search could change individual scores, though all models share the same folds and inputs.
7. **Importance is associative.** Correlated bands split VIP and gain, region shares vary by fold, XGBoost gain reflects tree splits rather than physico-chemical absorption, and `ridge_indices` cannot be interpreted by wavelength. `xgb_pca` and Ridge coefficient signs are not interpreted as mechanisms.
8. **No operational claims.** Soil nitrogen, nitrogen credits, yield, species classification, stress, spatial context and deployment outside Maryland/BARC and the Delmarva Peninsula are out of scope. The two released N-credit GeoTIFFs are not project outputs.
