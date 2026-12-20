"""Grouped bootstrap intervals and paired band-plan tests from saved predictions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ccn.bandplans import BAND_PLAN_NAMES

BOOTSTRAP_RESAMPLES = 2000
PERMUTATION_DRAWS = 2000
CI_LEVEL = 0.95

CELL_KEYS = ("sensor", "preprocessing", "protocol", "trait", "band_plan", "model")
FOLD_KEYS = (*CELL_KEYS, "outer_fold")
PAIR_CELL_KEYS = ("sensor", "preprocessing", "protocol", "trait", "model")
PAIR_KEYS = (*PAIR_CELL_KEYS, "reference_plan", "band_plan")


def _fold_sums(predictions: pd.DataFrame) -> pd.DataFrame:
    """Collapse predictions to per-fold sufficient statistics for metric resampling."""
    required = [*FOLD_KEYS, "y_true", "y_pred"]
    missing = [column for column in required if column not in predictions.columns]
    if missing:
        raise ValueError(f"Predictions are missing columns: {missing}")
    records: list[dict[str, object]] = []
    for keys, group in predictions.groupby(list(FOLD_KEYS), sort=True, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        y_true = group["y_true"].to_numpy(dtype=float)
        y_pred = group["y_pred"].to_numpy(dtype=float)
        if y_true.shape != y_pred.shape or y_true.size == 0:
            raise ValueError("Each fold needs non-empty paired y_true and y_pred")
        residual = y_pred - y_true
        records.append(
            {
                **dict(zip(FOLD_KEYS, keys)),
                "n": int(y_true.size),
                "sum_y": float(y_true.sum()),
                "sum_y2": float(np.sum(y_true**2)),
                "sse": float(np.sum(residual**2)),
            }
        )
    if not records:
        raise ValueError("No predictions supplied")
    return pd.DataFrame.from_records(records)


def _draw_counts(rng: np.random.Generator, n_folds: int, n_resamples: int) -> np.ndarray:
    probabilities = np.full(n_folds, 1.0 / n_folds)
    return rng.multinomial(n_folds, probabilities, size=n_resamples)


def _r2_from_sums(
    counts: np.ndarray, n: np.ndarray, sum_y: np.ndarray, sum_y2: np.ndarray, sse: np.ndarray
) -> np.ndarray:
    total_n = counts @ n
    total_y = counts @ sum_y
    total_y2 = counts @ sum_y2
    total_sse = counts @ sse
    ss_tot = total_y2 - total_y**2 / total_n
    r2 = np.full(total_sse.shape, np.nan, dtype=float)
    valid = (total_n >= 2) & (ss_tot > 0) & np.isfinite(total_sse)
    r2[valid] = 1.0 - total_sse[valid] / ss_tot[valid]
    return r2


def _rmse_from_sums(counts: np.ndarray, n: np.ndarray, sse: np.ndarray) -> np.ndarray:
    return np.sqrt((counts @ sse) / (counts @ n))


def _interval(values: np.ndarray, ci_level: float) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan"), float("nan")
    alpha = 1.0 - ci_level
    low, high = np.quantile(finite, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(low), float(high)


def bootstrap_metric_table(
    predictions: pd.DataFrame,
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 42,
    ci_level: float = CI_LEVEL,
) -> pd.DataFrame:
    """95% group-bootstrap intervals for pooled R² and RMSE.

    Whole outer folds are resampled with replacement, matching the held-out unit
    of LOFO and LODO. Predictions are held fixed; this interval reflects
    held-out-group composition, not model refitting uncertainty.
    """
    if n_resamples < 1 or not 0.0 < ci_level < 1.0:
        raise ValueError("n_resamples must be positive and ci_level must lie in (0, 1)")
    folds = _fold_sums(predictions)
    rng = np.random.default_rng(seed)
    records: list[dict[str, object]] = []
    for cell, group in folds.groupby(list(CELL_KEYS), sort=True, dropna=False):
        if not isinstance(cell, tuple):
            cell = (cell,)
        group = group.sort_values("outer_fold")
        n_folds = int(len(group))
        n = group["n"].to_numpy(dtype=float)
        sum_y = group["sum_y"].to_numpy(dtype=float)
        sum_y2 = group["sum_y2"].to_numpy(dtype=float)
        sse = group["sse"].to_numpy(dtype=float)
        one = np.ones((1, n_folds), dtype=float)
        point_r2 = _r2_from_sums(one, n, sum_y, sum_y2, sse)[0]
        point_rmse = _rmse_from_sums(one, n, sse)[0]
        counts = _draw_counts(rng, n_folds, n_resamples)
        boot_r2 = _r2_from_sums(counts, n, sum_y, sum_y2, sse)
        boot_rmse = _rmse_from_sums(counts, n, sse)
        r2_low, r2_high = _interval(boot_r2, ci_level)
        rmse_low, rmse_high = _interval(boot_rmse, ci_level)
        records.append(
            {
                **dict(zip(CELL_KEYS, cell)),
                "n_samples": int(n.sum()),
                "n_folds": n_folds,
                "r2": float(point_r2),
                "r2_ci_low": r2_low,
                "r2_ci_high": r2_high,
                "rmse": float(point_rmse),
                "rmse_ci_low": rmse_low,
                "rmse_ci_high": rmse_high,
            }
        )
    return pd.DataFrame.from_records(records).sort_values(list(CELL_KEYS)).reset_index(drop=True)


def _paired_rows(
    folds: pd.DataFrame,
) -> list[tuple[tuple[object, ...], pd.DataFrame, pd.DataFrame]]:
    """Return ordered plan pairs (reference, comparison) for every cell."""
    present = set(folds["band_plan"].unique())
    unknown = present - set(BAND_PLAN_NAMES)
    if unknown:
        raise ValueError(f"Unknown band plans in predictions: {sorted(unknown)}")
    plans = [name for name in BAND_PLAN_NAMES if name in present]
    if len(plans) < 2:
        raise ValueError("Need at least two band plans for paired tests")
    lookup: dict[tuple[tuple[object, ...], str], pd.DataFrame] = {}
    for keys, group in folds.groupby([*PAIR_CELL_KEYS, "band_plan"], sort=True):
        cell = tuple(keys[: len(PAIR_CELL_KEYS)])
        plan = str(keys[-1])
        lookup[(cell, plan)] = group.sort_values("outer_fold").reset_index(drop=True)

    pairs: list[tuple[tuple[object, ...], pd.DataFrame, pd.DataFrame]] = []
    for cell in sorted({cell for cell, _ in lookup}):
        for first_index, reference_plan in enumerate(plans):
            reference = lookup.get((cell, reference_plan))
            if reference is None:
                continue
            for comparison_plan in plans[first_index + 1 :]:
                comparison = lookup.get((cell, comparison_plan))
                if comparison is None:
                    continue
                if not np.array_equal(
                    reference["outer_fold"].to_numpy(),
                    comparison["outer_fold"].to_numpy(),
                ):
                    raise ValueError(
                        f"Unpaired folds for {cell} / {reference_plan} vs {comparison_plan}"
                    )
                for column in ("n", "sum_y", "sum_y2"):
                    if not np.allclose(reference[column].to_numpy(), comparison[column].to_numpy()):
                        raise ValueError(
                            f"Unpaired target rows for {cell} / "
                            f"{reference_plan} vs {comparison_plan}"
                        )
                pairs.append(((*cell, reference_plan, comparison_plan), reference, comparison))
    if not pairs:
        raise ValueError("No paired band-plan comparisons found")
    return pairs


def paired_band_plan_tests(
    predictions: pd.DataFrame,
    *,
    n_bootstrap: int = BOOTSTRAP_RESAMPLES,
    n_permutations: int = PERMUTATION_DRAWS,
    seed: int = 42,
    ci_level: float = CI_LEVEL,
) -> pd.DataFrame:
    """All pairwise band-plan comparisons with paired group bootstrap and permutation tests.

    Deltas are comparison minus reference; reference plans follow the canonical
    BAND_PLAN_NAMES order. Rows with reference_plan='full' reproduce the
    band-plan deltas table with uncertainty.
    """
    if n_bootstrap < 1 or n_permutations < 1 or not 0.0 < ci_level < 1.0:
        raise ValueError("resample counts must be positive and ci_level must lie in (0, 1)")
    folds = _fold_sums(predictions)
    rng = np.random.default_rng(seed)
    records: list[dict[str, object]] = []
    for keys, reference, comparison in _paired_rows(folds):
        n_folds = int(len(reference))
        n = reference["n"].to_numpy(dtype=float)
        sum_y = reference["sum_y"].to_numpy(dtype=float)
        sum_y2 = reference["sum_y2"].to_numpy(dtype=float)
        sse_reference = reference["sse"].to_numpy(dtype=float)
        sse_comparison = comparison["sse"].to_numpy(dtype=float)
        one = np.ones((1, n_folds), dtype=float)

        point_r2_ref = _r2_from_sums(one, n, sum_y, sum_y2, sse_reference)[0]
        point_r2_cmp = _r2_from_sums(one, n, sum_y, sum_y2, sse_comparison)[0]
        point_rmse_ref = _rmse_from_sums(one, n, sse_reference)[0]
        point_rmse_cmp = _rmse_from_sums(one, n, sse_comparison)[0]
        observed_delta_r2 = float(point_r2_cmp - point_r2_ref)
        observed_delta_rmse = float(point_rmse_cmp - point_rmse_ref)

        counts = _draw_counts(rng, n_folds, n_bootstrap)
        boot_r2_ref = _r2_from_sums(counts, n, sum_y, sum_y2, sse_reference)
        boot_r2_cmp = _r2_from_sums(counts, n, sum_y, sum_y2, sse_comparison)
        boot_rmse_ref = _rmse_from_sums(counts, n, sse_reference)
        boot_rmse_cmp = _rmse_from_sums(counts, n, sse_comparison)
        delta_r2_low, delta_r2_high = _interval(boot_r2_cmp - boot_r2_ref, ci_level)
        delta_rmse_low, delta_rmse_high = _interval(boot_rmse_cmp - boot_rmse_ref, ci_level)

        # Swap the two plans' predictions at the fold level under the null of no difference.
        swap = rng.integers(0, 2, size=(n_permutations, n_folds), dtype=np.int8).astype(float)
        perm_sse_ref = swap @ (sse_comparison - sse_reference) + sse_reference.sum()
        perm_sse_cmp = swap @ (sse_reference - sse_comparison) + sse_comparison.sum()
        total_n = n.sum()
        ss_tot = float(sum_y2.sum() - sum_y.sum() ** 2 / total_n)
        if ss_tot > 0:
            perm_delta_r2 = (perm_sse_ref - perm_sse_cmp) / ss_tot
            p_r2 = float(
                (1 + np.sum(np.abs(perm_delta_r2) >= abs(observed_delta_r2) - 1e-12))
                / (n_permutations + 1)
            )
        else:
            p_r2 = float("nan")
        perm_delta_rmse = np.sqrt(perm_sse_cmp / total_n) - np.sqrt(perm_sse_ref / total_n)
        p_rmse = float(
            (1 + np.sum(np.abs(perm_delta_rmse) >= abs(observed_delta_rmse) - 1e-12))
            / (n_permutations + 1)
        )

        records.append(
            {
                **dict(zip(PAIR_KEYS, keys)),
                "delta_r2": observed_delta_r2,
                "delta_r2_ci_low": delta_r2_low,
                "delta_r2_ci_high": delta_r2_high,
                "p_value_r2": p_r2,
                "delta_rmse": observed_delta_rmse,
                "delta_rmse_ci_low": delta_rmse_low,
                "delta_rmse_ci_high": delta_rmse_high,
                "p_value_rmse": p_rmse,
                "n_folds": n_folds,
                "n_bootstrap": int(n_bootstrap),
                "n_permutations": int(n_permutations),
            }
        )
    return pd.DataFrame.from_records(records).sort_values(list(PAIR_KEYS)).reset_index(drop=True)
