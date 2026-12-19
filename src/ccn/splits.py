"""Grouped folds for new-field (LOFO) and new-date (LODO) validation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fold:
    """Integer row positions for one train/test split."""

    train_idx: np.ndarray
    test_idx: np.ndarray
    label: str


def group_values(meta: pd.DataFrame, protocol: str) -> np.ndarray:
    """Return the grouping labels for a protocol."""
    if protocol == "lofo":
        return meta["field_id"].astype(str).to_numpy()
    if protocol == "lodo":
        return meta["overpass_date"].dt.strftime("%Y-%m-%d").to_numpy()
    raise ValueError(f"Unknown validation protocol: {protocol!r}")


def make_outer_folds(meta: pd.DataFrame, protocol: str) -> list[Fold]:
    """Hold out every row belonging to one field or one overpass date."""
    groups = group_values(meta, protocol)
    unique_groups = sorted(np.unique(groups).tolist())
    if len(unique_groups) < 2:
        raise ValueError(
            f"At least two groups are needed for {protocol}, found {len(unique_groups)}"
        )
    folds: list[Fold] = []
    for group in unique_groups:
        test_idx = np.flatnonzero(groups == group)
        train_idx = np.flatnonzero(groups != group)
        folds.append(Fold(train_idx=train_idx, test_idx=test_idx, label=str(group)))
    return folds


def make_inner_folds(meta: pd.DataFrame, protocol: str, max_splits: int) -> list[Fold]:
    """Create deterministic grouped inner folds, balanced by row count.

    The returned indices are positions inside ``meta`` and are meant for the
    outer training rows only.
    """
    groups = group_values(meta, protocol)
    unique_groups, counts = np.unique(groups, return_counts=True)
    n_splits = min(max_splits, len(unique_groups))
    if n_splits < 2:
        raise ValueError(
            f"Inner tuning for {protocol} needs at least two training groups, "
            f"found {len(unique_groups)}"
        )

    # Largest groups go first so the folds end up similar in size, independent of row order.
    order = sorted(
        range(len(unique_groups)), key=lambda i: (-int(counts[i]), str(unique_groups[i]))
    )
    buckets: list[list[str]] = [[] for _ in range(n_splits)]
    bucket_sizes = [0] * n_splits
    for position in order:
        target = min(range(n_splits), key=lambda j: (bucket_sizes[j], j))
        buckets[target].append(str(unique_groups[position]))
        bucket_sizes[target] += int(counts[position])

    folds: list[Fold] = []
    for fold_number, bucket in enumerate(buckets):
        is_test = np.isin(groups, bucket)
        folds.append(
            Fold(
                train_idx=np.flatnonzero(~is_test),
                test_idx=np.flatnonzero(is_test),
                label=f"inner_{fold_number}",
            )
        )
    return folds
