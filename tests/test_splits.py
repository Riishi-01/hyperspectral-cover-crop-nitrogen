from __future__ import annotations

import numpy as np
import pytest
from conftest import make_tiny_dataset

from ccn.splits import group_values, make_inner_folds, make_outer_folds


def test_outer_lofo_holds_out_every_row_of_one_field() -> None:
    meta = make_tiny_dataset().meta
    folds = make_outer_folds(meta, "lofo")

    assert [fold.label for fold in folds] == ["F1", "F2", "F3", "F4", "F5"]
    for fold in folds:
        train_fields = set(meta.iloc[fold.train_idx]["field_id"])
        test_fields = set(meta.iloc[fold.test_idx]["field_id"])
        assert test_fields == {fold.label}
        assert train_fields.isdisjoint(test_fields)
        assert set(fold.test_idx).isdisjoint(set(fold.train_idx))
    combined_test = np.sort(np.concatenate([fold.test_idx for fold in folds]))
    assert np.array_equal(combined_test, np.arange(len(meta)))


def test_outer_lodo_holds_out_every_row_of_one_date() -> None:
    meta = make_tiny_dataset().meta
    folds = make_outer_folds(meta, "lodo")

    assert len(folds) == 3
    for fold in folds:
        train_dates = set(meta.iloc[fold.train_idx]["overpass_date"].astype(str))
        test_dates = set(meta.iloc[fold.test_idx]["overpass_date"].astype(str))
        assert test_dates == {fold.label}
        assert train_dates.isdisjoint(test_dates)


def test_inner_folds_keep_groups_whole_and_cover_every_row() -> None:
    meta = make_tiny_dataset().meta
    outer = make_outer_folds(meta, "lofo")[0]
    training_meta = meta.iloc[outer.train_idx].reset_index(drop=True)
    folds = make_inner_folds(training_meta, "lofo", max_splits=5)

    assert len(folds) == 4
    test_coverage: list[int] = []
    for fold in folds:
        train_groups = set(group_values(training_meta.iloc[fold.train_idx], "lofo"))
        test_groups = set(group_values(training_meta.iloc[fold.test_idx], "lofo"))
        assert train_groups.isdisjoint(test_groups)
        assert set(fold.train_idx).isdisjoint(set(fold.test_idx))
        test_coverage.extend(fold.test_idx.tolist())
    assert sorted(test_coverage) == list(range(len(training_meta)))

    again = make_inner_folds(training_meta, "lofo", max_splits=5)
    assert [fold.test_idx.tolist() for fold in again] == [fold.test_idx.tolist() for fold in folds]


def test_missing_trait_drops_empty_outer_folds() -> None:
    meta = make_tiny_dataset().meta
    subset = meta[meta["overpass_date"] != meta["overpass_date"].max()].reset_index(drop=True)
    assert len(make_outer_folds(subset, "lodo")) == 2

    one_group = meta[meta["field_id"] == "F1"].reset_index(drop=True)
    with pytest.raises(ValueError, match="At least two groups"):
        make_outer_folds(one_group, "lofo")
    with pytest.raises(ValueError, match="at least two training groups"):
        make_inner_folds(one_group, "lofo", max_splits=5)
    with pytest.raises(ValueError, match="Unknown validation protocol"):
        group_values(meta, "random")
