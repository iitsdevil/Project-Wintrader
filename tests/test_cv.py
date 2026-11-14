from __future__ import annotations

import pytest

from wintrader.cv import final_split, walk_forward_splits


@pytest.mark.parametrize("horizon", [1, 4, 24, 168])
def test_folds_are_chronological_purged_and_embargoed(cfg, horizon):
    n = 30_000
    folds = list(walk_forward_splits(n, horizon, cfg.cv))
    assert len(folds) > 3
    prev_test_end = -1
    for f in folds:
        # label of the last fit row ends before calibration starts
        assert f.fit[-1] + horizon < f.calib[0]
        # label of the last training row ends before the test block, plus the embargo
        assert f.calib[-1] + horizon + cfg.cv.embargo_bars < f.test[0]
        # test blocks tile the timeline with no overlap and no reuse
        assert f.test[0] > prev_test_end
        prev_test_end = f.test[-1]
        if cfg.cv.max_train_bars is not None:
            assert f.calib[-1] - f.fit[0] < cfg.cv.max_train_bars
    assert prev_test_end == n - 1


def test_final_split_uses_only_rows_with_known_labels(cfg):
    n, h = 20_000, 24
    fit, calib = final_split(n, h, cfg.cv)
    assert calib[-1] + h <= n - 1  # outcome of the last training row is already observed
    assert fit[-1] + h < calib[0]
