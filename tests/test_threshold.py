"""Test threshold in the release configuration."""

import math
import numpy as np
import pytest
from test_rating_auc import config, data
from mcreckit.evaluator import ThresholdRatingAUC


def test_mean_auc_uses_only_mixed_users():
    metric = ThresholdRatingAUC(dict(config(), rating_prediction=True))
    metric.users.extend([np.array([1, 1, 2]), np.array([2, 2, 3, 3])])
    assert metric.calculate_metric(data([2, 3, 2, 3, 5, 1, 2], [0, 1, 1, 0, .1, 0, .2])) == {'auc': .5}
    assert not metric.users


def test_user_auc_has_no_defined_sample():
    metric = ThresholdRatingAUC(dict(config(), rating_prediction=True))
    metric.users.append(np.array([1, 1, 2, 2]))
    with pytest.warns(RuntimeWarning, match='no user'):
        assert math.isnan(metric.calculate_metric(data([1, 2, 3, 5], [.1, .2, .3, .4]))['auc'])
