"""Test early stopping control in the release configuration."""

import pytest
from conftest import RUN
from mcreckit.config.cv import uses_best_selection
from mcreckit.config.v2 import resolve


@pytest.mark.parametrize('flag', [True, False])
def test_gradient_early_stop_switch(flag):
    cfg = resolve(RUN / 'itm_MCTF.yaml', overrides={'run.training.shared.early_stopping_enabled': flag}).native
    assert uses_best_selection(cfg) is flag
