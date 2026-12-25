"""Test criteria parallel disabled in the release configuration."""

import pytest
from conftest import RUN
from mcreckit.config.v2 import resolve


def test_per_criterion_threads_rejected():
    with pytest.raises(ValueError, match='MIGRATION.md'):
        resolve(RUN / 'itm_IndNeuMF.yaml', overrides={'model.criteria_model.parallel': True})
