"""Test config V2 lifecycle in the release configuration."""

import pytest
from conftest import RUN
from mcreckit.config.v2 import resolve


@pytest.mark.parametrize('name', ['IndNeuMF', 'MONeuMF'])
def test_component_schedule_is_independent(name):
    r = resolve(RUN / f'itm_{name}.yaml', overrides={'run.training.criteria_model.epochs': 2})
    assert r.native['criteria_model']['epochs'] == 2
    assert r.native['overall_model']['epochs'] == 300


def test_duplicate_writer_rejected():
    with pytest.raises(ValueError, match='multiple'):
        resolve(RUN / 'itm_CriteriaSort_Relaxed.yaml', overrides={'model.epsilon': 1})
