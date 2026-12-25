"""Test config V2 CV in the release configuration."""

import pytest
from conftest import RUN
from mcreckit.config.v2 import resolve


@pytest.mark.parametrize('folds', [2, 3, 5])
def test_split_settings(folds):
    r = resolve(RUN / 'itm_OMO.yaml', overrides={'run.split.folds': folds, 'run.runtime.cv_parallel': False})
    assert r.native['eval_args']['split']['CV'] == folds
    assert not r.native['eval_args']['split']['parallel']


def test_explicit_validation_holdout():
    cfg = resolve(RUN / 'itm_OMO.yaml', overrides={'run.split.type': 'holdout', 'run.split.ratios': [.7, .2, .1]})
    assert cfg.native['eval_args']['split'] == {'RS': [.7, .2, .1]}
