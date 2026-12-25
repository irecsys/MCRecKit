"""Test MCTF initialization in the release configuration."""

from conftest import RUN, DATASETS
import pytest
from mcreckit.config.v2 import resolve


@pytest.mark.parametrize('dataset', DATASETS)
def test_mctf_learning_and_initialization(dataset):
    cfg = resolve(RUN / f'{dataset}_MCTF.yaml').native
    assert cfg['learner'] == 'sgd' and cfg['weight_decay'] == 0.
    assert cfg['init_std'] == .1 and cfg['lambda_reg'] == .01
    assert cfg['learning_rate'] == (1e-6 if dataset == 'yahoo13' else 1e-5)
