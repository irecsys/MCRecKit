"""Test V2 eval batch in the release configuration."""

import pytest
from conftest import RUN, DATASETS, EXAMPLES
from mcreckit.config.v2 import resolve


@pytest.mark.parametrize('dataset', DATASETS)
@pytest.mark.parametrize('name', EXAMPLES)
def test_evaluation_budgets(dataset, name):
    native = resolve(RUN / f'{dataset}_{name}.yaml').native
    assert native['eval_batch_size'] == (65536 if dataset == 'yahoo13' else 4096)
