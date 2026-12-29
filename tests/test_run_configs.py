"""Test run configs in the release configuration."""

import pytest
from conftest import RUN, DATASETS, EXAMPLES
from mcreckit.config import MCConfig


@pytest.mark.parametrize('dataset', DATASETS)
@pytest.mark.parametrize('name', EXAMPLES)
def test_each_example_loads(dataset, name):
    cfg = MCConfig(config_file_list=[str(RUN / f'{dataset}_{name}.yaml')])
    assert cfg['dataset'] == dataset
    assert cfg['eval_args']['split']['CV'] == 5
    assert cfg['cv_valid_ratio'] == .1 and cfg['cv_protocol'] == 'inner_valid'
    assert cfg['cold_start_strategy'] == 'warm_only'
    assert cfg['eval_args']['mode'] == 'labeled'
    assert cfg['threshold'] == {'rating': 8 if dataset == 'yahoo13' else 4}
    assert cfg['train_batch_size'] == {'itm': 256, 'opentable': 512, 'opentable2': 512, 'yahoo13': 4096}[dataset]
