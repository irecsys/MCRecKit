"""Test config V2 consumers in the release configuration."""

import pytest
from conftest import RUN, EXAMPLES
from mcreckit.config import MCConfig
from mcreckit.utils import get_model, get_trainer


@pytest.mark.parametrize('name', EXAMPLES)
def test_resolved_model_and_trainer(name):
    cfg = MCConfig(config_file_list=[str(RUN / f'itm_{name}.yaml')])
    assert get_model(cfg['model']).__name__ == cfg['model']
    assert callable(get_trainer(cfg['MODEL_TYPE'], cfg['model']))
    assert cfg['seed'] == 2024 and cfg['valid_metric_bigger']
    assert cfg['valid_metric'].lower() == 'recall@10'
    assert cfg.config_provenance['files']
