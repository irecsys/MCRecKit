"""Configuration defaults reach real consumers without replacing explicit values."""
from conftest import case

import pytest

from mcreckit.data import create_dataset
from mcreckit.model.multi_criteria_recommender.omomany import OMOMany


@pytest.fixture
def config():
    return case('omo', 'itm', config_dict={'use_gpu': False})


def test_missing_key_returns_default_without_inserting_it(config):
    fallback = object()
    assert 'missing_option' not in config
    assert config.get('missing_option', fallback) is fallback
    assert 'missing_option' not in config


def test_missing_key_without_default_returns_none(config):
    assert config.get('missing_option') is None
    assert 'missing_option' not in config


@pytest.mark.parametrize('value', [None, False, 0, 0.0, '', [], {}, 'configured'])
def test_present_value_is_preserved(config, value):
    config['configured_option'] = value
    assert config.get('configured_option', object()) is value
    assert config.get('configured_option') is value


@pytest.mark.parametrize('omitted', [('owa_quantifier',), ('similarity_type',),
                                    ('owa_quantifier', 'similarity_type')])
def test_omomany_uses_defaults_for_missing_options(config, omitted):
    # Redundant declarations must match the single approved identity.
    config['owa_quantifier'] = 'many'
    config['similarity_type'] = 'OS'
    for key in omitted:
        config.final_config_dict.pop(key)
    model = OMOMany(config, create_dataset(config))
    assert model.owa_quantifier == 'many'
    assert model.similarity_type == 'OS'
    assert all(key not in config for key in omitted)
