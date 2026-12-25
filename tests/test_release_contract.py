"""Test release contract in the release configuration."""

from conftest import ROOT
import mcreckit
import yaml


def test_sources_and_recipes():
    assert mcreckit.__version__ == '2.0.0'
    for file in (ROOT / 'config/run').glob('*.yaml'):
        doc = yaml.safe_load(file.read_text())
        assert doc['schema'] == 'MCRecKit.config.v2'
        assert (file.parent / doc['config_root'] / 'models' / (doc['model'] + '.yaml')).is_file()
