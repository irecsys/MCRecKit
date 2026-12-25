"""Test config V2 checkpoint in the release configuration."""

from conftest import RUN
from mcreckit.config import MCConfig
from mcreckit.utils.run_status import configuration_identity


def test_yaml_identity_tracks_settings_and_execution_mode():
    path = str(RUN / 'itm_MCTF.yaml')
    def identity(speed, serial):
        cfg = MCConfig(config_file_list=[path], config_dict={'overrides': {'model.learning_rate': speed}})
        return configuration_identity([path], serial, cfg)
    assert identity(.001, True) == identity(.001, True)
    assert identity(.001, False) != identity(.001, True)
    assert identity(.002, True) != identity(.001, True)
