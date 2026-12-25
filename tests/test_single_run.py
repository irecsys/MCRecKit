"""Test single run in the release configuration."""

import sys
import pytest
import run_config


@pytest.mark.parametrize('args', [['first.yaml', 'second.yaml'], ['check_gpu.py'], ['check_torch.py'], ['--config_files']])
def test_unknown_commands_point_to_migration(args, monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['run_config.py', *args])
    with pytest.raises(SystemExit) as error:
        run_config.main()
    assert error.value.code == 2 and 'MIGRATION.md' in capsys.readouterr().err
