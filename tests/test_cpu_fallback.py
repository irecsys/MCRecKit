"""Test CPU fallback in the release configuration."""

import torch
from conftest import RUN
from mcreckit.config import MCConfig


def test_cpu_when_cuda_is_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    c = MCConfig(config_file_list=[str(RUN / 'itm_IndNeuMF.yaml')], config_dict={'overrides': {'system.use_gpu': True}})
    assert not c['use_gpu'] and c['device'].type == 'cpu'
