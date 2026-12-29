"""Isolation and V2 configuration fixtures for CPU tests."""
import sys
from pathlib import Path
import pytest
import torch
from mcreckit.config import MCConfig
from mcreckit.config.v2 import resolve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RUN = ROOT / 'config/run'
DATASETS = ('itm', 'opentable', 'opentable2', 'yahoo13')
EXAMPLES = ('IndAE', 'IndNeuMF', 'MONeuMF', 'MCTF', 'OMO', 'Hybrid', 'CriteriaSort', 'CriteriaSort_Relaxed')


@pytest.fixture(scope='session', autouse=True)
def session_directory(tmp_path_factory):
    import os
    old = Path.cwd()
    try:
        os.chdir(tmp_path_factory.mktemp('unit'))
        yield
    finally:
        os.chdir(old)


@pytest.fixture(autouse=True)
def repo_root_cwd(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', [sys.argv[0]])
    torch.set_num_threads(4)


@pytest.fixture
def source_root():
    return ROOT


@pytest.fixture
def runtime_cwd(tmp_path, monkeypatch):
    runtime = tmp_path / 'runtime'
    runtime.mkdir()
    monkeypatch.chdir(runtime)
    return runtime


def recipe(model, dataset='itm'):
    name = {'CombRP_Ind_AE': 'IndAE', 'mct': 'MCTF', 'omo': 'OMO', 'CombRP_Ind_NeuMF': 'IndNeuMF', 'CombRP_MONeuMF': 'MONeuMF'}.get(model, model)
    native = resolve(RUN / f'{dataset}_{name}.yaml', overrides={'system.use_gpu': False}).native
    native.update(use_tensorboard=False, epochs=1)
    native['eval_args']['split']['parallel'] = False
    for role in ('criteria_model', 'overall_model'):
        if role in native:
            native[role]['epochs'] = 1
            native[role]['eval_args']['split']['parallel'] = False
    return native


def cpu_config(source):
    """Check device selection after resolving each component, including nested slots."""
    config = MCConfig(config_dict=source)
    assert config['use_gpu'] is False
    assert config['device'] == torch.device('cpu')

    def check(node, path):
        children = [(key, node[key]) for key in ('criteria_model', 'overall_model') if node.get(key)]
        children.extend((f'sub_models[{i}]', slot) for i, slot in enumerate(node.get('sub_models', [])))
        for name, child in children:
            role = f'{path}.{name}'
            # Hand-built slots may inherit device settings from the parent.
            settings = {**node, **child}
            for key in ('criteria_model', 'overall_model', 'sub_models'):
                if key not in child:
                    settings.pop(key, None)
            component = MCConfig(config_dict=settings)
            assert component['use_gpu'] is config['use_gpu'], role
            assert component['device'] == config['device'], role
            check(settings, role)

    check(source, source['model'])
    return config


def case(model, dataset='itm', config_dict=None):
    source = recipe(model, dataset)
    source.update(config_dict or {})
    return cpu_config(source)
