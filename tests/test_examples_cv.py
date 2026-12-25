"""Test examples CV in the release configuration."""

from conftest import RUN, EXAMPLES
from mcreckit.config.v2 import resolve
import pytest


@pytest.mark.parametrize('name', EXAMPLES)
def test_smoke_training_cap_propagates(name):
    n = resolve(RUN / f'itm_{name}.yaml', overrides={'run.training.shared.epochs': 1}).native
    def walk(node):
        if 'epochs' in node:
            assert node['epochs'] == 1
        for key in ['criteria_model','overall_model']:
            if key in node:
                walk(node[key])
        for child in node.get('sub_models', []):
            walk(child)
    walk(n)
