"""Engineering repairs must not change the ranking methods or training math."""
from conftest import case
import copy
from types import SimpleNamespace

import pytest
import torch
from recbole.data import Interaction

from mcreckit.model.multi_criteria_recommender.hybridrp import HybridRP
from mcreckit.trainer.trainer import CriteriaSortTrainer


class Child(torch.nn.Module):
    def __init__(self, config, dataset):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(2.))
    def predict(self, interaction):
        return self.weight * interaction['item_id'].float()


def hybrid(monkeypatch, user='user_id'):
    monkeypatch.setattr('mcreckit.model.multi_criteria_recommender.hybridrp.get_model', lambda name: Child)
    cfg = case('CombRP_MONeuMF', 'itm', config_dict={
        'USER_ID_FIELD': user, 'use_gpu': False, 'sorting_algorithm': None,
        'ranking_weight': [1, 3], 'sub_models': [{'model': 'MONeuMF'}, {'model': 'MONeuMF'}]})
    return HybridRP(cfg, SimpleNamespace(num=lambda field: 5))


@pytest.mark.parametrize('user', ['user_id', 'account'])
def test_hybrid_uses_configured_user_and_preserves_weighted_prediction(monkeypatch, user):
    model = hybrid(monkeypatch, user)
    data = Interaction({user: torch.tensor([1, 1, 1]), 'item_id': torch.tensor([1, 2, 3])})
    scores = model.predict(data)
    expected = sum(weight * model.min_max_scale(child.predict(data))
                   for weight, child in zip(model.ranking_weight, model.sub_model))
    assert torch.equal(scores, expected)
    assert isinstance(model.sub_model, torch.nn.ModuleList)
    assert set(model.state_dict()) == {'sub_model.0.weight', 'sub_model.1.weight'}
    model.eval()
    assert all(not child.training for child in model.sub_model)


def test_hybrid_parent_checkpoint_roundtrip_and_missing_children_are_explicit(monkeypatch):
    model = hybrid(monkeypatch)
    state = copy.deepcopy(model.state_dict())
    with torch.no_grad():
        for child in model.sub_model:child.weight.fill_(7.)
    model.load_state_dict(state)
    assert all(child.weight.item() == 2. for child in model.sub_model)
    for strict in (True, False):
        with pytest.raises(RuntimeError, match='missing sub-model weights'):
            model.load_state_dict({}, strict=strict)
    assert all(child.weight.item() == 2. for child in model.sub_model)


def test_criteriasort_records_both_stages_without_retraining(monkeypatch):
    instance = CriteriaSortTrainer.__new__(CriteriaSortTrainer)
    instance.criteria_config = instance.overall_config = {}
    instance.built_datasets = [object(), object(), object()]
    instance.best_model_state = {}
    calls = []
    def stage(name, epoch):
        return SimpleNamespace(best_model_state={'epoch': epoch},
            fit=lambda *a, **kw: calls.append((name, kw['saved'])) or {'rmse': float(epoch)})
    instance.criteria_trainer = stage('criteria', 2)
    instance.overall_trainer = stage('overall', 4)
    monkeypatch.setattr('mcreckit.trainer.trainer.create_samplers', lambda *a, **kw: (None, None, None))
    monkeypatch.setattr('mcreckit.trainer.trainer.get_dataloader', lambda *a: lambda *a, **kw: object())
    result = instance.fit(object(), saved=False)
    assert calls == [('criteria', False), ('overall', False)]
    assert instance.best_model_state['epoch'] == {'criteria': 2, 'overall': 4}
    assert result == {'criteria_training': {'rmse': 2.}, 'overall_training': {'rmse': 4.}}
