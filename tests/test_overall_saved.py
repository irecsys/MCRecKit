"""disk policy is independent of best-weight restoration and legacy output."""
from conftest import case
from types import SimpleNamespace

import pytest
import torch
from recbole.data import Interaction

from mcreckit.trainer.trainer import OverallRPTrainer
from test_inner_validation import EpochModel


@pytest.mark.parametrize('protocol', ['inner_valid', 'legacy'])
@pytest.mark.parametrize('saved', [False, None, True])
def test_overall_saved_controls_only_disk_not_returned_predictions(tmp_path, monkeypatch, protocol, saved):
    config = case('omo', 'itm', config_dict={
        'use_gpu': False, 'use_tensorboard': False, 'epochs': 3,
        'checkpoint_dir': str(tmp_path), 'cv_protocol': protocol,
        'eval_args': {'split': {'CV': 2, 'parallel': False}},
    })
    model = EpochModel()
    trainer = OverallRPTrainer(config, model, built_datasets=None, fold_id=0)
    def loader():
        fields = {label: torch.ones(2) for label in trainer.label_fields}
        return SimpleNamespace(dataset=SimpleNamespace(inter_feat=Interaction(fields)))
    train, valid = loader(), loader()
    monkeypatch.setattr(trainer.eval_collector, 'data_collect', lambda *args: None)
    monkeypatch.setattr(trainer, '_add_hparam_to_tensorboard', lambda *args: None)
    def train_epoch(*args, **kwargs):
        with torch.no_grad():
            model.weight.add_(1)
            model.runtime.add_(10)
        return 0.0
    monkeypatch.setattr(trainer, '_train_epoch', train_epoch)
    scores = iter([1.0, .5, .2])
    monkeypatch.setattr(trainer, '_valid_epoch', lambda *a, **k: (next(scores), {'recall@10': 1.0}))
    assert trainer.fit(train, valid, saved=saved, verbose=False) == {'recall@10': 1.0}
    assert bool(list(tmp_path.glob('*.pth'))) == bool(saved)
    assert trainer.best_model_state['epoch'] == 0
    # New protocol always restores best in memory; legacy still returns the last model.
    assert model.weight.item() == (1 if protocol == 'inner_valid' else 3)
    assert model.runtime.item() == (10 if protocol == 'inner_valid' else 30)
    if protocol == 'inner_valid':
        with torch.no_grad():model.weight.add_(100)
        assert trainer.best_model_state['state_dict']['weight'].item() == 1
        assert trainer.best_model_state['other_parameter']['runtime'].item() == 10
