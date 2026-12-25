"""Real disk contract for CP-A1--A4; no replacement of torch serialization."""
from conftest import case
import copy

import numpy as np
import pytest
import torch

from mcreckit.trainer.trainer import Trainer
from mcreckit.utils.checkpoint_io import (
    CHECKPOINT_FORMAT, FORMAT_VERSION, CheckpointFormatError,
    decode_value, encode_value, load_safe_checkpoint, load_trusted_legacy_checkpoint,
)
from test_inner_validation import EpochModel


def trainer_at(folder, protocol='inner_valid'):
    config = case('omo', 'itm', config_dict={
        'use_gpu': False, 'use_tensorboard': False, 'checkpoint_dir': str(folder),
        'cv_protocol': protocol, 'epochs': 3,
        'eval_args': {'split': {'CV': 2, 'parallel': False}}})
    return Trainer(config, EpochModel())


def select_best(trainer, epoch=0, weight=1., score=.9):
    with torch.no_grad():
        trainer.model.weight.fill_(weight)
        trainer.model.runtime.fill_(10 * weight)
    trainer.best_valid_score = np.float64(score)
    trainer.best_valid_result = {'recall@10': score}
    trainer._capture_cv_best(epoch)


@pytest.mark.parametrize('value', [np.arange(6, dtype=np.int64).reshape(2, 3),
    np.array([1.25, 3.5], dtype=np.float32), np.float64(.25),
    {'a': [None, True, 7, .2, 'value'], 'b': (torch.tensor([3.]),)}])
def test_codec_real_safe_roundtrip(tmp_path, value):
    file = tmp_path / 'codec.pth'
    torch.save(encode_value(value), file)
    restored = decode_value(torch.load(file, weights_only=True))
    if isinstance(value, np.ndarray):
        assert restored.dtype == value.dtype and restored.shape == value.shape
        assert np.array_equal(restored, value)
    elif isinstance(value, np.generic):
        assert type(restored) is type(value) and restored == value
    else:
        assert restored['a'] == value['a'] and isinstance(restored['b'], tuple)
        assert torch.equal(restored['b'][0], value['b'][0])


@pytest.mark.parametrize('value', [object(), lambda: None, b'x', {1, 2}, 1 + 2j,
                                  np.array(['x'], dtype=object)])
def test_codec_refuses_arbitrary_objects(value):
    with pytest.raises((TypeError, ValueError)):
        encode_value(value)


def test_validation_best_is_safe_and_deduplication_preserves_both_roles(tmp_path, monkeypatch):
    trainer = trainer_at(tmp_path)
    select_best(trainer)
    trainer._save_checkpoint(0, state_role='validation_best')
    raw = torch.load(trainer.saved_model_file, weights_only=True)
    assert raw['format'] == CHECKPOINT_FORMAT and raw['format_version'] == FORMAT_VERSION
    assert raw['state_role'] == 'validation_best' and raw['current_is_best'] is True
    assert raw['current']['state_dict']['weight'].data_ptr() == raw['best']['state_dict']['weight'].data_ptr()
    assert isinstance(raw['config_snapshot'], dict)
    fresh = trainer_at(tmp_path / 'fresh')
    fresh.resume_checkpoint(trainer.saved_model_file)
    assert fresh.model.weight.item() == fresh.best_model_state['state_dict']['weight'].item() == 1
    assert fresh.best_valid_result == {'recall@10': .9}
    fresh.epochs = 2
    monkeypatch.setattr(fresh.eval_collector, 'data_collect', lambda *_: None)
    monkeypatch.setattr(fresh, '_add_hparam_to_tensorboard', lambda *_: None)
    def train(*a, **k):
        with torch.no_grad():fresh.model.weight.fill_(2.)
        return 0.
    monkeypatch.setattr(fresh, '_train_epoch', train)
    monkeypatch.setattr(fresh, '_valid_epoch', lambda *a, **k: (.1, {'recall@10': .1}))
    fresh.fit(object(), object(), saved=False, verbose=False)
    assert fresh.model.weight.item() == 1 and fresh.best_valid_result == {'recall@10': .9}


def test_writer_does_not_silently_relabel_current_as_best(tmp_path):
    trainer = trainer_at(tmp_path)
    select_best(trainer)
    with torch.no_grad():trainer.model.weight.fill_(2.)
    with pytest.raises(ValueError, match='differs from the selected snapshot'):
        trainer._save_checkpoint(0, state_role='validation_best')


@pytest.mark.parametrize('bad', [
    {'__mcreckit_checkpoint_type__': 'ndarray', 'dtype': '<i8', 'shape': [2], 'data': torch.ones(1)},
    {'__mcreckit_checkpoint_type__': 'ndarray', 'dtype': 'O', 'shape': [1], 'data': torch.ones(1)},
    {'__mcreckit_checkpoint_type__': 'other', 'dtype': '<i8', 'data': 1},
])
def test_malformed_codec_tag_is_rejected(bad):
    with pytest.raises(CheckpointFormatError):decode_value(bad)


@pytest.mark.parametrize('new_best', [False, True])
def test_resume_current_B_and_historical_A_then_no_best_or_new_C(tmp_path, monkeypatch, new_best):
    original = trainer_at(tmp_path)
    select_best(original, epoch=0, weight=1., score=.9)
    with torch.no_grad():
        original.model.weight.fill_(2.)
        original.model.runtime.fill_(20.)
    # Create nonempty optimizer state belonging to current B.
    original.model.weight.sum().backward()
    original.optimizer.step()
    original.cur_step = 1
    original._save_checkpoint(1, state_role='current')
    current = copy.deepcopy(original.model.state_dict())
    opt = copy.deepcopy(original.optimizer.state_dict())
    fresh = trainer_at(tmp_path / 'fresh')
    fresh.resume_checkpoint(original.saved_model_file)
    assert torch.equal(fresh.model.weight, current['weight'])
    assert fresh.start_epoch == 2 and fresh.cur_step == 1 and fresh.best_valid_score == .9
    assert fresh.best_model_state['state_dict']['weight'].item() == 1
    for key, state in opt['state'].items():
        for name, value in state.items():
            assert torch.equal(fresh.optimizer.state_dict()['state'][key][name], value)
    monkeypatch.setattr(fresh.eval_collector, 'data_collect', lambda *_: None)
    monkeypatch.setattr(fresh, '_add_hparam_to_tensorboard', lambda *_: None)
    began_at = []
    def epoch(*a, **k):
        began_at.append(fresh.model.weight.detach().clone())
        with torch.no_grad():
            fresh.model.weight.fill_(3.)
            fresh.model.runtime.fill_(30.)
        return 0.
    monkeypatch.setattr(fresh, '_train_epoch', epoch)
    score = 1. if new_best else .1
    monkeypatch.setattr(fresh, '_valid_epoch', lambda *a, **k: (score, {'recall@10': score}))
    fresh.fit(object(), object(), saved=True, verbose=False)
    assert torch.equal(began_at[0], current['weight'])
    assert fresh.model.weight.item() == (3 if new_best else 1)
    assert fresh.model.runtime.item() == (30 if new_best else 10)
    assert fresh.best_valid_result == {'recall@10': score if new_best else .9}
    assert fresh.best_model_state['epoch'] == (2 if new_best else 0)
    if new_best:
        cp = load_safe_checkpoint(fresh.saved_model_file)
        assert cp['best']['epoch'] == 2 and cp['best']['best_valid_result'] == {'recall@10': 1.}
        assert cp['best']['state_dict']['weight'].item() == 3


def test_new_best_result_and_weights_are_same_epoch(tmp_path, monkeypatch):
    trainer = trainer_at(tmp_path)
    trainer.epochs = 2
    monkeypatch.setattr(trainer.eval_collector, 'data_collect', lambda *_: None)
    monkeypatch.setattr(trainer, '_add_hparam_to_tensorboard', lambda *_: None)
    def epoch(epoch, **kw):
        with torch.no_grad():trainer.model.weight.fill_(epoch + 1)
        return 0.
    monkeypatch.setattr(trainer, '_train_epoch', lambda data, idx, **kw: epoch(idx))
    results = iter([(.2, {'recall@10': .2}), (.8, {'recall@10': .8})])
    monkeypatch.setattr(trainer, '_valid_epoch', lambda *a, **k: next(results))
    trainer.fit(object(), object(), saved=True, verbose=False)
    cp = load_safe_checkpoint(trainer.saved_model_file)
    assert cp['best']['epoch'] == 1 and cp['best']['state_dict']['weight'].item() == 2
    assert cp['best']['best_valid_score'] == .8
    assert cp['best']['best_valid_result'] == {'recall@10': .8}


def legacy_file(trainer, file):
    torch.save({'config': trainer.config, 'state_dict': trainer.model.state_dict(),
                'other_parameter': trainer.model.other_parameter(),
                'optimizer': trainer.optimizer.state_dict(), 'epoch': 0,
                'cur_step': 0, 'best_valid_score': .9}, file)


def test_legacy_requires_explicit_trust_and_never_becomes_best(tmp_path, monkeypatch):
    original = trainer_at(tmp_path)
    select_best(original)
    file = tmp_path / 'legacy.pth'
    legacy_file(original, file)
    calls = []
    real_load = torch.load
    def observe(*a, **kw):
        calls.append(kw.get('weights_only'))
        return real_load(*a, **kw)
    monkeypatch.setattr(torch, 'load', observe)
    with pytest.raises(CheckpointFormatError, match='MIGRATION'):
        load_safe_checkpoint(file)
    assert calls == [True]
    with pytest.raises(CheckpointFormatError, match='MIGRATION'):
        load_trusted_legacy_checkpoint(file)


@pytest.mark.parametrize('mutation', ['version', 'missing', 'wrong_type', 'missing_best', 'identity'])
def test_safe_schema_fail_fast(tmp_path, mutation):
    trainer = trainer_at(tmp_path)
    select_best(trainer)
    trainer._save_checkpoint(0, state_role='validation_best')
    cp = torch.load(trainer.saved_model_file, weights_only=True)
    if mutation == 'version':cp['format_version'] = 999
    elif mutation == 'missing':del cp['current']['optimizer']
    elif mutation == 'wrong_type':cp['current']['epoch'] = '0'
    elif mutation == 'missing_best':cp['best'] = None
    else:cp['identity']['model_class'] = 'wrong.Model'
    file = tmp_path / 'bad.pth'
    torch.save(cp, file)
    with pytest.raises((CheckpointFormatError, ValueError)):
        trainer_at(tmp_path / 'fresh').resume_checkpoint(file)
