"""Validation-only prediction policy; training and final prediction stay native."""
from conftest import case
import hashlib
import logging
import copy
from types import SimpleNamespace

import pytest
import torch
from recbole.data import Interaction
from recbole.utils import EvaluatorType

from mcreckit.data import create_dataset
from mcreckit.model.multi_criteria_recommender.jointrp import JointRP
from mcreckit.model.multi_criteria_recommender.overallrp import OverallRP
from mcreckit.trainer.trainer import Trainer, JointRPTrainer
from mcreckit.utils import get_model
from mcreckit.utils.validation import rating_validation_errors


class ScoreModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(9.))
        self.calls = 0

    def predict(self, interaction):
        self.calls += 1
        return self.weight.expand(len(interaction))

    def other_parameter(self):return {}
    def load_other_parameter(self, value):pass


class JointScore(JointRP, ScoreModel):
    def __init__(self):
        ScoreModel.__init__(self)
        self.USER_ID, self.ITEM_ID = 'user_id', 'item_id'
        self.eval_mode, self.sorting_weight = 'labeled', 0
        self.clamp = lambda value: value.clamp(1, 5)

    def forward(self, users, items):
        self.calls += 1
        return self.weight.expand(len(users), 2)


class OverallScore(OverallRP, ScoreModel):
    def __init__(self):ScoreModel.__init__(self)
    def predict_raw(self, interaction):return ScoreModel.predict(self, interaction)
    def predict(self, interaction):return ScoreModel.predict(self, interaction).clamp(1, 5)


class ValueLoader:
    def __init__(self, vector=False):
        fields = {'user_id': torch.tensor([1, 2]), 'item_id': torch.tensor([1, 2]),
                  'rating': torch.tensor([5., 5.]), 'a': torch.tensor([5., 5.]),
                  'b': torch.tensor([5., 5.])}
        if vector:fields['CRITERIA_VECTOR'] = torch.full((2, 2), 5.)
        self.batch = Interaction(fields)
        self.dataset = SimpleNamespace(inter_feat=self.batch)
    def __iter__(self):return iter([(self.batch, None, None, None)])
    def __len__(self):return 1


def trainer(tmp_path, mode=None, model=None, joint=False, **updates):
    cfg = case('omo', 'itm', config_dict={
        'use_gpu': False, 'use_tensorboard': False, 'epochs': 2, 'stopping_step': 2,
        'checkpoint_dir': str(tmp_path), 'metrics': ['RMSE', 'MAE'], 'valid_metric': 'RMSE',
        'MULTI_LABEL_FIELD': ['a', 'b'], 'eval_batch_size': 4,
        'eval_args': {'split': {'CV': 2, 'parallel': False}, 'mode': 'labeled'},
        **({} if mode is None else {'valid_prediction': mode}), **updates})
    cls = JointRPTrainer if joint else Trainer
    return cls(cfg, model or ScoreModel())


@pytest.mark.parametrize('joint', [False, True])
def test_default_is_raw_and_clipped_is_strict_with_paired_logs(tmp_path, caplog, joint):
    model = JointScore() if joint else ScoreModel()
    instance = trainer(tmp_path, model=model, joint=joint)
    assert instance.valid_prediction == 'raw'
    data = ValueLoader(vector=joint)
    rng = torch.get_rng_state().clone()
    with caplog.at_level(logging.INFO):
        raw, _ = instance._valid_epoch(data)
        instance.valid_prediction = 'clipped'
        clipped, _ = instance._valid_epoch(data)
    assert (raw, clipped) == (4., 0.)
    assert model.calls == 2 and torch.equal(rng, torch.get_rng_state())
    assert instance.last_validation_errors == {
        'raw': {'rmse': 4., 'mae': 4.}, 'clipped': {'rmse': 0., 'mae': 0.}, 'selected': 'clipped'}
    assert 'selected=raw' in caplog.text and 'selected=clipped' in caplog.text
    assert "raw={'rmse': 4.0" in caplog.text and "clipped={'rmse': 0.0" in caplog.text
    # Final evaluation stays native: JointRP clips; a scalar child stays raw.
    result, _ = instance.evaluate(data, load_best_model=False)
    assert result['rmse'] == (0. if joint else 4.)


@pytest.mark.parametrize('mode,epoch,weight', [('raw', 1, 4.5), ('clipped', 0, 9.)])
@pytest.mark.parametrize('model_kind', ['scalar', 'joint', 'overall'])
def test_policy_selects_different_best_epochs_and_restores_in_memory(
        tmp_path, monkeypatch, mode, epoch, weight, model_kind):
    joint = model_kind == 'joint'
    model = {'scalar': ScoreModel, 'joint': JointScore, 'overall': OverallScore}[model_kind]()
    instance = trainer(tmp_path, mode, model, joint)
    monkeypatch.setattr(instance.eval_collector, 'data_collect', lambda *args: None)
    def step(data, epoch_idx, **kwargs):
        with torch.no_grad():instance.model.weight.fill_([9., 4.5][epoch_idx])
        return 0.
    monkeypatch.setattr(instance, '_train_epoch', step)
    instance.fit(ValueLoader(joint), ValueLoader(joint), saved=False, verbose=False)
    assert instance.best_model_state['epoch'] == epoch
    assert instance.model.weight.item() == weight
    assert not list(tmp_path.glob('*.pth'))


@pytest.mark.parametrize('mode', ['raw', 'clipped'])
def test_overall_validation_uses_policy_but_final_prediction_is_unchanged(tmp_path, mode, caplog):
    instance = trainer(tmp_path, mode, OverallScore())
    with caplog.at_level(logging.INFO):
        score, _ = instance._valid_epoch(ValueLoader())
    assert score == (4. if mode == 'raw' else 0.)
    assert instance.last_validation_errors['selected'] == mode
    assert instance.last_validation_errors['raw'] == {'rmse': 4., 'mae': 4.}
    assert instance.last_validation_errors['clipped'] == {'rmse': 0., 'mae': 0.}
    assert 'raw=' in caplog.text and 'clipped=' in caplog.text
    assert instance._validation_prediction_batches is None
    assert instance.evaluate(ValueLoader(), load_best_model=False)[0]['rmse'] == 0.


def test_batch_splitting_predicts_once_and_logs_do_not_evaluate_twice(tmp_path, monkeypatch):
    instance = trainer(tmp_path, eval_batch_size=1)
    calls = []
    native = instance.evaluator.evaluate
    monkeypatch.setattr(instance.evaluator, 'evaluate', lambda struct: (calls.append(1), native(struct))[1])
    assert instance._valid_epoch(ValueLoader())[0] == 4.
    assert calls == [1] and instance.model.calls == 2  # two chunks, no logging forward


def test_ranking_validation_keeps_native_path(tmp_path, monkeypatch):
    instance = trainer(tmp_path, 'clipped')
    instance.eval_type = EvaluatorType.RANKING
    instance.valid_metric = 'recall@10'
    def evaluate(*args, **kwargs):
        assert instance._validation_prediction_batches is None
        return {'recall@10': .5}, 0
    monkeypatch.setattr(instance, 'evaluate', evaluate)
    assert instance._valid_epoch(ValueLoader())[0] == .5
    assert instance.last_validation_errors is None


def test_evaluation_failure_restores_native_prediction_context(tmp_path, monkeypatch):
    instance = trainer(tmp_path)
    def fail(*args, **kwargs):raise RuntimeError('evaluation failed')
    monkeypatch.setattr(instance, 'evaluate', fail)
    with pytest.raises(RuntimeError, match='evaluation failed'):instance._valid_epoch(ValueLoader())
    assert instance._validation_prediction_batches is None


@pytest.mark.parametrize('mode', [None, 'unexpected', 0])
def test_explicit_invalid_policy_errors(tmp_path, mode):
    with pytest.raises(ValueError, match='valid_prediction'):
        trainer(tmp_path, valid_prediction=mode)


@pytest.mark.parametrize('template', ['CombRP_Ind_NeuMF'])
def test_real_non_mon_child_default_preserves_native_prediction_and_hash(tmp_path, template):
    cfg = case(template, 'itm', config_dict={
        'use_gpu': False, 'use_tensorboard': False, 'checkpoint_dir': str(tmp_path)})
    dataset = create_dataset(cfg).build()[0][0]
    parent = get_model(cfg['model'])(cfg, dataset)
    child_cfg = copy.deepcopy(cfg)
    child_cfg.final_config_dict.update(child_cfg.final_config_dict.pop('criteria_model'))
    child_cfg['LABEL_FIELD'] = cfg['MULTI_LABEL_FIELD'][0]
    child_cfg['metrics'], child_cfg['valid_metric'] = ['RMSE', 'MAE'], 'RMSE'
    child_cfg['eval_type'] = EvaluatorType.VALUE
    if template.startswith('CombRP'):
        child = parent.criteria_model.general_model
        child.LABEL = child_cfg['LABEL_FIELD']
        if hasattr(child, 'bind_training_data'):child.bind_training_data(dataset)
    else:child = parent.criteria_model[0]
    child.eval()
    instance = Trainer(child_cfg, child)
    interaction = dataset.inter_feat[:4]
    with torch.no_grad():
        native = child.predict(interaction)
        instance._validation_prediction_batches = {'raw': [], 'clipped': [], 'labels': []}
        selected = instance._validation_predict(interaction, len(interaction))
    assert torch.equal(native, selected)
    digest = lambda value: hashlib.sha256(value.detach().cpu().numpy().tobytes()).hexdigest()
    assert digest(native) == digest(selected)
    instance.valid_prediction = 'clipped'
    with torch.no_grad():clipped = instance._validation_predict(interaction, len(interaction))
    assert torch.equal(clipped, native.clamp(*cfg['RATING_RANGE']))


def test_paired_joint_error_is_mean_of_per_criterion_errors_without_auc():
    cfg = {'metric_decimal_place': 4}
    labels = torch.tensor([[1., 5.], [3., 4.]])
    scores = torch.tensor([[0., 7.], [2., 4.]])
    assert rating_validation_errors(labels, scores, cfg) == {'rmse': 1.2071, 'mae': 1.}
