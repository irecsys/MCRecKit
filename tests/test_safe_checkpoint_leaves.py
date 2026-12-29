"""Six real single-leaf architectures; actual training, files and prediction roundtrip."""
from conftest import cpu_config, recipe
import copy
import hashlib

import numpy as np
import pytest
import torch
from recbole.utils import init_seed

from mcreckit.data import create_dataset
from mcreckit.data.utils import data_preparation
from mcreckit.utils import get_model, get_trainer
from mcreckit.model.multi_criteria_recommender.criteriarp import CriteriaRP


def equal_state(left, right):
    if torch.is_tensor(left):assert torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        assert left.dtype == right.dtype and np.array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:equal_state(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert type(left) is type(right)
        assert len(left) == len(right)
        for a, b in zip(left, right):equal_state(a, b)
    else:assert left == right


@pytest.fixture(scope='module', autouse=True)
def operator_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(4)
    yield
    torch.set_num_threads(old)


def build(case, tmp_path):
    source_name = {'AE': 'IndAE', 'NeuMF': 'CombRP_Ind_NeuMF', 'OverallRP': 'CombRP_Ind_NeuMF',
                   'MONeuMF': 'CombRP_MONeuMF'}.get(case, case)
    source = recipe(source_name)
    if case == 'mct':
        source.update(learner='sgd', weight_decay=0., lambda_reg=.01, learning_rate=recipe('mct')['learning_rate'])
    if case == 'MONeuMF':
        child = source.pop('criteria_model')
        source.pop('overall_model')
        source.update(child)
        source['model'] = 'MONeuMF'
        source['MULTI_LABEL_FIELD'] += ['rating']
        source['criteria_weights'] = [1.] * len(source['MULTI_LABEL_FIELD'])
    source.update(use_tensorboard=False, show_progress=False, print_loss=False,
                  epochs=1, checkpoint_dir=str(tmp_path / 'saved'))
    source['eval_args']['split'] = {'RS': [.8, .1, .1]}
    for key in ('criteria_model', 'overall_model'):
        if key in source:source[key]['epochs'] = 1
    config = cpu_config(source)
    init_seed(config['seed'], True)
    dataset = create_dataset(config)
    parts = dataset.build()
    model = get_model(config['model'])(config, parts[0])
    parent = get_trainer(config['MODEL_TYPE'], config['model'])(config, model, parts, fold_id=0)
    train, valid, test = data_preparation(config, dataset, parts, use_criteria_model=True)
    parent.fit(train, valid, saved=True, verbose=False, show_progress=False)
    if case in ('NeuMF', 'AE'):leaf = parent.criteria_trainer.general_trainer['app']
    elif case == 'OverallRP':leaf = parent.overall_trainer
    else:leaf = parent
    return leaf, parts, valid


@pytest.mark.parametrize('case', ['mct', 'MONeuMF', 'OverallRP', 'NeuMF', 'AE', 'omo'])
def test_real_leaf_train_safe_disk_fresh_resume_prediction(case, tmp_path, monkeypatch, record_property):
    loads = []
    real_load = torch.load
    def observed(*args, **kwargs):
        loads.append(kwargs.get('weights_only'))
        return real_load(*args, **kwargs)
    monkeypatch.setattr(torch, 'load', observed)
    leaf, parts, _ = build(case, tmp_path)
    payload = torch.load(leaf.saved_model_file, weights_only=True)
    assert payload['format'] == 'MCRecKit.single_leaf'
    config = copy.deepcopy(leaf.config)
    config['checkpoint_dir'] = str(tmp_path / 'fresh')
    # CriteriaRP adapts RecBole NeuMF to rating regression (Identity + MSE).
    # Rebuild through that real factory, not raw RecBole's sigmoid classifier.
    fresh_model = (CriteriaRP(config, parts[0]).general_model if case == 'NeuMF'
                   else type(leaf.model)(config, parts[0]))
    fresh = type(leaf)(config, fresh_model, parts, fold_id=0)
    batch = copy.deepcopy(parts[0].inter_feat[:16])
    if case == 'OverallRP' and leaf.criteria_vector_name not in batch:
        batch[leaf.criteria_vector_name] = torch.stack([batch[k] for k in leaf.label_fields], dim=-1)
    leaf.model.eval()
    with torch.no_grad():expected = leaf.model.predict(copy.deepcopy(batch))
    fresh.resume_checkpoint(leaf.saved_model_file)
    fresh.model.eval()
    with torch.no_grad():actual = fresh.model.predict(copy.deepcopy(batch))
    assert torch.equal(actual, expected)
    expected_hash = hashlib.sha256(expected.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    actual_hash = hashlib.sha256(actual.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    assert actual_hash == expected_hash
    record_property('leaf', case)
    record_property('score_sha256', actual_hash)
    record_property('format', payload['format'])
    record_property('format_version', payload['format_version'])
    record_property('best_epoch', payload['best']['epoch'])
    record_property('current_epoch', payload['current']['epoch'])
    equal_state(leaf.model.state_dict(), fresh.model.state_dict())
    equal_state(leaf.model.other_parameter(), fresh.model.other_parameter())
    equal_state(leaf.optimizer.state_dict(), fresh.optimizer.state_dict())
    assert fresh.start_epoch == 1 and fresh.cur_step == leaf.cur_step
    assert fresh.best_valid_score == leaf.best_valid_score
    equal_state(fresh.best_valid_result, leaf.best_valid_result)
    fresh._restore_cv_best()
    with torch.no_grad():assert torch.equal(fresh.model.predict(copy.deepcopy(batch)), expected)
    assert loads and all(flag is True for flag in loads)
    record_property('all_loads_weights_only', 'True')


@pytest.mark.parametrize('case', ['MONeuMF', 'OverallRP'])
def test_explicit_safe_file_A_wins_over_memory_B_and_no_file_uses_B(case, tmp_path):
    leaf, parts, valid = build(case, tmp_path)
    A = copy.deepcopy(leaf.model.state_dict())
    batch = copy.deepcopy(parts[0].inter_feat[:16])
    if case == 'OverallRP' and leaf.criteria_vector_name not in batch:
        batch[leaf.criteria_vector_name] = torch.stack([batch[k] for k in leaf.label_fields], dim=-1)
    leaf.model.eval()
    with torch.no_grad():prediction_A = leaf.model.predict(copy.deepcopy(batch))
    # Overall owns rating evaluation rather than its parent's ranking loader.
    if case == 'OverallRP':
        _, valid, _ = data_preparation(leaf.config, parts[0], parts, use_criteria_model=True)
    with torch.no_grad():
        for param in leaf.model.parameters():param.add_(.25)
    B = copy.deepcopy(leaf.model.state_dict())
    leaf.best_model_state = {'epoch': 7, 'state_dict': copy.deepcopy(B),
                             'other_parameter': copy.deepcopy(leaf.model.other_parameter())}
    leaf.evaluate(valid, model_file=leaf.saved_model_file, show_progress=False)
    equal_state(leaf.model.state_dict(), A)
    with torch.no_grad():assert torch.equal(leaf.model.predict(copy.deepcopy(batch)), prediction_A)
    leaf.evaluate(valid, show_progress=False)
    equal_state(leaf.model.state_dict(), B)
    # The explicit file is also usable in a fresh instance with no memory snapshot.
    config = copy.deepcopy(leaf.config)
    config['checkpoint_dir'] = str(tmp_path / 'fresh')
    fresh = type(leaf)(config, type(leaf.model)(config, parts[0]), parts, fold_id=0)
    fresh.evaluate(valid, model_file=leaf.saved_model_file, show_progress=False)
    equal_state(fresh.model.state_dict(), A)
    with torch.no_grad():assert torch.equal(fresh.model.predict(copy.deepcopy(batch)), prediction_A)
