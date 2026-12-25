"""CP-A5: complete OMO prediction state across protocols; no incomplete restore."""
from conftest import cpu_config, recipe
import copy
import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch
from recbole.utils import init_seed

from mcreckit.data import create_dataset
from mcreckit.data.utils import data_preparation
from mcreckit.utils import get_model, get_trainer
from mcreckit.utils.checkpoint_io import CheckpointFormatError, encode_value, load_safe_checkpoint


REQUIRED = ('total_similarity', 'user_mean_ratings', 'rating_matrix',
            'agg_rating_matrix', 'interaction_mask')
INCOMPLETE = 'OMOMany checkpoint is incomplete'


def exact(left, right):
    if torch.is_tensor(left):
        assert left.dtype == right.dtype and left.shape == right.shape and torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        assert left.dtype == right.dtype and np.array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            exact(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right) and len(left) == len(right)
        for a, b in zip(left, right):
            exact(a, b)
    else:
        assert left == right


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


@pytest.fixture(scope='module')
def trained(tmp_path_factory):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    cases = {}
    try:
        for protocol in ('legacy', 'inner_valid', 'rs3'):
            folder = tmp_path_factory.mktemp('omo-' + protocol)
            source = recipe('omo')
            source.update(use_tensorboard=False, epochs=1,
                          checkpoint_dir=str(folder / 'saved'),
                          cv_protocol='legacy' if protocol == 'legacy' else 'inner_valid')
            source['eval_args']['split'] = ({'RS': [.8, .1, .1]} if protocol == 'rs3'
                                            else {'CV': 2, 'parallel': False, 'num_processes': 1})
            config = cpu_config(source)
            init_seed(config['seed'], True)
            dataset = create_dataset(config)
            built = dataset.build()
            parts = built[0] if isinstance(built[0], (list, tuple)) else built
            model = get_model(config['model'])(config, parts[0])
            trainer = get_trainer(config['MODEL_TYPE'], config['model'])(config, model, parts, fold_id=0)
            train, valid, test = data_preparation(config, dataset, parts, use_criteria_model=True)
            trainer.fit(train, valid, saved=True, verbose=False, show_progress=False)
            cases[protocol] = (trainer, parts, valid if protocol == 'legacy' else test)
        yield cases
    finally:
        torch.set_num_threads(old_threads)


def fresh(case, folder):
    original, parts, _ = case
    config = copy.deepcopy(original.config)
    config['checkpoint_dir'] = str(folder)
    model = get_model(config['model'])(config, parts[0])
    return type(original)(config, model, parts, fold_id=0)


def snapshot(trainer):
    return copy.deepcopy({
        'state': trainer.model.state_dict(), 'aux': trainer.model.other_parameter(),
        'optimizer': trainer.optimizer.state_dict(), 'start_epoch': trainer.start_epoch,
        'cur_step': trainer.cur_step, 'best_valid_score': trainer.best_valid_score,
        'best': trainer.best_model_state,
    })


@pytest.mark.parametrize('protocol', ['legacy', 'inner_valid', 'rs3'])
def test_real_complete_safe_roundtrip_all_protocols(trained, protocol, tmp_path, record_property):
    leaf, parts, evaluation = trained[protocol]
    file = Path(leaf.saved_model_file)
    raw = torch.load(file, weights_only=True)
    assert raw['format'] == 'MCRecKit.single_leaf' and raw['format_version'] == 1
    assert set(REQUIRED).issubset(raw['current']['other_parameter'])
    restored = fresh(trained[protocol], tmp_path / 'fresh')
    batch = copy.deepcopy(parts[0].inter_feat[:128])
    leaf.model.eval()
    with torch.no_grad():
        expected = leaf.model.predict(copy.deepcopy(batch))
    # A stale derived cache must not survive restoration, including legacy.
    restored.model.diff_matrix = torch.full_like(leaf.model.rating_matrix, 99.)
    restored.resume_checkpoint(file)
    assert not hasattr(restored.model, 'diff_matrix')
    exact(leaf.model.state_dict(), restored.model.state_dict())
    exact(leaf.optimizer.state_dict(), restored.optimizer.state_dict())
    exact(leaf.model.other_parameter(), restored.model.other_parameter())
    assert restored.start_epoch == 1 and restored.cur_step == leaf.cur_step
    for name in REQUIRED:
        before, after = getattr(leaf.model, name), getattr(restored.model, name)
        assert torch.is_tensor(before) and torch.is_tensor(after)
        exact(before, after)
        assert digest(before) == digest(after)
        record_property(name + '_sha256', digest(after))
    with torch.no_grad():
        actual = restored.model.predict(copy.deepcopy(batch))
    exact(expected, actual)
    record_property('prediction_sha256', digest(actual))
    record_property('checkpoint_sha256', hashlib.sha256(file.read_bytes()).hexdigest())
    record_property('protocol', protocol)
    # Explicit evaluate really loads the same file in a second new instance.
    evaluating = fresh(trained[protocol], tmp_path / 'evaluating')
    metrics, epoch = evaluating.evaluate(evaluation, model_file=str(file), show_progress=False)
    assert metrics and epoch == 0
    with torch.no_grad():
        exact(expected, evaluating.model.predict(copy.deepcopy(batch)))
    exact(leaf.model.other_parameter(), evaluating.model.other_parameter())


@pytest.mark.parametrize('missing', ['all', *REQUIRED])
@pytest.mark.parametrize('route', ['safe-load', 'safe-evaluate', 'safe-resume'])
def test_incomplete_files_rejected_before_model_optimizer_or_prediction(trained, missing, route,
                                                                       tmp_path, monkeypatch):
    case = trained['legacy']
    leaf, _, evaluation = case
    cp = load_safe_checkpoint(leaf.saved_model_file)
    aux = copy.deepcopy(cp['current']['other_parameter'])
    if missing == 'all':
        aux = {}
    else:
        aux.pop(missing)
    target = fresh(case, tmp_path / 'fresh')
    before = snapshot(target)
    current = copy.deepcopy(cp['current'])
    current['other_parameter'] = aux
    current['state_dict']['dummy_param'].fill_(99.)
    file = tmp_path / 'incomplete.pth'
    if route.startswith('trusted'):
        torch.save({'config': leaf.config, **{k: current[k] for k in
                   ('state_dict', 'other_parameter', 'optimizer', 'epoch', 'cur_step', 'best_valid_score')}}, file)
    else:
        cp['state_role'], cp['current_is_best'] = 'current', False
        cp['current'] = current
        torch.save(encode_value(cp), file)

    def forbidden_predict(*args, **kwargs):
        pytest.fail('Incomplete checkpoint must be rejected before predicting')

    monkeypatch.setattr(target.model, 'predict', forbidden_predict)
    with pytest.raises(ValueError, match=INCOMPLETE):
        if route == 'safe-load':
            target._load_prediction_state(target._load_checkpoint_file(file)['current'])
        elif route == 'safe-evaluate':
            target.evaluate(evaluation, model_file=str(file))
        elif route == 'safe-resume':
            target.resume_checkpoint(file)
        elif route == 'trusted-load':
            target.load_trusted_legacy_checkpoint(file)
        elif route == 'trusted-evaluate':
            target.evaluate_trusted_legacy_checkpoint(evaluation, file)
        else:
            target.resume_trusted_legacy_checkpoint(file)
    exact(before, snapshot(target))


@pytest.mark.parametrize('missing', REQUIRED)
def test_incomplete_historical_best_rejected_before_applying_current(trained, missing, tmp_path):
    case = trained['inner_valid']
    cp = load_safe_checkpoint(case[0].saved_model_file)
    cp['state_role'], cp['current_is_best'] = 'current', False
    cp['current']['state_dict']['dummy_param'] = torch.tensor([99.])
    cp['best']['other_parameter'].pop(missing)
    file = tmp_path / 'incomplete-best.pth'
    torch.save(encode_value(cp), file)
    target = fresh(case, tmp_path / 'fresh')
    before = snapshot(target)
    with pytest.raises(ValueError, match=INCOMPLETE):
        target.resume_checkpoint(file)
    exact(before, snapshot(target))


@pytest.mark.parametrize('name', REQUIRED)
def test_none_aux_is_not_a_complete_tensor_state(trained, name, tmp_path):
    target = fresh(trained['legacy'], tmp_path)
    aux = copy.deepcopy(trained['legacy'][0].model.other_parameter())
    aux[name] = None
    before = snapshot(target)
    with pytest.raises(ValueError, match=INCOMPLETE):
        target.model.load_other_parameter(aux)
    exact(before, snapshot(target))


def test_safe_default_rejects_old_pickle_without_unsafe_fallback(trained, tmp_path, monkeypatch):
    case = trained['legacy']
    leaf = case[0]
    file = tmp_path / 'old-pickle.pth'
    torch.save({'config': leaf.config, 'state_dict': leaf.model.state_dict(), 'other_parameter': {},
                'optimizer': leaf.optimizer.state_dict(), 'epoch': 0, 'cur_step': 0,
                'best_valid_score': leaf.best_valid_score}, file)
    calls = []
    real_load = torch.load

    def observed_load(*args, **kwargs):
        calls.append(kwargs.get('weights_only'))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, 'load', observed_load)
    target = fresh(case, tmp_path / 'fresh')
    with pytest.raises(CheckpointFormatError, match='MIGRATION.md'):
        target.resume_checkpoint(file)
    assert calls == [True]


def test_writer_refuses_uninitialized_aux_instead_of_creating_incomplete_file(trained, tmp_path):
    target = fresh(trained['legacy'], tmp_path)
    file = Path(target.saved_model_file)
    assert not file.exists()
    with pytest.raises(ValueError, match=INCOMPLETE):
        target._save_checkpoint(0, state_role='current')
    assert not file.exists()


@pytest.mark.parametrize('protocol', ['legacy', 'inner_valid', 'rs3'])
def test_saving_does_not_change_live_parameters_optimizer_aux_or_prediction(trained, protocol, tmp_path):
    leaf, parts, _ = trained[protocol]
    batch = copy.deepcopy(parts[0].inter_feat[:128])
    with torch.no_grad():
        prediction = leaf.model.predict(copy.deepcopy(batch)).clone()
    before = snapshot(leaf)
    identities = (id(leaf.model), id(leaf.optimizer),
                  [id(p) for group in leaf.optimizer.param_groups for p in group['params']])
    original_file = leaf.saved_model_file
    try:
        leaf.saved_model_file = str(tmp_path / 'observational-save.pth')
        leaf._save_checkpoint(0, state_role='validation_best')
    finally:
        leaf.saved_model_file = original_file
    assert identities == (id(leaf.model), id(leaf.optimizer),
                          [id(p) for group in leaf.optimizer.param_groups for p in group['params']])
    exact(before, snapshot(leaf))
    with torch.no_grad():
        exact(prediction, leaf.model.predict(copy.deepcopy(batch)))
