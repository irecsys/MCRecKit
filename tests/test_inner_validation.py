"""Independent outer test folds, rule B, cache identity, and best-epoch prediction state."""
from conftest import case, ROOT
import copy
import json
import logging
from pathlib import Path

import numpy as np
import pytest
import torch
from recbole.data.interaction import Interaction

from mcreckit.config import MCConfig
from mcreckit.config.cv import uses_inner_validation, validate_cv_protocol
from mcreckit.data import create_dataset
from mcreckit.data.dataset.mcdataset import MCDataset
from mcreckit.model.multi_criteria_recommender.omomany import OMOMany
from mcreckit.trainer.trainer import Trainer
from mcreckit.utils import workflow_tools


@pytest.fixture
def toy(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ds = MCDataset.__new__(MCDataset)
    ds.config = {'dataset': 'inner-test', 'seed': 2024, 'cv_protocol': 'inner_valid',
                 'cv_valid_ratio': 0.1, 'threshold': {'rating': 3},
                 'USER_ID_FIELD': 'user', 'ITEM_ID_FIELD': 'item', 'RATING_FIELD': 'rating',
                 'TIME_FIELD': None, 'eval_args': {'order': 'RO', 'split': {'CV': 5}}}
    ds.uid_field = 'user'
    ds.logger = logging.getLogger('inner-test')
    users = np.repeat(np.arange(1, 8), [1, 2, 9, 10, 11, 25, 40])
    ds.inter_feat = Interaction({'user': torch.tensor(users), 'item': torch.arange(len(users)),
                                 'rating': torch.full((len(users),), 5.0)})
    ds._drop_unused_col = lambda: None
    return ds


def rows(part):
    return part.inter_feat['item'].tolist()


def test_rule_b_keeps_outer_tests_and_splits_only_their_complements(toy):
    old = toy._build_userwise_cv_indices(5, toy.inter_feat['user'].numpy(), 2024)
    splits = toy.split_by_folds(5, 'user')
    tests = []
    for (train, valid, test), (outer_train, outer_test) in zip(splits, old):
        assert rows(test) == outer_test.tolist()
        assert set(rows(train)) | set(rows(valid)) == set(outer_train)
        assert not set(rows(train)) & set(rows(valid))
        assert not (set(rows(train)) | set(rows(valid))) & set(rows(test))
        outer_users = toy.inter_feat['user'][outer_train]
        for user in torch.unique(outer_users):
            n = int((outer_users == user).sum())
            m = int((valid.inter_feat['user'] == user).sum())
            assert m == n // 10
            assert int((train.inter_feat['user'] == user).sum()) == n - m >= 1
        tests.extend(rows(test))
    assert sorted(tests) == list(range(len(toy)))


def test_new_cache_roundtrip_preserves_three_arrays_and_global_rng(toy, monkeypatch):
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state().clone()
    cold = toy.split_by_folds(5, 'user')
    metadata = toy._get_cv_cache_metadata(5, 'user')
    path = toy._get_cv_cache_file(metadata)
    with np.load(path, allow_pickle=False) as cache:
        stored = json.loads(cache['metadata'].item())
        assert stored['format_version'] == 1
        assert all(f'valid_{f}' in cache for f in range(5))
        assert stored['identity']['inner_validation']['seed_source'] == 'master_seed'
        assert stored['identity']['inner_validation']['master_seed'] == 2024
    monkeypatch.setattr(toy, '_build_userwise_cv_indices', lambda *a: pytest.fail('cold outer split'))
    monkeypatch.setattr(toy, '_split_inner_validation', lambda *a: pytest.fail('cold inner split'))
    warm = toy.split_by_folds(5, 'user')
    assert [[rows(p) for p in fold] for fold in cold] == [[rows(p) for p in fold] for fold in warm]
    now = np.random.get_state()
    assert numpy_state[0] == now[0] and numpy_state[2:] == now[2:]
    np.testing.assert_array_equal(numpy_state[1], now[1])
    assert torch.equal(torch_state, torch.get_rng_state())


@pytest.mark.parametrize('damage', ['missing', 'overlap', 'dtype', 'rank', 'empty', 'wrong_count', 'out_of_range'])
def test_invalid_validation_cache_is_rejected_and_rebuilt(toy, damage):
    expected = toy.split_by_folds(5, 'user')
    metadata = toy._get_cv_cache_metadata(5, 'user')
    path = toy._get_cv_cache_file(metadata)
    with np.load(path, allow_pickle=False) as cache:
        data = {k: cache[k] for k in cache.files}
    if damage == 'missing':
        del data['valid_0']
    elif damage == 'overlap':
        data['valid_0'][0] = data['test_0'][0]
    elif damage == 'dtype':
        data['valid_0'] = data['valid_0'].astype(float)
    elif damage == 'rank':
        data['valid_0'] = data['valid_0'].reshape(1, -1)
    elif damage == 'empty':
        data['train_0'] = np.r_[data['train_0'], data['valid_0']]
        data['valid_0'] = np.array([], dtype=np.int64)
    elif damage == 'wrong_count':
        # Valid index set and full coverage, but violates rule B's per-user counts.
        data['train_0'] = np.r_[data['train_0'], data['valid_0'][:1]]
        data['valid_0'] = data['valid_0'][1:]
    else:
        data['valid_0'][0] = len(toy)
    np.savez_compressed(path, **data)
    assert toy._load_cached_cv_indices(path, metadata) is None
    rebuilt = toy.split_by_folds(5, 'user')
    assert [[rows(p) for p in fold] for fold in rebuilt] == [[rows(p) for p in fold] for fold in expected]


def test_retry_seed_does_not_replace_the_inner_master_seed(toy, monkeypatch):
    feasible = toy._is_userwise_cv_feasible
    calls = []
    def third(candidate, *args):
        calls.append(1)
        return len(calls) >= 3 and feasible(candidate, *args)
    monkeypatch.setattr(toy, '_is_userwise_cv_feasible', third)
    actual = toy.split_by_folds(5, 'user')
    metadata = toy._get_cv_cache_metadata(5, 'user')
    with np.load(toy._get_cv_cache_file(metadata), allow_pickle=False) as cache:
        stored = json.loads(cache['metadata'].item())
    settings = stored['identity']['inner_validation']
    assert stored['result']['split_seed'] == 2026
    assert settings['seeds'] == [1002027, 2002030, 3002033, 4002036, 5002039]
    # Independently construct this retry's outer rows, with the unchanged master-seed inner shuffle.
    for f, (train, valid, test) in enumerate(actual):
        outer = toy._build_userwise_cv_indices(5, toy.inter_feat['user'].numpy(), 2026)[f][0]
        rng = np.random.RandomState(settings['seeds'][f])
        selected = []
        for user in sorted(set(toy.inter_feat['user'][outer].tolist())):
            positions = outer[toy.inter_feat['user'][outer].numpy() == user].copy()
            rng.shuffle(positions)
            selected.extend(positions[:len(positions) // 10])
        assert rows(valid) == selected


@pytest.mark.parametrize('key,value', [('ratio', 0.2), ('master_seed', 2025),
                                     ('sampling_rule', 'other'), ('seed_source', 'retry'),
                                     ('seeds', [1, 2, 3, 4, 5])])
def test_inner_identity_changes_invalidate_cache(toy, key, value):
    toy.split_by_folds(5, 'user')
    metadata = toy._get_cv_cache_metadata(5, 'user')
    changed = copy.deepcopy(metadata)
    changed['identity']['inner_validation'][key] = value
    assert toy._get_cv_cache_file(metadata) != toy._get_cv_cache_file(changed)
    assert toy._load_cached_cv_indices(toy._get_cv_cache_file(metadata), changed) is None


def test_legacy_and_inner_cache_names_and_layouts_are_separate(toy):
    new = toy._get_cv_cache_metadata(5, 'user')
    toy.config['cv_protocol'] = 'legacy'
    old = toy._get_cv_cache_metadata(5, 'user')
    assert 'inner_validation' not in old['identity']
    assert toy._get_cv_cache_file(new) != toy._get_cv_cache_file(old)
    assert all(len(fold[2]) == 0 for fold in toy.split_by_folds(5, 'user'))


def test_tiny_ratio_does_not_force_sparse_users_into_validation(toy):
    toy.config['cv_valid_ratio'] = 0.01
    with pytest.raises(ValueError, match='no inner validation samples.*rule B'):
        toy.split_by_folds(5, 'user')
    assert not list(Path('log/split_cache').glob('*.npz'))


def test_empty_outer_test_cannot_fall_back_to_inner_validation(toy):
    all_rows = np.arange(len(toy))
    with pytest.raises(ValueError, match='nonempty training and outer test'):
        toy._split_inner_validation([[all_rows, np.array([], dtype=np.int64)]],
                                     toy._inner_validation_identity(1))


def test_ungrouped_outer_cv_still_has_independent_userwise_inner_validation(toy):
    from sklearn.model_selection import KFold
    actual = toy.split_by_folds(5)
    for fold, (_, test) in zip(actual, KFold(n_splits=5, random_state=233, shuffle=True).split(np.arange(len(toy)))):
        assert rows(fold[2]) == test.tolist()
        assert len(fold[1]) > 0
    assert not Path('log/split_cache').exists()


@pytest.mark.parametrize('ratio', [0, 1, -0.1, 1.1, None, True, '0.1', float('nan'), float('inf')])
def test_invalid_cv_ratios_are_rejected(ratio):
    # Validate raw settings too: RecBole normalizes numeric strings to numbers
    # before MCConfig receives them, so this explicitly exercises invalid types.
    with pytest.raises(ValueError, match='cv_valid_ratio'):
        validate_cv_protocol({'eval_args': {'split': {'CV': 5}}, 'cv_valid_ratio': ratio})
    if not isinstance(ratio, str):
        with pytest.raises(ValueError, match='cv_valid_ratio'):
            case('omo', 'itm', config_dict={'cv_valid_ratio': ratio})


def test_missing_parameters_default_to_new_protocol():
    config = MCConfig(model='OMOMany', dataset='itm', config_dict={})
    assert config['cv_protocol'] == 'inner_valid'
    assert config['cv_valid_ratio'] == 0.1


def test_unknown_cv_protocol_is_rejected():
    with pytest.raises(ValueError, match='cv_protocol'):
        case('omo', 'itm', config_dict={'cv_protocol': 'typo'})


@pytest.mark.parametrize('split', [{'RS': [0.8, 0.2]}, {'RS': [0.8, 0.1, 0.1]}, {'LS': 'valid_and_test'}])
def test_non_cv_does_not_activate_new_restoration_or_validate_ignored_ratio(split):
    config = case('omo', 'itm', config_dict={
        'eval_args': {'split': split}, 'cv_valid_ratio': 0})
    assert not uses_inner_validation(config)


class EpochModel(torch.nn.Module):
    """A real parameter and mutable non-parameter prediction state."""
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.runtime = torch.zeros(1)
    def other_parameter(self):
        return {'runtime': self.runtime}
    def load_other_parameter(self, state):
        if state:
            self.runtime = state['runtime']


def scripted_trainer(tmp_path, monkeypatch, protocol='inner_valid', split=None, model=None):
    config = case('omo', 'itm', config_dict={
        'use_gpu': False, 'use_tensorboard': False, 'epochs': 3,
        'checkpoint_dir': str(tmp_path), 'cv_protocol': protocol,
        'eval_args': {'split': split or {'CV': 5, 'parallel': False}},
    })
    trainer = Trainer(config, model or EpochModel())
    monkeypatch.setattr(trainer.eval_collector, 'data_collect', lambda *a: None)
    monkeypatch.setattr(trainer, '_add_hparam_to_tensorboard', lambda *a: None)
    def train_epoch(*args, **kwargs):
        with torch.no_grad():
            trainer.model.weight.add_(1)
            trainer.model.runtime.add_(10)
        return 0.0
    monkeypatch.setattr(trainer, '_train_epoch', train_epoch)
    scores = iter([1.0, 0.5, 0.2])
    monkeypatch.setattr(trainer, '_valid_epoch', lambda *a, **k: (next(scores), {'recall@10': 1.0}))
    return trainer


@pytest.mark.parametrize('saved', [False, None, True])
def test_fit_returns_with_independent_best_weights_and_prediction_state(tmp_path, monkeypatch, saved):
    trainer = scripted_trainer(tmp_path, monkeypatch)
    trainer.fit(object(), object(), saved=saved, verbose=False)
    assert trainer.model.weight.item() == 1
    assert trainer.model.runtime.item() == 10
    assert trainer.best_model_state['epoch'] == 0
    with torch.no_grad():
        trainer.model.weight.add_(100)
        trainer.model.runtime.add_(100)
    assert trainer.best_model_state['state_dict']['weight'].item() == 1
    assert trainer.best_model_state['other_parameter']['runtime'].item() == 10
    assert bool(list(tmp_path.glob('*.pth'))) == bool(saved)


@pytest.mark.parametrize('protocol,split', [('legacy', None), ('inner_valid', {'RS': [0.8, 0.1, 0.1]})])
def test_legacy_last_epoch_and_approved_holdout_best_epoch(tmp_path, monkeypatch, protocol, split):
    trainer = scripted_trainer(tmp_path, monkeypatch, protocol, split)
    trainer.fit(object(), object(), saved=False, verbose=False)
    expected = 3 if protocol == 'legacy' else 1
    assert trainer.model.weight.item() == expected
    assert trainer.model.runtime.item() == expected * 10
    assert trainer.best_model_state['state_dict']['weight'].item() == expected


@pytest.mark.parametrize('eval_step,valid', [(0, True), (1, False)])
def test_new_protocol_rejects_missing_validation_or_disabled_evaluation(tmp_path, monkeypatch, eval_step, valid):
    trainer = scripted_trainer(tmp_path, monkeypatch)
    trainer.eval_step = eval_step
    with pytest.raises(ValueError, match='requires evaluable validation'):
        trainer.fit(object(), object() if valid else None, saved=False, verbose=False)


def test_best_state_returns_in_eval_mode_after_an_unevaluated_final_epoch(tmp_path, monkeypatch):
    trainer = scripted_trainer(tmp_path, monkeypatch)
    trainer.eval_step = 2
    train = trainer._train_epoch
    def train_in_train_mode(*args, **kwargs):
        trainer.model.train()
        return train(*args, **kwargs)
    monkeypatch.setattr(trainer, '_train_epoch', train_in_train_mode)
    trainer.fit(object(), object(), saved=False, verbose=False)
    assert trainer.best_model_state['epoch'] == 1
    assert trainer.model.weight.item() == 2
    assert trainer.model.runtime.item() == 20
    assert not trainer.model.training


def test_omomany_restores_non_parameter_neighborhood_state(tmp_path, monkeypatch):
    config = case('omo', 'itm', config_dict={'use_gpu': False})
    dataset = create_dataset(config)
    dataset._change_feat_format()
    model = OMOMany(config, dataset)
    trainer = scripted_trainer(tmp_path, monkeypatch, model=model)
    first, second = dataset.inter_feat[:12], dataset.inter_feat[12:24]
    expected = {}
    def train_epoch(train, epoch, **kwargs):
        model.calculate_loss(first if epoch == 0 else second)
        if epoch == 0:
            expected['rating_matrix'] = model.rating_matrix.clone()
            expected['similarity'] = model.total_similarity.clone()
            expected['predictions'] = model.predict(first).clone()
        return 0.0
    monkeypatch.setattr(trainer, '_train_epoch', train_epoch)
    trainer.fit(object(), object(), saved=False, verbose=False)
    assert torch.equal(model.rating_matrix, expected['rating_matrix'])
    assert torch.equal(model.total_similarity, expected['similarity'])
    assert not hasattr(model, 'diff_matrix')
    assert torch.equal(model.predict(first), expected['predictions'])


@pytest.mark.parametrize('template', ['CombRP_Ind_NeuMF', 'CombRP_MONeuMF', 'CriteriaSort'])
def test_composite_fits_never_see_outer_test_labels_and_return_restored_children(tmp_path, monkeypatch, template):
    root = ROOT
    config = case(template, config_dict={
        'use_tensorboard': False, 'save_pth': False,
        'data_path': str(root / 'dataset'),
        'eval_args': {'split': {'CV': 2, 'parallel': False}, 'group_by': 'user', 'order': 'RO', 'mode': 'labeled'},
    })
    for key in ('criteria_model', 'overall_model'):
        if config.get(key):
            config[key]['epochs'] = 2
    monkeypatch.chdir(tmp_path)
    dataset = create_dataset(config)
    fold = dataset.build()[0]
    fold[2].inter_feat[config['RATING_FIELD']].fill_(999)
    monkeypatch.setattr(dataset, 'build', lambda: [fold])
    trained, validated, restored = [], [], []
    original_train, original_valid, original_fit = Trainer._train_epoch, Trainer._valid_epoch, Trainer.fit
    def train(self, data, *a, **kw):
        assert not (data.dataset.inter_feat[config['RATING_FIELD']] == 999).any()
        trained.append(type(self.model).__name__)
        return original_train(self, data, *a, **kw)
    def validate(self, data, *a, **kw):
        assert not (data.dataset.inter_feat[config['RATING_FIELD']] == 999).any()
        validated.append(type(self.model).__name__)
        return original_valid(self, data, *a, **kw)
    def fit(self, *a, **kw):
        result = original_fit(self, *a, **kw)
        for key, tensor in self.model.state_dict().items():
            assert torch.equal(tensor, self.best_model_state['state_dict'][key])
        restored.append(type(self.model).__name__)
        return result
    monkeypatch.setattr(Trainer, '_train_epoch', train)
    monkeypatch.setattr(Trainer, '_valid_epoch', validate)
    monkeypatch.setattr(Trainer, 'fit', fit)
    config.config_file_name = f'{template}.yaml'
    config['time_id'] = 'unit'
    output = workflow_tools.run_model_training(dataset, config, show_progress=False, saved=False, run_serial=True)
    assert trained and validated and restored
    assert all(np.isfinite(v) for v in output.values())


@pytest.mark.parametrize('protocol', ['inner_valid', 'legacy'])
def test_no_threshold_positive_validation_cannot_silently_fallback_in_new_protocol(tmp_path, monkeypatch, protocol):
    from mcreckit.data.utils import create_samplers
    from mcreckit.data.dataloader.general_dataloader import LabeledRankingEvalDataLoader
    config = case('omo', 'itm', config_dict={'use_gpu': False, 'cv_protocol': protocol})
    dataset = create_dataset(config)
    dataset._change_feat_format()
    uid = dataset.uid_field
    users, counts = torch.unique(dataset.inter_feat[uid], return_counts=True)
    user = users[counts >= 10][0]
    indices = torch.nonzero(dataset.inter_feat[uid] == user).flatten()
    train = dataset.copy(dataset.inter_feat[indices[:5]])
    valid = dataset.copy(dataset.inter_feat[indices[5:10]])
    valid.inter_feat[config['RATING_FIELD']].zero_()
    test = dataset.copy(dataset.inter_feat[[]])
    _, sampler, _ = create_samplers(config, dataset, [train, valid, test])
    # now rejects the legacy fallback as well; both protocols retain threshold semantics.
    with pytest.raises(ValueError, match='refusing all-positive fallback'):
        LabeledRankingEvalDataLoader(config, valid, sampler)
