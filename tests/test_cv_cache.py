"""CV cache identity, row alignment and per-user fold balance."""
from conftest import case, ROOT
import copy
import json
import logging
from pathlib import Path

import numpy as np
import pytest
import torch
from recbole.data.interaction import Interaction
from recbole.utils import init_seed

from mcreckit.data import create_dataset
from mcreckit.data.dataset.mcdataset import MCDataset


@pytest.fixture
def dataset_factory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def make(seed=2024, permutation=None):
        # Include sparse users and counts both divisible and not divisible by k.
        users = np.repeat(np.arange(1, 8), [1, 2, 4, 5, 7, 8, 11])
        count = len(users)
        ds = MCDataset.__new__(MCDataset)
        ds.config = {
            'dataset': 'cache_test', 'seed': seed, 'threshold': {'rating': 3}, 'cv_protocol': 'legacy',
            'USER_ID_FIELD': 'user_id', 'ITEM_ID_FIELD': 'item_id',
            'RATING_FIELD': 'rating', 'TIME_FIELD': None,
            'eval_args': {'order': 'RO', 'group_by': 'user', 'split': {'CV': 3}},
        }
        ds.logger = logging.getLogger('test_cv_cache')
        ds.uid_field = 'user_id'
        ds.inter_feat = Interaction({
            'user_id': torch.tensor(users),
            'item_id': torch.arange(1, count + 1),
            'rating': torch.full((count,), 5.0),
            'criterion': torch.arange(count, dtype=torch.float32),
        })
        if permutation is not None:
            ds.inter_feat = ds.inter_feat[permutation]
        ds._drop_unused_col = lambda: None
        return ds

    return make


def split_rows(splits):
    return [[part.inter_feat['item_id'].tolist() for part in fold] for fold in splits]


def assert_user_balance(ds, splits):
    users, counts = torch.unique(ds.inter_feat['user_id'], return_counts=True)
    k = len(splits)
    for user, count in zip(users, counts):
        observed = [int((fold[1].inter_feat['user_id'] == user).sum()) for fold in splits]
        # np.array_split assigns the remainder to the first folds, even n < k.
        expected = [int(count) // k + (i < int(count) % k) for i in range(k)]
        assert observed == expected
        assert max(observed) - min(observed) <= 1
    all_test = [row for fold in splits for row in fold[1].inter_feat['item_id'].tolist()]
    assert sorted(all_test) == sorted(ds.inter_feat['item_id'].tolist())
    for train, test, empty in splits:
        assert not set(train.inter_feat['item_id'].tolist()) & set(test.inter_feat['item_id'].tolist())
        assert len(train) + len(test) == len(ds)
        assert len(empty) == 0


def test_cache_hit_preserves_rows_balance_and_global_rng(dataset_factory, monkeypatch):
    ds = dataset_factory()
    numpy_before = np.random.get_state()
    torch_before = torch.get_rng_state().clone()
    cold = ds.split_by_folds(3, 'user_id')
    monkeypatch.setattr(ds, '_build_userwise_cv_indices',
                        lambda *args: pytest.fail('a matching cache must be used'))
    warm = ds.split_by_folds(3, 'user_id')
    assert split_rows(cold) == split_rows(warm)
    assert_user_balance(ds, cold)
    assert_user_balance(ds, warm)
    numpy_after = np.random.get_state()
    assert numpy_before[0] == numpy_after[0]
    np.testing.assert_array_equal(numpy_before[1], numpy_after[1])
    assert numpy_before[2:] == numpy_after[2:]
    assert torch.equal(torch_before, torch.get_rng_state())


@pytest.mark.parametrize('change_seed', [False, True])
def test_reordered_rows_rebuild_and_preserve_each_users_fold_counts(dataset_factory, monkeypatch, change_seed):
    ds = dataset_factory()
    original = ds.split_by_folds(3, 'user_id')
    order = np.random.RandomState(42).permutation(len(ds))
    reordered = dataset_factory(seed=2025 if change_seed else 2024, permutation=order)

    # Reproduce the original consequence directly: old position indices applied
    # to new rows can pass feasibility while breaking per-user balancing.
    old_indices = [[np.array(part.inter_feat['item_id']) - 1 for part in fold[:2]] for fold in original]
    users = reordered.inter_feat['user_id'].numpy()
    ratings = reordered.inter_feat['rating'].numpy()
    assert reordered._is_userwise_cv_feasible(old_indices, users, ratings)
    assert any(max(np.count_nonzero(users[test] == user) for _, test in old_indices)
               - min(np.count_nonzero(users[test] == user) for _, test in old_indices) > 1
               for user in np.unique(users))

    rebuilt = reordered.split_by_folds(3, 'user_id')
    assert_user_balance(reordered, rebuilt)
    # Same rows/seed in a clean directory must produce exactly these splits.
    clean = Path('clean')
    clean.mkdir()
    with monkeypatch.context() as m:
        m.chdir(clean)
        fresh = dataset_factory(seed=reordered.config['seed'], permutation=order).split_by_folds(3, 'user_id')
    assert split_rows(rebuilt) == split_rows(fresh)
    assert len(list(Path('log/split_cache').glob('cv-v1-*.npz'))) == 2


def test_seed_alone_changes_identity_and_rebuilds(dataset_factory):
    ds = dataset_factory()
    first = ds.split_by_folds(3, 'user_id')
    changed = dataset_factory(seed=2025)
    second = changed.split_by_folds(3, 'user_id')
    assert split_rows(first) != split_rows(second)
    assert_user_balance(changed, second)
    assert len(list(Path('log/split_cache').glob('cv-v1-*.npz'))) == 2


@pytest.mark.parametrize('change', ['criterion', 'rating', 'item', 'user', 'row_count',
                                   'threshold', 'field_name', 'folds', 'order'])
def test_changed_content_or_split_settings_cannot_reuse_cache(dataset_factory, change):
    ds = dataset_factory()
    ds.split_by_folds(3, 'user_id')
    old = ds._get_cv_cache_metadata(3, 'user_id')
    path = ds._get_cv_cache_file(old)
    folds = 3
    if change in ('criterion', 'rating', 'item', 'user'):
        field = {'item': 'item_id', 'user': 'user_id'}.get(change, change)
        ds.inter_feat[field][0] += 1
    elif change == 'row_count':
        ds.inter_feat = ds.inter_feat[:-1]
    elif change == 'threshold':
        ds.config['threshold'] = {'rating': 4}
    elif change == 'field_name':
        ds.config['RATING_FIELD'] = 'criterion'
    elif change == 'folds':
        folds = 2
    else:
        ds.config['eval_args']['order'] = 'TO'
    new = ds._get_cv_cache_metadata(folds, 'user_id')
    assert ds._get_cv_cache_file(new) != path
    # Metadata is checked even if a file is copied/renamed under a different key.
    assert ds._load_cached_cv_indices(path, new) is None


def test_future_inner_validation_fields_extend_identity_without_new_format(dataset_factory):
    ds = dataset_factory()
    ds.split_by_folds(3, 'user_id')
    outer = ds._get_cv_cache_metadata(3, 'user_id')
    extended = copy.deepcopy(outer)
    extended['identity']['inner_validation'] = {'ratio': 0.10, 'seeds': [4100, 4101, 4102]}
    path = ds._get_cv_cache_file(extended)
    assert path != ds._get_cv_cache_file(outer)
    indices = ds._build_userwise_cv_indices(3, ds.inter_feat['user_id'].numpy(), 2024)
    ds._save_cached_cv_indices(path, extended, 2024, indices)
    assert ds._load_cached_cv_indices(path, extended) is not None
    assert ds._load_cached_cv_indices(path, outer) is None
    for key, value in [('ratio', 0.2), ('seeds', [5100, 5101, 5102])]:
        changed = copy.deepcopy(extended)
        changed['identity']['inner_validation'][key] = value
        assert ds._get_cv_cache_file(changed) != path
        assert ds._load_cached_cv_indices(path, changed) is None
    assert extended['format_version'] == outer['format_version'] == 1


def test_retry_seed_is_separate_from_requested_seed_and_cache_still_hits(dataset_factory, monkeypatch):
    ds = dataset_factory()
    feasible = ds._is_userwise_cv_feasible
    attempts = []

    def retry(candidate, users, ratings):
        attempts.append(candidate)
        return len(attempts) >= 3 and feasible(candidate, users, ratings)

    monkeypatch.setattr(ds, '_is_userwise_cv_feasible', retry)
    cold = ds.split_by_folds(3, 'user_id')
    metadata = ds._get_cv_cache_metadata(3, 'user_id')
    with np.load(ds._get_cv_cache_file(metadata), allow_pickle=False) as data:
        stored = json.loads(data['metadata'].item())
    assert stored['identity']['seed'] == 2024
    assert stored['result']['split_seed'] == 2026
    monkeypatch.setattr(ds, '_is_userwise_cv_feasible', feasible)
    monkeypatch.setattr(ds, '_build_userwise_cv_indices', lambda *args: pytest.fail('retry cache missed'))
    assert split_rows(cold) == split_rows(ds.split_by_folds(3, 'user_id'))


@pytest.mark.parametrize('damage', ['legacy', 'version', 'seed', 'result_seed', 'missing_result',
                                   'missing_fold', 'negative', 'out_of_range', 'float', 'rank',
                                   'overlap', 'duplicate', 'missing_row', 'test_coverage', 'truncated'])
def test_bad_cache_is_ignored_and_rebuilt(dataset_factory, damage):
    ds = dataset_factory()
    original = ds.split_by_folds(3, 'user_id')
    metadata = ds._get_cv_cache_metadata(3, 'user_id')
    path = Path(ds._get_cv_cache_file(metadata))
    with np.load(path, allow_pickle=False) as data:
        payload = {key: data[key] for key in data.files}
    stored = json.loads(payload['metadata'].item())
    if damage == 'legacy':
        payload = {'tot_cnt': len(ds), 'seed': 2024, 'fingerprint': 'legacy',
                   'train_indices': np.array([[0]], dtype=object),
                   'test_indices': np.array([[1]], dtype=object)}
    elif damage == 'version':
        stored['format_version'] = 999
    elif damage == 'seed':
        stored['identity']['seed'] = 2025
    elif damage == 'result_seed':
        stored['result']['split_seed'] = 9999
    elif damage == 'missing_result':
        stored.pop('result')
    elif damage == 'missing_fold':
        payload.pop('test_2')
    elif damage in ('negative', 'out_of_range'):
        payload['test_0'][0] = -1 if damage == 'negative' else len(ds)
    elif damage == 'float':
        payload['test_0'] = payload['test_0'].astype(float) + 0.25
    elif damage == 'rank':
        payload['test_0'] = payload['test_0'].reshape(1, -1)
    elif damage == 'overlap':
        payload['train_0'][0] = payload['test_0'][0]
    elif damage == 'duplicate':
        payload['test_0'][0] = payload['test_0'][1]
    elif damage == 'missing_row':
        payload['train_0'] = payload['train_0'][1:]
    elif damage == 'test_coverage':
        payload['train_1'] = payload['train_0'].copy()
        payload['test_1'] = payload['test_0'].copy()
    if damage != 'legacy':
        payload['metadata'] = json.dumps(stored)
    if damage == 'truncated':
        path.write_bytes(b'not an npz file')
    else:
        np.savez_compressed(path, **payload)
    assert ds._load_cached_cv_indices(str(path), metadata) is None
    assert split_rows(ds.split_by_folds(3, 'user_id')) == split_rows(original)
    assert ds._load_cached_cv_indices(str(path), metadata) is not None


def test_legacy_filename_is_retained_and_never_loaded(dataset_factory):
    ds = dataset_factory()
    old = Path('log/split_cache/cache_test_cv3_group-user_id_thr-3.npz')
    old.parent.mkdir(parents=True)
    old.write_bytes(b'legacy file must stay untouched')
    result = ds.split_by_folds(3, 'user_id')
    assert old.read_bytes() == b'legacy file must stay untouched'
    assert_user_balance(ds, result)
    assert len(list(old.parent.glob('cv-v1-*.npz'))) == 1


def test_failed_atomic_write_keeps_complete_cache(dataset_factory, monkeypatch):
    ds = dataset_factory()
    ds.split_by_folds(3, 'user_id')
    metadata = ds._get_cv_cache_metadata(3, 'user_id')
    path = Path(ds._get_cv_cache_file(metadata))
    before = path.read_bytes()
    indices = ds._load_cached_cv_indices(str(path), metadata)

    def fail(*args, **kwargs):
        raise OSError('simulated incomplete write')

    monkeypatch.setattr(np, 'savez_compressed', fail)
    ds._save_cached_cv_indices(str(path), metadata, 2024, indices)
    assert path.read_bytes() == before
    assert list(path.parent.iterdir()) == [path]
    assert ds._load_cached_cv_indices(str(path), metadata) is not None


def test_ungrouped_cv_keeps_existing_kfold_path(dataset_factory, monkeypatch):
    from sklearn.model_selection import KFold

    ds = dataset_factory()
    monkeypatch.setattr(ds, '_get_cv_cache_metadata', lambda *args: pytest.fail('ungrouped CV uses no cache'))
    actual = ds.split_by_folds(3)
    for fold, (train, test) in zip(actual, KFold(n_splits=3, random_state=233, shuffle=True).split(np.arange(len(ds)))):
        assert fold[0].inter_feat['item_id'].tolist() == (train + 1).tolist()
        assert fold[1].inter_feat['item_id'].tolist() == (test + 1).tolist()
    assert not Path('log/split_cache').exists()


@pytest.mark.parametrize('folder', ['itm', 'opentable', 'yahoo13'])
def test_smoke_datasets_rebuild_cache_and_reuse_it_with_balanced_folds(tmp_path, monkeypatch, folder):
    root = ROOT
    config = case('omo',folder, config_dict={
        'use_gpu': False, 'data_path': str(root / 'dataset'), 'cv_protocol': 'legacy',
        'eval_args': {'split': {'CV': 2, 'parallel': False}, 'group_by': 'user', 'order': 'RO', 'mode': 'labeled'},
    })
    monkeypatch.chdir(tmp_path)
    for seed in (2024, 2025):
        config['seed'] = seed
        init_seed(seed, True)
        cold_dataset = create_dataset(config)
        cold = cold_dataset.build()
        init_seed(seed, True)
        warm_dataset = create_dataset(config)
        monkeypatch.setattr(warm_dataset, '_build_userwise_cv_indices',
                            lambda *args: pytest.fail('real dataset cache missed'))
        warm = warm_dataset.build()
        for cold_fold, warm_fold in zip(cold, warm):
            for part, cached in zip(cold_fold, warm_fold):
                for field in part.inter_feat.columns:
                    assert torch.equal(part.inter_feat[field], cached.inter_feat[field])
        users, counts = torch.unique(cold_dataset.inter_feat['user_id'], return_counts=True)
        for user, count in zip(users, counts):
            observed = [int((fold[1].inter_feat['user_id'] == user).sum()) for fold in warm]
            assert observed == [int(count) // 2 + int(count) % 2, int(count) // 2]
    assert len(list(Path('log/split_cache').glob('cv-v1-*.npz'))) == 2


@pytest.mark.parametrize('group_by', ['user', 'none'])
@pytest.mark.parametrize('ratios', [[0.8, 0.2], [0.8, 0.1, 0.1]])
def test_training_testing_ratio_split_matches_recbole_and_never_uses_cv_cache(tmp_path, monkeypatch, group_by, ratios):
    root = ROOT
    config = case('omo', 'itm', config_dict={
        'use_gpu': False, 'data_path': str(root / 'dataset'),
        'eval_args': {'split': {'RS': ratios}, 'group_by': group_by, 'order': 'RO', 'mode': 'labeled'},
    })
    ds = create_dataset(config)
    reference = create_dataset(config)
    monkeypatch.chdir(tmp_path)

    def fail(*args, **kwargs):
        pytest.fail('RS must never enter the CV cache path')

    monkeypatch.setattr(ds, 'split_by_folds', fail)
    monkeypatch.setattr(ds, '_get_cv_cache_metadata', fail)
    init_seed(2024, True)
    actual = ds.build()
    actual_rng = torch.get_rng_state().clone()
    init_seed(2024, True)
    reference._change_feat_format()
    reference.shuffle()
    expected = reference.split_by_ratio(ratios, group_by=reference.uid_field if group_by == 'user' else None)
    assert torch.equal(actual_rng, torch.get_rng_state())
    assert len(actual) == len(expected) == len(ratios)
    for part, oracle in zip(actual, expected):
        for field in oracle.inter_feat.columns:
            assert torch.equal(part.inter_feat[field], oracle.inter_feat[field])
    assert not Path('log/split_cache').exists()
