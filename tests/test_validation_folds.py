"""Exercise seeded folds, replay validation and the two public evaluation domains."""

import copy
import random
from collections import defaultdict

import numpy as np
import pytest
import torch
from recbole.utils import EvaluatorType

from conftest import RUN
from mcreckit.config import MCConfig
from mcreckit.data.utils import create_dataset, data_preparation, get_dataloader


def _config(strategy='positive_plus_rating', policy='redraw', split_seed=91, **extra):
    """Construct a CPU configuration through the public V2 entry."""
    overrides = {'system.use_gpu': False, 'run.runtime.cv_parallel': False}
    for key, value in [('valid_strategy', strategy), ('loo_cold_policy', policy), ('seed', split_seed)]:
        if value is not None:
            overrides['run.split.' + key] = value
    overrides.update(extra)
    return MCConfig(config_file_list=[str(RUN / 'itm_IndNeuMF.yaml')], config_dict={'overrides': overrides})


def _pairs(dataset):
    """Keep the physical row order for equality and cache comparisons."""
    data = dataset.inter_feat
    return list(zip(data[dataset.uid_field].tolist(), data[dataset.iid_field].tolist()))


def _snapshot(folds):
    """Collect physical splits and their rank-target assignments."""
    return [(_pairs(train), _pairs(valid), _pairs(test), getattr(valid, '_topn_validation_items', None))
            for train, valid, test in folds]


def _targets(loader):
    """Get the positive items the ranking evaluator will actually consume."""
    return {(u, i) for u in loader.uid_list.tolist() for i in loader.uid2positive_item[u].tolist()}


def _items(pairs):
    """Group item histories by user."""
    by_user = defaultdict(set)
    for user, item in pairs:
        by_user[user].add(item)
    return by_user


@pytest.mark.parametrize('group', ['user', None])
def test_split_seed_is_independent_of_training_and_local_to_the_split(group, tmp_path, monkeypatch):
    """Force two uncached draws under different training seeds and compare their exact row order."""
    def build(seed, partition_seed):
        path = tmp_path / f'{seed}-{partition_seed}'
        path.mkdir()
        monkeypatch.chdir(path)
        ds = create_dataset(_config(split_seed=partition_seed, **{'run.seed': seed, 'run.split.group_by': group}))
        torch.manual_seed(seed)
        cpu = torch.get_rng_state().clone()
        python = random.getstate()
        numpy = np.random.get_state()
        data = ds.build()
        assert torch.equal(cpu, torch.get_rng_state())
        assert python == random.getstate()
        now = np.random.get_state()
        assert numpy[0] == now[0] and numpy[2:] == now[2:]
        np.testing.assert_array_equal(numpy[1], now[1])
        return _snapshot(data)

    a = build(7, 0)
    assert a == build(42, 0)
    assert [v[2] for v in a] != [v[2] for v in build(7, 1)]


def test_cache_identity_includes_explicit_seed_strategy_and_policy():
    """The optional settings must not rename the historical default cache."""
    def identity(strategy, policy, seed=91):
        ds = create_dataset(_config(strategy, policy, seed))
        ds._change_feat_format()
        return ds._get_cv_cache_file(ds._get_cv_cache_metadata(5, ds.uid_field))

    historical = identity(None, None, None)
    assert identity('ratio', None, None) == historical
    assert identity('positive_loo', None) == identity('positive_loo', 'keep')
    assert len({historical, identity('ratio', None), identity('positive_loo', 'keep'),
                identity('positive_loo', 'redraw'), identity('rating_loo', 'redraw'),
                identity('positive_plus_rating', 'redraw')}) == 6


@pytest.mark.parametrize('strategy', ['positive_loo', 'rating_loo', 'positive_plus_rating'])
def test_cache_replays_the_exact_draw_and_rejects_swaps(strategy, monkeypatch):
    """Keep counts and positivity intact while substituting a different validation item."""
    config = _config(strategy)
    ds = create_dataset(config)
    expected = _snapshot(ds.build())
    meta = ds._get_cv_cache_metadata(5, ds.uid_field)
    path = ds._get_cv_cache_file(meta)
    cached = create_dataset(config)
    monkeypatch.setattr(cached, '_save_cached_cv_indices', lambda *args: pytest.fail('cache not reused'))
    assert _snapshot(cached.build()) == expected
    with np.load(path, allow_pickle=False) as arrays:
        values = {k: arrays[k] for k in arrays.files}
    train, valid = values['train_0'], values['valid_0']
    users = ds.inter_feat[ds.uid_field].numpy()
    positive = ds.inter_feat['rating'].numpy() >= config['threshold']['rating']
    j, k = next((j, k) for j, v in enumerate(valid)
                for k in np.flatnonzero((users[train] == users[v]) & (positive[train] == positive[v])))
    train[k], valid[j] = valid[j], train[k]
    np.savez_compressed(path, **values)
    assert ds._load_cached_cv_indices(path, meta) is None
    assert _snapshot(create_dataset(config).build()) == expected
    assert ds._load_cached_cv_indices(path, meta) is not None


@pytest.mark.parametrize('strategy,policy,seed', [
    ('ratio', None, 12), ('positive_plus_rating', 'redraw', 12), ('positive_loo', 'keep', None),
])
def test_opt_in_cache_rejects_reordered_rows(strategy, policy, seed):
    """Reordering any partition must be detected even with all counts and labels preserved."""
    ds = create_dataset(_config(strategy, policy, seed))
    ds.build()
    meta = ds._get_cv_cache_metadata(5, ds.uid_field)
    path = ds._get_cv_cache_file(meta)
    with np.load(path, allow_pickle=False) as arrays:
        values = {k: arrays[k] for k in arrays.files}
    for key in ('train_0', 'valid_0', 'test_0'):
        assert len(values[key]) > 1
        np.savez_compressed(path, **{**values, key: values[key][::-1]})
        assert ds._load_cached_cv_indices(path, meta) is None


@pytest.mark.parametrize('mode', ['labeled', 'full'])
def test_ranking_uses_designated_positives_but_rating_keeps_both_draws(mode):
    """A second high rating remains scoreable and is excluded from the validation history."""
    config = _config(**{'eval.mode': mode})
    ds = create_dataset(config)
    split = ds.build()[0]
    fit, valid, test = split
    targets = set(valid._topn_validation_items.items())
    ratings = set(_pairs(valid))
    relevant = {pair for pair, value in zip(_pairs(valid), valid.inter_feat['rating'].tolist())
                if value >= config['threshold']['rating']}
    assert targets < relevant <= ratings
    assert not hasattr(fit, '_topn_validation_items') and not hasattr(test, '_topn_validation_items')
    _, rank, final = data_preparation(config, ds, split)
    assert _targets(rank) == targets
    assert set(_pairs(rank.dataset)) == ratings
    histories = _items(_pairs(fit))
    for user in rank.uid_list.tolist():
        assert set(rank.uid2history_item[user].tolist()) == histories[user]
    physical = _items(_pairs(fit) + _pairs(valid))
    for user in final.uid_list.tolist():
        assert set(final.uid2history_item[user].tolist()) == physical[user]
    assert _targets(final).isdisjoint(ratings)
    # The actual ranking batches must agree with the metadata, even after sorting.
    actual = set()
    for batch, _, row, col in rank:
        actual.update(zip(batch[ds.uid_field][row].tolist(), col.tolist()))
    assert actual == targets
    if mode == 'labeled':
        child = MCConfig(config_dict=copy.deepcopy(config['criteria_model']))
        assert child['eval_type'] == EvaluatorType.VALUE
        loader = get_dataloader(child, 'evaluation')(child, rank.dataset, None, shuffle=False)
        assert {p for batch, *_ in loader for p in zip(batch[ds.uid_field].tolist(),
                                                       batch[ds.iid_field].tolist())} == ratings


def test_rating_task_retains_the_full_union():
    """Pointwise selection and ranking selection share physical validation membership."""
    rank = _config()
    rating = _config(**{'run.task': 'rating_prediction'})
    assert rating['eval_type'] == EvaluatorType.VALUE
    expected = create_dataset(rank).build()[0][1]
    ds = create_dataset(rating)
    folds = ds.build()
    _, loader, _ = data_preparation(rating, ds, folds[0])
    assert set(_pairs(loader.dataset)) == set(_pairs(expected))
    assert len(expected) > len(expected._topn_validation_items)


def test_binary_labels_and_held_out_ratings_cannot_change_the_draw():
    """Only the supplied outer training rows contribute labels and item counts."""
    ds = create_dataset(_config())
    ds._change_feat_format()
    users = ds.inter_feat[ds.uid_field].numpy()
    train, test = ds._build_userwise_cv_indices(5, users, 91)[0]
    settings = ds._inner_validation_identity(5)
    before = ds._loo_roles(train, settings, 0)
    ds.inter_feat['rating'][test] = 1
    ds.label_field = 'binary'
    ds.inter_feat['binary'] = (ds.inter_feat['rating'] >= 4).long()
    ds.inter_feat.drop('rating')
    for a, b in zip(before, ds._loo_roles(train[::-1], settings, 0)):
        np.testing.assert_array_equal(a, b)


def test_empty_draw_cannot_fall_back_to_outer_test():
    """A fold without an eligible positive raises an actionable error."""
    ds = create_dataset(_config('positive_loo'))
    ds._change_feat_format()
    train = np.arange(50)
    ds.inter_feat['rating'][train] = 1
    with pytest.raises(ValueError, match='no eligible positive_loo'):
        ds._split_inner_validation([(train, np.arange(50, len(ds)))], ds._inner_validation_identity(1))
