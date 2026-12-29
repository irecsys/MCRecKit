"""Compare preference-order ranks with hand calculations and direct subset enumeration."""

from itertools import combinations
from math import comb

import numpy as np
import pytest
import torch
from recbole.data import Interaction

from conftest import RUN
from mcreckit.config.v2 import resolve
from mcreckit.model.pareto_sort import FastNonDominatedSort, PreferenceOrderRanking
from test_fast_non_dominated_sort import make_config


# Ratings, eligibility in input order, and expected ranks for each strategy.
CASES = [
    ([[1, 1, 1], [1, 1, 5]], '11',
     [2, 1], [2, 1]),
    ([[1, 1, 1], [5, 1, 1]], '11',
     [2, 1], [2, 1]),
    ([[2], [5], [5], [1]], '1111',
     [2, 1, 1, 3], [2, 1, 1, 3]),
    ([[5, 5, 1], [3, 1, 5], [1, 3, 4]], '111',
     [1, 2, 2], [1, 2, 2]),
    ([[4, 4, 2, 2], [2, 2, 4, 4], [5, 1, 3, 1]], '111',
     [1, 1, 2], [2, 1, 9]),
    ([[3, 1, 1], [1, 3, 1], [1, 1, 3]], '111',
     [1, 1, 1], [1, 1, 1]),
    ([[5, 3], [3, 5], [4, 2], [2, 4], [2, 2], [1, 1]], '111111',
     [1, 1, 2, 2, 3, 4], [1, 1, 2, 2, 3, 4]),
    ([[2, 2, 2], [2, 2, 2], [2, 2, 2]], '111',
     [1, 1, 1], [1, 1, 1]),
    ([[9, 9, 9], [1, 1, 1], [1, 1, 5], [6, 6, 6], [8, 8, 8]], '01100',
     [None, 2, 1, None, None], [None, 2, 1, None, None]),
    ([[2.25, 2], [2, 2], [2.125, 2]], '111',
     [1, 3, 2], [1, 3, 2]),
    ([[3, 3, 1], [3, 3, 1], [1, 1, 3]], '111',
     [1, 1, 2], [1, 1, 5]),
    ([[4, 4, 2, 2], [2, 2, 4, 4], [5, 1, 3, 1], [1, 1, 1, 1]], '1111',
     [1, 1, 2, 3], [2, 1, 9, 10]),
    ([[5, 4], [1, 2]], '01',
     [None, 1], [None, 1]),
    ([[1, 1], [2, 2]], '00',
     [None, None], [None, None]),
    ([[5, 3, 1], [1, 3, 5]], '11',
     [1, 1], [1, 1]),
    ([[5, 5, 5, 1], [1, 1, 1, 5]], '11',
     [1, 3], [1, 3]),
    ([[4, 4, 2, 2], [2, 2, 4, 4], [2, 2, 4, 4], [5, 1, 3, 1]], '1111',
     [1, 1, 1, 2], [2, 1, 1, 9]),
    ([[2, 2, 4, 4], [4, 4, 2, 2], [1, 3, 1, 5]], '111',
     [1, 1, 2], [2, 1, 9]),
]


def sorter(strategy, device='cpu'):
    return PreferenceOrderRanking(make_config(po_strategy=strategy, device=torch.device(device)))


def masked_scores(method, matrix, valid):
    # Model the active evaluator's exclusions, including an optional padding row.
    ids = torch.arange(1, len(matrix) + 1, device=matrix.device)
    if len(ids) and not valid[0]:
        ids[0] = 0
    rows = Interaction({'user_id': torch.ones_like(ids), 'item_id': ids})
    method.setCandidateHistory({1: {i + 1 for i, keep in enumerate(valid) if not keep}})
    return method.sort(rows, matrix)


@pytest.mark.parametrize('matrix,mask,order,refined', CASES)
@pytest.mark.parametrize('strategy', ['k', 'k_z'])
def test_hand_ranks(matrix, mask, order, refined, strategy):
    values = torch.tensor(matrix, dtype=torch.float64)
    valid = [bit == '1' for bit in mask]
    expected = order if strategy == 'k' else refined
    scores = masked_scores(sorter(strategy), values, valid)
    assert scores.tolist() == [0 if rank is None else -rank for rank in expected]


def reference(matrix):
    """Use direct pairwise comparisons and all nonempty column subsets."""
    n, m = matrix.shape

    def dominates(values, columns):
        # Rows are challengers, columns are targets. Never count an equal peer.
        weak = np.ones((len(values), len(values)), dtype=bool)
        strict = np.zeros_like(weak)
        for column in columns:
            x = values[:, column]
            weak &= x[:, None] >= x[None, :]
            strict |= x[:, None] > x[None, :]
        return weak & strict

    # Recompute dominance on the remaining items at every depth.
    layers = np.zeros(n, dtype=np.int64)
    remaining = np.arange(n)
    level = 1
    while len(remaining):
        beaten = dominates(matrix[remaining], range(m)).any(axis=0)
        layers[remaining[~beaten]] = level
        remaining = remaining[beaten]
        level += 1
    first = np.flatnonzero(layers == 1)
    front = matrix[first]
    counts = {}
    for size in range(1, m + 1):
        counts[size] = sum((~dominates(front, subset).any(axis=0)).astype(np.int64)
                           for subset in combinations(range(m), size))
    orders = np.array([next(k for k in range(1, m + 1) if counts[k][i] == comb(m, k))
                       for i in range(len(first))])
    minimum = orders.min()
    best = orders == minimum
    primary = orders - minimum + 1
    refined = primary.copy()
    if 2 <= minimum < m and best.sum() > 1:
        z = counts[minimum - 1][best]
        refined[best] = z.max() - z + 1
        refined[~best] = z.max() + orders[~best]

    def finish(ranks):
        result = ranks.max() + layers - 1
        result[first] = ranks
        return result

    return layers, orders, counts, finish(primary), finish(refined)


@pytest.mark.parametrize('m', range(1, 6))
@pytest.mark.parametrize('kind', ['continuous', 'discrete', 'duplicates', 'masked'])
def test_exhaustive_subset_reference(m, kind):
    """Run 2,500 cases per input family and 2,000 per criterion count."""
    rng = np.random.RandomState(7321 + 31 * m + ['continuous', 'discrete', 'duplicates', 'masked'].index(kind))
    plain, refined = sorter('k'), sorter('k_z')
    for trial in range(500):
        n = 1 + trial % (59 if kind == 'masked' else 60)
        if kind == 'duplicates':
            n = max(n, 2)
        if kind == 'continuous' or (kind == 'masked' and trial % 2):
            x = rng.uniform(-1, 5, size=(n, m))
        else:
            x = rng.randint(1, 6, size=(n, m)).astype(np.float64)
        if kind == 'duplicates':
            x[-1] = x[0]
        valid = np.ones(n, dtype=bool)
        if kind == 'masked':
            x = np.vstack([x, rng.uniform(1, 5, size=m)])
            valid = np.append(rng.rand(n) > .3, False)
            valid[rng.randint(n)] = True
        layers, orders, counts, expected, expected_z = reference(x[valid])
        matrix = torch.from_numpy(x)
        eligible = matrix[valid]
        first = eligible[layers == 1]
        assert plain._layers(eligible).tolist() == layers.tolist()
        assert plain._orders(first).tolist() == orders.tolist()
        for size, values in counts.items():
            observed = plain._efficiency_counts(first, torch.arange(len(first)), size)
            assert observed.tolist() == values.tolist()
        permutation = rng.permutation(m)
        for method, ranks in [(plain, expected), (refined, expected_z)]:
            actual = masked_scores(method, matrix, valid)
            assert actual[~valid].eq(0).all()
            assert actual[valid].tolist() == (-ranks).tolist()
            assert method._scores(eligible[:, permutation]).tolist() == (-ranks).tolist()


@pytest.mark.parametrize('strategy', ['k', 'k_z'])
def test_permutation_and_efficiency(strategy):
    method = sorter(strategy)
    x = torch.tensor([[1., 1., 1.], [1., 1., 5.]])
    assert method.cpu_sort_algorithm(x).tolist() == [-2, -1]
    assert method.cpu_sort_algorithm(x.flip(1)).tolist() == [-2, -1]
    front = torch.tensor([[5, 5, 1], [1, 1, 5]])
    assert method.is_efficient(0, front, 2)
    assert not method.is_efficient(1, front, 2)
    assert method.is_efficient(1, front, 3)
    with pytest.raises(ValueError, match='number of criteria'):
        method.is_efficient(0, front, 0)


@pytest.mark.parametrize('n', [127, 128, 129, 257])
def test_block_boundaries_and_equal_front(n):
    x = torch.arange(n, dtype=torch.float64)
    values = torch.stack([x, x, -x, -x], dim=1)
    # All items are efficient at order three. Each mixed-sign pair
    # contributes one to z. Each endpoint also wins a same-sign pair.
    assert sorter('k')._scores(values).tolist() == [-1] * n
    assert sorter('k_z')._scores(values).tolist() == [-1] + [-2] * (n - 2) + [-1]
    assert sorter('k')._scores(x[:, None]).tolist() == list(range(-n, 0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
@pytest.mark.parametrize('strategy', ['k', 'k_z'])
def test_device_identity(strategy):
    rng = np.random.RandomState(7383)
    cpu, gpu = sorter(strategy), sorter(strategy, 'cuda')
    for m in range(1, 6):
        for n in (1, 2, 29, 127, 128, 129, 260):
            for raw in (rng.uniform(-3, 5, (n, m)), rng.randint(1, 6, (n, m))):
                values = torch.tensor(raw, dtype=torch.float64)
                valid = rng.rand(n) > .25
                expected = masked_scores(cpu, values, valid)
                actual = masked_scores(gpu, values.cuda(), valid)
                assert torch.equal(actual.cpu(), expected)
                assert np.array_equal(gpu.sort_gpu(values, n), cpu.cpu_sort_algorithm(values))
    for matrix, mask, _, _ in CASES:
        values = torch.tensor(matrix, dtype=torch.float64)
        valid = [bit == '1' for bit in mask]
        assert torch.equal(masked_scores(cpu, values, valid), masked_scores(gpu, values.cuda(), valid).cpu())


@pytest.mark.parametrize('secondary', [False, True])
def test_strategy_resolution(secondary):
    options = {'model.sub_sort' if secondary else 'model.sorting_algorithm': 'PreferenceOrderRanking'}
    path = RUN / 'itm_CriteriaSort.yaml'
    assert resolve(path, overrides=options).native['po_strategy'] == 'k_z'
    for strategy in ('k', 'k_z'):
        options['model.po_strategy'] = strategy
        assert resolve(path, overrides=options).native['po_strategy'] == strategy
    for invalid in ('K', 'z', None, 1, [], {}):
        options['model.po_strategy'] = invalid
        with pytest.raises(ValueError, match='po_strategy'):
            resolve(path, overrides=options)


def test_secondary_score_stays_below_one():
    # The first two candidates have the same primary count. The third still
    # participates in their secondary comparison, even across primary scores.
    values = torch.tensor([[4, 4, 2, 2], [2, 2, 4, 4], [5, 1, 3, 1], [5, 1, 2, 1]], dtype=torch.float32)
    rows = Interaction({'user_id': torch.ones(4, dtype=torch.long), 'item_id': torch.arange(1, 5)})
    method = FastNonDominatedSort(make_config(sub_sort='PreferenceOrderRanking', local_sort=False))
    actual = method.sort(rows, values) * len(values)
    assert 1 <= actual[2] < 2
    assert 0 <= actual[3] < actual[0] < actual[1] < 1


@pytest.mark.parametrize('overrides, reason', [
    ({'model.sorting_algorithm': 'PreferenceOrderRanking',
      'model.sub_sort': 'AverageRanking'}, 'sub_sort'),
    ({'model.sub_sort': 'PreferenceOrderRanking',
      'model.local_sort': True}, 'local_sort'),
    ({'model.po_strategy': 'k'}, 'po_strategy'),
])
def test_strategy_combination_validation(overrides, reason):
    """Reject unused strategies and unsupported primary or local combinations."""
    with pytest.raises(ValueError, match=reason):
        resolve(RUN / 'itm_CriteriaSort.yaml', overrides=overrides)
