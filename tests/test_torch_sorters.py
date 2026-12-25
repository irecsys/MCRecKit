"""Frozen CPU equations are the independent oracle; no tolerance for rank/ties."""
import numpy as np
import pytest
import torch
from recbole.data import Interaction
from mcreckit.model.pareto_sort import GlobalDetriment, ProfitGain, KDominance, EpsilonDominance, _numpy_pairwise_sum
from test_fast_non_dominated_sort import make_config


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable'))])
@pytest.mark.parametrize('cls', [GlobalDetriment, ProfitGain, KDominance, EpsilonDominance])
@pytest.mark.parametrize('n,c', [(1,3), (7,4), (17,13), (137,3)])
def test_cpu_equation_matches_torch_scores_order_and_ties(device, cls, n, c):
    s = cls(make_config(device=torch.device(device), dominance_k=2, epsilon=.1))
    rng = np.random.RandomState(2024)
    cases = [rng.normal(size=(n,c)).astype(np.float32), rng.randint(-3,4,(n,c)).astype(np.float32),
             np.ones((n,c), dtype=np.float32)]
    for values in cases:
        expected = s.cpu_sort_algorithm(values).numpy()
        actual = s.sort_gpu(values, n)
        assert np.array_equal(actual, expected)
        assert np.array_equal(actual[:,None] == actual, expected[:,None] == expected)
        assert np.array_equal(actual.argsort(kind='stable'), expected.argsort(kind='stable'))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('n', [1,7,8,9,15,16,127,128,129,255,256,1025])
def test_reduction_order_without_new_tolerance(dtype, n):
    a = np.random.RandomState(4).normal(size=(5,n)).astype(dtype)
    assert np.array_equal(_numpy_pairwise_sum(torch.from_numpy(a)).numpy(), a.sum(axis=-1))


def test_torch_groups_do_not_mix_users_or_local_subsort_classes():
    s = GlobalDetriment(make_config())
    values = torch.tensor([[1.,2.],[5.,6.],[3.,4.],[9.,10.]])
    s.use_gpu = True  # exercise GPU path on CPU, independently of hardware
    rows = Interaction({'user_id':torch.tensor([1,2,1,2]), 'item_id':torch.tensor([1,1,2,2])})
    expected = torch.tensor([0.,0.,4.,8.], dtype=torch.float64)
    assert torch.equal(s.sort(rows, values), expected)
    assert s.sort(rows, values, dominated_scores=torch.arange(4)).eq(0).all()


@pytest.mark.parametrize('n', [1, 9, 127, 128, 129, 257])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_epsilon_block_counts_are_exact(n, dtype):
    sorter = EpsilonDominance(make_config(device=torch.device('cpu'), epsilon=.1))
    values = np.random.RandomState(2024).normal(size=(n, 8)).astype(dtype)[:, ::2]
    if n > 4:
        values[1] = values[0]
        values[2] = (1 + .1) * values[0]
        values[3] = np.nextafter(values[2], np.asarray(np.inf, dtype=dtype))
        values[4] = 0
    original = values.copy()
    reference = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            difference = (1 + .1) * values[i] - values[j]
            if difference.min() >= 0:
                reference[i, j] = 1
    result = sorter.cpu_sort_algorithm(values)
    assert result.dtype == torch.float64
    assert torch.equal(result, torch.tensor(reference.sum(axis=1)))
    assert np.array_equal(original, values)
