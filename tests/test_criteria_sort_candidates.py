"""Candidate-domain contracts for every configured CriteriaSort method."""

from types import SimpleNamespace

import pytest
import torch
from recbole.data import Interaction

from mcreckit.cold_prediction import prediction_scope
from mcreckit.config.v2 import SORTERS
from mcreckit.model import pareto_sort
from mcreckit.model.multi_criteria_recommender.criteriasort import CriteriaSort
from mcreckit.model.multi_criteria_recommender.hybridrp import HybridRP
from mcreckit.model.ranking_utils import evaluation_candidates
from test_fast_non_dominated_sort import make_config


CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
DEVICES = ['cpu', pytest.param('cuda', marks=CUDA)]
METHODS = sorted(SORTERS)
FNS = 'FastNonDominatedSort'


class Raw(torch.nn.Module):
    def predict_raw(self, rows):
        return rows['raw']


class Overall(torch.nn.Module):
    criteria_vector_name = 'criteria'

    def predict(self, rows):
        return rows[self.criteria_vector_name][:, 0]


def build(method, device, sub=None, local=False):
    model = CriteriaSort.__new__(CriteriaSort)
    torch.nn.Module.__init__(model)
    model.USER_ID, model.ITEM_ID = 'user_id', 'item_id'
    model.device = torch.device(device)
    model.min_rating_value, model.max_rating_value = 1, 5
    model.criteria_model = Raw()
    model.overall_model = Overall() if 'OverallRatingRanking' in (method, sub) else None
    config = make_config(device=model.device, epsilon=0.1, dominance_k=0.4,
                         criteria_weight=[1, 1],
                         fitness_functions=[{'func': 'lp_norm', 'params': {'p': 2, 'weight': [.5, .5]}}],
                         sub_sort=sub, local_sort=local)
    model.sorting_algorithm = getattr(pareto_sort, method)(config)
    return model


def batch(device, items, raw, users=None):
    return Interaction({'user_id': torch.tensor(users or [7] * len(items), device=device),
                        'item_id': torch.tensor(items, device=device),
                        'raw': torch.tensor(raw, dtype=torch.float32, device=device)})


def predict(model, rows, history):
    users = sorted(set(rows['user_id'].tolist()))
    query = Interaction({'user_id': torch.tensor(users)})
    indices = (torch.tensor([users.index(u) for u, _ in history]),
               torch.tensor([i for _, i in history]))
    with evaluation_candidates(model, query, indices):
        return model.predict(rows)


def assert_order(a, b):
    a, b = a.cpu(), b.cpu()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    assert torch.equal(a[:, None] > a, b[:, None] > b)
    assert torch.equal(a[:, None] == a, b[:, None] == b)


@pytest.mark.parametrize('method', METHODS)
def test_four_items_exclude_padding_and_duplicate_history(method):
    model = build(method, 'cpu')
    rows = batch('cpu', [0, 1, 2, 3], [[0, 0], [2, 1], [1, 2], [1, 2]])
    actual = predict(model, rows, [(7, 3)])
    reference = model.predict(rows[1:3])
    assert_order(actual[1:3], reference)
    assert actual[0] == actual[3] == 0
    if method == 'EpsilonDominance':
        assert actual[1] == actual[2]


def masked_scores(method, device, sub=None, local=False):
    model = build(method, device, sub, local)
    # Different histories and candidate counts, with non-consecutive user IDs.
    items = [0, 1, 2, 3, 4, 5] * 2
    raw = [[0, 0], [5, 2], [3, 4], [3, 4], [2, 1], [5, 5]] * 2
    rows = batch(device, items, raw, [42] * 6 + [7] * 6)
    history = [(42, 5), (7, 1), (7, 3)]
    keep = [1, 2, 3, 4, 8, 10, 11]
    invalid = [0, 5, 6, 7, 9]
    scores = predict(model, rows, history)
    assert scores[invalid].eq(0).all()
    rows['raw'][invalid] = torch.tensor([1e5, -1e5], device=device)
    varied = predict(model, rows, history)
    torch.testing.assert_close(scores[keep], varied[keep], rtol=0, atol=0)
    assert not hasattr(model.sorting_algorithm, 'candidate_history')
    reduced = model.predict(rows[keep])
    for group in (slice(0, 4), slice(4, 7)):
        assert_order(scores[keep][group], reduced[group])
    return scores[keep]


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('device', DEVICES)
def test_history_and_padding_do_not_change_candidate_order(method, device):
    masked_scores(method, device)


@CUDA
@pytest.mark.parametrize('method', METHODS)
def test_masked_order_and_ties_match_on_cuda(method):
    cpu = masked_scores(method, 'cpu')
    gpu = masked_scores(method, 'cuda')
    for group in (slice(0, 4), slice(4, 7)):
        assert_order(cpu[group], gpu[group])


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('sub,local', [('AverageRankRanking', True), ('OverallRatingRanking', False),
                                      ('PreferenceOrderRanking', False), ('EpsilonDominance', False)])
def test_secondary_sort_receives_only_candidates(device, sub, local):
    masked_scores(FNS, device, sub, local)


@pytest.mark.parametrize('device', DEVICES)
def test_plain_fns_retains_previous_scores_and_ties(device):
    model = build(FNS, device)
    rows = batch(device, list(range(7)) * 2,
                 [[0, 0], [4, 3], [3, 2], [3, 2], [2, 1], [5, 5], [1, 1]] * 2,
                 [7] * 7 + [42] * 7)
    history = [(7, 5), (42, 2), (42, 4)]
    model.sorting_algorithm.setCandidateHistory({7: {5}, 42: {2, 4}})
    previous = model.sorting_algorithm.sort(rows, rows['raw']) * len(rows) / 65536
    current = predict(model, rows, history)
    for keep in ([1, 2, 3, 4, 6], [8, 10, 12, 13]):
        assert_order(previous[keep], current[keep])
        assert (previous[keep] - current[keep]).abs().max().item() <= 1e-6


@pytest.mark.parametrize('device', DEVICES)
def test_hybrid_ignores_placeholder_and_history_extrema(device):
    hybrid = HybridRP.__new__(HybridRP)
    torch.nn.Module.__init__(hybrid)
    hybrid.USER_ID, hybrid.ITEM_ID = 'user_id', 'item_id'
    hybrid.device = torch.device(device)
    hybrid.min_rating_value, hybrid.max_rating_value = 1, 5
    children = [build('EpsilonDominance', device), build(FNS, device)]
    hybrid.sub_model = torch.nn.ModuleList(children)
    hybrid.ranking_weight = [.6, .4]
    rows = batch(device, [0, 1, 2, 3, 4], [[0, 0], [2, 1], [1, 2], [1, 2], [4, 4]])
    keep = [1, 2, 4]
    reference = hybrid.predict(rows[keep])
    for child in children:
        original = child.predict

        def with_extremes(data, predict_child=original):
            result = predict_child(data)
            result[0], result[3] = -1e6, 1e6
            return result

        child.predict = with_extremes
    actual = predict(hybrid, rows, [(7, 3)])
    torch.testing.assert_close(actual[keep], reference, rtol=0, atol=0)
    assert_order(actual[keep], reference)


def test_no_candidates_does_not_call_sorter():
    model = build('EpsilonDominance', 'cpu')
    rows = batch('cpu', [0, 1], [[0, 0], [3, 5]])
    assert predict(model, rows, [(7, 1)]).eq(0).all()


@pytest.mark.parametrize('device', DEVICES)
def test_fallback_clamp_follows_selected_rows_and_restores_parent(device):
    # One warm and one cold candidate share a constant score. The user's
    # history and padding must not shift the identity used by the clamp.
    coverage = SimpleNamespace(user_field='user_id', item_field='item_id',
                               warm_mask=lambda rows: rows['item_id'] == 1)
    rows = batch(device, [0, 1, 2, 3], [[0, 0], [.5, .5], [.5, .5], [4, 5]])
    model = build('AverageRanking', device)
    hybrid = HybridRP.__new__(HybridRP)
    torch.nn.Module.__init__(hybrid)
    hybrid.USER_ID, hybrid.ITEM_ID = 'user_id', 'item_id'
    hybrid.device = torch.device(device)
    hybrid.min_rating_value, hybrid.max_rating_value = 1, 5
    hybrid.sub_model = torch.nn.ModuleList([build(FNS, device), build(FNS, device)])
    hybrid.ranking_weight = [.6, .4]
    with prediction_scope(coverage, 'mean_fallback'):
        assert predict(model, rows, [(7, 3)]).tolist() == [0, 1, .5, 0]
        assert predict(hybrid, rows, [(7, 3)]).tolist() == [0, 1, 0, 0]
