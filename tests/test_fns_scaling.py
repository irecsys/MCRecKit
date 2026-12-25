"""CriteriaSort-only output units: preserve order and ties, bound batch delta."""
import pytest
import torch
from recbole.data import Interaction
from mcreckit.model.multi_criteria_recommender.criteriasort import CriteriaSort
from mcreckit.model.pareto_sort import FastNonDominatedSort
from mcreckit.model.ranking_utils import scale_fns_scores
from test_fast_non_dominated_sort import make_config


class Raw(torch.nn.Module):
    def predict_raw(self, interaction):
        return interaction['criteria']


def model(sub):
    result = CriteriaSort.__new__(CriteriaSort)
    torch.nn.Module.__init__(result)
    result.criteria_model = Raw()
    result.overall_model = None
    result.USER_ID, result.ITEM_ID = 'user_id', 'item_id'
    result.min_rating_value, result.max_rating_value = 1, 5
    result.device = torch.device('cpu')
    result.sorting_algorithm = FastNonDominatedSort(make_config(sub_sort=sub))
    return result


@pytest.mark.parametrize('sub', [None, 'AverageRanking', 'CrowdingDistanceRanking'])
def test_existing_per_user_order_ties_and_new_batch_independence(sub):
    m = model(sub)
    data = Interaction({'user_id': torch.tensor([1]*4 + [2]*4),
                        'item_id': torch.tensor([1, 2, 3, 4]*2),
                        'criteria': torch.tensor([[5., 1.], [3., 3.], [3., 3.], [1., 1.],
                                                  [4., 4.], [4., 4.], [4., 4.], [4., 4.]])})
    old = scale_fns_scores(m, data, m.sorting_algorithm.sort(data, data['criteria']))
    new = m.predict(data)
    for start in (0, 4):
        a, b = old[start:start+4], new[start:start+4]
        assert torch.equal(a[:, None] == a[None, :], b[:, None] == b[None, :])
        assert torch.equal(a[:, None] < a[None, :], b[:, None] < b[None, :])
        separate = m.predict(data[start:start+4])
        assert float((separate-b).abs().max()) <= 1e-4
    assert torch.isfinite(new).all()
    assert torch.equal(new[4:], new[4].expand(4))


def test_constant_and_masked_candidates_remain_tied_and_excluded():
    m = model(None)
    m.sorting_algorithm.setCandidateHistory({1: {2}})
    data = Interaction({'user_id': torch.tensor([1, 1, 1, 1]),
                        'item_id': torch.tensor([0, 1, 2, 3]),
                        'criteria': torch.tensor([[999., 999.], [3., 3.], [999., 999.], [3., 3.]])})
    scores = m.predict(data)
    assert torch.isfinite(scores).all()
    assert scores[1] == scores[3]
    assert scores[0] == scores[2] == 0
