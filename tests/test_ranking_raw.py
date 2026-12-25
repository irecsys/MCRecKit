"""Ranking-only scalar boundary; rating/selection APIs retain their contracts."""
import torch
import pytest
from recbole.data import Interaction
from recbole.utils import EvaluatorType
from mcreckit.cold_prediction import protocol_predict, prediction_scope, rating_adapter
from mcreckit.model.multi_criteria_recommender.combrp import CombRP
from mcreckit.model.multi_criteria_recommender.jointrp import JointRP
from test_cold_protocol_paths import Constant, trainer


class RawScalar(Constant):
    @rating_adapter('scalar')
    def predict_raw(self, rows):
        return rows['i'].float() - 10
    @rating_adapter('scalar')
    def predict(self, rows):
        return self.predict_raw(rows).clamp(1, 5)


@pytest.mark.parametrize('block', [1, 1000])
def test_cold_full_pair_and_value_boundaries(block):
    m = RawScalar(); t = trainer(m, 'mean_fallback', block)
    users = Interaction({'u': torch.tensor([1, 2])})
    history = (torch.tensor([], dtype=torch.long), torch.tensor([], dtype=torch.long))
    pu = torch.tensor([0, 1]); pi = torch.tensor([1, 1])
    pairs = Interaction({'u': torch.tensor([1, 1, 2]), 'i': torch.tensor([1, 2, 1])})
    with prediction_scope(t.coverage_context, 'mean_fallback'):
        _, scores, _, _ = t._cold_full_sort_batch_eval((users, history, pu, pi))
        assert scores[0, 1:3].tolist() == [-9., -8.]
        assert scores[1, 1:3].tolist() == [4., 4.]
        _, pairscores, _, _ = t._neg_sample_batch_eval((pairs, torch.tensor([0, 0, 1]), pu, pi))
        assert pairscores[0, 1:3].tolist() == [-9., -8.]
        t.config['eval_type'] = EvaluatorType.VALUE
        _, values, _, _ = t._neg_sample_batch_eval((pairs, None, pu, pi))
        assert values.tolist() == [1., 1., 4.]


class Criteria(torch.nn.Module):
    def predict(self, rows):
        return torch.tensor([[-2., 9.], [-3., 8.]])


class Overall(torch.nn.Module):
    def predict_raw(self, rows):
        self.seen = rows['criteria'].clone()
        return torch.tensor([-3., 8.])
    def predict(self, rows):
        return self.predict_raw(rows).clamp(1, 5)


def test_combrp_only_final_output_changes():
    m = CombRP.__new__(CombRP); torch.nn.Module.__init__(m)
    m.criteria_model = Criteria(); m.overall_model = Overall()
    m.min_rating_value = 1.; m.max_rating_value = 5.
    m.criteria_vector_name = 'criteria'; m.sorting_weight = 0; m.device = 'cpu'
    rows = Interaction({'u': torch.tensor([1, 1])})
    assert protocol_predict(m, rows, ranking=True).tolist() == [-3., 8.]
    assert m.overall_model.seen.tolist() == [[1., 5.], [1., 5.]]
    assert m.predict(rows).tolist() == [1., 5.]


def test_joint_raw_vector_remains_separate_from_scalar_ranking_and_clipped_rating():
    m = JointRP.__new__(JointRP); torch.nn.Module.__init__(m)
    m.USER_ID = 'u'; m.ITEM_ID = 'i'; m.LABEL = 'r'; m.criteria_label = ['c', 'r']
    m.min_rating_value = 1.; m.max_rating_value = 5.; m.eval_mode = 'labeled'
    m.sorting_weight = 0
    m.forward = lambda u, i: torch.tensor([[-2., -3.], [8., 9.]])
    rows = Interaction({'u': torch.tensor([1, 1]), 'i': torch.tensor([1, 2])})
    assert protocol_predict(m, rows, ranking=True).tolist() == [-3., 9.]
    assert m.predict_raw(rows).tolist() == [[-2., -3.], [8., 9.]]
    assert m.predict(rows).tolist() == [[1., 1.], [5., 5.]]


def test_already_unclipped_fallback_preserves_identical_values():
    m = Constant()
    rows = Interaction({'u': torch.tensor([1, 1]), 'i': torch.tensor([1, 2])})
    assert torch.equal(protocol_predict(m, rows, ranking=True), m.predict(rows))


@pytest.mark.parametrize('block', [1, 1000])
def test_joint_legacy_full_sort_accepts_scalar_ranking_boundary(block):
    from mcreckit.trainer.trainer import JointRPTrainer
    m = JointRP.__new__(JointRP); torch.nn.Module.__init__(m)
    m.USER_ID = 'u'; m.ITEM_ID = 'i'; m.LABEL = 'r'; m.criteria_label = ['c','r']
    m.min_rating_value = 1.; m.max_rating_value = 5.; m.eval_mode = 'labeled'
    m.sorting_weight = 0
    m.forward = lambda u, i: torch.stack((i.float(), i.float() - 10), dim=1)
    t = trainer(m, block=block); t.__class__ = JointRPTrainer
    t.coverage_context = None; t.overall_label_idx = 1
    empty = torch.tensor([], dtype=torch.long)
    data = (Interaction({'u':torch.tensor([1])}), (empty,empty), torch.tensor([0]),torch.tensor([1]))
    _, scores, _, _ = t._full_sort_batch_eval(data)
    assert scores.shape == (1,16)
    assert scores[0,1:].tolist() == list(range(-9,6))
