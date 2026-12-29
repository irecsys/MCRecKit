"""Actual trainer prediction paths, independent of recommendation performance."""
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from recbole.data import Interaction
from recbole.utils import EvaluatorType

from mcreckit.cold_prediction import prediction_scope, rating_adapter, protocol_predict
from mcreckit.data.coverage import FoldCoverageContext
from mcreckit.final_ranking import final_item_order
from mcreckit.model.multi_criteria_recommender.criteriasort import CriteriaSort
from mcreckit.model.ranking_utils import normalize_candidate_scores
from mcreckit.trainer.trainer import Trainer
from mcreckit.cold_evaluation import selected_bundle
from mcreckit.model.multi_criteria_recommender.criteriarp import CriteriaRP
from mcreckit.model.multi_criteria_recommender.combrp import CombRP


class Fit:
    field2id_token = {'u': np.array(['PAD', 'warm', 'cold']),
                      'i': np.array(['PAD'] + [str(i) for i in range(1, 16)])}
    def __init__(self):
        self.inter_feat = Interaction({'u': torch.ones(12, dtype=torch.long),
            'i': torch.arange(1, 13), 'rating': torch.full((12,), 4.),
            'c1': torch.full((12,), 3.), 'c2': torch.full((12,), 5.)})
    def num(self, field):
        return len(self.field2id_token[field])


def context():
    return FoldCoverageContext.from_dataset(Fit(), {'USER_ID_FIELD': 'u', 'ITEM_ID_FIELD': 'i',
        'RATING_FIELD': 'rating', 'MULTI_LABEL_FIELD': ['c1', 'c2']})


class Constant(torch.nn.Module):
    USER_ID = 'u'; ITEM_ID = 'i'; LABEL = 'rating'
    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.tensor(4.))
        self.native_rows = []
    def setHistory(self, history):
        self.history = history
    @rating_adapter('scalar')
    def predict(self, rows):
        assert (rows['u'] == 1).all()
        assert (rows['i'] <= 12).all()
        self.native_rows.extend(zip(rows['u'].tolist(), rows['i'].tolist()))
        return self.p.expand(len(rows))


@contextmanager
def no_history(*args):
    yield


def trainer(model, strategy='warm_only', block=3):
    t = object.__new__(Trainer)
    t.model = model; t.coverage_context = context()
    t._cold_evaluation_strategy = strategy
    t.config = {'ITEM_ID_FIELD': 'i', 'eval_type': EvaluatorType.RANKING}
    t.eval_type = EvaluatorType.RANKING
    t.device = torch.device('cpu'); t.tot_item_num = 16
    t.item_tensor = Interaction({'i': torch.arange(16)})
    t.test_batch_size = block
    t._cold_selecting = False
    t._cold_fallback_counts = dict.fromkeys(['warm_warm', 'cold_user_only', 'cold_item_only', 'cold_both'], 0)
    t._validation_prediction_batches = None
    t._set_candidate_history = no_history
    return t


@pytest.mark.parametrize('strategy', ['warm_only', 'mean_fallback'])
@pytest.mark.parametrize('block', [1, 3, 1000])
def test_full_and_blocked_and_pair_share_global_ties_and_skip_native_cold(strategy, block):
    model = Constant(); t = trainer(model, strategy, block)
    users = torch.tensor([1] if strategy == 'warm_only' else [1, 2])
    history = (torch.tensor([], dtype=torch.long), torch.tensor([], dtype=torch.long))
    positive_u, positive_i = torch.arange(len(users)), torch.ones(len(users), dtype=torch.long)
    batch = (Interaction({'u': users}), history, positive_u, positive_i)
    with prediction_scope(t.coverage_context, strategy):
        _, full, _, _ = t._cold_full_sort_batch_eval(batch)
        ids = torch.arange(16).expand_as(full)
        expected = final_item_order(full, ids, 12, torch.isfinite(full))
        # Reassemble pair inputs in reverse ID order; global IDs stay real.
        allowed = list(range(1, 13 if strategy == 'warm_only' else 16))[::-1]
        pairs = Interaction({'u': users.repeat_interleave(len(allowed)),
                             'i': torch.tensor(allowed).repeat(len(users))})
        row_idx = torch.arange(len(users)).repeat_interleave(len(allowed))
        _, pair_scores, _, _ = t._neg_sample_batch_eval((pairs, row_idx, positive_u, positive_i))
        actual = final_item_order(pair_scores, torch.arange(16).expand_as(pair_scores), 12,
                                  torch.isfinite(pair_scores))
    assert torch.equal(actual, expected)
    assert expected.tolist() == [list(range(1, 13))] * len(users)
    assert all(u == 1 and i <= 12 for u, i in model.native_rows)
    if strategy == 'warm_only':
        assert not torch.isfinite(full[:, 13:]).any()
    else:
        assert t._cold_fallback_counts['cold_item_only'] == 3
        assert t._cold_fallback_counts['cold_both'] == 3


class Vector(torch.nn.Module):
    criteria_label = ['c1', 'c2']
    @rating_adapter('vector')
    def predict_raw(self, rows):
        # Cold item 13 would contaminate native normalization if allowed in.
        return torch.stack([rows['i'].float(), -rows['i'].float()], dim=1)


class DomainNormalization:
    def __init__(self):
        self.seen = []
    def sort(self, rows, criteria, overall):
        self.seen.extend(rows['i'].tolist())
        return normalize_candidate_scores(criteria[:, 0], rows, 'u', 'i')


def test_warm_candidates_removed_before_criteria_sort_normalization_matches_oracle():
    # Run the actual CriteriaSort.predict and trainer candidate construction.
    model = object.__new__(CriteriaSort)
    torch.nn.Module.__init__(model)
    model.criteria_model = Vector(); model.overall_model = None
    model.sorting_algorithm = DomainNormalization()
    model.device = torch.device('cpu')
    model.USER_ID = 'u'; model.ITEM_ID = 'i'
    model.min_rating_value = 1; model.max_rating_value = 5
    model.setHistory = lambda history: None
    model.scaling = 'none'
    # scale_fns_scores has an identity branch for non-FNS sorters.
    t = trainer(model, 'warm_only', 2)
    batch = (Interaction({'u': torch.tensor([1])}), None, torch.tensor([0]), torch.tensor([1]))
    with prediction_scope(t.coverage_context, 'warm_only'):
        _, result, _, _ = t._cold_full_sort_batch_eval(batch)
        oracle_rows = Interaction({'u': torch.ones(13, dtype=torch.long), 'i': torch.arange(13)})
        oracle = model.predict(oracle_rows)
    assert torch.equal(result[0, 1:13], oracle[1:13])
    assert max(model.sorting_algorithm.seen) == 12
    assert not torch.isfinite(result[0, 13:]).any()


def test_unknown_hybrid_child_role_is_not_guessed_from_label_attribute():
    class ArbitraryScore:
        LABEL = 'rating'
        def predict(self, rows):
            raise AssertionError('unknown output role must fail before native forward')
    with prediction_scope(context(), 'mean_fallback'):
        with pytest.raises(ValueError, match='cannot prove'):
            protocol_predict(ArbitraryScore(), Interaction({'u': torch.tensor([1]), 'i': torch.tensor([13])}))


def test_selected_criteria_identity_tracks_authoritative_states_not_swapping_workspace():
    model = CriteriaRP.__new__(CriteriaRP)
    torch.nn.Module.__init__(model)
    model.general_model = torch.nn.Linear(2, 1)
    model.trained_weights = {'c1': {'weight': torch.tensor([[1., 2.]])}}
    model.trained_histories = {'c1': {'matrix': np.arange(30)}}
    t = SimpleNamespace(model=model, best_model_state={'epoch': {'c1': 0}})
    before = selected_bundle(t)
    with torch.no_grad():
        model.general_model.weight.fill_(123)
    after = selected_bundle(t)
    assert after['root']['parameters'] == before['root']['parameters']
    assert after['root']['runtime_state_dict'] != before['root']['runtime_state_dict']
    model.trained_histories['c1']['matrix'][0] += 1
    assert selected_bundle(t)['root']['parameters'] != before['root']['parameters']
    model.trained_histories['c1']['matrix'][0] -= 1
    model.trained_weights['c1']['weight'][0, 0] = 3
    assert selected_bundle(t)['root']['parameters'] != before['root']['parameters']


def test_cold_candidate_would_reverse_mixed_order_but_is_excluded_before_normalization():
    fit = Fit()
    fit.inter_feat = fit.inter_feat[:2]
    fit.inter_feat['rating'][:] = 1.
    ctx = FoldCoverageContext.from_dataset(fit, {'USER_ID_FIELD': 'u', 'ITEM_ID_FIELD': 'i',
        'RATING_FIELD': 'rating', 'MULTI_LABEL_FIELD': ['c1', 'c2']})
    class Criteria(Vector):
        @rating_adapter('vector')
        def predict(self, rows):
            return torch.stack([3. - rows['i'].float(), torch.ones(len(rows))], dim=1)
    class Overall(Constant):
        @rating_adapter('scalar')
        def predict(self, rows):
            return 3. - rows['cv'][:, 0]
    class Sorter:
        def sort(self, rows, criteria, overall):
            return criteria[:, 0]
    model = CombRP.__new__(CombRP)
    torch.nn.Module.__init__(model)
    model.USER_ID = 'u'; model.ITEM_ID = 'i'
    model.criteria_vector_name = 'cv'
    model.criteria_model = Criteria(); model.overall_model = Overall()
    model.sorting_algorithm = Sorter(); model.sorting_weight = .6
    model.min_rating_value = 1; model.max_rating_value = 5
    model.device = torch.device('cpu'); model.setHistory = lambda _: None
    t = trainer(model); t.coverage_context = ctx
    batch = (Interaction({'u': torch.tensor([1])}), None, torch.tensor([0]), torch.tensor([1]))
    with prediction_scope(ctx, 'warm_only'):
        _, filtered, _, _ = t._cold_full_sort_batch_eval(batch)
        oracle = model.predict(Interaction({'u': torch.tensor([1, 1]), 'i': torch.tensor([1, 2])}))
    assert torch.equal(filtered[0, 1:3], oracle)
    assert filtered[0, 1] > filtered[0, 2]
    assert not torch.isfinite(filtered[0, 3:]).any()
    # Negative control: real dimension-wise fallback C changes the mixed domain
    # and reverses A/B. Final-only masking would therefore be incorrect.
    with prediction_scope(ctx, 'mean_fallback'):
        contaminated = model.predict(Interaction({'u': torch.tensor([1, 1, 1]), 'i': torch.tensor([1, 2, 3])}))
    assert contaminated[0] < contaminated[1]
