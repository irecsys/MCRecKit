"""Approved cold protocol contracts; no recommendation-performance assertions."""
from conftest import case
import copy
import pickle
from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest
import torch
from recbole.data import Interaction

from mcreckit.config.cold_start import cold_start_policy
from mcreckit.data.coverage import FoldCoverageContext
from mcreckit.data.dataset.cleaning import clean_interactions, FILL_OVERALL_WARNING
from mcreckit.cold_prediction import rating_adapter, prediction_scope
from mcreckit.final_ranking import final_item_order, ProtocolCollector


class FitDataset:
    field2id_token = {'u': np.array(['[PAD]', 'u1', 'u2', 'cold-u', 'u4']),
                      'i': np.array(['[PAD]', 'i1', 'i2', 'i3', 'cold-i', 'i5'])}
    def __init__(self):
        self.inter_feat = Interaction({'u': torch.tensor([1, 1, 2]), 'i': torch.tensor([1, 2, 1]),
            'rating': torch.tensor([5., 3., 4.]), 'c1': torch.tensor([3., 1., 2.]),
            'c2': torch.tensor([5., 3., 4.])})
    def num(self, field):
        return len(self.field2id_token[field])


def config(**extra):
    value = dict(USER_ID_FIELD='u', ITEM_ID_FIELD='i', LABEL_FIELD='rating', RATING_FIELD='rating',
                 MULTI_LABEL_FIELD=['c1', 'c2'], criteria_missing_strategy='drop_interaction')
    value.update(extra)
    return value


def coverage(**extra):
    return FoldCoverageContext.from_dataset(FitDataset(), config(**extra))


def four_pairs():
    return Interaction({'u': torch.tensor([1, 3, 1, 3]), 'i': torch.tensor([1, 1, 4, 4]),
                        'rating': torch.tensor([5., 5., 5., 5.])})


@pytest.mark.parametrize('dataset', ['itm', 'opentable', 'yahoo13'])
@pytest.mark.parametrize('model', ['CombRP_Ind_NeuMF', 'CombRP_MONeuMF', 'CriteriaSort', 'mct', 'omo'])
def test_unsupported_combination_is_config_level_before_any_training(dataset, model):
    with pytest.raises(ValueError, match='Unsupported combination.*fill_overall.*mean_fallback') as error:
        case(model, dataset, config_dict={
            'criteria_missing_strategy': 'fill_overall', 'cold_start_strategy': 'mean_fallback'})
    text = str(error.value)
    for phrase in ('target-derived', 'original-observed', 'per-cell', 'drop_interaction + mean_fallback',
                   'fill_overall + warm_only'):
        assert phrase in text


@pytest.mark.parametrize('missing,strategy', [('drop_interaction', 'warm_only'),
    ('drop_interaction', 'mean_fallback'), ('fill_overall', 'warm_only')])
def test_supported_matrix_resolves_without_modifying_caller(missing, strategy):
    original = {'criteria_missing_strategy': missing, 'cold_start_strategy': strategy}
    before = copy.deepcopy(original)
    cfg = case('omo', 'itm', config_dict=original)
    assert cfg['cold_start_strategy'] == strategy
    assert cfg['_cold_start_contract']['selection_strategy'] == 'warm_only'
    assert original == before


@pytest.mark.parametrize('bad', [None, True, 0, [], 'MEAN_FALLBACK', 'typo'])
def test_cold_strategy_strict_fail_fast(bad):
    with pytest.raises(ValueError, match='cold_start_strategy'):
        cold_start_policy({'cold_start_strategy': bad})


def test_default_is_warm_only_and_selection_cannot_switch_to_fallback():
    cfg = case('omo', 'itm')
    assert cfg['cold_start_strategy'] == 'warm_only'
    assert cfg['_cold_start_contract'] == {'contract_version': 1, 'selection_strategy': 'warm_only',
                                           'evaluation_strategy': 'warm_only'}


def test_fit_means_field_identity_and_four_way_conservation():
    ctx = coverage()
    pairs = four_pairs()
    expected = torch.tensor([[4., 4., 2.], [4.5, 4.5, 2.5], [4., 4., 2.], [4., 4., 2.]], dtype=torch.float64)
    # Warm placeholder is global mean; native adapter overwrites that row.
    assert torch.equal(ctx.means(pairs, ['c2', 'rating', 'c1'], dtype=torch.float64), expected)
    report = ctx.coverage(pairs, threshold=3)
    assert report == {'warm_warm_rows': 1, 'cold_user_only_rows': 1, 'cold_item_only_rows': 1,
        'cold_both_rows': 1, 'heldout_total_rows': 4, 'warm_coverage': .25,
        'positive_total_rows': 4, 'positive_warm_rows': 1, 'positive_cold_user_only': 1,
        'positive_cold_item_only': 1, 'positive_cold_both': 1, 'positive_warm_coverage': .25}


def test_immutable_context_survives_deepcopy_and_worker_pickle():
    ctx = coverage()
    assert copy.deepcopy(ctx) is ctx
    for current in (ctx, pickle.loads(pickle.dumps(ctx))):
        with pytest.raises(ValueError):
            current.user_sum[1, 0] = 99
        with pytest.raises(ValueError):
            current.user_sum.setflags(write=True)
        with pytest.raises(FrozenInstanceError):
            current.fit_rows = 99


def test_fit_statistics_cannot_read_heldout_labels_or_other_fold():
    before = coverage()
    heldout = four_pairs()
    heldout['rating'][:] = -300
    other = FitDataset(); other.inter_feat['c1'][:] = 400
    after = coverage()
    for field in ('user_sum', 'user_count', 'item_sum', 'item_count', 'global_sum', 'global_count'):
        assert np.array_equal(getattr(before, field), getattr(after, field))
    assert before.fit_fingerprint == after.fit_fingerprint


class Scalar(torch.nn.Module):
    USER_ID = 'u'; ITEM_ID = 'i'; LABEL = 'rating'
    def __init__(self):
        super().__init__(); self.p = torch.nn.Parameter(torch.tensor(10., dtype=torch.float64)); self.calls = []
    @rating_adapter('scalar')
    def predict(self, rows):
        assert bool(((rows['u'] <= 2) & (rows['i'] <= 2)).all())
        self.calls.extend(zip(rows['u'].tolist(), rows['i'].tolist()))
        return self.p.expand(len(rows))


def test_scalar_native_warm_and_no_cold_parameter_forward():
    model = Scalar(); pairs = four_pairs()
    with prediction_scope(coverage(), 'mean_fallback'):
        result = model.predict(pairs)
    assert model.calls == [(1, 1)]
    assert torch.equal(result, torch.tensor([10., 4.5, 4., 4.], dtype=torch.float64))
    model.calls.clear()
    with prediction_scope(coverage(), 'mean_fallback'):
        result = model.predict(pairs[torch.tensor([False, True, True, True])])
    assert model.calls == []
    assert result.dtype == torch.float64


def test_fill_warm_keeps_existing_cleaning_values_and_no_observed_mask():
    frame = pd.DataFrame({'u':['u1','u1','u2'], 'i':['i1','i1','i2'], 'rating':[4., 5., 2.],
                          'c1':[np.nan, 1., 0.], 'c2':[5., 2., 3.]})
    cfg = config(criteria_missing_strategy='fill_overall', criteria_missing_values=[0],
                 cold_start_strategy='warm_only')
    assert cold_start_policy(cfg)['selection_strategy'] == 'warm_only'
    result, stats = clean_interactions(frame, cfg)
    pd.testing.assert_frame_equal(result, pd.DataFrame({'u':['u1','u2'], 'i':['i1','i2'],
        'rating':[4.,2.], 'c1':[4.,2.], 'c2':[5.,3.]}, index=[0,2]))
    assert stats['missing_policy']['filled_cells'] == 2
    assert stats['target_derived_imputation'] is True
    assert stats['removed_duplicate_rows'] == 1
    assert list(result.columns) == list(frame.columns)
    assert 'target leakage' in FILL_OVERALL_WARNING
    ctx = coverage(criteria_missing_strategy='fill_overall')
    assert ctx.global_sum is None


@pytest.mark.parametrize('reverse', [False, True])
def test_twelve_equal_scores_and_fewer_than_k_never_recommend_mask_fillers(reverse):
    ids = torch.arange(1, 13).reshape(1, -1)
    if reverse: ids = ids.flip(1)
    assert final_item_order(torch.ones_like(ids, dtype=torch.float64), ids, 10).tolist() == [list(range(1,11))]
    ids = torch.tensor([[0, 3, 2, 1]])
    valid = torch.tensor([[False, False, True, True]])
    assert final_item_order(torch.tensor([[-float('inf'), -float('inf'), 1., 1.]]), ids, 5, valid).tolist() == [[1,2,-1,-1,-1]]


def test_exact_adjacent_floats_signed_zero_and_score_primary():
    values = torch.tensor([[1.,1.,0.,-0.,1.]], dtype=torch.float64)
    values[0,-1] = torch.nextafter(values[0,0], torch.tensor(float('inf'),dtype=torch.float64))
    ids = torch.tensor([[5,2,6,3,9]])
    assert final_item_order(values, ids, 5).tolist() == [[9,2,5,3,6]]


def test_collector_rec_items_and_hits_share_order_with_non_item_padding():
    cfg = {'metrics':['Recall','Precision','NDCG','ItemCoverage'], 'topk':[5],
           'eval_args':{'mode':'labeled'}, 'device':torch.device('cpu')}
    collector = ProtocolCollector(cfg)
    collector.eval_batch_collect(torch.tensor([[-float('inf'),1.,1.,-float('inf')]]), None,
                                 torch.tensor([0]), torch.tensor([2]))
    assert collector.data_struct.get('rec.items').tolist() == [[1,2,-1,-1,-1]]
    assert collector.data_struct.get('rec.topk').tolist() == [[0,1,0,0,0,1]]
