"""Distribution metrics consume real item IDs, not the short-TopK -1 sentinel."""
import pytest
import torch
from recbole.evaluator.collector import DataStruct
from recbole.evaluator.metrics import ItemCoverage, ShannonEntropy, GiniIndex
from mcreckit.evaluator import RealItemCoverage, RealShannonEntropy, RealGiniIndex


@pytest.mark.parametrize('native,adapted', [(ItemCoverage, RealItemCoverage),
    (ShannonEntropy, RealShannonEntropy), (GiniIndex, RealGiniIndex)])
def test_full_item_lists_are_exactly_the_original_metric(native, adapted):
    cfg = {'metric_decimal_place': 8, 'topk': [2, 3]}
    data = DataStruct()
    data['rec.items'] = torch.tensor([[1, 2, 3], [4, 2, 5]])
    data['data.num_items'] = 9
    assert adapted(cfg).calculate_metric(data) == native(cfg).calculate_metric(data)


@pytest.mark.parametrize('native,adapted', [(ItemCoverage, RealItemCoverage),
    (ShannonEntropy, RealShannonEntropy), (GiniIndex, RealGiniIndex)])
def test_non_item_slots_never_enter_original_recommendation_distribution(native, adapted):
    cfg = {'metric_decimal_place': 8, 'topk': [5]}
    short = DataStruct(); short['rec.items'] = torch.tensor([[1, 2, -1, -1, -1]])
    short['data.num_items'] = 9
    original = DataStruct(); original['rec.items'] = torch.tensor([[1, 2]])
    original['data.num_items'] = 9
    actual = adapted(cfg).calculate_metric(short)
    expected = native(dict(cfg, topk=[2])).calculate_metric(original)
    assert list(actual.values()) == list(expected.values())
