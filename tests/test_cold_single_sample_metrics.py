"""A one-row warm validation keeps a sample axis, without changing formulas."""
import pytest
import torch
from recbole.evaluator.collector import DataStruct
from recbole.evaluator.metrics import MAE, RMSE
from mcreckit.evaluator import RatingMAE, RatingRMSE
from mcreckit.utils.validation import rating_validation_errors


@pytest.mark.parametrize('metric', [RatingMAE, RatingRMSE])
def test_single_real_observation_preserves_sample_dimension(metric):
    data = DataStruct()
    data['data.label'] = torch.tensor([4.])
    data['rec.score'] = torch.tensor([2.])
    assert next(iter(metric({'metric_decimal_place': 4}).calculate_metric(data).values())) == 2.


@pytest.mark.parametrize('n', [2, 3, 101])
@pytest.mark.parametrize('old,new', [(MAE, RatingMAE), (RMSE, RatingRMSE)])
def test_multiple_observations_exactly_match_unchanged_recbole_formula(n, old, new):
    cfg = {'metric_decimal_place': 8}
    data = DataStruct()
    data['data.label'] = torch.arange(n, dtype=torch.float32) / 3
    data['rec.score'] = torch.arange(n, dtype=torch.float32) / 7
    assert old(cfg).calculate_metric(data) == new(cfg).calculate_metric(data)


def test_single_sample_paired_scalar_and_multicolumn_validation_errors():
    cfg = {'metric_decimal_place': 4}
    assert rating_validation_errors(torch.tensor([4.]), torch.tensor([2.]), cfg) == {'rmse': 2., 'mae': 2.}
    assert rating_validation_errors(torch.tensor([[4., 3.]]), torch.tensor([[2., 4.]]), cfg) == {'rmse': 1.5, 'mae': 1.5}
