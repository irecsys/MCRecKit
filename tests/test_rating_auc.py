"""rating relevance for AUC without changing regression labels or scores."""
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from recbole.evaluator.collector import DataStruct
from recbole.evaluator.metrics import MAE, RMSE

from mcreckit.evaluator import RatingEvaluator


def config(label='rating'):
    return {'metrics': ['RMSE', 'MAE', 'AUC'], 'LABEL_FIELD': label,
            'RATING_FIELD': 'rating', 'threshold': {'rating': 3}, 'metric_decimal_place': 4}


def data(ratings, predictions):
    struct = DataStruct()
    struct['data.label'] = torch.tensor(ratings, dtype=torch.float32)
    struct['rec.score'] = torch.tensor(predictions, dtype=torch.float32)
    return struct


def test_threshold_equality_is_positive_and_raw_labels_are_unchanged():
    evaluator = RatingEvaluator(config())
    struct = data([2.99, 3., 4.], [.1, .8, .9])
    before = {key: struct[key].clone() for key in ('data.label', 'rec.score')}
    result = evaluator.evaluate(struct)
    assert result['auc'] == 1
    for key, tensor in before.items():assert torch.equal(struct[key], tensor)
    assert result['rmse'] == RMSE(config()).calculate_metric(struct)['rmse']
    assert result['mae'] == MAE(config()).calculate_metric(struct)['mae']


def test_pure_positive_and_negative_users_are_pooled_not_dropped():
    # First user's two rows positive; second user's two rows negative.
    result = RatingEvaluator(config()).evaluate(data([4., 5., 1., 2.], [.8, .9, .1, .2]))
    assert result['auc'] == 1


@pytest.mark.parametrize('ratings,warning', [([3., 4.], 'No negative samples'),
                                            ([1., 2.], 'No positive samples')])
def test_entire_single_class_pool_remains_undefined(ratings, warning, caplog):
    result = RatingEvaluator(config()).evaluate(data(ratings, [.1, .2]))
    assert np.isnan(result['auc']) and warning in caplog.text
    assert np.isfinite(result['rmse']) and np.isfinite(result['mae'])


def test_criterion_never_calls_auc_even_when_old_yaml_requests_it():
    evaluator = RatingEvaluator(config('service'))
    evaluator.metric_class['auc'] = Mock()
    evaluator.metric_class['auc'].calculate_metric.side_effect = AssertionError('criterion AUC called')
    assert set(evaluator.evaluate(data([1., 4.], [2., 3.]))) == {'rmse', 'mae'}
    evaluator.metric_class['auc'].calculate_metric.assert_not_called()


def test_joint_scope_keeps_auc_only_for_overall_and_restores_scope():
    evaluator = RatingEvaluator(config('CRITERIA_VECTOR'))
    assert evaluator.metrics == ['rmse', 'mae']
    struct = data([1., 3.], [.1, .9])
    with evaluator.for_label('rating'):
        assert evaluator.evaluate(struct)['auc'] == 1
    assert evaluator.metrics == ['rmse', 'mae']
    with evaluator.for_label('food'):
        assert 'auc' not in evaluator.evaluate(struct)


def test_no_new_auc_for_unconfigured_metrics():
    cfg = config();cfg['metrics'] = ['RMSE', 'MAE']
    assert set(RatingEvaluator(cfg).evaluate(data([1., 3.], [.1, .9]))) == {'rmse', 'mae'}


def test_joint_non_auc_means_match_original_recbole_exactly():
    from recbole.evaluator import Evaluator as OriginalEvaluator
    from mcreckit.trainer.trainer import JointRPTrainer

    cfg = config('CRITERIA_VECTOR')
    trainer = JointRPTrainer.__new__(JointRPTrainer)
    trainer.config = cfg
    trainer.label_fields = ['food', 'rating', 'service']
    trainer.decimal_place = 4
    trainer.evaluator = RatingEvaluator(cfg)
    struct = data([[1., 1., 4.], [3., 3., 1.], [5., 5., 3.]],
                  [[.1, .1, .8], [.8, .8, .1], [.9, .9, .7]])
    original = []
    for index in range(3):
        column = data(struct['data.label'][:, index].tolist(), struct['rec.score'][:, index].tolist())
        original.append(OriginalEvaluator(cfg).evaluate(column))
    old_array = np.array([list(row.values()) for row in original])
    before = {key: struct[key].clone() for key in ('data.label', 'rec.score')}
    average, by_label = trainer.criteria_evaluate(struct)
    for index, key in enumerate(('rmse', 'mae')):
        assert average[key] == round(old_array[:, index].mean(), 4)
    assert 'auc' not in by_label['food'] and 'auc' not in by_label['service']
    assert average['auc'] == by_label['rating']['auc'] == 1
    for key in before:assert torch.equal(struct[key], before[key])


def test_configured_rating_field_and_threshold_are_used():
    cfg = config('overall');cfg.update(RATING_FIELD='overall', threshold={'overall': 7})
    assert RatingEvaluator(cfg).evaluate(data([6., 7., 8.], [.1, .8, .9]))['auc'] == 1


def test_inherited_evaluate_keeps_existing_regression_hooks():
    from recbole.evaluator import Evaluator as OriginalEvaluator
    assert RatingEvaluator.evaluate is OriginalEvaluator.evaluate
