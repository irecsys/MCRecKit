"""Compute raw or clipped validation errors without an extra evaluation pass."""

import numpy as np
from recbole.evaluator.collector import DataStruct
from mcreckit.evaluator import RatingMAE as MAE, RatingRMSE as RMSE


def rating_validation_errors(labels, scores, config):
    """Compute per-column RMSE and MAE and average the rounded results.

    Args:
        labels (torch.Tensor): Observed ratings with the same element count as the predictions.
        scores (torch.Tensor): Score values aligned with the supplied observations.
        config (MCConfig or dict): Resolved field names, model options and execution settings.

    Returns:
        dict: Rounded mean errors keyed by rmse and mae.

    Raises:
        ValueError: Element counts differ or scores are neither a vector nor a matrix.
    """
    if labels.numel() != scores.numel():
        raise ValueError('validation labels and scores must have matching sizes')
    labels = labels.reshape_as(scores)
    if scores.ndim == 1:
        labels, scores = labels.unsqueeze(1), scores.unsqueeze(1)
    if scores.ndim != 2:
        raise ValueError('rating validation expects scalar or column-wise scores')
    metrics = (RMSE(config), MAE(config))
    results = np.zeros((scores.shape[1], len(metrics)), dtype=float)
    for column in range(scores.shape[1]):
        data = DataStruct()
        data['data.label'] = labels[:, column]
        data['rec.score'] = scores[:, column]
        for index, metric in enumerate(metrics):
            results[column, index] = next(iter(metric.calculate_metric(data).values()))
    return {name: round(results[:, index].mean(), config['metric_decimal_place'])
            for index, name in enumerate(('rmse', 'mae'))}
