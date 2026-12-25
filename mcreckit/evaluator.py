"""Evaluate ratings and catalog statistics with explicit handling of empty slots."""

from contextlib import contextmanager

import warnings

import numpy as np
from recbole.evaluator.evaluator import Evaluator
from recbole.evaluator.metrics import AUC, MAE, RMSE, ItemCoverage, ShannonEntropy, GiniIndex


def _real_recommendations(item_matrix):
    """Remove the negative sentinel marking missing recommendation slots."""
    if (item_matrix < 0).any():
        return item_matrix[item_matrix >= 0].reshape(1, -1)
    return item_matrix


class RealItemCoverage(ItemCoverage):
    """Compute catalog coverage without counting missing recommendation slots.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
    """
    def get_coverage(self, item_matrix, num_items):
        """Exclude non-item slots before measuring catalog coverage.

        Args:
            item_matrix (numpy.ndarray): Recommended IDs by user and rank, with negative values for
                missing slots.
            num_items (int): Positive number of items in the catalog or per user block.

        Returns:
            float: Fraction of catalog items covered by recommendations.
        """
        return super().get_coverage(_real_recommendations(item_matrix), num_items)


class RealShannonEntropy(ShannonEntropy):
    """Measure diversity over real recommended items.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
    """
    def get_entropy(self, item_matrix):
        """Discard empty slots before computing item-frequency entropy.

        Args:
            item_matrix (numpy.ndarray): Recommended IDs by user and rank, with negative values for
                missing slots.

        Returns:
            float: Shannon entropy of the recommendations.
        """
        return super().get_entropy(_real_recommendations(item_matrix))


class RealGiniIndex(GiniIndex):
    """Measure recommendation concentration without counting empty slots.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
    """
    def get_gini(self, item_matrix, num_items):
        """Remove non-item slots before computing concentration.

        Args:
            item_matrix (numpy.ndarray): Recommended IDs by user and rank, with negative values for
                missing slots.
            num_items (int): Positive number of items in the catalog or per user block.

        Returns:
            float: Gini index over catalog item frequencies.
        """
        return super().get_gini(_real_recommendations(item_matrix), num_items)


class _RatingSampleAxis:
    """Preserve a sample axis even when evaluating just one observation."""
    def used_info(self, dataobject):
        """Recover predictions and ratings with a sample axis.

        Args:
            dataobject (DataStruct): Collected scores and labels for this metric.

        Returns:
            tuple: Prediction and rating arrays, each at least one-dimensional.
        """
        predictions, ratings = super().used_info(dataobject)
        return np.atleast_1d(predictions), np.atleast_1d(ratings)


class RatingMAE(_RatingSampleAxis, MAE):
    """Preserve a one-element sample dimension for mean absolute error.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
    """
    pass


class RatingRMSE(_RatingSampleAxis, RMSE):
    """Preserve a one-element sample dimension for root mean square error.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
    """
    pass


class ThresholdRatingAUC(_RatingSampleAxis, AUC):
    """Compute user-wise AUC for users with both positive and negative ratings.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
    """
    def __init__(self, config):
        """Initialize ThresholdRatingAUC with the arguments documented on the class."""
        super().__init__(config)
        self.config = config
        self.users = []

    def calculate_metric(self, dataobject):
        """Compute AUC using an inclusive rating threshold.

        Args:
            dataobject (DataStruct): Collected user IDs, scores and observed ratings.

        Returns:
            dict: Rounded AUC. With rating-task user IDs, average eligible users and report NaN if
                none have both classes.

        Raises:
            ValueError: The threshold is absent or user and rating counts differ.
        """
        field = self.config.get('RATING_FIELD') or 'rating'
        thresholds = self.config.get('threshold')
        if not isinstance(thresholds, dict) or field not in thresholds:
            raise ValueError(f'rating AUC requires threshold[{field!r}]')
        predictions, ratings = self.used_info(dataobject)
        # Allocate binary labels only for this metric; never modify data.label.
        labels = (ratings >= thresholds[field]).astype(np.int64)
        if self.config.get('rating_prediction') and self.users:
            users = np.concatenate(self.users)
            self.users.clear()
            if len(users) != len(labels):
                raise ValueError('AUC user and rating counts differ')
            scores = []
            for user in np.unique(users):
                mask = users == user
                if np.unique(labels[mask]).size == 2:
                    scores.append(self.metric_info(predictions[mask], labels[mask]))
            if not scores:
                warnings.warn('AUC is undefined because no user has both positive and negative ratings.',
                              RuntimeWarning)
                return {'auc': float('nan')}
            value = float(np.mean(scores))
        else:
            value = self.metric_info(predictions, labels)
        return {'auc': round(value, self.decimal_place)}


class RatingEvaluator(Evaluator):

    """Select metrics by label and restrict AUC to the overall rating.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
    """
    def __init__(self, config):
        """Initialize RatingEvaluator with the arguments documented on the class."""
        super().__init__(config)
        self.requested_metrics = tuple(self.metrics)
        self.rating_field = config.get('RATING_FIELD') or 'rating'
        for name, metric in (('mae', RatingMAE), ('rmse', RatingRMSE)):
            if name in self.metric_class:
                self.metric_class[name] = metric(config)
        for name, metric in (('itemcoverage', RealItemCoverage),
                             ('shannonentropy', RealShannonEntropy), ('giniindex', RealGiniIndex)):
            if name in self.metric_class:
                self.metric_class[name] = metric(config)
        if 'auc' in self.metric_class:
            self.metric_class['auc'] = ThresholdRatingAUC(config)
        self.metrics = self._metrics_for_label(config['LABEL_FIELD'])

    def _metrics_for_label(self, label):
        """Restrict AUC to the configured overall rating field."""
        return [metric for metric in self.requested_metrics
                if metric != 'auc' or label == self.rating_field]

    @contextmanager
    def for_label(self, label):
        """Temporarily select metrics for one rating field.

        Args:
            label (str): Target field name, with AUC restricted to the overall field.

        Returns:
            ContextManager: Scope restoring the previous metric selection on exit.
        """
        previous = self.metrics
        self.metrics = self._metrics_for_label(label)
        try:
            yield
        finally:
            self.metrics = previous
