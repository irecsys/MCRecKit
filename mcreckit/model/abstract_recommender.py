"""Define shared prediction interfaces, history and rating bounds."""

# @Time   : 2022/01/19
# @Author : David Wang, Yong Zheng


import importlib
from logging import getLogger

import numpy as np
from recbole.utils import InputType, set_color
from torch import nn
from torch.nn.init import normal_

from mcreckit.utils.enum_type import CustomColumn, MCModelType


class AbstractRecommender(nn.Module):
    """Define loss, prediction and auxiliary-state interfaces for recommenders."""

    def __init__(self):
        """Initialize AbstractRecommender with the arguments documented on the class."""
        self.logger = getLogger()
        self.history = {}
        super(AbstractRecommender, self).__init__()

    def calculate_loss(self, interaction):
        """Specify the training objective for a batch.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.

        Returns:
            torch.Tensor or tuple: Scalar loss or component losses supplied by the subclass.

        Raises:
            NotImplementedError: The base class has no training objective.
        """
        raise NotImplementedError

    def predict(self, interaction):
        """Specify the prediction interface for observed user-item pairs.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.

        Returns:
            torch.Tensor: Subclass scores aligned with the interaction rows.

        Raises:
            NotImplementedError: A concrete predictor is required.
        """
        raise NotImplementedError

    def full_sort_predict(self, interaction):
        """Specify the full-catalog prediction interface.

        Args:
            interaction (Interaction): Input batch with one user identifier per row.

        Returns:
            torch.Tensor: Subclass scores in user-major item order.

        Raises:
            NotImplementedError: The base implementation provides no catalog scorer.
        """
        raise NotImplementedError

    def other_parameter(self):
        """Collect named attributes outside the PyTorch parameter dictionary.

        Returns:
            dict: Auxiliary state keyed by attribute name.
        """
        if hasattr(self, 'other_parameter_name'):
            return {key: getattr(self, key) for key in self.other_parameter_name}
        return dict()

    def load_other_parameter(self, para):
        """Restore auxiliary attributes from a saved prediction state.

        Args:
            para (dict): Named auxiliary attributes to restore, or None to leave unchanged.

        Returns:
            None.
        """
        if para is None:
            return
        for key, value in para.items():
            setattr(self, key, value)

    def setHistory(self, history):
        """Store the history supplied by the caller.

        Args:
            history (dict): User IDs mapped to previously seen item IDs.

        Returns:
            None.
        """
        self.history = history

    def __str__(self):
        """Format the object for display."""
        model_parameters = filter(lambda p: p.requires_grad, self.parameters())
        params = sum([np.prod(p.size()) for p in model_parameters])
        return super().__str__() + set_color('\nTrainable parameters', 'blue') + f': {params}'


class GeneralRecommender(AbstractRecommender):
    """Bind dataset dimensions, ID columns and device for a single target.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        dataset (Dataset): Initialized interaction dataset with shared ID mappings.
    """
    type = MCModelType.GENERAL

    def __init__(self, config, dataset):
        """Initialize GeneralRecommender with the arguments documented on the class."""
        super(GeneralRecommender, self).__init__()

        # load dataset info
        self.USER_ID = config['USER_ID_FIELD']
        self.ITEM_ID = config['ITEM_ID_FIELD']
        self.NEG_ITEM_ID = config['NEG_PREFIX'] + self.ITEM_ID
        self.n_users = dataset.num(self.USER_ID)
        self.n_items = dataset.num(self.ITEM_ID)

        # load parameters info
        self.device = config['device']


# added by David Wang
class MultiCriteriaRecommender(GeneralRecommender):
    """Extend the recommendation interface with rating bounds and criterion sorting.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        dataset (Dataset): Initialized interaction dataset with shared ID mappings.
    """
    type = MCModelType.MULTICRITERIA
    input_type = InputType.POINTWISE

    def __init__(self, config, dataset):
        """Initialize MultiCriteriaRecommender with the arguments documented on the class."""
        super(MultiCriteriaRecommender, self).__init__(config, dataset)

        self.history = {}

        # load dataset info
        self.USER_ID = config['USER_ID_FIELD']
        self.ITEM_ID = config['ITEM_ID_FIELD']
        self.NEG_ITEM_ID = config['NEG_PREFIX'] + self.ITEM_ID
        self.n_users = dataset.num(self.USER_ID)
        self.n_items = dataset.num(self.ITEM_ID)
        self.eval_mode = config['eval_args']['mode']

        # get multi criteria specific parameters
        self.LABEL = config['LABEL_FIELD']
        self.criteria_label = config['MULTI_LABEL_FIELD']
        self.criteria_vector_name = CustomColumn.CRITERIA_VECTOR.name

        self.num_criteria = len(self.criteria_label)
        self.max_rating_value = config['RATING_RANGE'][1]
        self.min_rating_value = config['RATING_RANGE'][0]

        # load parameters info
        self.device = config['device']

        # get sorting algorithm
        if config['sorting_algorithm']:
            self.sorting_algorithm = getattr(importlib.import_module('mcreckit.model.pareto_sort'),
                                             config['sorting_algorithm'])(config) if config[
                'sorting_algorithm'] else None
            self.sorting_weight = min(1, config['sorting_weight'] if config['sorting_weight'] else 0)
            self.sorting_algorithm.setHistoryItems(self.history)
        else:
            self.sorting_algorithm = None
            self.sorting_weight = 0

    def setHistory(self, history):
        """Set the item history used for ranking.

        Args:
            history (dict): User IDs mapped to previously seen item IDs.

        Returns:
            None.
        """
        self.history = history

    def _init_weights(self, module):
        """Initialize the model's embedding or factor parameters."""
        if isinstance(module, nn.Embedding):
            normal_(module.weight.data, mean=0.0, std=0.05)

    def clamp(self, ratings):
        """Apply configured rating limits through the active prediction policy.

        Args:
            ratings (torch.Tensor): Rating values in interaction order.

        Returns:
            torch.Tensor: Bounded native ratings with the input shape and device.
        """
        from mcreckit.cold_prediction import protocol_clamp
        return protocol_clamp(ratings, self.min_rating_value, self.max_rating_value)

    def min_max_scale(self, score):
        """Scale scores to the configured rating interval.

        Args:
            score (torch.Tensor): Input scores on the working device.

        Returns:
            torch.Tensor: Rescaled values with the original shape.
        """

        v_min = score.min()
        v_max = score.max()

        if v_max == v_min:
            scaled_score = self.clamp(score)
        else:
            scaled_score = (score - v_min) / (v_max - v_min) * (self.max_rating_value - self.min_rating_value) \
                           + self.min_rating_value

        return scaled_score
