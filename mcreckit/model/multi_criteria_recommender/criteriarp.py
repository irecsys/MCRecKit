"""Use a separate fitted recommender state for each criterion."""

# @Time : 2021/12/04
# @Author : David Wang

import torch
from mcreckit.cold_prediction import rating_adapter
import torch.nn as nn

from mcreckit.model.abstract_recommender import MultiCriteriaRecommender
from mcreckit.utils import get_model
from recbole.utils import init_seed


class CriteriaRP(MultiCriteriaRecommender):
    """Predict individual criteria from separate fitted states of a general model.

    IndNeuMF uses independent predictors as described by Zheng and Wang (2022). IndAE
    uses the per-criterion reconstruction stage of AE-MCCF from Batmaz and Kaleli (2019).

    Each prediction reloads every label's selected weights and, for AE, its fit history.
    The shared general_model retains the final label after the call. It is a working
    copy, not a complete selected state. Use the wrapper for repeated predictions.

    Args:
        config (MCConfig or dict): GENERAL_MODEL selector and ordered criterion fields.
        dataset (Dataset): Initialized interaction dataset with shared ID mappings.

    Returns:
        CriteriaRP: Initialized model using the dataset field and ID mappings.

    References:
        - Zheng Y., Wang D. X. (2022). Multi-criteria ranking: Next generation of
          multi-criteria recommendation framework. IEEE Access, 10, 90715-90725.
        - Batmaz Z., Kaleli C. (2019). AE-MCCF: An autoencoder-based multi-criteria
          recommendation algorithm. Arabian Journal for Science and Engineering, 44,
          9235-9247. doi:10.1007/s13369-019-03946-z
    """

    def __init__(self, config, dataset):
        """Initialize CriteriaRP with the arguments documented on the class."""
        super(CriteriaRP, self).__init__(config, dataset)

        # get general model
        self.general_model_name = config['GENERAL_MODEL']
        init_seed(config['seed'], True)
        self.general_model = get_model(config['GENERAL_MODEL'])(config, dataset)

        if self.general_model_name == 'AE':
            self.trained_histories = {}
        else:
            self.general_model.sigmoid = nn.Identity()
            self.general_model.loss = nn.MSELoss()

        self.trained_weights = {}

    @rating_adapter('vector')
    def predict(self, interaction):
        """Stack bounded predictions in criterion field order.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.

        Returns:
            torch.Tensor: Matrix of shape (batch, criteria) on the model device.

        Raises:
            KeyError: A criterion has no selected weights.
            RuntimeError: A required AE history is missing.
            ValueError: A supplied AE history is invalid for the active criterion.
        """
        return self._predict_criteria(interaction, clipped=True)

    @rating_adapter('vector')
    def predict_raw(self, interaction):
        """Stack criterion predictions without applying the rating bounds.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.

        Returns:
            torch.Tensor: Raw values of shape (batch, criteria) on the model device.

        Raises:
            KeyError: A criterion has no selected weights.
            RuntimeError: A required AE history is missing.
            ValueError: A supplied AE history is invalid for the active criterion.
        """
        return self._predict_criteria(interaction, clipped=False)

    def _predict_criteria(self, interaction, clipped):

        """Restore each criterion's selected weights and collect its predictions."""
        predicted_results = ()
        for label in self.criteria_label:
            self.general_model.load_state_dict(self.trained_weights[label])
            if self.general_model_name == 'AE':
                if label not in self.trained_histories:
                    raise RuntimeError(f'AE is missing training history for criterion {label}')
                self.general_model.LABEL = label
                self.general_model.load_other_parameter(self.trained_histories[label])

            predicted_rating = self.general_model.predict(interaction)

            if not clipped:
                # A predictor may return a view of its parameters/buffers.
                # Loading the next criterion must not overwrite this output.
                predicted_rating = predicted_rating.clone()

            # clamp prediction if evaluation is based on label value
            if clipped and self.eval_mode == 'labeled':
                predicted_rating = self.clamp(predicted_rating)

            predicted_results = predicted_results + (predicted_rating,)

        return torch.stack(predicted_results, dim=1)
