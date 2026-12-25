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

    Args:
        config (MCConfig or dict): GENERAL_MODEL selector and ordered criterion fields.
        dataset (Dataset): Initialized interaction dataset with shared ID mappings.

    Returns:
        CriteriaRP: Initialized model using the dataset field and ID mappings.
    """

    def __init__(self, config, dataset):
        """Initialize CriteriaRP with the arguments documented on the class."""
        super(CriteriaRP, self).__init__(config, dataset)

        # get general model
        self.general_model_name = config['GENERAL_MODEL']
        init_seed(config['seed'], True)
        self.general_model = get_model(config['GENERAL_MODEL'])(config, dataset)

        # modify general model set up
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
        """
        return self._predict_criteria(interaction, clipped=False)

    def _predict_criteria(self, interaction, clipped):

        """Restore each criterion's selected weights and collect its predictions."""
        predicted_results = ()
        for label in self.criteria_label:
            self.general_model.load_state_dict(self.trained_weights[label])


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
