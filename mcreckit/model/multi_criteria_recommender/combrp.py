"""Combine criterion predictions with a learned overall rating."""

# @Time : 2021/12/04
# @Author : David Wang

import copy
import torch
from mcreckit.cold_prediction import rating_adapter, protocol_clamp, protocol_predict

from recbole.data.interaction import Interaction
from mcreckit.model.abstract_recommender import MultiCriteriaRecommender
from mcreckit.model.ranking_utils import normalize_candidate_scores, scale_fns_scores
from mcreckit.utils import get_model
from recbole.utils import init_seed


class CombRP(MultiCriteriaRecommender):
    """Predict an overall rating in two stages using the selected recipe.

    First, ``criteria_model`` predicts the rating for each criterion. Then
    ``overall_model`` aggregates the predictions in the configured field order. The raw
    interface changes only the final rating stage.

    The recipe selects the algorithm. IndNeuMF fits each criterion independently. MONeuMF
    predicts the criteria jointly. IndAE adapts the reconstruction stage of AE-MCCF and
    uses a single OverallRP network for all users.

    Args:
        config (MCConfig or dict): Resolved criteria_model and overall_model settings and rating
            limits.
        dataset (Dataset): Initialized interaction dataset with shared ID mappings.

    Returns:
        CombRP: Initialized model using the dataset field and ID mappings.

    References:
        - ``CombRP_Ind_NeuMF`` (IndNeuMF). Zheng Y., Wang D. X. (2022). Multi-criteria
          ranking: Next generation of multi-criteria recommendation framework. IEEE
          Access, 10, 90715-90725.
        - ``CombRP_MONeuMF`` (MONeuMF, named by Zheng and Wang in 2022). Nassar N., Jafar
          A., Rahhal Y. (2020). Multi-criteria collaborative filtering recommender by
          fusing deep neural network and matrix factorization. Journal of Big Data, 7(1).
        - ``CombRP_Ind_AE`` (AE-MCCF reconstruction stage). Batmaz Z., Kaleli C. (2019).
          AE-MCCF: An autoencoder-based multi-criteria recommendation algorithm. Arabian
          Journal for Science and Engineering, 44, 9235-9247.
          doi:10.1007/s13369-019-03946-z
    """

    def __init__(self, config, dataset):
        """Initialize CombRP with the arguments documented on the class."""
        super(CombRP, self).__init__(config, dataset)

        # get criteria model for criteria rating prediction
        self.criteria_model_name = config['criteria_model']['model']

        # get config for criteria rating model
        criteria_config = copy.deepcopy(config)
        criteria_config.final_config_dict.update(criteria_config['criteria_model'])

        # get criteria model
        init_seed(config['seed'], True)
        self.criteria_model = get_model(self.criteria_model_name)(criteria_config, dataset)

        # get overall rating model
        overall_config = copy.deepcopy(config)
        overall_config.final_config_dict.update(overall_config['overall_model'])
        self.overall_model_name = config['overall_model']['model']
        init_seed(config['seed'], True)
        self.overall_model = get_model(self.overall_model_name)(overall_config, dataset)

    @rating_adapter('composite')
    def predict(self, interaction):
        """Compute the composite score using bounded criterion inputs.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.

        Returns:
            torch.Tensor: One prediction per pair on the model device.
        """
        return self._predict_overall(interaction, raw=False)

    @rating_adapter('composite')
    def predict_raw(self, interaction):
        """Keep criterion inputs bounded and request the raw overall output.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.

        Returns:
            torch.Tensor: One overall score per pair before final clipping.
        """
        return self._predict_overall(interaction, raw=True)

    def _predict_overall(self, interaction, raw):
        """Predict from bounded criteria and optional sorting scores."""
        dic_criteria_ratings = {}

        # get criteria rating prediction
        criteria_ratings = self.criteria_model.predict(interaction)

        # Bound the predicted ratings without rounding.
        criteria_ratings = protocol_clamp(criteria_ratings, self.min_rating_value, self.max_rating_value)

        # sort criteria ratings
        if self.sorting_weight > 0 and self.sorting_algorithm:
            if 0 < self.sorting_weight < 1:
                sort_score = self.sorting_algorithm.sort(interaction, criteria_ratings, None).to(self.device)
            else:
                sort_score = self.sorting_algorithm.sort(interaction, criteria_ratings)
                sort_score = scale_fns_scores(self, interaction, sort_score).to(self.device)
        else:
            sort_score = torch.zeros(criteria_ratings.shape[0]).to(self.device)

        # calculate the weighted sum of sorting score and overall rating score as the final sort_score
        if self.sorting_weight < 1:
            # convert to Interaction type
            dic_criteria_ratings[self.criteria_vector_name] = criteria_ratings
            interaction_criteria_ratings = Interaction(dic_criteria_ratings)

            # get overall rating
            overall_rating_score = protocol_predict(self.overall_model, interaction_criteria_ratings, raw=raw)

            if 0 < self.sorting_weight < 1:
                history = getattr(self.sorting_algorithm, 'candidate_history', None)
                sort_score = normalize_candidate_scores(sort_score, interaction, self.USER_ID, self.ITEM_ID, history)
                overall_rating_score = normalize_candidate_scores(
                    overall_rating_score, interaction, self.USER_ID, self.ITEM_ID, history)

            # calculate weighted score
            sort_score = self.sorting_weight * sort_score + (1 - self.sorting_weight) * overall_rating_score

        return sort_score
