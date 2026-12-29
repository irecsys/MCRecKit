"""Rank eligible items using predicted criterion ratings."""

# @Time : 2022/02/21
# @Author : David Wang

import copy

import torch
from mcreckit.cold_prediction import _candidate_rows, rating_adapter, protocol_clamp

from mcreckit.model.abstract_recommender import MultiCriteriaRecommender
from mcreckit.model.ranking_utils import valid_candidate_mask
from mcreckit.model.pareto_sort import FastNonDominatedSort, PreferenceOrderRanking
from mcreckit.utils import get_model
from recbole.utils import init_seed


class CriteriaSort(MultiCriteriaRecommender):
    """Rank eligible items per user using a configured multi-criteria sorter.

    Zheng and Wang (2022) introduced the multi-criteria ranking framework (MCRank). Their
    UMAP 2023 paper describes relaxed Pareto ranking with ``KDominance``,
    ``EpsilonDominance`` and the g-dominance rule set by ``error_margin``. Their M-PREF
    2023 paper describes how ``sub_sort`` breaks ties. Their SDS 2023 study compares
    other preference ordering methods.

    The evaluator supplies user history. Padding and excluded items are removed before
    sorting.

    Args:
        config (MCConfig or dict): Criterion predictor, sorting_algorithm, optional sub_sort and
            any required overall_model.
        dataset (Dataset): Initialized interaction dataset with shared ID mappings.

    Returns:
        CriteriaSort: Initialized model using the dataset field and ID mappings.

    Raises:
        ValueError: OverallRatingRanking lacks an overall model.

    References:
        - Zheng Y., Wang D. X. (2022). Multi-criteria ranking: Next generation of
          multi-criteria recommendation framework. IEEE Access, 10, 90715-90725.
        - Zheng Y., Wang D. X. (2023). Multi-criteria ranking by using relaxed Pareto
          ranking methods. Adjunct Proceedings of the 31st ACM Conference on User
          Modeling, Adaptation and Personalization (UMAP '23 Adjunct), 81-85.
          doi:10.1145/3563359.3597401
        - Zheng Y., Wang D. X. (2023). Hybrid multi-criteria preference ranking by
          subsorting. The Multidisciplinary Workshop on Advances in Preference Handling
          (M-PREF) at IJCAI 2023. arXiv:2306.11233
        - Zheng Y., Wang D. X. (2023). A comparative study of preference ordering methods
          for multi-criteria ranking. Proceedings of the 10th IEEE Swiss Conference on
          Data Science (SDS 2023), 108-111. doi:10.1109/SDS57534.2023.00023
    """

    def __init__(self, config, dataset):
        """Initialize CriteriaSort with the arguments documented on the class."""
        super(CriteriaSort, self).__init__(config, dataset)

        # get criteria model for criteria rating prediction
        self.criteria_model_name = config['criteria_model']['model']
        if (config['sub_sort'] == 'OverallRatingRanking'
                or config['sorting_algorithm'] == 'OverallRatingRanking'):
            if config['overall_model']:
                self.overall_model_name = config['overall_model']['model']
            else:
                raise ValueError("CriteriaSort OverallRatingRanking requires overall_model in config")
        else:
            self.overall_model_name = None

        # get config for criteria rating model
        criteria_config = copy.deepcopy(config)
        criteria_config.final_config_dict.update(criteria_config['criteria_model'])

        # get criteria model
        init_seed(config['seed'], True)
        self.criteria_model = get_model(self.criteria_model_name)(criteria_config, dataset)

        # create overall rating model for overall rating prediction if needed
        if self.overall_model_name is not None:
            overall_config = copy.deepcopy(config)
            overall_config.final_config_dict.update(overall_config['overall_model'])
            init_seed(config['seed'], True)
            self.overall_model = get_model(self.overall_model_name)(overall_config, dataset)
        else:
            self.overall_model = None

    @rating_adapter('composite')
    def predict(self, interaction):

        # get criteria rating prediction
        """Score valid candidates and scatter the results back to interaction order.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.

        Returns:
            torch.Tensor: One score per row on the model device. Zero marks excluded positions until
                the evaluator masks them.

        Raises:
            NotImplementedError: The criterion model cannot produce raw scores.
        """
        predict_raw = getattr(self.criteria_model, 'predict_raw', None)
        if predict_raw is None:
            raise NotImplementedError('CriteriaSort requires predict_raw for unclipped criterion ranking')
        criteria_ratings = predict_raw(interaction)

        # get overall rating is needed
        if self.overall_model is not None:
            # add predicted criteria rating to interaction data for overall rating prediction
            # This optional branch predicts a bounded rating, not the Pareto
            # criterion vector; retain its original inputs and final clipping.
            interaction.interaction[self.overall_model.criteria_vector_name] = self.clamp(criteria_ratings)
            overall_ratings = self.overall_model.predict(interaction)
            overall_ratings = protocol_clamp(overall_ratings, self.min_rating_value, self.max_rating_value)
        else:
            overall_ratings = None

        return self._rank_candidates(interaction, criteria_ratings, overall_ratings)

    def _candidate_mask(self, interaction):
        """Exclude padding and the active evaluator history by user ID."""
        sorter = self.sorting_algorithm
        user = getattr(self, 'USER_ID', getattr(sorter, 'USER_ID', 'user_id'))
        item = getattr(self, 'ITEM_ID', getattr(sorter, 'ITEM_ID', 'item_id'))
        return valid_candidate_mask(interaction, user, item, getattr(sorter, 'candidate_history', None))

    def _rank_candidates(self, interaction, criteria, overall):
        # Keep the original pointwise prediction batch. Only the evaluator's
        # candidates may participate in comparisons or extrema, including ties.
        """Score eligible rows and scatter them into the original batch layout."""
        valid = self._candidate_mask(interaction)
        indices = valid.nonzero(as_tuple=True)[0]
        if not len(indices):
            return criteria.new_zeros(len(interaction), device=self.device)

        sorter = self.sorting_algorithm
        secondary = getattr(sorter, 'sub_sort_algorithm', None)
        user = getattr(self, 'USER_ID', getattr(sorter, 'USER_ID', 'user_id'))
        users = interaction[user][indices]
        # Pairwise CPU sorters expect contiguous rows for each user.
        indices = indices[torch.argsort(users, stable=True)]
        groups = (indices,)
        if isinstance(sorter, PreferenceOrderRanking) or isinstance(secondary, PreferenceOrderRanking):
            # This sorter needs a rectangular item grid. Histories can differ
            # even for users with the same number of remaining candidates.
            counts = users.unique(return_counts=True)[1]
            groups = indices.split(counts.tolist())

        parts = []
        for rows in groups:
            ratings = criteria[rows.to(criteria.device)]
            values = overall[rows.to(overall.device)] if overall is not None else None
            scores = sorter.sort(interaction[rows], ratings, values)
            if isinstance(sorter, FastNonDominatedSort):
                # Undo the sorter's batch divisor. With no secondary sort the
                # numerator is an integer. Replay the original division and
                # multiplication to preserve its rounding in weighted hybrids.
                scores = scores * len(rows)
                if secondary is None:
                    scores = scores.round() / len(interaction) * len(interaction)
                scores = scores / 65536
            parts.append(scores)

        scores = torch.cat(parts)
        if not isinstance(sorter, FastNonDominatedSort):
            with _candidate_rows(indices):
                scores = self.min_max_scale(scores)
        # Zero is only a layout placeholder. Hybrid scaling selects the same
        # mask before computing extrema; the evaluator excludes these slots.
        result = scores.new_zeros(len(interaction), device=self.device)
        result[indices.to(self.device)] = scores.to(self.device)
        return result
