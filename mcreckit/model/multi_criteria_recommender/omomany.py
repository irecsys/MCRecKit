"""Predict ratings with ordered weighted aggregation and user neighborhoods."""

import torch
from mcreckit.cold_prediction import rating_adapter
import torch.nn as nn
from mcreckit.model.abstract_recommender import MultiCriteriaRecommender
from mcreckit.utils import MCModelType


class OMOMany(MultiCriteriaRecommender):
    """Estimate ratings from neighbors using ordered weighted criterion aggregation.

    Select OS or CRS and the most, least or many quantifier. The default is OS with many.
    Similarity statistics are computed during fitting.

    Args:
        config (MCConfig): Neighborhood size, rating range, similarity_type, owa_quantifier and
            device.
        dataset (Dataset): Initialized interaction dataset with shared ID mappings.

    Returns:
        OMOMany: Initialized model using the dataset field and ID mappings.

    Raises:
        ValueError: The similarity, quantifier or algorithm identity is unsupported.

    References:
        - Anwar, Wasid, Zafar and Iqbal (2025). An efficient framework to combat
          multidimensionality in multi-criteria recommender systems. Cluster Computing,
          28, 245.
    """
    type = MCModelType.MULTICRITERIA
    prediction_state_fields = ('total_similarity', 'user_mean_ratings', 'rating_matrix',
                               'agg_rating_matrix', 'interaction_mask')

    def __init__(self, config, dataset):
        """Initialize OMOMany with the arguments documented on the class."""
        self._validate_algorithm_identity(config)
        super(OMOMany, self).__init__(config, dataset)

        # 1. Base configuration
        self.rating_range = config['RATING_RANGE']
        self.rating_midpoint = (self.rating_range[0] + self.rating_range[1]) / 2.0
        self.LABEL_FIELD = config['LABEL_FIELD']
        self.k_neighbors = config['k_neighbors'] or 40
        self.device = config['device']
        self.dummy_param = nn.Parameter(torch.zeros(1))

        # OS with the many quantifier is the default.
        self.owa_quantifier = config.get('owa_quantifier', 'many').lower()
        self.similarity_type = config.get('similarity_type', 'OS').upper()
        self.owa_weights = self._get_owa_weights(self.owa_quantifier)

        self.total_similarity = None
        self.user_mean_ratings = None
        self.rating_matrix = None
        self.agg_rating_matrix = None
        self.interaction_mask = None

    @staticmethod
    def _validate_algorithm_identity(config):
        """Reject unsupported neighborhood similarity or aggregation selectors."""
        if (str(config.get('similarity_type', 'OS')).upper() not in ('OS', 'CRS')
                or str(config.get('owa_quantifier', 'many')).lower() not in ('most', 'least', 'many')):
            raise ValueError('Unknown similarity_type or owa_quantifier')
        for key in ('similarity', 'owa_type', 'quantifier', 'aggregation', 'version', 'adf_version', 'owa_version'):
            if key in config:
                raise ValueError(f'Unsupported algorithm selector {key}')

    def other_parameter(self):
        """Collect neighborhood statistics and cached matrices for prediction.

        Returns:
            dict: State outside the trainable parameter dictionary.
        """
        state = super().other_parameter()
        # Prediction state is required independently of the experiment protocol.
        state.update({name: getattr(self, name) for name in self.prediction_state_fields})
        return state

    def validate_other_parameter(self, state):
        """Verify that saved neighborhood state is complete.

        Args:
            state (dict): Previously saved model attributes outside the parameter dictionary.

        Returns:
            None.

        Raises:
            ValueError: A required prediction component is absent or incompatible.
        """
        invalid = [name for name in self.prediction_state_fields
                   if not isinstance(state, dict) or not torch.is_tensor(state.get(name))]
        if invalid:
            raise ValueError('OMOMany checkpoint is incomplete and cannot restore prediction state; '
                             'historical incomplete OMOMany checkpoints are unsupported. '
                             'Missing/non-Tensor aux fields: ' + ', '.join(invalid))

    def load_other_parameter(self, state):
        """Restore validated neighborhood statistics.

        Args:
            state (dict): Previously saved model attributes outside the parameter dictionary.

        Returns:
            None.

        Raises:
            ValueError: Saved neighborhood state is invalid.
        """
        self.validate_other_parameter(state)
        super().load_other_parameter(state)
        if hasattr(self, 'diff_matrix'):
            # This is a derived cache; rebuild it from the restored rating state.
            del self.diff_matrix

    def _get_owa_weights(self, quantifier):
        """Compute successive differences of the chosen fuzzy quantifier."""
        n = len(self.criteria_label)
        # Set quantifier parameters a and b.
        if quantifier == "most":
            a, b = 0.0, 0.5
        elif quantifier == "least":
            a, b = 0.5, 1.0
        elif quantifier == "many":
            a, b = 0.3, 0.8
        else:
            raise ValueError(f'Unknown OWA helper quantifier: {quantifier}')

        def Q(r):
            """Evaluate the piecewise linear quantifier at a cumulative proportion."""
            if r < a: return 0.0
            if r > b: return 1.0
            return (r - a) / (b - a)

        weights = []
        for j in range(1, n + 1):
            weights.append(Q(j / n) - Q((j - 1) / n))
        return torch.tensor(weights, device=self.device).float()

    def _adf(self, common_counts):
        """Average normalized discrepancies over co-rated items in blocks."""
        sums = torch.zeros_like(common_counts)
        right = self.rating_matrix.unsqueeze(0)
        right_mask = self.interaction_mask.unsqueeze(0)
        for start in range(0, self.n_users, 128):
            end = min(start + 128, self.n_users)
            left = self.rating_matrix[start:end].unsqueeze(1)
            common = self.interaction_mask[start:end].unsqueeze(1) & right_mask
            if self.rating_matrix.is_cuda:
                # Keep the 128-user block and item reduction. A scalar avoids a full
                # ones tensor; the maximum temporary is released by this call.
                denominator = torch.where(common, torch.maximum(left, right), 1.0)
            else:
                maximum = torch.maximum(left, right)
                denominator = torch.where(common, maximum, torch.ones_like(maximum))
            terms = torch.exp(-torch.abs(left - right) / denominator)
            sums[start:end] = (terms * common).sum(dim=-1)
            if self.rating_matrix.is_cuda:
                del denominator, terms, common  # no previous-block temporaries
        return sums / common_counts.clamp_min(1)

    def _overall_similarity(self):
        """Compute overall-rating similarity for all user pairs."""
        mask = self.interaction_mask.float()
        common_counts = torch.mm(mask, mask.t())
        if getattr(self, 'similarity_type', 'OS') == 'CRS':
            sizes = mask.sum(dim=1)
            union = sizes[:, None] + sizes[None, :] - common_counts
            return common_counts / (union + 1e-9)
        # Keep the existing project catalog/vocabulary convention, including padding.
        pncr = torch.exp(-(self.n_items - common_counts) / self.n_items)
        return pncr * self._adf(common_counts)

    def _precompute_similarities(self, interaction):
        """Build the rating caches and fused user similarities used for prediction."""
        user_ids = interaction[self.USER_ID]
        item_ids = interaction[self.ITEM_ID]
        ratings = interaction[self.LABEL_FIELD]

        if self.rating_matrix is None:
            self.rating_matrix = torch.zeros((self.n_users, self.n_items), device=self.device)
        if self.agg_rating_matrix is None:
            self.agg_rating_matrix = torch.zeros((self.n_users, self.n_items), device=self.device)
        if self.interaction_mask is None:
            self.interaction_mask = torch.zeros((self.n_users, self.n_items), dtype=torch.bool, device=self.device)

        self.rating_matrix[user_ids, item_ids] = ratings.float()
        self.interaction_mask[user_ids, item_ids] = True
        mask = self.interaction_mask
        self.user_mean_ratings = (self.rating_matrix.sum(dim=1) / (mask.sum(dim=1) + 1e-9))

        # 1. Overall similarity from OS or CRS.
        sim_overall = self._overall_similarity()

        # 2. OWA aggregation over criteria ratings.
        mc_labels = [interaction[field] for field in self.criteria_label]
        mc_ratings = torch.stack(mc_labels, dim=-1).float()
        mc_norm = (mc_ratings - self.rating_range[0]) / (self.rating_range[1] - self.rating_range[0] + 1e-9)
        sorted_mc, _ = torch.sort(mc_norm, dim=-1, descending=True)
        aggregated_scores = torch.sum(sorted_mc * self.owa_weights, dim=-1)

        # 3. MED-like similarity and fusion.
        self.agg_rating_matrix[user_ids, item_ids] = aggregated_scores
        dist = torch.cdist(self.agg_rating_matrix, self.agg_rating_matrix, p=2)
        sim_med = 1.0 / (1.0 + dist)

        # Final fused similarity.
        self.total_similarity = sim_overall * sim_med

    def calculate_loss(self, interaction):
        """Prepare similarity statistics and supply a zero objective for the training interface.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.

        Returns:
            torch.Tensor: Zero linked to a dummy parameter. No gradient fitting is needed.
        """
        self._precompute_similarities(interaction)
        if hasattr(self, 'diff_matrix'):
            del self.diff_matrix
        return self.dummy_param * 0

    @rating_adapter('scalar')
    def predict(self, interaction):
        """Estimate each pair from weighted neighbor deviations and user means.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.

        Returns:
            torch.Tensor: One rating per pair, using the rating midpoint before fitting.
        """
        user_ids, item_ids = interaction[self.USER_ID], interaction[self.ITEM_ID]
        if self.total_similarity is None:
            return torch.full_like(user_ids, self.rating_midpoint).float()

        if not hasattr(self, 'diff_matrix'):
            self.diff_matrix = (self.rating_matrix - self.user_mean_ratings.unsqueeze(1)) * (self.rating_matrix > 0)

        # Vectorized prediction.
        batch_sims = self.total_similarity[user_ids]
        item_rated_mask = (self.rating_matrix[:, item_ids] > 0).float().t()
        masked_sims = batch_sims * item_rated_mask

        k = min(self.k_neighbors, masked_sims.size(1))
        if k <= 0:
            return self.user_mean_ratings[user_ids]

        topk_sims, topk_idx = torch.topk(masked_sims, k, dim=1)
        batch_diffs = self.diff_matrix[topk_idx, item_ids.unsqueeze(1)]

        sum_abs_sim = torch.sum(torch.abs(topk_sims), dim=1) + 1e-9
        weighted_diff = torch.sum(topk_sims * batch_diffs, dim=1) / sum_abs_sim
        return self.user_mean_ratings[user_ids] + weighted_diff
