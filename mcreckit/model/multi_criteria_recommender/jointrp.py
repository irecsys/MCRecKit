"""Train and evaluate several rating targets in one forward pass."""

# @Time   : 2021/12/27
# @Author : David Wang

import torch
from mcreckit.model.abstract_recommender import MultiCriteriaRecommender
from mcreckit.model.ranking_utils import normalize_candidate_scores, scale_fns_scores
from mcreckit.cold_prediction import rating_adapter


class JointRP(MultiCriteriaRecommender):
    """Share a prediction network across the configured rating fields.

    Args:
        config (MCConfig or dict): Output field order, loss weights and evaluation mode.
        dataset (Dataset): Initialized interaction dataset with shared ID mappings.

    Returns:
        JointRP: Initialized model using the dataset field and ID mappings.
    """

    def __init__(self, config, dataset):
        """Initialize JointRP with the arguments documented on the class."""
        super(JointRP, self).__init__(config, dataset)

    def calculate_loss(self, interaction):
        """Combine per-field training losses with their criterion weights.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.

        Returns:
            torch.Tensor: Scalar joint objective on the model device.
        """
        user = interaction[self.USER_ID]
        item = interaction[self.ITEM_ID]

        # get predicted rating for each user and item
        outputs = self.forward(user, item)

        # add loss for each criteria rating
        joint_loss = 0
        for i, label in enumerate(self.criteria_label):
            joint_loss += self.loss(outputs[:, i], interaction[label]) * self.criteria_weights[i]

        # normalize by total weight
        joint_loss = joint_loss / sum(self.criteria_weights)

        return joint_loss

    @rating_adapter('vector')
    def predict_raw(self, interaction):
        """Return the forward outputs in configured label order.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.

        Returns:
            torch.Tensor: Unclipped rating matrix of shape (batch, labels).
        """
        return self.forward(interaction[self.USER_ID], interaction[self.ITEM_ID])

    @rating_adapter('composite')
    def predict(self, interaction):
        """Produce a matrix of label predictions with the configured rating policy.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.

        Returns:
            torch.Tensor: Rating matrix of shape (batch, labels).

        Raises:
            ValueError: Sorting requires an overall label in the output fields.
        """
        return self._predict_composite(interaction, ranking=False)

    @rating_adapter('composite')
    def predict_rank(self, interaction):
        """Select the overall ranking column using its raw rating for ranking.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.

        Returns:
            torch.Tensor: One ranking score per interaction.

        Raises:
            ValueError: The overall label is absent from the output fields.
        """
        return self._predict_composite(interaction, ranking=True)

    def _predict_composite(self, interaction, ranking):
        """Combine output columns with optional sorting and select the ranking view."""
        raw_rating = self.predict_raw(interaction)
        predicted_rating = raw_rating

        # clamp prediction if evaluation is based on label value
        if self.eval_mode == 'labeled':
            predicted_rating = self.clamp(predicted_rating)

        if ranking:
            overall_label_idx = self.criteria_label.index(self.LABEL)
            predicted_rating = predicted_rating.clone()
            predicted_rating[:, overall_label_idx] = raw_rating[:, overall_label_idx]

        # apply sorting algorithm
        if self.sorting_weight > 0:

            # check if overall rating is in the criteria labels
            try:
                # get index if overall rating.
                # This is needed since overall rating may be at any position in the config file
                overall_label_idx = self.criteria_label.index(self.LABEL)
            except ValueError:
                raise ValueError(f"'{self.LABEL}' not in 'MULTI_LABEL_FIELD' setting: {self.criteria_label}")

            # get predicted overall rating
            predicted_overall_rating = predicted_rating[:, overall_label_idx].unsqueeze(1)

            # get predicted criteria rating
            predicted_criteria_rating = predicted_rating[:, [i for i in range(len(self.criteria_label))
                                                             if i != overall_label_idx]]

            # calculate sorting score
            if 0 < self.sorting_weight < 1:
                sort_score = self.sorting_algorithm.sort(interaction, predicted_criteria_rating, None)
            else:
                sort_score = self.sorting_algorithm.sort(interaction, predicted_criteria_rating)

            print('start Pareto ranking...')
            # map sort score to value in [min, max] rating
            if 0 < self.sorting_weight < 1:
                history = getattr(self.sorting_algorithm, 'candidate_history', None)
                sort_score = normalize_candidate_scores(
                    sort_score.to(self.device), interaction, self.USER_ID, self.ITEM_ID, history).unsqueeze(1)
                predicted_overall_rating = normalize_candidate_scores(
                    predicted_overall_rating, interaction, self.USER_ID, self.ITEM_ID, history)
            else:
                sort_score = scale_fns_scores(self, interaction, sort_score).unsqueeze(1).to(self.device)

            # calculate weighted sum
            predicted_overall_rating = self.sorting_weight * sort_score \
                                       + (1 - self.sorting_weight) * predicted_overall_rating

            # combine weighted overall rating and criteria rating together
            if overall_label_idx == 0:
                predicted_rating = torch.cat((predicted_overall_rating, predicted_criteria_rating), -1)
            elif overall_label_idx == len(self.criteria_label) - 1:
                predicted_rating = torch.cat((predicted_criteria_rating, predicted_overall_rating), -1)
            else:
                predicted_rating = \
                    torch.cat((predicted_criteria_rating[:, range(overall_label_idx)],
                               predicted_overall_rating,
                               predicted_criteria_rating[:,
                               range(overall_label_idx, predicted_criteria_rating.shape[1])]
                               ), -1)

        return predicted_rating[:, overall_label_idx] if ranking else predicted_rating
