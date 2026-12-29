"""Map a vector of criterion ratings to a single overall prediction."""

# @Time : 2021/12/04
# @Author : David Wang

from numbers import Integral

import torch
from mcreckit.cold_prediction import rating_adapter
import torch.nn as nn
from recbole.model.layers import MLPLayers
from mcreckit.model.abstract_recommender import MultiCriteriaRecommender


class OverallRP(MultiCriteriaRecommender):
    """Map criterion values or their embeddings to an overall rating.

    This is the multilayer perceptron (MLP) aggregation stage of the IndNeuMF and MONeuMF
    recipes.

    Args:
        config (MCConfig or dict): Input criteria, rating range, optional embedding width and
            network layers.
        dataset (Dataset): Initialized interaction dataset with shared ID mappings.

    Returns:
        OverallRP: Initialized model using the dataset field and ID mappings.

    Raises:
        ValueError: The embedding dimension or derived rating vocabulary is invalid.

    References:
        - Zheng Y., Wang D. X. (2022). Multi-criteria ranking: Next generation of
          multi-criteria recommendation framework. IEEE Access, 10, 90715-90725.
        - Nassar N., Jafar A., Rahhal Y. (2020). Multi-criteria collaborative filtering
          recommender by fusing deep neural network and matrix factorization. Journal of
          Big Data, 7(1).
    """

    def __init__(self, config, dataset):
        """Initialize OverallRP with the arguments documented on the class."""
        super(OverallRP, self).__init__(config, dataset)

        # special data properties
        self.rating_range = config['RATING_RANGE'][1] - config['RATING_RANGE'][0] + 2

        # get network parameters
        self.mlp_embedding_size = config['mlp_embedding_size']
        if self.mlp_embedding_size is None:
            self.mlp_embedding_size = 0
        if not isinstance(self.mlp_embedding_size, Integral) or isinstance(self.mlp_embedding_size, bool) or \
                self.mlp_embedding_size < 0:
            raise ValueError('mlp_embedding_size must be None or a nonnegative integer')
        self.mlp_hidden_size = config['mlp_hidden_size']
        self.dropout_prob = config['dropout_prob']
        self.use_pretrain = config['use_pretrain']

        # define embedding and network layers
        if self.mlp_embedding_size > 0:
            if not float(self.rating_range).is_integer() or self.rating_range < 1:
                raise ValueError('criteria embedding index count derived from RATING_RANGE must be a positive integer')
            self.rating_range = int(self.rating_range)
            self.criteria_mlp_embedding = nn.ModuleDict()

            # set up embedding layer for each criteria
            for label in self.criteria_label:
                self.criteria_mlp_embedding[label] = nn.Embedding(self.rating_range, self.mlp_embedding_size).to(
                    self.device)

            # set up MLP layer
            self.mlp_layers = MLPLayers([self.num_criteria * self.mlp_embedding_size] + self.mlp_hidden_size,
                                        self.dropout_prob, activation='leakyrelu').to(self.device)
        else:
            self.mlp_layers = MLPLayers([self.num_criteria] + self.mlp_hidden_size, self.dropout_prob,
                                        activation='leakyrelu').to(self.device)

        self.predict_layer = nn.Linear(self.mlp_hidden_size[-1], 1).to(self.device)
        from mcreckit.utils.utils import get_activation
        self.actfun_output = get_activation(config.get('output_activation', 'linear'))
        self.loss = nn.MSELoss()

        # initialize weights
        self.apply(self._init_weights)

    def forward(self, criteria_ratings):
        """Apply the optional criterion embeddings and overall rating network.

        Args:
            criteria_ratings (torch.Tensor): Criterion matrix of shape (rows, criteria) in
                configured field order.

        Returns:
            torch.Tensor: Predictions of shape (batch,) on the network device.

        Raises:
            ValueError: Criterion shape, finiteness or embedding indices are invalid.
        """
        if self.mlp_embedding_size > 0:
            if criteria_ratings.ndim != 2 or criteria_ratings.shape[1] != self.num_criteria:
                raise ValueError(f'criteria ratings must have shape [batch, {self.num_criteria}]')
            if not torch.isfinite(criteria_ratings).all():
                raise ValueError('criteria embedding ratings must be finite')
            # Keep the existing cast (truncation toward zero), without rebasing ratings.
            criteria_ratings = criteria_ratings.int()
            if torch.any(criteria_ratings < 0) or torch.any(criteria_ratings >= self.rating_range):
                raise ValueError(f'criteria embedding index must be in [0, {self.rating_range - 1}] after casting')
            criteria_embedding = ()
            for i, label in enumerate(self.criteria_mlp_embedding):
                criteria_embedding = criteria_embedding + (self.criteria_mlp_embedding[label](criteria_ratings[:, i]),)
            embedding_output = torch.cat(criteria_embedding, -1)
            mlp_output = self.mlp_layers(embedding_output)
        else:
            mlp_output = self.mlp_layers(criteria_ratings)

        output = self.actfun_output(self.predict_layer(mlp_output))
        return output.squeeze(-1)

    def calculate_loss(self, interaction):
        """Compare the predicted overall rating to the observed target.

        Args:
            interaction (Interaction): Criterion vectors of shape (batch, criteria) and the overall
                label when computing loss.

        Returns:
            torch.Tensor: Scalar training loss.
        """
        criteria_ratings = interaction[self.criteria_vector_name]
        label = interaction[self.LABEL]

        output = self.forward(criteria_ratings)
        return self.loss(output, label)

    @rating_adapter('scalar')
    def predict_raw(self, interaction):
        """Read criterion vectors and return the unclipped network outputs.

        Args:
            interaction (Interaction): Criterion vectors of shape (batch, criteria) and the overall
                label when computing loss.

        Returns:
            torch.Tensor: One raw overall prediction per row.
        """
        criteria_ratings = interaction[self.criteria_vector_name]
        return self.forward(criteria_ratings)

    @rating_adapter('scalar')
    def predict(self, interaction):
        """Predict overall ratings under the configured evaluation policy.

        Args:
            interaction (Interaction): Criterion vectors of shape (batch, criteria) and the overall
                label when computing loss.

        Returns:
            torch.Tensor: One overall prediction per row.
        """
        predicted_rating = self.predict_raw(interaction)

        # clamp prediction if evaluation is based on label value
        if self.eval_mode == 'labeled':
            predicted_rating = self.clamp(predicted_rating)

        return predicted_rating
