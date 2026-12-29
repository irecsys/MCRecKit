"""Blend scaled scores from multiple recommenders."""

import copy
import torch
from mcreckit.cold_prediction import rating_adapter, protocol_predict

from mcreckit.model.abstract_recommender import MultiCriteriaRecommender
from mcreckit.model.ranking_utils import scale_fns_scores
from mcreckit.utils import get_model
from recbole.utils import init_seed


class HybridRP(MultiCriteriaRecommender):
    """Combine scaled scores from child models with normalized nonnegative weights.

    The weighted combination follows Section IV.C, equation 8 in Zheng and Wang (2022).

    Args:
        config (MCConfig or dict): Ordered sub_models and one finite nonnegative weight each
            with a positive total.
        dataset (Dataset): Initialized interaction dataset with shared ID mappings.

    Returns:
        HybridRP: Initialized model using the dataset field and ID mappings.

    Raises:
        ValueError: Models or weights are missing, misaligned, nonfinite, negative or sum to
            zero.

    References:
        - Zheng Y., Wang D. X. (2022). Multi-criteria ranking: Next generation of
          multi-criteria recommendation framework. IEEE Access, 10, 90715-90725.
    """

    def __init__(self, config, dataset):
        """Initialize HybridRP with the arguments documented on the class."""
        super(HybridRP, self).__init__(config, dataset)

        # check basic settings in config file
        if 'ranking_weight' in config and 'sub_models' in config:
            # check size

            self.ranking_weight = config['ranking_weight']
            sub_model_config = config['sub_models']
        else:
            raise ValueError("Either 'ranking_weight' or 'sub_models' is not in config file")

        if len(self.ranking_weight) != len(sub_model_config) or not sub_model_config:
            raise ValueError('ranking_weight must contain one weight per sub_model')
        if any(not torch.isfinite(torch.tensor(weight)) or weight < 0 for weight in self.ranking_weight) \
                or sum(self.ranking_weight) <= 0:
            raise ValueError('ranking_weight must be finite, nonnegative and have a positive sum')

        # normalize ranking weight
        self.ranking_weight = [weight / sum(self.ranking_weight) for weight in self.ranking_weight]

        # get list of sub model names and ranking weight
        self.sub_model_name = [sub_model['model'] for sub_model in sub_model_config]

        # create sub model object
        self.sub_model = torch.nn.ModuleList()
        for model in sub_model_config:
            # get config for each sub model
            model_config = copy.deepcopy(config)
            # The overlay belongs to the source slot, not this consumer. A
            # shallow update would let a constructor mutate the later Trainer
            # input through its nested maps/lists, despite the root deepcopy.
            model_config.final_config_dict.update(copy.deepcopy(model))

            # get sub model object
            init_seed(config['seed'], True)
            self.sub_model.append(get_model(model['model'])(model_config, dataset))

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        # Old parent checkpoints omitted the unregistered children. Even a
        # non-strict load must not silently retain randomly initialized models.
        """Require all child weights before restoring the ensemble.

        Args:
            state_dict (dict): Named parameters and persistent buffers.
            strict (bool): Require matching parameter names. Default is True.
            kwargs (dict): Additional keyword arguments forwarded to PyTorch.

        Returns:
            NamedTuple: PyTorch missing and unexpected keys.

        Raises:
            RuntimeError: Child weights are missing or incompatible.
        """
        required = {key for key in self.state_dict() if key.startswith('sub_model.')}
        missing = required.difference(state_dict)
        if missing:
            raise RuntimeError('HybridRP checkpoint is missing sub-model weights: ' + ', '.join(sorted(missing)))
        return super().load_state_dict(state_dict, strict=strict, **kwargs)

    @rating_adapter('composite')
    def predict(self, interaction):

        # calculated weighted sum of score from each sub model prediction
        """Blend child scores while excluding masked placeholders from scaling.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.

        Returns:
            torch.Tensor: One weighted score per input row.
        """
        final_score = torch.zeros(interaction.interaction[self.USER_ID].shape[0])
        for i, model in enumerate(self.sub_model):
            if self.ranking_weight[i] == 0:
                continue

            model_output = protocol_predict(model, interaction)
            # if there are multiple outputs, get the overall rating score
            if len(model_output.shape) > 1 and model_output.shape[1] > 1:
                label_score = model_output[:, model.criteria_label.index(model.LABEL)]
            else:
                label_score = model_output

            # normalize the score
            label_score = scale_fns_scores(model, interaction, label_score, scale=self.min_max_scale).to(self.device)
            final_score = final_score.to(self.device) + self.ranking_weight[i] * label_score

        return final_score
