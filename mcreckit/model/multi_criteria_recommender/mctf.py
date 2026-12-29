"""Factorize a user by item by rating-field tensor."""

import copy
import hashlib
import json
import math

import torch
from torch import nn

from mcreckit.cold_prediction import rating_adapter
from mcreckit.model.abstract_recommender import MultiCriteriaRecommender
from mcreckit.utils import MCModelType
from mcreckit.utils.checkpoint_io import primitive_config


class MCTF(MultiCriteriaRecommender):
    """Factorize user, item and rating-type interactions with overall rating first.

    The tensor objective follows Hong and Jung (2021). One positive integer sets the rank
    of the user, item and rating-type factors. Use SGD and a strictly positive
    initialization scale.

    Args:
        config (MCConfig): One positive latent dimension for all three axes, observed rating
            fields, positive init_std and nonnegative lambda_reg.
        dataset (Dataset): Initialized interaction dataset with shared ID mappings.

    Returns:
        MCTF: Initialized model using the dataset field and ID mappings.

    Raises:
        ValueError: The observation domain, ranks, optimizer or factor settings are
            incompatible.

    References:
        - Hong M., Jung J. J. (2021). Multi-criteria tensor model for tourism recommender
          systems. Expert Systems with Applications, 170, 114537.
          doi:10.1016/j.eswa.2020.114537
    """
    type = MCModelType.MULTICRITERIA
    semantic_version = 'MCRecKit.MCTF.MCTu-C0R.recipeB.global_sgd.v1'
    _semantic_keys = (
        'dataset', 'USER_ID_FIELD', 'ITEM_ID_FIELD', 'LABEL_FIELD',
        'MULTI_LABEL_FIELD', 'RATING_RANGE', 'criteria_missing_strategy',
        'criteria_missing_values', 'cold_start_strategy', 'deduplicate_interactions',
        'seed', 'cv_protocol', 'cv_valid_ratio', 'eval_args', 'threshold',
        'metrics', 'topk', 'valid_metric', 'valid_prediction', 'learner',
        'learning_rate', 'weight_decay', 'epochs', 'stopping_step', 'eval_step',
        'train_batch_size', 'clip_grad_norm', 'lambda_reg', 'init_std')

    def __init__(self, config, dataset):
        # No caller-owned eval_args/split mutation.
        """Initialize MCTF with the arguments documented on the class."""
        super().__init__(config, dataset)
        if not isinstance(self.criteria_label, (list, tuple)) or not self.criteria_label:
            raise ValueError('MCTF requires an ordered nonempty MULTI_LABEL_FIELD')
        fields = [self.LABEL, *self.criteria_label]
        if (any(not isinstance(f, str) or not f for f in fields)
                or len(set(fields)) != len(fields)):
            raise ValueError('MCTF rating-type fields must be distinct named fields')
        self.rating_type_fields = tuple(fields)
        self.overall_index = 0
        self.num_rating_types = len(fields)
        rank = config.get('latent_dims')
        if rank is None:
            rank = config.get('mf_embedding_size')
        if rank is None:
            rank = 64  # Implementation default.
        if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
            raise ValueError('MCTF latent_dims must be a positive integer')
        self.d_u = self.d_i = self.d_r = rank
        self.core_tensor = nn.Parameter(torch.empty(rank, rank, rank))
        self.U = nn.Embedding(self.n_users, rank)
        self.I = nn.Embedding(self.n_items, rank)
        self.R = nn.Embedding(self.num_rating_types, rank)
        if str(config.get('learner', '')).lower() != 'sgd':
            raise ValueError('MCTF Recipe B requires explicit learner=sgd. See MIGRATION.md.')
        if config.get('weight_decay') != 0:
            raise ValueError('MCTF Recipe B requires optimizer weight_decay=0; L2 is explicit in the objective')
        coefficient = config.get('lambda_reg')
        if (isinstance(coefficient, bool) or not isinstance(coefficient, (int, float))
                or not torch.isfinite(torch.tensor(coefficient)) or coefficient < 0):
            raise ValueError('MCTF Recipe B requires explicit finite nonnegative lambda_reg (no model default)')
        self.lambda_reg = coefficient
        sampling = config.get('train_neg_sample_args')
        if sampling is not None and sampling.get('strategy') != 'none':
            raise ValueError('MCTF Recipe B requires uniform observed FIT batches without negative sampling')
        # Workflow supplies train_data_loader.dataset, never the parent dataset
        # or an evaluation loader. Bare inference-only fixtures may omit rows;
        # calculate_loss fails closed unless the actual FIT domain was supplied.
        fit_rows = getattr(dataset, 'inter_feat', None)
        self.fit_row_count = None
        self.fit_observation_count = None
        if fit_rows is not None:
            fit_targets = self.supervision(fit_rows)
            self.fit_row_count = len(fit_targets)
            self.fit_observation_count = fit_targets.numel()
            if not self.fit_observation_count:
                raise ValueError('MCTF Recipe B requires a nonempty observed FIT domain')
        self.init_std = config.get('init_std', 0.1)
        if (isinstance(self.init_std, bool) or not isinstance(self.init_std, (int, float))
                or not math.isfinite(self.init_std) or self.init_std <= 0):
            raise ValueError('MCTF init_std must be finite and positive')
        self._init_weights()
        self._semantic_config = self._config_semantics(config)
        self._contract = dict(
            version=self.semantic_version, rating_type_fields=list(self.rating_type_fields),
            ranks=[self.d_u, self.d_i, self.d_r], overall_index=0,
            objective='half_observed_FIT_SSE+factor_L2;global_gradient_estimator',
            fit_observation_count=self.fit_observation_count,
            initialization=f'seeded_Normal(0,{self.init_std})',
            optimizer='plain_SGD;constant_config_LR;optimizer_weight_decay=0',
            semantic_config_identity=hashlib.sha256(self._json(self._semantic_config)).hexdigest())
        # Protect raw/nested state_dict loads too: shape equality is insufficient.
        self.register_buffer('_c0r_contract', torch.tensor(
            list(self._json(self._contract)), dtype=torch.uint8))

    @staticmethod
    def _json(value):
        """Encode model semantics as deterministic JSON."""
        return json.dumps(value, sort_keys=True, separators=(',', ':'),
                          allow_nan=False).encode('utf-8')

    @classmethod
    def _config_semantics(cls, config):
        """Select configuration values that determine the meaning of the factorization."""
        raw = getattr(config, 'final_config_dict', config)
        semantics = primitive_config({key: raw.get(key) for key in cls._semantic_keys})
        # Execution placement is not model semantics. Keep the source config
        # untouched and retain CV count/protocol in this private identity view.
        evaluation = semantics.get('eval_args')
        split = evaluation.get('split') if isinstance(evaluation, dict) else None
        if isinstance(split, dict):
            split.pop('parallel', None)
            split.pop('num_processes', None)
        return semantics

    def _init_weights(self):
        # The workflow seeds torch from config before constructing each model.
        # Existing nonzero scale is an implementation setting, not paper data.
        """Initialize the model's embedding or factor parameters."""
        for parameter in self.parameters():
            nn.init.normal_(parameter, mean=0.0, std=self.init_std)

    def forward(self, user, item):
        """Reconstruct every rating type for aligned user-item pairs.

        Args:
            user (torch.Tensor): One-dimensional integer user IDs on the model device.
            item (torch.Tensor): Integer item IDs matching the user vector on the same device.

        Returns:
            torch.Tensor: Matrix of shape (batch, rating types) on the factor device.
        """
        return torch.einsum('xyz,bx,by,mz->bm', self.core_tensor,
                            self.U(user), self.I(item), self.R.weight)

    def supervision(self, interaction):
        """Stack observed targets with the overall rating in column zero.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.

        Returns:
            torch.Tensor: Target matrix of shape (batch, rating types).

        Raises:
            ValueError: Required fields are missing or contain nonfinite ratings.
        """
        missing = [field for field in self.rating_type_fields if field not in interaction]
        if missing:
            raise ValueError(f'MCTF requires observed Overall+criteria fields: {missing}')
        target = torch.stack([interaction[f] for f in self.rating_type_fields], dim=-1)
        if target.ndim != 2 or not torch.isfinite(target).all():
            raise ValueError('MCTF requires finite retained Overall+criteria observations')
        return target

    def calculate_loss(self, interaction):
        """Scale the batch half-squared error by fit observations and add regularization.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.

        Returns:
            torch.Tensor: Scalar objective on the factor device.

        Raises:
            ValueError: Observations are empty, invalid or misaligned with the predictions.
        """
        prediction = self.forward(interaction[self.USER_ID], interaction[self.ITEM_ID])
        target = self.supervision(interaction).to(dtype=prediction.dtype)
        if target.shape != prediction.shape:
            raise ValueError('MCTF supervision shape does not match rating-type order')
        if self.fit_observation_count is None:
            raise ValueError('MCTF Recipe B loss requires the constructor actual FIT observation domain')
        batch_observations = target.numel()
        if not batch_observations:
            raise ValueError('MCTF Recipe B requires a nonempty observed batch')
        half_sse = (prediction - target).square().sum() / 2
        return (self.fit_observation_count / batch_observations) * half_sse + self.regularization_loss()

    def regularization_loss(self):
        """Compute the global quadratic penalty over the factorization parameters.

        Returns:
            torch.Tensor: Scalar regularization term.
        """
        return self.lambda_reg / 2 * (self.U.weight.square().sum()
            + self.I.weight.square().sum() + self.R.weight.square().sum())

    @rating_adapter('scalar')
    def predict(self, interaction):
        """Select the overall slice of each pair's reconstruction.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.

        Returns:
            torch.Tensor: Overall scores of shape (batch,).
        """
        return self.forward(interaction[self.USER_ID],
                            interaction[self.ITEM_ID])[:, self.overall_index]

    def full_sort_predict(self, interaction):
        """Score every catalog item from the overall slice without query labels.

        Args:
            interaction (Interaction): Input batch with one user identifier per row.

        Returns:
            torch.Tensor: Flattened scores in user-major order on the factor device.
        """
        user_core = torch.einsum('xyz,bx,z->by', self.core_tensor,
                                 self.U(interaction[self.USER_ID]), self.R.weight[0])
        return (user_core @ self.I.weight.T).reshape(-1)

    def other_parameter(self):
        """Copy the field order, ranks and model semantics needed for restoration.

        Returns:
            dict: Versioned factorization contract.
        """
        return {'mctf_c0r_contract': copy.deepcopy(self._contract)}

    def validate_other_parameter(self, state):
        """Check that a snapshot preserves the rating-type contract.

        Args:
            state (dict): Previously saved model attributes outside the parameter dictionary.

        Returns:
            None.

        Raises:
            ValueError: Saved and active contracts differ.
        """
        if not isinstance(state, dict) or state.get('mctf_c0r_contract') != self._contract:
            raise ValueError('MCTF C0R checkpoint contract mismatch; old checkpoints unsupported')

    def load_other_parameter(self, state):
        """Validate auxiliary metadata before accepting the restored factors.

        Args:
            state (dict): Previously saved model attributes outside the parameter dictionary.

        Returns:
            None.

        Raises:
            ValueError: The factorization contract differs.
        """
        self.validate_other_parameter(state)

    def validate_checkpoint_config(self, saved_config):
        """Compare saved settings that determine the meaning of the factors.

        Args:
            saved_config (dict): Snapshot of the model settings at save time.

        Returns:
            None.

        Raises:
            ValueError: Model semantics differ.
        """
        if self._config_semantics(saved_config) != self._semantic_config:
            raise ValueError('MCTF C0R checkpoint semantic config mismatch')

    def _validate_state(self, state_dict, prefix=''):
        """Check completeness, tensor dimensions and the encoded factorization contract."""
        expected = self.state_dict()
        actual = {key[len(prefix):]: value for key, value in state_dict.items()
                  if key.startswith(prefix)}
        if actual.keys() != expected.keys():
            raise RuntimeError('MCTF C0R requires complete versioned state; old/partial checkpoint rejected')
        for key, value in actual.items():
            if not torch.is_tensor(value) or value.shape != expected[key].shape:
                raise RuntimeError(f'MCTF C0R checkpoint shape mismatch: {key}')
        marker = actual['_c0r_contract']
        if marker.dtype != torch.uint8 or not torch.equal(
                marker.cpu(), expected['_c0r_contract'].cpu()):
            raise RuntimeError('MCTF C0R checkpoint rating-type/rank/semantic contract mismatch')

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        # strict=False must never authorize a partial old-to-new conversion.
        """Require a complete compatible factorization even for a non-strict request.

        Args:
            state_dict (dict): Named parameters and persistent buffers.
            strict (bool): Retained for PyTorch compatibility. Complete restoration is always
                enforced. Default is True.
            kwargs (dict): Additional keyword arguments forwarded to PyTorch.

        Returns:
            NamedTuple: PyTorch missing and unexpected keys.

        Raises:
            RuntimeError: The state is partial or has incompatible shapes or semantics.
        """
        self._validate_state(state_dict)
        return super().load_state_dict(state_dict, strict=True, **kwargs)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Validate nested factorization state before delegating to PyTorch."""
        self._validate_state(state_dict, prefix)
        return super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
