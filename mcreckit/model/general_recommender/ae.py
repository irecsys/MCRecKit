"""Reconstruct one rating field at a time from observed training interactions."""
import copy
import hashlib
import json
from numbers import Integral

import numpy as np
from scipy.sparse import csr_matrix
import torch
from torch import nn
from recbole.utils import InputType

from mcreckit.model.abstract_recommender import GeneralRecommender


class AE(GeneralRecommender):
    """Reconstruct one criterion's user-by-item ratings from the current training split.

    IndAE adapts the per-criterion reconstruction stage of AE-MCCF. CriteriaRP manages
    one selected state per criterion. A single OverallRP network combines predictions for
    all users. The original method trains a separate aggregation network for each user.

    Args:
        config (MCConfig or dict): Label, device, positive encoder widths, direct
            or mirror decoder, activations, initialization and regularization.
            See the IndAE recipe for defaults. Negative sampling must be off.
        dataset (Dataset): Shared user and item vocabulary including padding ID 0.

    Raises:
        ValueError: A required option is missing, invalid or incompatible with
            explicit rating reconstruction.

    References:
        - Batmaz Z., Kaleli C. (2019). AE-MCCF: An autoencoder-based multi-criteria
          recommendation algorithm. Arabian Journal for Science and Engineering, 44,
          9235-9247. doi:10.1007/s13369-019-03946-z
    """
    input_type = InputType.POINTWISE

    def __init__(self, config, dataset):
        """Initialize the layers and vocabulary without binding a training split."""
        super().__init__(config, dataset)
        self.LABEL = config['LABEL_FIELD']
        self.item_width = self.n_items - 1
        if self.item_width < 1:
            raise ValueError('AE requires at least one non-padding item')

        def required(key):
            """Read a mandatory model option, including valid zero values."""
            value = config[key]
            if value is None:
                raise ValueError(f'AE requires YAML parameter {key}')
            return value

        hidden = required('encoder_hidden_size')
        if not isinstance(hidden, (list, tuple)) or not hidden or any(
                not isinstance(v, Integral) or isinstance(v, bool) or v < 1 for v in hidden):
            raise ValueError('encoder_hidden_size must contain positive integer layer widths')
        decoder = required('decoder')
        if decoder not in ('direct', 'mirror'):
            raise ValueError('decoder must be direct or mirror')
        self.loss_reduction = required('loss_reduction')
        if self.loss_reduction not in ('paper_sum', 'observed_mean'):
            raise ValueError('loss_reduction must be paper_sum or observed_mean')
        self.duplicate_policy = required('duplicate_policy')
        if self.duplicate_policy != 'mean':
            raise ValueError('AE duplicate_policy currently supports only training-fold mean')
        if required('reg_scope') != 'all_linear_weights':
            raise ValueError('reg_scope must be all_linear_weights (biases excluded)')
        self.reg_weight = float(required('reg_weight'))
        self.init_uniform_low = float(required('init_uniform_low'))
        self.init_uniform_high = float(required('init_uniform_high'))
        self.bias_init = float(required('bias_init'))
        self.elu_alpha = float(required('elu_alpha'))
        if not all(np.isfinite(v) for v in [self.reg_weight, self.init_uniform_low,
                self.init_uniform_high, self.bias_init, self.elu_alpha]) or self.reg_weight < 0 or \
                self.init_uniform_low >= self.init_uniform_high or self.elu_alpha <= 0:
            raise ValueError('AE initialization/regularization parameters must be finite and valid')
        if config['train_neg_sample_args']['strategy'] != 'none':
            raise ValueError('AE rating reconstruction does not use negative sampling')
        self.actfun_hidden = self._activation(required('actfun_hidden'))
        self.actfun_output = self._activation(required('actfun_output'))
        enc_widths = [self.item_width] + list(hidden)
        self.encoder = nn.ModuleList(nn.Linear(a, b) for a, b in zip(enc_widths, enc_widths[1:]))
        dec_widths = [hidden[-1]] + (list(reversed(hidden[:-1])) if decoder == 'mirror' else []) + [self.item_width]
        self.decoder = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dec_widths, dec_widths[1:]))
        self.apply(self._init_linear_weights)
        tokens = {field: [str(v) for v in dataset.field2id_token[field]]
                  for field in (self.USER_ID, self.ITEM_ID)}
        self.vocabulary_signature = hashlib.sha256(json.dumps(tokens, sort_keys=True).encode()).hexdigest()
        self.training_history = None
        self.rating_matrix = None
        self.observation_mask = None
        self.training_user_count = 0

    def _activation(self, name):
        """Build the named activation with the configured ELU scale."""
        activations = {'identity': nn.Identity, 'sigmoid': nn.Sigmoid, 'tanh': nn.Tanh,
                       'relu': nn.ReLU, 'elu': lambda: nn.ELU(alpha=self.elu_alpha)}
        if name not in activations:
            raise ValueError(f'Unsupported AE activation: {name}')
        return activations[name]()

    def _init_linear_weights(self, module):
        """Initialize linear weights uniformly and set a constant bias."""
        if isinstance(module, nn.Linear):
            nn.init.uniform_(module.weight, self.init_uniform_low, self.init_uniform_high)
            nn.init.constant_(module.bias, self.bias_init)

    @staticmethod
    def _history_fingerprint(history):
        """Bind the field, vocabulary, counts and sparse values to one history."""
        digest = hashlib.sha256(json.dumps({key: history[key] for key in
            ('schema_version', 'label', 'shape', 'vocabulary_signature')}, sort_keys=True).encode())
        for key, dtype in [('indptr', np.int64), ('indices', np.int64),
                           ('values', np.float32), ('counts', np.int64)]:
            digest.update(np.asarray(history[key], dtype=dtype).tobytes())
        return digest.hexdigest()

    def bind_training_data(self, dataset, label=None):
        """Build the sparse ratings and observation mask for one training field.

        Args:
            dataset (Dataset): Fit split only. Duplicate user-item rows are averaged.
            label (str or None): Current criterion. None selects the configured label.

        Returns:
            None. The sparse history remains on the CPU.

        Raises:
            ValueError: The field, indices or values are invalid, or no observations remain.
        """
        label = self.LABEL if label is None else label
        if label != self.LABEL:
            raise ValueError('AE training label must match model LABEL')
        inter = dataset.inter_feat
        users = inter[self.USER_ID].detach().cpu().numpy().astype(np.int64)
        items = inter[self.ITEM_ID].detach().cpu().numpy().astype(np.int64)
        ratings = inter[label].detach().cpu().numpy().astype(np.float32)
        if np.any(users < 0) or np.any(users >= self.n_users) or np.any(items < 0) or np.any(items >= self.n_items):
            raise ValueError('AE training indices exceed the user/item vocabulary')
        if not np.all(np.isfinite(ratings)):
            raise ValueError('AE observed ratings must be finite')
        keep = (users > 0) & (items > 0)
        users, items, ratings = users[keep], items[keep], ratings[keep]
        if not len(users):
            raise ValueError('AE current training fold has no observed ratings')
        keys, inverse, counts = np.unique(users * self.item_width + items - 1,
                                         return_inverse=True, return_counts=True)
        means = (np.bincount(inverse, weights=ratings) / counts).astype(np.float32)
        matrix = csr_matrix((means, (keys // self.item_width, keys % self.item_width)),
                            shape=(self.n_users, self.item_width))
        history = dict(schema_version=1, label=label, shape=[self.n_users, self.item_width],
                       vocabulary_signature=self.vocabulary_signature, indptr=matrix.indptr.astype(np.int64),
                       indices=matrix.indices.astype(np.int64), values=matrix.data.copy(), counts=counts.astype(np.int64))
        history['fingerprint'] = self._history_fingerprint(history)
        # Rebinding deliberately replaces the prior fold context; loading a checkpoint
        # into an already bound context below cannot silently substitute another fold.
        self.training_history = None
        self.load_other_parameter({'rating_history': history})

    def other_parameter(self):
        """Expose the training history required alongside the network weights.

        Returns:
            dict: The sparse field history, or a null history before binding.
        """
        return {'rating_history': self.training_history}

    def load_other_parameter(self, parameter):
        """Restore observed ratings for the selected field.

        Args:
            parameter (dict): History from :meth:`other_parameter` for this label
                and vocabulary. An already bound label must match the current fold.

        Returns:
            None. Rebuilds the rating matrix and boolean observation mask.

        Raises:
            ValueError: History is missing, corrupted or incompatible with this field.
        """
        history = parameter.get('rating_history') if isinstance(parameter, dict) else None
        if not isinstance(history, dict):
            raise ValueError('AE checkpoint is missing current-training-fold rating_history')
        if history.get('schema_version') != 1 or history.get('label') != self.LABEL or \
                history.get('shape') != [self.n_users, self.item_width] or \
                history.get('vocabulary_signature') != self.vocabulary_signature:
            raise ValueError('AE history schema/label/vocabulary mismatch')
        if not {'indptr', 'indices', 'values', 'counts', 'fingerprint'}.issubset(history):
            raise ValueError('AE checkpoint history is missing sparse matrix identity')
        if self._history_fingerprint(history) != history.get('fingerprint'):
            raise ValueError('AE training history fingerprint mismatch')
        if self.training_history is not None and self.training_history['label'] == self.LABEL and \
                self.training_history['fingerprint'] != history['fingerprint']:
            raise ValueError('AE checkpoint training-fold identity mismatch')
        history = copy.deepcopy(history)
        matrix = csr_matrix((np.asarray(history['values'], dtype=np.float32).copy(),
                             np.asarray(history['indices'], dtype=np.int64).copy(),
                             np.asarray(history['indptr'], dtype=np.int64).copy()), shape=history['shape'])
        matrix.check_format(full_check=True)
        counts = np.asarray(history['counts'], dtype=np.int64)
        if len(counts) != len(matrix.data) or np.any(counts < 1) or not np.all(np.isfinite(matrix.data)) or \
                matrix.getnnz(axis=1)[0] != 0:
            raise ValueError('AE history contains invalid counts/ratings/padding observations')
        self.training_history = history
        self.rating_matrix = matrix
        self.observation_mask = matrix.copy()
        self.observation_mask.data = np.ones(len(matrix.data), dtype=bool)
        self.training_user_count = int(np.count_nonzero(matrix.getnnz(axis=1)))

    def _user_rows(self, users):
        """Densify the requested CSR rows and move values and masks to the model device."""
        if self.rating_matrix is None:
            raise RuntimeError('AE requires bind_training_data with the current training fold')
        ids = users.detach().cpu().numpy().astype(np.int64)
        if np.any(ids < 0) or np.any(ids >= self.n_users):
            raise ValueError('AE user index exceeds vocabulary')
        return (torch.from_numpy(self.rating_matrix[ids].toarray()).to(self.device),
                torch.from_numpy(self.observation_mask[ids].toarray()).to(self.device))

    def forward(self, ratings):
        """Encode and decode dense user ratings.

        Args:
            ratings (torch.Tensor): Float matrix of shape (users, real items) on the
                model device. Unobserved inputs are zero.

        Returns:
            torch.Tensor: Reconstructions of the same shape and device.
        """
        hidden = ratings
        for layer in self.encoder:
            hidden = self.actfun_hidden(layer(hidden))
        for index, layer in enumerate(self.decoder):
            hidden = layer(hidden)
            hidden = self.actfun_output(hidden) if index == len(self.decoder) - 1 else self.actfun_hidden(hidden)
        return hidden

    def reconstruct_users(self, users):
        """Reconstruct each distinct user once and restore the original row order.

        Args:
            users (torch.Tensor): One-dimensional vector of internal user IDs.

        Returns:
            torch.Tensor: One row per input ID and one column per non-padding item.

        Raises:
            RuntimeError: No training history is bound.
            ValueError: A user ID is outside the vocabulary.
        """
        unique, inverse = torch.unique(users, sorted=True, return_inverse=True)
        ratings, _ = self._user_rows(unique)
        return self.forward(ratings)[inverse]

    def calculate_loss(self, interaction):
        """Compute masked reconstruction loss and the squared linear-weight penalty.

        Only observed entries contribute, including true zeros. The default paper_sum
        scales batch squared error by the ratio of observed users to batch users.
        The observed_mean option divides by the number of observed batch entries.

        Args:
            interaction (Interaction): Nonempty training batch of distinct user IDs.

        Returns:
            torch.Tensor: Scalar differentiable loss on the model device.

        Raises:
            RuntimeError: No training history is bound.
            ValueError: A user is invalid or the batch has no observed entries.
        """
        users = interaction[self.USER_ID]
        ratings, mask = self._user_rows(users)
        observed = int(mask.sum())
        if not observed:
            raise ValueError('AE training batch has no observed ratings')
        reconstruction = self.forward(ratings)
        squared_error = (reconstruction - ratings)[mask].square().sum()
        if self.loss_reduction == 'paper_sum':
            reconstruction_loss = squared_error * (self.training_user_count / len(users))
        else:
            reconstruction_loss = squared_error / observed
        penalty = sum(module.weight.square().sum() for module in self.modules() if isinstance(module, nn.Linear))
        return reconstruction_loss + self.reg_weight * penalty

    def predict(self, interaction):
        """Gather a rating for each user-item pair.

        Args:
            interaction (Interaction): Aligned vectors of internal user and item IDs.

        Returns:
            torch.Tensor: One score per pair on the model device, zero for item ID 0.

        Raises:
            RuntimeError: No history is bound.
            ValueError: An ID lies outside its vocabulary.
        """
        items = interaction[self.ITEM_ID]
        if torch.any(items < 0) or torch.any(items >= self.n_items):
            raise ValueError('AE item index exceeds vocabulary')
        outputs = self.reconstruct_users(interaction[self.USER_ID])
        scores = outputs.gather(1, (items.long() - 1).clamp_min(0).unsqueeze(1)).squeeze(1)
        # The composite trainer fallback asks for padding item 0 before masking it.
        return torch.where(items == 0, torch.zeros_like(scores), scores)

    def full_sort_predict(self, interaction):
        """Score the catalog in user-major order.

        Args:
            interaction (Interaction): User IDs in the requested order.

        Returns:
            torch.Tensor: Flat vector with n_items entries per user, including a
                leading zero for the padding item on the model device.

        Raises:
            RuntimeError: No history is bound.
            ValueError: A user ID is invalid.
        """
        outputs = self.reconstruct_users(interaction[self.USER_ID])
        return torch.cat((outputs.new_zeros((outputs.shape[0], 1)), outputs), dim=1).reshape(-1)
