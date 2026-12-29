"""Share neural collaborative filtering features across rating heads."""

# @Time   : 2021/12/27
# @Author : Yong Zheng and David Wang

import torch
import torch.nn as nn
from recbole.model.layers import MLPLayers
from mcreckit.model.multi_criteria_recommender.jointrp import JointRP


class MONeuMF(JointRP):
    """Combine matrix factorization and neural features for multiple rating heads.

    Zheng and Wang (2022) call the model of Nassar et al. (2020) MONeuMF.

    Enable mf_train, mlp_train or both. Each active branch contributes features to every
    output head. Supply one criterion weight per target field.

    Args:
        config (MCConfig): Output fields, branch flags, embedding widths, network sizes and
            activation.
        dataset (Dataset): Initialized interaction dataset with shared ID mappings.

    Returns:
        MONeuMF: Initialized model using the dataset field and ID mappings.

    Raises:
        ValueError: Both branches are disabled, criterion weights are misaligned or pretrained
            state is invalid.

    References:
        - Nassar N., Jafar A., Rahhal Y. (2020). Multi-criteria collaborative filtering
          recommender by fusing deep neural network and matrix factorization. Journal of
          Big Data, 7(1).
        - Zheng Y., Wang D. X. (2022). Multi-criteria ranking: Next generation of
          multi-criteria recommendation framework. IEEE Access, 10, 90715-90725.
    """

    def __init__(self, config, dataset):
        """Initialize MONeuMF with the arguments documented on the class."""
        super(MONeuMF, self).__init__(config, dataset)

        # load parameters info
        self.mf_embedding_size = config['mf_embedding_size']
        self.mlp_embedding_size = config['mlp_embedding_size']
        self.mlp_hidden_size = config['mlp_hidden_size']
        self.dropout_prob = config['dropout_prob']
        self.mf_train = config['mf_train']
        self.mlp_train = config['mlp_train']
        self.use_pretrain = config['use_pretrain']
        self.mf_pretrain_path = config['mf_pretrain_path']
        self.mlp_pretrain_path = config['mlp_pretrain_path']
        self.criteria_weights = config['criteria_weights']

        if not self.mf_train and not self.mlp_train:
            raise ValueError('MONeuMF requires at least one of mf_train/mlp_train')

        # check criteria weights to match number of rating inputs
        if len(self.criteria_weights) != len(config['MULTI_LABEL_FIELD']):
            raise ValueError(f"'criteria_weights' and 'MULTI_LABEL_FIELD' must have same number element: \n"
                             f"criteria_weights: {self.criteria_weights} \n"
                             f"MULTI_LABEL_FIELD: {config['MULTI_LABEL_FIELD']}")

        # define layers and loss
        self.user_mf_embedding = nn.Embedding(self.n_users, self.mf_embedding_size).to(self.device)
        self.item_mf_embedding = nn.Embedding(self.n_items, self.mf_embedding_size).to(self.device)
        self.user_mlp_embedding = nn.Embedding(self.n_users, self.mlp_embedding_size).to(self.device)
        self.item_mlp_embedding = nn.Embedding(self.n_items, self.mlp_embedding_size).to(self.device)

        self.mlp_layers = MLPLayers([2 * self.mlp_embedding_size] + self.mlp_hidden_size, self.dropout_prob).to(
            self.device)

        self.mlp_layers.logger = None  # remove logger to use torch.save()

        if self.mf_train and self.mlp_train:
            self.predict_layer = nn.Linear(self.mf_embedding_size + self.mlp_hidden_size[-1], self.num_criteria).to(
                self.device)
        elif self.mf_train:
            self.predict_layer = nn.Linear(self.mf_embedding_size, self.num_criteria).to(self.device)
        elif self.mlp_train:
            self.predict_layer = nn.Linear(self.mlp_hidden_size[-1], self.num_criteria).to(self.device)

        from mcreckit.utils.utils import get_activation
        self.actfun_output = get_activation(config.get('output_activation', 'linear'))
        self.loss = nn.MSELoss()

        # Ordinary local trainer checkpoints carry the exact input/output identity.
        self.pretrain_metadata = {
            'schema_version': 1, 'model': 'MONeuMF',
            'user_field': self.USER_ID, 'item_field': self.ITEM_ID, 'label_field': self.LABEL,
            'user_tokens': [str(v) for v in dataset.field2id_token[self.USER_ID]],
            'item_tokens': [str(v) for v in dataset.field2id_token[self.ITEM_ID]],
            'labels': list(self.criteria_label), 'num_criteria': self.num_criteria,
            'mf_embedding_size': self.mf_embedding_size, 'mlp_embedding_size': self.mlp_embedding_size,
            'mlp_hidden_size': list(self.mlp_hidden_size), 'dropout_prob': self.dropout_prob,
            'output_activation': type(self.actfun_output).__name__,
            'mf_train': self.mf_train, 'mlp_train': self.mlp_train,
        }

        # parameters initialization
        if self.use_pretrain:
            self.load_pretrain()
        else:
            self.apply(self._init_weights)

    def other_parameter(self):
        """Collect auxiliary state used by the multi-output predictor.

        Returns:
            dict: Attributes to save alongside learned tensors.
        """
        parameters = super().other_parameter()
        parameters['pretrain_metadata'] = self.pretrain_metadata
        return parameters

    def load_pretrain(self):
        """Validate local branch snapshots and combine their projections.

        Both snapshots are checked before any weights change. The combined projection averages the
        two branch projections. A single active branch retains its own projection.

        Returns:
            None.

        Raises:
            ValueError: A requested file, metadata field, shape or tensor is invalid.
        """
        sources = []
        for branch, enabled, path in [('mf', self.mf_train, self.mf_pretrain_path),
                                      ('mlp', self.mlp_train, self.mlp_pretrain_path)]:
            if not enabled:
                continue
            if not path:
                raise ValueError(f'MONeuMF {branch}_pretrain_path is required for use_pretrain=True. See MIGRATION.md.')
            import pickle
            try:
                checkpoint = torch.load(path, map_location=self.device, weights_only=True)
            except (pickle.UnpicklingError, EOFError, RuntimeError) as exc:
                raise ValueError('Cannot read pretrained weights. See MIGRATION.md.') from exc
            if not isinstance(checkpoint, dict):
                raise ValueError(f'MONeuMF {branch} checkpoint must be a dictionary. See MIGRATION.md.')
            other = checkpoint.get('other_parameter')
            metadata = other.get('pretrain_metadata') if isinstance(other, dict) else None
            expected = dict(self.pretrain_metadata, mf_train=branch == 'mf', mlp_train=branch == 'mlp')
            if not isinstance(metadata, dict):
                raise ValueError(f'MONeuMF {branch} checkpoint is missing pretrain_metadata; '
                                 'old weights without label identity are unsupported. See MIGRATION.md.')
            for field, value in expected.items():
                if metadata.get(field) != value:
                    raise ValueError(f'MONeuMF {branch} pretrain metadata mismatch: {field}. See MIGRATION.md.')
            state = checkpoint.get('state_dict')
            if not isinstance(state, dict):
                raise ValueError(f'MONeuMF {branch} checkpoint is missing state_dict')
            target = self.state_dict()
            names = [f'user_{branch}_embedding.weight', f'item_{branch}_embedding.weight']
            if branch == 'mlp':
                names.extend(key for key in target if key.startswith('mlp_layers.'))
            width = self.mf_embedding_size if branch == 'mf' else self.mlp_hidden_size[-1]
            shapes = {key: tuple(target[key].shape) for key in names}
            shapes.update({'predict_layer.weight': (self.num_criteria, width),
                           'predict_layer.bias': (self.num_criteria,)})
            for key, shape in shapes.items():
                value = state.get(key)
                if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
                    raise ValueError(f'MONeuMF {branch} checkpoint tensor missing or shape mismatch: {key}')
                if value.dtype != target[key].dtype or not torch.isfinite(value).all():
                    raise ValueError(f'MONeuMF {branch} checkpoint tensor dtype/nonfinite mismatch: {key}')
            sources.append((names, state))
        replacement = self.state_dict()
        for names, state in sources:
            for key in names:
                replacement[key] = state[key]
        if len(sources) == 2:
            replacement['predict_layer.weight'] = 0.5 * torch.cat(
                [state['predict_layer.weight'] for _, state in sources], dim=1)
            replacement['predict_layer.bias'] = 0.5 * sum(
                state['predict_layer.bias'] for _, state in sources)
        else:
            replacement['predict_layer.weight'] = sources[0][1]['predict_layer.weight']
            replacement['predict_layer.bias'] = sources[0][1]['predict_layer.bias']
        self.load_state_dict(replacement)

    def forward(self, user, item):
        """Compute one rating per head for aligned user-item pairs.

        Args:
            user (torch.Tensor): One-dimensional integer user IDs on the model device.
            item (torch.Tensor): Integer item IDs matching the user vector on the same device.

        Returns:
            torch.Tensor: Outputs of shape (batch, labels) on the embedding device, including
                singleton batches.

        Raises:
            RuntimeError: Both feature branches are disabled.
        """

        outputs = []
        user_mf_e = self.user_mf_embedding(user).to(self.device)
        item_mf_e = self.item_mf_embedding(item).to(self.device)
        user_mlp_e = self.user_mlp_embedding(user).to(self.device)
        item_mlp_e = self.item_mlp_embedding(item).to(self.device)

        if self.mf_train:
            mf_output = torch.mul(user_mf_e, item_mf_e)  # [batch_size, embedding_size]
        if self.mlp_train:
            mlp_output = self.mlp_layers(torch.cat((user_mlp_e, item_mlp_e), -1))  # [batch_size, layers[-1]]
        if self.mf_train and self.mlp_train:
            output = self.actfun_output(self.predict_layer(torch.cat((mf_output, mlp_output), -1)))
        elif self.mf_train:
            output = self.actfun_output(self.predict_layer(mf_output))
        elif self.mlp_train:
            output = self.actfun_output(self.predict_layer(mlp_output))
        else:
            raise RuntimeError('mf_train and mlp_train can not be False at the same time')

        for i in range(self.num_criteria):
            # The slice is already [batch]; keep that axis when batch size is 1.
            outputs.append(output[:, i])

        return torch.stack(outputs, dim=1)
