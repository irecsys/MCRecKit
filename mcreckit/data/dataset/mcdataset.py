"""Build reproducible recommendation splits from cleaned interactions."""

# @Time : 2024/10/24
# @Author : David Wang, Qin Ruan


import numpy as np
from sklearn.model_selection import KFold
from recbole.data.dataset import Dataset
from recbole.utils import FeatureSource, FeatureType
import os
import hashlib
import json
import tempfile
from mcreckit.config.cv import LOO_PROTOCOLS, uses_inner_validation, validate_cv_protocol
from .cleaning import DataCleaningMixin, cleaning_identity
from .positive_loo import EXTRA_STREAM, validation_roles


class MCDataset(DataCleaningMixin, Dataset):
    """Build threshold labels and reproducible partitions for multi-criteria data.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
    """
    _CV_CACHE_FORMAT_VERSION = 1
    _CV_MAX_RETRIES = 3
    _INNER_CACHE_PROTOCOLS = ('userwise-inner-valid-v1', *LOO_PROTOCOLS.values())

    def __init__(self, config):
        """Initialize MCDataset with the arguments documented on the class."""
        super(MCDataset, self).__init__(config)

    def _get_innderid_from_rawid(self, field, rawid):
        """Look up the internal identifier for an original field value."""
        innerid = -1
        dict = self.field2token_id[field]
        if rawid in dict:
            innerid = dict[rawid]
        return innerid

    def _get_rawid_from_innerid(self, field, innerid):
        """Resolve an internal identifier to its original field value."""
        rawid = -1
        dict = self.field2token_id[field]
        if innerid in dict.values():
            rawid = list(dict.keys())[list(dict.values()).index(innerid)]
        return rawid

    def _set_label_by_threshold(self):
        """Apply the inclusive threshold when the binary label is a distinct field."""
        threshold = self.config['threshold']
        if threshold is None:
            return

        self.logger.debug(f'Set label by {threshold}.')

        if len(threshold) != 1:
            raise ValueError('Threshold length should be 1.')

        self.set_field_property(self.label_field, FeatureType.FLOAT, FeatureSource.INTERACTION, 1)
        for field, value in threshold.items():
            if field in self.inter_feat:  # if LABEL_FIELD is the same as in threshold dic key, do not convert data
                if self.label_field != field and self.label_field is not None:
                    binary_label = self.inter_feat[field] >= value
                    if hasattr(binary_label, 'int'):
                        binary_label = binary_label.int()
                    elif hasattr(binary_label, 'astype'):
                        binary_label = binary_label.astype(int)
                    else:
                        binary_label = np.asarray(binary_label, dtype=int)

                    self.inter_feat[self.label_field] = binary_label
                    # if label_field == field in threshold setting , it will delete the label_field from data
                    self._del_col(self.inter_feat, field)
            else:
                raise ValueError(f'Field [{field}] not in inter_feat.')

    def unique(self, field):
        """Look up unique vocabulary entries for a field.

        Args:
            field (str): Field name in the interaction data.

        Returns:
            numpy.ndarray: Sorted unique tokens from the field vocabulary.

        Raises:
            KeyError: The field has no token mapping.
        """
        values = np.unique(self.field2id_token[field])
        return values

    def _build_userwise_cv_indices(self, folds, groups, seed):
        """Shuffle each user's rows reproducibly and distribute them among folds."""
        rng = np.random.RandomState(seed)

        group_to_indices = {}
        for idx, gid in enumerate(groups):
            group_to_indices.setdefault(gid, []).append(idx)

        test_indices_per_fold = [[] for _ in range(folds)]
        for indices in group_to_indices.values():
            indices = np.array(indices, dtype=np.int64)
            rng.shuffle(indices)
            for fold_id, chunk in enumerate(np.array_split(indices, folds)):
                if chunk.size > 0:
                    test_indices_per_fold[fold_id].append(chunk)

        all_indices = np.arange(len(groups), dtype=np.int64)
        folds_index_list = []
        for fold_id in range(folds):
            if test_indices_per_fold[fold_id]:
                test_index = np.concatenate(test_indices_per_fold[fold_id])
            else:
                test_index = np.array([], dtype=np.int64)
            train_index = np.setdiff1d(all_indices, test_index, assume_unique=False)
            folds_index_list.append([train_index, test_index])

        return folds_index_list

    def _is_userwise_cv_feasible(self, folds_index_list, users, ratings):
        """Check that the proposed partitions support the requested evaluation."""
        threshold_cfg = self.config.get('threshold')
        rating_field = self.config.get('RATING_FIELD')
        threshold = None
        if isinstance(threshold_cfg, dict) and rating_field in threshold_cfg:
            threshold = threshold_cfg[rating_field]

        for fold_id, indices in enumerate(folds_index_list):
            train_index, test_index = indices[:2]
            if len(test_index) == 0:
                self.logger.warning(f'Fold #{fold_id}: empty test split during CV generation.')
                return False

            train_users = set(users[train_index].tolist())
            if not train_users:
                self.logger.warning(f'Fold #{fold_id}: empty train split during CV generation.')
                return False

            test_users = users[test_index]
            if threshold is None:
                valid_users = set(test_users.tolist()) & train_users
            else:
                pos_users = set(test_users[ratings[test_index] >= threshold].tolist())
                valid_users = pos_users & train_users

            if len(valid_users) == 0:
                self.logger.warning(
                    f'Fold #{fold_id}: no valid users for labeled ranking (threshold={threshold}) during CV generation.'
                )
                return False

        return True

    @staticmethod
    def _cv_metadata_json(metadata):
        """Serialize split metadata in a stable key order."""
        return json.dumps(metadata, sort_keys=True, separators=(',', ':'), ensure_ascii=False)

    def _get_cv_cache_metadata(self, folds, group_by):
        """Identify the dataset, requested protocol and split seed for cache reuse."""
        metadata = {
            'format_version': self._CV_CACHE_FORMAT_VERSION,
            'identity': {
                'splitter': 'userwise-cv',
                'dataset': self.config.get('dataset', 'dataset'),
                'folds': int(folds),
                'group_by': group_by,
                'seed': int(self.config.get('seed', 233)),
                'max_retries': self._CV_MAX_RETRIES,
                'order': self.config['eval_args']['order'],
                'fields': {key: self.config.get(key) for key in
                           ('USER_ID_FIELD', 'ITEM_ID_FIELD', 'RATING_FIELD', 'TIME_FIELD')},
                'threshold': self.config.get('threshold'),
                'interaction_count': len(self.inter_feat),
                'ordered_fingerprint': self._get_split_fingerprint(),
                'data_cleaning': cleaning_identity(self.config),
            },
        }
        split = self.config['eval_args']['split']
        if 'seed' in split:
            metadata['identity'].update(seed=int(split['seed']), seed_source='run.split.seed')
        if uses_inner_validation(self.config):
            metadata['identity']['inner_validation'] = self._inner_validation_identity(folds)
        return metadata

    def _inner_validation_identity(self, folds):
        """Bind fold-local seeds and all options that can change a validation draw."""
        validate_cv_protocol(self.config)
        split = self.config['eval_args']['split']
        master_seed = int(split.get('seed', self.config.get('seed', 233)))
        settings = {
            'seed_source': 'run.split.seed' if 'seed' in split else 'master_seed',
            'master_seed': master_seed,
            'seed_derivation': '(master_seed + 1000003*(fold_index+1)) % 2**32',
            'fold_index_base': 0,
            'seeds': [(master_seed + 1000003 * (f + 1)) % (2**32) for f in range(folds)],
            'rng': 'numpy.RandomState',
            'user_order': 'ascending_internal_user_id',
        }
        strategy = split.get('valid_strategy', 'ratio')
        if strategy in LOO_PROTOCOLS:
            settings.update(protocol=LOO_PROTOCOLS[strategy], strategy=strategy,
                            row_order='ascending_physical_row_id',
                            cold_policy=split.get('loo_cold_policy', 'keep'))
            if strategy == 'positive_plus_rating':
                settings['second_seed_offset'] = EXTRA_STREAM
        else:
            # Keep the existing metadata and filename for the default split.
            settings.update(protocol='userwise-inner-valid-v1',
                            ratio=float(self.config.get('cv_valid_ratio', 0.10)),
                            sampling_rule='floor(n*ratio)', row_order='outer_train_row_order',
                            shuffle_zero_validation_users=True)
        return settings

    def _loo_roles(self, outer_train, settings, fold_id):
        """Resolve both validation roles using only outer training rows.

        Args:
            outer_train (numpy.ndarray): Integer row IDs of the outer training partition.
            settings (dict): Split identity with the strategy, policy and per-fold seeds.
            fold_id (int): Zero-based outer fold number.

        Returns:
            tuple: Physical row IDs for ranking targets and all rating validation rows.

        Raises:
            ValueError: The requested sampling policy or seed is invalid.
        """
        field = self.config['RATING_FIELD']
        if field in self.inter_feat:
            positive = self.inter_feat[field].numpy()[outer_train] >= self.config['threshold'][field]
        else:
            # A distinct binary label can replace the original rating column.
            positive = self.inter_feat[self.label_field].numpy()[outer_train] == 1
        return validation_roles(
            outer_train, self.inter_feat[self.uid_field].numpy()[outer_train],
            self.inter_feat[self.config['ITEM_ID_FIELD']].numpy()[outer_train],
            positive, settings['seeds'][fold_id], settings['strategy'], settings['cold_policy'])

    def _split_inner_validation(self, outer_folds, settings):
        """Reserve validation rows only from each outer training partition."""
        users = self.inter_feat[self.uid_field].numpy()
        result = []
        for fold_id, (outer_train, test) in enumerate(outer_folds):
            if settings.get('strategy') in LOO_PROTOCOLS:
                top, valid = self._loo_roles(outer_train, settings, fold_id)
                train = outer_train[~np.isin(outer_train, valid)]
                self._validate_inner_fold(train, valid, test, settings, fold_id)
                # Only the first three arrays partition the data. Top-N targets
                # are an in-memory subset of the rating rows, never a fourth split.
                result.append([train, test, valid, top])
                continue
            rng = np.random.RandomState(settings['seeds'][fold_id])
            _, inverse, counts = np.unique(users[outer_train], return_inverse=True, return_counts=True)
            order = np.argsort(inverse, kind='stable')
            offsets = np.r_[0, np.cumsum(counts)]
            valid_parts = []
            for i, count in enumerate(counts):
                positions = order[offsets[i]:offsets[i + 1]].copy()
                rng.shuffle(positions)
                size = int(np.floor(int(count) * settings['ratio']))
                valid_parts.append(outer_train[positions[:size]])
            valid = np.concatenate(valid_parts).astype(np.int64) if valid_parts else np.array([], dtype=np.int64)
            train = outer_train[~np.isin(outer_train, valid)]
            self._validate_inner_fold(train, valid, test, settings, fold_id)
            result.append([train, test, valid])
        return result

    def _validate_inner_fold(self, train, valid, test, settings, fold_id):
        """Check fold membership and inner validation constraints."""
        users = self.inter_feat[self.uid_field].numpy()
        if len(train) == 0 or len(test) == 0:
            raise ValueError(f'CV fold {fold_id}: inner_valid requires nonempty training and outer test splits')
        if len(valid) == 0:
            if settings.get('strategy') in LOO_PROTOCOLS:
                raise ValueError(f"CV fold {fold_id}: no eligible {settings['strategy']} validation rows "
                                 f"with run.split.loo_cold_policy={settings['cold_policy']}")
            raise ValueError(f'CV fold {fold_id}: no inner validation samples with '
                             f'cv_valid_ratio={settings["ratio"]}; rule B uses floor(n * ratio) per user')
        outer_users, outer_counts = np.unique(users[np.concatenate((train, valid))], return_counts=True)
        train_users = set(users[train].tolist())
        if train_users != set(outer_users.tolist()):
            raise ValueError(f'CV fold {fold_id}: inner validation removed all training rows of a user')
        if settings.get('strategy') in LOO_PROTOCOLS:
            return
        valid_counts = dict(zip(*np.unique(users[valid], return_counts=True)))
        if any(valid_counts.get(u, 0) != int(np.floor(int(n) * settings['ratio']))
               for u, n in zip(outer_users, outer_counts)):
            raise ValueError(f'CV fold {fold_id}: inner validation counts do not follow rule B')

    def _get_cv_cache_file(self, metadata):
        """Derive a cache filename from split metadata."""
        cache_dir = os.path.join('log', 'split_cache')
        os.makedirs(cache_dir, exist_ok=True)
        digest = hashlib.sha256(self._cv_metadata_json(metadata).encode('utf-8')).hexdigest()
        cache_name = f"cv-v{metadata['format_version']}-{digest}.npz"
        return os.path.join(cache_dir, cache_name)

    def _get_split_fingerprint(self):
        """Bind positional indices to the ordered interaction columns."""
        hasher = hashlib.sha256()
        for field in sorted(self.inter_feat.columns):
            arr = np.ascontiguousarray(self.inter_feat[field].numpy())
            header = self._cv_metadata_json([field, str(arr.dtype), list(arr.shape)]).encode('utf-8')
            hasher.update(len(header).to_bytes(8, 'big'))
            hasher.update(header)
            hasher.update(arr.tobytes())
        return hasher.hexdigest()

    def _load_cached_cv_indices(self, cache_file, metadata):
        """Reuse cached indices only when identity and partitions are compatible."""
        if not os.path.exists(cache_file):
            return None

        try:
            with np.load(cache_file, allow_pickle=False) as data:
                stored = json.loads(str(data['metadata'].item()))
                if (stored.get('format_version') != metadata['format_version']
                        or stored.get('identity') != metadata['identity']):
                    self.logger.info(f'Ignore cached CV split {cache_file}: metadata mismatch.')
                    return None

                identity = metadata['identity']
                settings = identity.get('inner_validation', {})
                inner = settings.get('protocol') in self._INNER_CACHE_PROTOCOLS
                replay = identity.get('seed_source') == 'run.split.seed' or settings.get('strategy') in LOO_PROTOCOLS
                split_seed = stored['result']['split_seed']
                if (type(split_seed) is not int
                        or not identity['seed'] <= split_seed < identity['seed'] + identity['max_retries']):
                    return None
                expected_size = identity['interaction_count']
                all_indices = np.arange(expected_size, dtype=np.int64)
                folds_index_list = []
                for fold_id in range(identity['folds']):
                    train_idx = data[f'train_{fold_id}']
                    test_idx = data[f'test_{fold_id}']
                    parts = [train_idx, test_idx]
                    if inner:
                        parts.append(data[f'valid_{fold_id}'])
                    for indices in parts:
                        if (indices.ndim != 1 or indices.dtype.kind not in 'iu'
                                or np.any(indices < 0) or np.any(indices >= expected_size)):
                            return None
                    # A sorted union equal to all rows also rejects duplicates and overlap.
                    if not np.array_equal(np.sort(np.concatenate(parts)), all_indices):
                        return None
                    if inner and not replay:
                        self._validate_inner_fold(train_idx, parts[2], test_idx, settings, fold_id)
                    folds_index_list.append([part.astype(np.int64) for part in parts])
                if not np.array_equal(
                        np.sort(np.concatenate([fold[1] for fold in folds_index_list])), all_indices):
                    return None

            if replay:
                # Counts alone cannot detect a substituted draw or a changed
                # training order. Replay only opt-in protocols, using the
                # successful outer seed and the original inner fold seeds.
                groups = self.inter_feat[identity['group_by']].numpy()
                expected = self._build_userwise_cv_indices(identity['folds'], groups, split_seed)
                if inner:
                    expected = self._split_inner_validation(expected, settings)
                for cached, drawn in zip(folds_index_list, expected):
                    if any(not np.array_equal(a, b) for a, b in zip(cached, drawn)):
                        return None
                # Ranking targets are derived during replay, never deserialized.
                folds_index_list = expected

            self.logger.info(f'Loaded cached CV split from {cache_file}')
            return folds_index_list
        except Exception as e:
            self.logger.warning(f'Failed to load cached CV split {cache_file}: {e}')
            return None

    def _save_cached_cv_indices(self, cache_file, metadata, seed, folds_index_list):
        """Publish fold indices and the successful seed through a temporary file."""
        temporary_path = None
        try:
            stored = dict(metadata, result={'split_seed': int(seed)})
            payload = {'metadata': self._cv_metadata_json(stored)}
            protocol = metadata['identity'].get('inner_validation', {}).get('protocol')
            for fold_id, indices in enumerate(folds_index_list):
                train_idx, test_idx = indices[:2]
                payload[f'train_{fold_id}'] = np.asarray(train_idx, dtype=np.int64)
                payload[f'test_{fold_id}'] = np.asarray(test_idx, dtype=np.int64)
                if protocol in self._INNER_CACHE_PROTOCOLS:
                    payload[f'valid_{fold_id}'] = np.asarray(indices[2], dtype=np.int64)
            # Concurrent runs may share this identity; readers only see a complete file.
            with tempfile.NamedTemporaryFile(dir=os.path.dirname(cache_file), suffix='.npz', delete=False) as f:
                temporary_path = f.name
                np.savez_compressed(f, **payload)
            os.replace(temporary_path, cache_file)
            self.logger.info(f'Saved CV split cache to {cache_file}')
        except Exception as e:
            self.logger.warning(f'Failed to save CV split cache {cache_file}: {e}')
        finally:
            if temporary_path is not None and os.path.exists(temporary_path):
                os.unlink(temporary_path)

    def split_by_folds(self, folds, group_by=None):
        """Build outer folds and optional validation partitions within training rows.

        With inner validation the partition order is training, inner validation, outer test. Legacy
        CV uses the outer fold in the validation slot and leaves the test partition empty.
        Leave-one-out validation keeps all sampled ratings in the validation dataset.
        The labeled ranking loader uses only the designated Top-N targets.

        Args:
            folds (int): Number of outer partitions, at least two.
            group_by (str or None): Grouping field for assigning interactions to folds. Default is
                None.

        Returns:
            list: One sequence of dataset partitions per fold.

        Raises:
            ValueError: The requested fold or inner partition is infeasible.
        """
        self.logger.debug(f'split by folds [{folds}], group_by=[{group_by}]')
        validate_cv_protocol(self.config)
        inner = uses_inner_validation(self.config)

        tot_cnt = self.__len__()
        tot_index = np.arange(0, tot_cnt, 1).reshape(-1)
        # create fold object
        if group_by is None:
            split_seed = self.config['eval_args']['split'].get('seed', 233)
            kf = KFold(n_splits=folds, random_state=split_seed, shuffle=True)
            folds_index = kf.split(tot_index)
            if inner:
                folds_index = self._split_inner_validation(list(folds_index), self._inner_validation_identity(folds))
        else:
            # Split interactions within each user across folds and retry up to 3 times for feasible folds.
            groups = self.inter_feat[group_by].numpy()
            rating_field = self.config['RATING_FIELD']
            strategy = self.config['eval_args']['split'].get('valid_strategy')
            if strategy in LOO_PROTOCOLS and rating_field not in self.inter_feat:
                threshold = self.config['threshold'][rating_field]
                ratings = np.where(self.inter_feat[self.label_field].numpy() == 1, threshold, -np.inf)
            else:
                ratings = self.inter_feat[rating_field].numpy()
            metadata = self._get_cv_cache_metadata(folds, group_by)
            cache_file = self._get_cv_cache_file(metadata)
            cached = self._load_cached_cv_indices(cache_file, metadata)
            if cached is not None and self._is_userwise_cv_feasible(cached, groups, ratings):
                folds_index = cached
            else:
                base_seed = metadata['identity']['seed']
                max_retries = metadata['identity']['max_retries']
                folds_index = None

                for retry_id in range(max_retries):
                    split_seed = base_seed + retry_id
                    candidate = self._build_userwise_cv_indices(folds, groups, split_seed)
                    if self._is_userwise_cv_feasible(candidate, groups, ratings):
                        folds_index = (self._split_inner_validation(candidate, metadata['identity']['inner_validation'])
                                       if inner else candidate)
                        self._save_cached_cv_indices(cache_file, metadata, split_seed, folds_index)
                        self.logger.info(
                            f'Using feasible CV split (seed={split_seed}, retry={retry_id + 1}/{max_retries}).'
                        )
                        break

                if folds_index is None:
                    # Keep running with the last candidate and let downstream fallback handle empty folds.
                    split_seed = base_seed + max_retries - 1
                    folds_index = self._build_userwise_cv_indices(folds, groups, split_seed)
                    if inner:
                        folds_index = self._split_inner_validation(folds_index, metadata['identity']['inner_validation'])
                    self._save_cached_cv_indices(cache_file, metadata, split_seed, folds_index)
                    self.logger.warning(
                        f'No fully feasible CV split found after {max_retries} retries; '
                        f'using last split (seed={split_seed}).'
                    )

        # create fold index list
        folds_index_list = []
        for indices in folds_index:
            folds_index_list.append(indices)


        self._drop_unused_col()
        ds_split_list = []
        for fold_id, fold in enumerate(folds_index_list):
            if inner:
                next_df = [self.inter_feat[fold[0]], self.inter_feat[fold[2]], self.inter_feat[fold[1]]]
                next_ds = [self.copy(part) for part in next_df]
                if len(fold) == 4:
                    # A user has at most one Top-N target. Key by IDs so sorting
                    # a loader or taking a warm view cannot move the role marker.
                    top = self.inter_feat[fold[3]]
                    next_ds[1]._topn_validation_items = dict(zip(
                        top[self.uid_field].tolist(), top[self.config['ITEM_ID_FIELD']].tolist()))
                    split = self.config['eval_args']['split']
                    detail = (f"strategy={split['valid_strategy']}, "
                              f"cold_policy={split.get('loo_cold_policy', 'keep')}, topn={len(fold[3])}")
                else:
                    detail = f'cv_valid_ratio={self.config.get("cv_valid_ratio", 0.10)}'
                self.logger.info(f'CV fold {fold_id}: inner validation '
                                 f'users={len(np.unique(next_df[1][self.uid_field].numpy()))}, '
                                 f'ratings={len(fold[2])}, {detail}')
            else:
                next_df = [self.inter_feat[fold[0]], self.inter_feat[fold[1]]]
                # Legacy CV places the outer test fold in the valid slot.
                next_ds = [self.copy(_) for _ in next_df] + [self.copy(self.inter_feat[[]])]
            ds_split_list.append(next_ds)

        return ds_split_list

    def build(self):
        """Order interactions and route to the configured splitting method.

        Returns:
            list: Dataset partitions or a list of fold partitions for CV.

        Raises:
            ValueError: Ordering or splitting options are invalid.
            NotImplementedError: The requested splitting strategy is unavailable.
        """
        # set feature format
        self._change_feat_format()

        if self.benchmark_filename_list is not None:
            cumsum = list(np.cumsum(self.file_size_list))
            datasets = [self.copy(self.inter_feat[start:end]) for start, end in zip([0] + cumsum[:-1], cumsum)]


            return datasets

        # ordering
        ordering_args = self.config['eval_args']['order']
        if ordering_args == 'RO':  # random order
            split = self.config['eval_args'].get('split')
            if isinstance(split, dict) and 'seed' in split:
                import torch
                validate_cv_protocol(self.config)
                # Match Interaction.shuffle without consuming the model's RNG.
                generator = torch.Generator(device='cpu').manual_seed(int(split['seed']))
                self.inter_feat = self.inter_feat[torch.randperm(len(self.inter_feat), generator=generator)]
            else:
                self.shuffle()
        elif ordering_args == 'TO':  # time order
            self.sort(by=self.time_field)
        else:
            raise NotImplementedError(f'The ordering_method [{ordering_args}] has not been implemented.')

        # splitting & grouping
        split_args = self.config['eval_args']['split']  # split_args = {'RS': [0.8, 0.1, 0.1]}
        if split_args is None:
            raise ValueError('The split_args in eval_args should not be None.')
        if not isinstance(split_args, dict):
            raise ValueError(f'The split_args [{split_args}] should be a dict.')

        split_mode = list(split_args.keys())[0]
        assert len(split_args.keys()) >= 1
        group_by = self.config['eval_args']['group_by']
        if split_mode == 'RS':  # random split
            if not isinstance(split_args['RS'], list):
                raise ValueError(f'The value of "RS" [{split_args}] should be a list.')
            if group_by is None or group_by.lower() == 'none':
                datasets = self.split_by_ratio(split_args['RS'], group_by=None)
            elif group_by == 'user':
                datasets = self.split_by_ratio(split_args['RS'], group_by=self.uid_field)
            else:
                raise NotImplementedError(f'The grouping method [{group_by}] has not been implemented.')


        elif split_mode == 'LS':
            datasets = self.leave_one_out(group_by=self.uid_field, leave_one_mode=split_args['LS'])


        elif split_mode == 'CV':
            if group_by is None or group_by.lower() == 'none':
                datasets = self.split_by_folds(split_args['CV'], group_by=None)
            elif group_by == 'user':
                datasets = self.split_by_folds(split_args['CV'], group_by=self.uid_field)
            else:
                raise NotImplementedError(f'The grouping method [{group_by}] has not been implemented.')
        else:
            raise NotImplementedError(f'The splitting_method [{split_mode}] has not been implemented.')

        return datasets
