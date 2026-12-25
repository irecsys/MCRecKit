"""Derive seen IDs, rating means and coverage statistics from a training fold."""

from dataclasses import dataclass
import hashlib
import json

import numpy as np
import torch


def _frozen(array):
    """Copy an array into immutable byte-backed storage."""
    array = np.ascontiguousarray(array)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _fingerprint(columns):
    """Hash the row multiset including duplicates independently of shuffle order."""
    digests = []
    arrays = [np.asarray(value) for _, value in columns]
    for row in zip(*arrays):
        h = hashlib.sha256()
        for (field, _), values, value in zip(columns, arrays, row):
            h.update(field.encode()); h.update(str(values.dtype).encode())
            h.update(np.asarray(value, dtype=values.dtype).tobytes())
        digests.append(h.digest())
    return hashlib.sha256(b''.join(sorted(digests))).hexdigest()


@dataclass(frozen=True, eq=False)
class FoldCoverageContext:
    """Describe training coverage in the cleaned dataset's shared ID space.

    Args:
        user_field (str): Interaction field holding user IDs.
        item_field (str): Interaction field holding item IDs.
        overall_field (str): Name of the overall rating column.
        criterion_fields (tuple): Criterion field names in their original order.
        fields (sequence): Rating field names in output order.
        fit_rows (int): Number of training interactions.
        fit_fingerprint (str): Digest of the training row multiset.
        vocab_fingerprint (str): Digest of the shared ID vocabulary.
        user_seen (numpy.ndarray): Boolean training coverage indexed by internal ID.
        item_seen (numpy.ndarray): Boolean training coverage indexed by internal ID.
        user_sum (numpy.ndarray or None): Per-ID rating sums in field order when means are
            available.
        user_count (numpy.ndarray or None): Per-ID observation counts when means are available.
        item_sum (numpy.ndarray or None): Per-ID rating sums in field order when means are
            available.
        item_count (numpy.ndarray or None): Per-ID observation counts when means are available.
        global_sum (numpy.ndarray or None): Rating sums over all training observations by field.
        global_count (object): Global observation counts for the available rating statistics.
        statistics_source (str): Provenance of the training statistics.
    """
    user_field: str
    item_field: str
    overall_field: str
    criterion_fields: tuple
    fields: tuple
    fit_rows: int
    fit_fingerprint: str
    vocab_fingerprint: str
    user_seen: np.ndarray
    item_seen: np.ndarray
    user_sum: object
    user_count: object
    item_sum: object
    item_count: object
    global_sum: object
    global_count: object
    statistics_source: str

    def __deepcopy__(self, memo):
        """Reuse the immutable coverage context when copying a dataset."""
        return self

    def __setstate__(self, state):
        # Multiprocessing/pickle must not turn read-only FIT arrays writable.
        """Restore coverage statistics with immutable array storage."""
        for name, value in state.items():
            object.__setattr__(self, name, _frozen(value) if isinstance(value, np.ndarray) else value)

    @classmethod
    def from_dataset(cls, dataset, config):
        """Build immutable seen masks and rating statistics from the fit partition.

        Args:
            dataset (Dataset): Initialized interaction dataset with shared ID mappings.
            config (MCConfig or dict): Resolved field names, model options and execution settings.

        Returns:
            FoldCoverageContext: Coverage and identity of the training rows.

        Raises:
            ValueError: Fit rows are empty, padded or contain unusable fallback observations.
        """
        uid, iid = config['USER_ID_FIELD'], config['ITEM_ID_FIELD']
        overall = config.get('RATING_FIELD') or 'rating'
        if overall not in dataset.inter_feat:
            overall = config['LABEL_FIELD']
        criteria = tuple(c for c in config.get('MULTI_LABEL_FIELD', ()) if c != overall)
        fields = tuple(dict.fromkeys((overall,) + criteria))
        data = dataset.inter_feat
        def values(field):
            """Read the field as a NumPy array on the CPU."""
            value = data[field]
            return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
        users, items = values(uid).astype(np.int64), values(iid).astype(np.int64)
        n_users, n_items = dataset.num(uid), dataset.num(iid)
        if not len(users) or (users <= 0).any() or (items <= 0).any():
            raise ValueError('FIT coverage requires nonempty non-padding user/item interactions')
        us = np.bincount(users, minlength=n_users) > 0
        it = np.bincount(items, minlength=n_items) > 0
        vocabulary = [(field, [str(v) for v in dataset.field2id_token[field]]) for field in (uid, iid)]
        vocab_hash = hashlib.sha256(json.dumps(vocabulary, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
        columns = [(field, values(field)) for field in (uid, iid) + fields]
        stats = [None] * 6
        source = 'coverage_only_target_derived_imputation'
        if config.get('criteria_missing_strategy', 'drop_interaction') == 'drop_interaction':
            ratings = np.column_stack([values(f) for f in fields]).astype(np.float64)
            if not np.isfinite(ratings).all():
                raise ValueError('FIT fallback dimensions must contain finite original-observed ratings')
            user_sum = np.zeros((n_users, len(fields)), dtype=np.float64)
            item_sum = np.zeros((n_items, len(fields)), dtype=np.float64)
            # Accumulate in original input order, before any training shuffle.
            np.add.at(user_sum, users, ratings); np.add.at(item_sum, items, ratings)
            user_count = np.bincount(users, minlength=n_users).astype(np.int64)
            item_count = np.bincount(items, minlength=n_items).astype(np.int64)
            stats = [user_sum, user_count, item_sum, item_count,
                     ratings.sum(axis=0, dtype=np.float64), np.full(len(fields), len(users), dtype=np.int64)]
            stats = [_frozen(v) for v in stats]
            source = 'current_predictor_FIT_original_observed'
        return cls(uid, iid, overall, criteria, fields, len(users), _fingerprint(columns), vocab_hash,
                   _frozen(us), _frozen(it), *stats, source)

    def categories(self, interaction):
        """Partition rows by whether their user and item occurred during fitting.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.

        Returns:
            tuple: Four NumPy boolean arrays for warm, cold user only, cold item only and both cold.

        Raises:
            ValueError: An ID falls outside the shared vocabulary.
        """
        u = interaction[self.user_field].detach().cpu().numpy()
        i = interaction[self.item_field].detach().cpu().numpy()
        if (u < 0).any() or (i < 0).any() or (u >= len(self.user_seen)).any() or (i >= len(self.item_seen)).any():
            raise ValueError('cold protocol requires legal global vocabulary IDs')
        wu, wi = self.user_seen[u], self.item_seen[i]
        return wu & wi, ~wu & wi, wu & ~wi, ~wu & ~wi

    def warm_mask(self, interaction):
        """Select rows whose user and item both occurred during fitting.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.

        Returns:
            torch.Tensor: Boolean mask with one entry per interaction.
        """
        return torch.as_tensor(self.categories(interaction)[0].copy(), dtype=torch.bool,
                               device=interaction[self.user_field].device)

    def matches_fit(self, dataset):
        """Check the training row multiset including multiplicities.

        Args:
            dataset (Dataset): Initialized interaction dataset with shared ID mappings.

        Returns:
            bool: True when the supplied dataset matches the stored fit identity.
        """
        if len(dataset.inter_feat) != self.fit_rows:
            return False
        columns = []
        for field in (self.user_field, self.item_field) + self.fields:
            if field not in dataset.inter_feat:
                return False
            values = dataset.inter_feat[field]
            values = values.detach().cpu().numpy() if torch.is_tensor(values) else np.asarray(values)
            columns.append((field, values))
        return _fingerprint(columns) == self.fit_fingerprint

    def means(self, interaction, fields, dtype=torch.float32, device=None):
        """Retrieve field means from the known side or the global training population.

        Cold users receive item means and cold items receive user means. When both IDs are
        cold, use the global means. Native predictions replace placeholders for warm rows.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.
            fields (sequence): Rating field names in output order.
            dtype (torch.dtype): Floating-point type for the returned means. Default is
                torch.float32.
            device (torch.device or str or None): Destination device for the output tensor. Default
                is None.

        Returns:
            torch.Tensor: Matrix of shape (rows, fields) in the requested dtype and device.

        Raises:
            ValueError: The fields or IDs are unknown, or original observations are unavailable.
        """
        if self.global_sum is None:
            raise ValueError('original-observed fallback statistics are unavailable for target-derived fill')
        positions = [self.fields.index(field) for field in fields]
        u = interaction[self.user_field].detach().cpu().numpy()
        i = interaction[self.item_field].detach().cpu().numpy()
        warm, cu, ci, both = self.categories(interaction)
        result = np.empty((len(u), len(positions)), dtype=np.float64)
        result[:] = self.global_sum[positions] / self.global_count[positions]
        if cu.any():
            result[cu] = self.item_sum[i[cu]][:, positions] / self.item_count[i[cu], None]
        if ci.any():
            result[ci] = self.user_sum[u[ci]][:, positions] / self.user_count[u[ci], None]
        # Warm values are placeholders; adapters always overwrite them natively.
        return torch.tensor(result, dtype=dtype, device=device)

    def coverage(self, interaction, threshold=None):
        """Count warm and cold rows and optionally their positive subsets.

        Args:
            interaction (Interaction): Aligned user and item rows with any required rating fields on
                the model device.
            threshold (float or None): Inclusive lower bound for counting positive overall ratings.
                Default is None.

        Returns:
            dict: Counts and coverage fractions with undefined fractions set to None.
        """
        groups = self.categories(interaction)
        counts = [int(v.sum()) for v in groups]
        n = len(interaction)
        result = dict(zip(('warm_warm_rows', 'cold_user_only_rows', 'cold_item_only_rows', 'cold_both_rows'), counts))
        result.update(heldout_total_rows=n, warm_coverage=counts[0] / n if n else None)
        if threshold is not None:
            positive = interaction[self.overall_field].detach().cpu().numpy() >= threshold
            pc = [int((v & positive).sum()) for v in groups]; total = int(positive.sum())
            result.update(positive_total_rows=total, positive_warm_rows=pc[0],
                          positive_cold_user_only=pc[1], positive_cold_item_only=pc[2], positive_cold_both=pc[3],
                          positive_warm_coverage=pc[0] / total if total else None)
        assert sum(counts) == n
        return result

    def metadata(self, strategy):
        """Describe the fold, vocabulary and candidate tie rule.

        Args:
            strategy (str): Final evaluation policy, warm_only or mean_fallback.

        Returns:
            dict: Serializable evaluation provenance.
        """
        return {'contract_version': 1, 'selection_strategy': 'warm_only', 'evaluation_strategy': strategy,
                'fit_rows': self.fit_rows, 'fit_fingerprint': self.fit_fingerprint,
                'overall_field': self.overall_field, 'ordered_criterion_fields': list(self.criterion_fields),
                'vocab_fingerprint': self.vocab_fingerprint, 'mapping_identity': 'global_cleaned_dataset_existing_IDs',
                'mapping_version': 1, 'mapping_provenance': 'Dataset.field2id_token; no refactorization',
                'statistics_source': self.statistics_source,
                'tie_break': 'actual_score_descending_then_internal_item_id_ascending'}


def attach_coverage(config, datasets):
    """Share the training coverage context among datasets in one fold.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        datasets (sequence): Dataset partitions in phase order with training first.

    Returns:
        FoldCoverageContext: Existing matching context or a newly computed one.

    Raises:
        ValueError: Training data cannot support coverage calculations.
    """
    context = getattr(datasets[0], '_fold_coverage', None)
    if context is None or not context.matches_fit(datasets[0]):
        context = FoldCoverageContext.from_dataset(datasets[0], config)
    for dataset in datasets:
        dataset._fold_coverage = context
    return context


def warm_dataset(dataset, context):
    """Filter to interactions with both IDs seen during training.

    Args:
        dataset (Dataset): Initialized interaction dataset with shared ID mappings.
        context (FoldCoverageContext): Seen IDs and statistics from the training partition.

    Returns:
        Dataset: A warm view or the original dataset when all rows qualify.
    """
    mask = context.warm_mask(dataset.inter_feat)
    if bool(mask.all()):
        return dataset
    result = dataset.copy(dataset.inter_feat[mask])
    result._fold_coverage = context
    result._cold_evaluation_strategy = 'warm_only'
    # Retain physical cleaned heldout rows for another evaluation of the same
    # selected model. This is not per-cell missing/imputation provenance.
    result._cold_physical_heldout = getattr(dataset, '_cold_physical_heldout', dataset)
    return result
