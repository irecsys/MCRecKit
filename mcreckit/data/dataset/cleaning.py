"""Audit missing criteria and duplicate pairs before dataset splitting."""

import hashlib
import json
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

import numpy as np
import pandas as pd
from recbole.data.dataset import Dataset
from mcreckit.config.missing import criteria_missing_policy


CLEANING_PROTOCOL = 'criteria-missing-before-first-pair-v3'
FILL_OVERALL_WARNING = (
    'fill_overall copies the overall target into missing criterion fields. '
    'For models trained from observed criterion features/targets this can create '
    'target leakage or target-derived supervision. This strategy is an explicit '
    'alternative/sensitivity protocol, not the formal default.')
_WARNED_FILL_RUNS = set()


def cleaning_identity(config):
    """Describe the cleaning protocol and the fields it uses.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.

    Returns:
        dict: Cleaning settings suitable for validating split caches.

    Raises:
        ValueError: Missing-value settings are invalid.
    """
    configured = list(config.get('MULTI_LABEL_FIELD') or [])
    overall = config.get('LABEL_FIELD')
    if not overall or overall in configured:
        overall = config.get('RATING_FIELD', 'rating')
    return {
        'protocol': CLEANING_PROTOCOL,
        **criteria_missing_policy(config),
        'schema_version': 3, 'missing_policy_version': 1,
        'criteria': [c for c in configured if c != overall],
        'overall_field': overall,
        'deduplicate_interactions': config.get('deduplicate_interactions', True),
        'key': [config.get('USER_ID_FIELD'), config.get('ITEM_ID_FIELD')],
        'policy': 'first_remaining_original_record',
        'order': ['criterion_missing_policy', 'deduplication', 'recbole_processing'],
    }


def interaction_summary(frame, criteria, uid, iid):
    """Count users, items, rows and rating dimensions in a frame.

    Args:
        frame (pandas.DataFrame): Interaction rows in original input order.
        criteria (sequence): Names of the criterion columns.
        uid (str): User identifier column.
        iid (str): Item identifier column.

    Returns:
        dict: Population and interaction statistics.
    """
    users = int(frame[uid].nunique()) if uid in frame else 0
    items = int(frame[iid].nunique()) if iid in frame else 0
    density = len(frame) / (users * items) if users and items else None
    return {'users': users, 'items': items, 'criteria_count': len(criteria),
            'entry_count': len(frame), 'density': density,
            'sparsity': None if density is None else 1.0 - density}


def ordered_frame_hash(frame):
    """Hash frame rows in their current order.

    Args:
        frame (pandas.DataFrame): Interaction rows in original input order.

    Returns:
        str: Hexadecimal digest sensitive to row order.
    """
    digest = hashlib.sha256()
    digest.update(json.dumps([(str(n), str(t)) for n, t in frame.dtypes.items()]).encode())
    digest.update(pd.util.hash_pandas_object(frame, index=False).values.tobytes())
    return digest.hexdigest()


def duplicate_audit(frame, criteria, overall, uid, iid):
    """Count repeated user-item pairs and disagreements in their ratings.

    Args:
        frame (pandas.DataFrame): Interaction rows in original input order.
        criteria (sequence): Names of the criterion columns.
        overall (str): Overall rating column name.
        uid (str): User identifier column.
        iid (str): Item identifier column.

    Returns:
        dict: Duplicate group and excess-row statistics.
    """
    result = {'duplicate_pair_groups': 0, 'identical_rating_pair_groups': 0,
              'conflicting_pair_groups': 0, 'conflicting_overall_pair_groups': 0,
              'conflicting_criteria_pair_groups': 0, 'duplicate_rows_to_remove': 0}
    if uid not in frame or iid not in frame:
        return result
    valid = frame.loc[frame[[uid, iid]].notna().all(axis=1)]
    repeated = valid.loc[valid.duplicated([uid, iid], keep=False)]
    for _, group in repeated.groupby([uid, iid], sort=False):
        overall_conflict = overall in group and group[overall].nunique(dropna=False) > 1
        criteria_conflict = any(group[c].nunique(dropna=False) > 1 for c in criteria)
        conflict = overall_conflict or criteria_conflict
        result['duplicate_pair_groups'] += 1
        result['duplicate_rows_to_remove'] += len(group) - 1
        result['conflicting_overall_pair_groups'] += int(overall_conflict)
        result['conflicting_criteria_pair_groups'] += int(criteria_conflict)
        result['conflicting_pair_groups'] += int(conflict)
        result['identical_rating_pair_groups'] += int(not conflict)
    return result


def clean_interactions(frame, config):
    """Handle missing ratings before resolving duplicate pairs in source order.

    Args:
        frame (pandas.DataFrame): Interaction rows in original input order.
        config (MCConfig or dict): Resolved field names, model options and execution settings.

    Returns:
        tuple: Cleaned frame and audit statistics.

    Raises:
        ValueError: The input fields or missing-value policy cannot be applied.
    """
    identity = cleaning_identity(config)
    criteria = identity['criteria']
    uid, iid = identity['key']
    enabled = identity['deduplicate_interactions']
    if type(enabled) is not bool:
        raise ValueError('deduplicate_interactions must be a bool')
    absent = [c for c in criteria if c not in frame]
    if absent:
        raise ValueError(f'MULTI_LABEL_FIELD criteria missing from interaction data: {absent}')
    overall = identity['overall_field']
    raw_audit = duplicate_audit(frame, criteria, overall, uid, iid)
    raw = interaction_summary(frame, criteria, uid, iid)
    raw.update(duplicate_pair_groups_raw=raw_audit['duplicate_pair_groups'],
               conflicting_duplicate_pair_groups_raw=raw_audit['conflicting_pair_groups'],
               duplicate_audit=raw_audit)
    values = identity['criteria_missing_values']
    nan_mask = frame[criteria].isna()
    sentinel_mask = frame[criteria].isin(values)
    missing = nan_mask | sentinel_mask
    affected = missing.any(axis=1)
    affected_rows = int(affected.sum())
    affected_cells = int(missing.to_numpy().sum())
    per_nan = {c: int(nan_mask[c].sum()) for c in criteria}
    per_sentinel = {c: int(sentinel_mask[c].sum()) for c in criteria}
    per_missing = {c: int(missing[c].sum()) for c in criteria}
    raw.update(per_criterion_nan_rows=per_nan, per_criterion_sentinel_rows=per_sentinel)
    strategy = identity['criteria_missing_strategy']
    remaining = frame.copy()
    removed_missing = filled_rows = filled_cells = 0
    if strategy == 'drop_interaction':
        remaining = remaining.loc[~affected].copy()
        removed_missing = affected_rows
    elif affected_rows:
        if overall not in frame:
            raise ValueError('fill_overall requires the original overall rating field')
        try:
            finite = np.isfinite(frame.loc[affected, overall].to_numpy()).all()
        except TypeError:
            finite = False
        if not finite:
            raise ValueError('fill_overall requires finite original overall ratings for every row needing fill')
        # Never fill complete cells, infer ratings, or alter the caller's frame.
        for criterion in criteria:
            mask = missing[criterion]
            remaining.loc[mask, criterion] = frame.loc[mask, overall]
        filled_rows, filled_cells = affected_rows, affected_cells
    after_missing = interaction_summary(remaining, criteria, uid, iid)
    after_missing['ordered_fingerprint'] = ordered_frame_hash(remaining)
    post_audit = duplicate_audit(remaining, criteria, overall, uid, iid)
    duplicates = pd.Series(False, index=remaining.index)
    if enabled and uid in remaining and iid in remaining:
        valid_ids = remaining[[uid, iid]].notna().all(axis=1)
        duplicates = remaining.duplicated([uid, iid], keep='first') & valid_ids
    cleaned = remaining.loc[~duplicates].copy()
    removed_duplicate = int(duplicates.sum())
    final = interaction_summary(cleaned, criteria, uid, iid)
    final['ordered_fingerprint'] = ordered_frame_hash(cleaned)
    # Keep the pre-existing observation counters for configured fields, even
    # if overall was listed there. These counters never define the missing mask.
    observed_fields = list(config.get('MULTI_LABEL_FIELD') or [])
    observed_zeros = {c: int(frame[c].eq(0).sum()) for c in observed_fields}
    policy_stats = {
        'strategy': strategy, 'configured_missing_values': list(values),
        'missing_includes_null_nan': True, 'affected_rows': affected_rows,
        'affected_cells': affected_cells, 'per_field_affected_cells': per_missing,
        'per_criterion_nan_rows': per_nan, 'per_criterion_sentinel_rows': per_sentinel,
        'removed_rows': removed_missing, 'filled_rows': filled_rows, 'filled_cells': filled_cells,
        'source': 'overall' if strategy == 'fill_overall' else None,
        'target_derived_imputation': strategy == 'fill_overall',
        'imputation_performed': filled_cells > 0,
        'per_criterion_zero_rows': observed_zeros, 'zero_observation_fields': observed_fields,
        'rows_with_any_zero_criterion': int(frame[observed_fields].eq(0).any(axis=1).sum()),
        'numeric_zero_is_missing': 0 in values,
        'entry_count_after_missing_filter': len(remaining), 'after': after_missing,
    }
    stats = {
        'format': 'MCRecKit.data_cleaning', 'schema_version': 2,
        'identity': identity, 'raw': raw,
        'missing_criterion_filter': policy_stats,
        'missing_policy': policy_stats,
        'after_missing_policy': after_missing,
        'target_derived_imputation': strategy == 'fill_overall',
        'deduplication': dict(post_audit, key=[uid, iid], policy=identity['policy'],
                              enabled=enabled, removed_rows=removed_duplicate),
        'final': final, 'removed_missing_criterion_rows': removed_missing,
        'removed_duplicate_rows': removed_duplicate,
        'raw_ordered_fingerprint': ordered_frame_hash(frame),
        'cleaned_ordered_fingerprint': final['ordered_fingerprint'],
        'nan_criterion_rows_raw': per_nan,
        'nan_policy': 'criterion null/NaN is missing before deduplication; noncriterion RecBole rules unchanged',
        'conflict_policy': 'ratings only; matching NaN counts as the same missing value',
    }
    assert len(frame) - removed_missing - removed_duplicate == len(cleaned)
    assert sum(per_missing.values()) == affected_cells
    return cleaned, stats


class DataCleaningMixin:
    """Apply interaction cleaning before the standard RecBole processing steps."""
    def _data_processing(self):
        """Clean interaction rows before parent dataset processing."""
        original_sizes = getattr(self, 'file_size_list', None)
        self.inter_feat, self.cleaning_statistics = clean_interactions(self.inter_feat, self.config)
        if self.benchmark_filename_list is not None and original_sizes is not None:
            # Keep the original predefined partition boundaries after row removal.
            starts = np.r_[0, np.cumsum(original_sizes)]
            self.file_size_list = [int(((self.inter_feat.index >= a) &
                                       (self.inter_feat.index < b)).sum())
                                   for a, b in zip(starts[:-1], starts[1:])]
        before = len(self.inter_feat)
        super()._data_processing()
        stats = self.cleaning_statistics
        stats['recbole_processing'] = {
            'entry_count_before': before, 'removed_rows': before - len(self.inter_feat),
            'after': interaction_summary(self.inter_feat, stats['identity']['criteria'],
                                         self.uid_field, self.iid_field),
            'settings': {k: self.config[k] for k in (
                'rm_dup_inter', 'val_interval', 'filter_inter_by_user_or_item',
                'user_inter_num_interval', 'item_inter_num_interval')},
        }
        stats['dataset_final'] = stats['recbole_processing']['after']
        self._publish_cleaning_statistics()

    def _remove_duplication(self):
        # RecBole sorts by timestamp before dedup. Global first-record policy
        # has already run and must not be replaced by that timestamp policy.
        """Avoid repeating the configured duplicate resolution."""
        if not self.config.get('deduplicate_interactions', True):
            return super()._remove_duplication()

    def _publish_cleaning_statistics(self):
        """Publish the cleaning counts for the current dataset."""
        from mcreckit.utils.run_status import atomic_write
        stats = self.cleaning_statistics
        stats['dataset'] = self.dataset_name
        run_id = str(self.config.get('time_id') or self.config.get('_checkpoint_run_id') or uuid4().hex)
        path = Path('log/results') / (
            f'run-{quote(run_id, safe="")}-{quote(str(self.dataset_name), safe="")}-data-cleaning.json')
        atomic_write(path, json.dumps(stats, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        self.cleaning_statistics_file = str(path)
        policy = stats['missing_policy']
        text = ('Data cleaning:\n'
                f'  criteria_missing_strategy={policy["strategy"]}; criteria_missing_values={policy["configured_missing_values"]}.\n'
                f'  Removed {stats["removed_missing_criterion_rows"]} entries because one or more criterion ratings were missing.\n'
                f'  Filled {policy["filled_cells"]} criterion cells in {policy["filled_rows"]} entries from the original overall rating.\n'
                f'  Removed {stats["removed_duplicate_rows"]} duplicate entries because (user, item) pairs were duplicated.\n'
                f'  Global cleaned interactions: {stats["final"]["entry_count"]}.\n'
                f'  Other RecBole filtering removed {stats["recbole_processing"]["removed_rows"]} entries.\n'
                f'  Final interactions: {stats["dataset_final"]["entry_count"]}.\n'
                'Missing criterion cells (NaN/null or configured sentinel):\n' +
                '\n'.join(f'  {c}: {n}' for c, n in policy['per_field_affected_cells'].items()))
        print(text)
        self.logger.info(text)
        if policy['filled_cells'] and run_id not in _WARNED_FILL_RUNS:
            self.logger.warning(FILL_OVERALL_WARNING)
            _WARNED_FILL_RUNS.add(run_id)
        self.logger.info('Data cleaning statistics JSON: %s', path)


class CleanedDataset(DataCleaningMixin, Dataset):
    """Apply multi-criteria cleaning to a standard RecBole dataset.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
    """
