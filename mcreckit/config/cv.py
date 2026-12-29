"""Identify splits that allow checkpoint selection and validate their ratios."""

import math
from numbers import Integral, Real

import numpy as np


LOO_PROTOCOLS = {
    'positive_loo': 'userwise-positive-loo-v1',
    'rating_loo': 'userwise-rating-loo-v1',
    'positive_plus_rating': 'userwise-positive-plus-rating-v1',
}
SPLIT_OPTIONS = ('seed', 'valid_strategy', 'loo_cold_policy')


def uses_inner_validation(config):
    """Detect a CV split with a separate inner validation set.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.

    Returns:
        bool: True for inner_valid CV without benchmark files.
    """
    split = (config.get('eval_args') or {}).get('split') or {}
    return (next(iter(split), None) == 'CV'
            and not config.get('benchmark_filename')
            and config.get('cv_protocol', 'inner_valid') == 'inner_valid')


def _validate_split_options(config, split):
    """Reject incompatible split controls before constructing a dataset.

    Args:
        config (MCConfig or dict): Native configuration with protocol and relevance fields.
        split (dict): Resolved split mapping, including any optional V2 controls.

    Returns:
        None.

    Raises:
        ValueError: A seed, strategy, policy or threshold is invalid for this split.
    """
    is_cv = next(iter(split), None) == 'CV' and not config.get('benchmark_filename')
    if 'seed' in split:
        seed = split['seed']
        # The outer splitter can retry with the next two seeds.
        if (not is_cv or isinstance(seed, bool) or not isinstance(seed, Integral)
                or not 0 <= seed <= 2**32 - 3):
            raise ValueError(f'run.split.seed={seed!r} requires CV and an integer in [0, 4294967293]')

    strategy = split.get('valid_strategy', 'ratio')
    if strategy not in ('ratio', *LOO_PROTOCOLS):
        raise ValueError(f'run.split.valid_strategy={strategy!r} must be one of '
                         'ratio, positive_loo, rating_loo, positive_plus_rating')
    if 'valid_strategy' in split and not uses_inner_validation(config):
        raise ValueError(f'run.split.valid_strategy={strategy!r} requires run.split.type=cv '
                         'and run.split.protocol=inner_valid without benchmark files')
    if strategy == 'ratio':
        if 'loo_cold_policy' in split:
            raise ValueError(f"run.split.loo_cold_policy={split['loo_cold_policy']!r} is not allowed "
                             "with run.split.valid_strategy=ratio. Omit run.split.loo_cold_policy.")
        return

    if strategy == 'positive_loo':
        policy = split.get('loo_cold_policy', 'keep')
        if policy not in ('keep', 'redraw'):
            raise ValueError(f'run.split.loo_cold_policy={policy!r} must be keep or redraw '
                             'for run.split.valid_strategy=positive_loo')
    elif split.get('loo_cold_policy') != 'redraw':
        value = repr(split['loo_cold_policy']) if 'loo_cold_policy' in split else '<missing>'
        raise ValueError(f'run.split.loo_cold_policy={value} is invalid for '
                         f'run.split.valid_strategy={strategy}. Set it explicitly to redraw.')

    field = config.get('RATING_FIELD', 'rating')
    thresholds = config.get('threshold')
    value = thresholds.get(field) if isinstance(thresholds, dict) else None
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f'data.threshold.{field}={value!r} must be a finite number '
                         f'for run.split.valid_strategy={strategy}')


def validate_cv_protocol(config):
    """Check the cross-validation protocol, split seed and inner sampling policy.

    The optional split seed controls partitioning independently of model training.
    The default ``ratio`` samples a fraction per user and forbids a cold policy.
    Leave-one-out validation requires an overall relevance threshold.
    ``positive_loo`` accepts ``keep`` (default) or ``redraw``. Both ``rating_loo`` and
    ``positive_plus_rating`` require explicit ``redraw``. In the latter, the first
    positive is the ranking target and both draws supply rating validation.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.

    Returns:
        None.

    Raises:
        ValueError: The protocol, fraction, seed, strategy, threshold or cold policy is invalid
            for this split.
    """
    split = (config.get('eval_args') or {}).get('split') or {}
    _validate_split_options(config, split)
    if next(iter(split), None) != 'CV' or config.get('benchmark_filename'):
        return
    if config.get('cv_protocol', 'inner_valid') not in ('inner_valid', 'legacy'):
        raise ValueError('cv_protocol must be inner_valid or legacy')
    if uses_inner_validation(config):
        ratio = config.get('cv_valid_ratio', 0.10)
        if (isinstance(ratio, bool) or not isinstance(ratio, Real)
                or not math.isfinite(ratio) or not 0 < ratio < 1):
            raise ValueError('cv_valid_ratio must be a finite number strictly between 0 and 1')


def is_holdout(config):
    """Identify a ratio split without predefined benchmark files.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.

    Returns:
        bool: True for a non-benchmark RS split.
    """
    split = (config.get('eval_args') or {}).get('split') or {}
    return next(iter(split), None) == 'RS' and not config.get('benchmark_filename')


def validate_training_protocol(config):
    """Require separate training, validation and test partitions for hold-out training.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.

    Returns:
        None.

    Raises:
        ValueError: The RS list lacks exactly three positive finite weights.
    """
    if is_holdout(config):
        ratio = config['eval_args']['split']['RS']
        if (not isinstance(ratio, list) or len(ratio) != 3
                or any(isinstance(v, bool) or not isinstance(v, (int, float))
                       or not np.isfinite(v) or v <= 0 for v in ratio)):
            raise ValueError('MCRecKit formal hold-out requires three positive train/validation/test '
                             'RS ratios, e.g. RS: [0.8, 0.1, 0.1]; two-way RS is unsupported '
                             'for model training. See MIGRATION.md.')


def uses_best_selection(config):
    """Check whether early stopping can select a validation snapshot.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.

    Returns:
        bool: True for enabled selection with an inner or hold-out validation set.
    """
    from mcreckit.config.cv import uses_inner_validation
    return (config.get('early_stopping_enabled', True)
            and (uses_inner_validation(config) or is_holdout(config)))
