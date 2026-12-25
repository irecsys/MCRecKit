"""Identify splits that allow checkpoint selection and validate their ratios."""

import math
from numbers import Real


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


def validate_cv_protocol(config):
    """Check the active cross-validation protocol and inner split fraction.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.

    Returns:
        None.

    Raises:
        ValueError: CV uses an unknown protocol or a nonfinite fraction outside the open unit
            interval.
    """
    split = (config.get('eval_args') or {}).get('split') or {}
    if next(iter(split), None) != 'CV' or config.get('benchmark_filename'):
        return
    if config.get('cv_protocol', 'inner_valid') not in ('inner_valid', 'legacy'):
        raise ValueError('cv_protocol must be inner_valid or legacy')
    if uses_inner_validation(config):
        ratio = config.get('cv_valid_ratio', 0.10)
        if (isinstance(ratio, bool) or not isinstance(ratio, Real)
                or not math.isfinite(ratio) or not 0 < ratio < 1):
            raise ValueError('cv_valid_ratio must be a finite number strictly between 0 and 1')

import numpy as np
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
