"""Define the missing-value policy shared by cleaning and checkpoint validation."""

import math
from numbers import Real, Integral


def criteria_missing_policy(config, require_explicit=False):
    """Resolve the row policy and normalize finite missing-value sentinels.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        require_explicit (bool): Require both the strategy and numeric sentinel list to be
            present. Default is False.

    Returns:
        dict: Versioned strategy, deduplicated sentinel list and null handling.

    Raises:
        ValueError: Required fields are absent or the strategy or sentinel list is invalid.
    """
    if require_explicit and any(key not in config for key in
                                ('criteria_missing_strategy', 'criteria_missing_values')):
        raise ValueError('Checkpoint has no criteria missing policy identity; '
                         'historical preprocessing cannot be assumed compatible')
    strategy = config.get('criteria_missing_strategy', 'drop_interaction')
    if type(strategy) is not str or strategy not in ('drop_interaction', 'fill_overall'):
        raise ValueError('criteria_missing_strategy must be drop_interaction or fill_overall')
    values = config.get('criteria_missing_values', [])
    if not isinstance(values, (list, tuple)):
        raise ValueError('criteria_missing_values must be a list/tuple of finite numeric sentinels')
    normalized = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError('criteria_missing_values must contain finite numeric sentinels, not bool/text/NaN')
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError('criteria_missing_values must be finite; NaN/null is already naturally missing')
        value = int(value) if isinstance(value, Integral) or value == int(value) else float(value)
        if value not in normalized:
            normalized.append(value)
    return {'schema_version': 1, 'criteria_missing_strategy': strategy,
            'criteria_missing_values': normalized, 'missing_includes_null_nan': True}


def validate_checkpoint_missing_policy(checkpoint, config):
    """Compare saved cleaning policy and field order before restoring state.

    Args:
        checkpoint (dict): Saved state including its configuration snapshot.
        config (MCConfig or dict): Resolved field names, model options and execution settings.

    Returns:
        None.

    Raises:
        ValueError: A multi-criteria checkpoint lacks matching preprocessing information.
    """
    if not config.get('MULTI_LABEL_FIELD'):
        return
    source = checkpoint.get('config_snapshot', checkpoint.get('legacy_config'))
    source = getattr(source, 'final_config_dict', source)
    if not isinstance(source, dict):
        raise ValueError('Checkpoint has no criteria missing policy identity')
    expected = criteria_missing_policy(config)
    actual = criteria_missing_policy(source, require_explicit=True)
    if expected != actual or list(config['MULTI_LABEL_FIELD']) != list(source.get('MULTI_LABEL_FIELD') or []):
        raise ValueError('Checkpoint criteria missing policy mismatch; restore/resume cannot cross data protocols')
