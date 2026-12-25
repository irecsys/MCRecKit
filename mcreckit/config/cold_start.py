"""Validate cold-start selection and evaluation policies."""

STRATEGIES = ('warm_only', 'mean_fallback')
CONTRACT_VERSION = 1


def cold_start_policy(config):
    """Resolve warm selection and the final evaluation strategy.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.

    Returns:
        dict: Contract version and strategies for selection and evaluation.

    Raises:
        ValueError: The strategy is unknown or combines mean fallback with overall imputation.
    """
    strategy = config.get('cold_start_strategy', 'warm_only')
    if type(strategy) is not str or strategy not in STRATEGIES:
        raise ValueError('cold_start_strategy must be warm_only or mean_fallback')
    if config.get('criteria_missing_strategy', 'drop_interaction') == 'fill_overall' and strategy == 'mean_fallback':
        raise ValueError(
            'Unsupported combination: fill_overall + mean_fallback. fill_overall is target-derived '
            'criterion imputation; mean_fallback requires FIT original-observed per-dimension '
            'statistics, but the cleaned FIT has no per-cell original-observation provenance. '
            'Use drop_interaction + mean_fallback or fill_overall + warm_only.')
    return {'contract_version': CONTRACT_VERSION, 'selection_strategy': 'warm_only',
            'evaluation_strategy': strategy}


def validate_checkpoint_cold_policy(checkpoint, config):
    """Check that a saved selection used only warm validation rows.

    Args:
        checkpoint (dict): Saved state including its configuration snapshot.
        config (MCConfig or dict): Resolved field names, model options and execution settings.

    Returns:
        None.

    Raises:
        ValueError: The active contract requires warm selection and its provenance is absent or
            incompatible.
    """
    if config.get('_cold_start_contract') is None:
        return
    source = checkpoint.get('config_snapshot', checkpoint.get('legacy_config'))
    source = getattr(source, 'final_config_dict', source)
    actual = source.get('_cold_start_contract') if isinstance(source, dict) else None
    if not isinstance(actual, dict) or actual.get('contract_version') != CONTRACT_VERSION or actual.get('selection_strategy') != 'warm_only':
        raise ValueError('Checkpoint lacks provable warm_only selection provenance for cold-start secondary evaluation')
