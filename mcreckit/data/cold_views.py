"""Construct fold views for warm selection and final evaluation."""

from .coverage import attach_coverage, warm_dataset


def protocol_datasets(config, datasets):
    """Prepare fold views for the configured cold-start protocol.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        datasets (sequence): Dataset partitions in phase order with training first.

    Returns:
        sequence: Dataset views retaining the fold's coverage context.
    """
    from ..config.cold_start import cold_start_policy
    cold_start_policy(config)
    context = attach_coverage(config, datasets)
    threshold = (config.get('threshold') or {}).get(context.overall_field)
    result = list(datasets)
    strategy = config.get('cold_start_strategy', 'warm_only')
    for index, role in ((1, 'valid'), (2, 'test')):
        original = result[index]
        original._cold_coverage_record = context.coverage(original.inter_feat, threshold)
        original._cold_role = role
        original._cold_evaluation_strategy = strategy
        if strategy == 'warm_only':
            result[index] = warm_dataset(original, context)
            result[index]._cold_coverage_record = original._cold_coverage_record
            result[index]._cold_role = role
    return result


def selection_inputs(trainer, train_data, valid_data):
    """Prepare warm validation inputs for a predictor or child trainer.

    Args:
        trainer (Trainer): Trainer holding the model and its selected prediction state.
        train_data (DataLoader): Training batches for the current fold.
        valid_data (DataLoader): Validation batches for selection, when available.

    Returns:
        tuple: Training and validation loaders for model selection.
    """
    from .utils import get_dataloader
    dataset = getattr(train_data, 'dataset', None)
    if dataset is None or not hasattr(dataset, 'field2id_token') or not hasattr(dataset, 'inter_feat'):
        # Lightweight trainer unit doubles are not public Dataset workflows.
        return train_data, valid_data
    from ..config.cold_start import cold_start_policy
    cold_start_policy(trainer.config)
    trainer._cold_checkpoint_prediction = None
    context = getattr(dataset, '_fold_coverage', None)
    if context is None or not context.matches_fit(dataset):
        from .coverage import FoldCoverageContext
        context = FoldCoverageContext.from_dataset(dataset, trainer.config)
        dataset._fold_coverage = context
    trainer.coverage_context = context
    # secondary evaluation applies to actual Dataset runs, including legacy-layout diagnostics.
    # Unit doubles without a FIT Dataset retain their existing trainer contract.
    trainer.restore_cv_best = trainer.config.get('early_stopping_enabled', True)
    if valid_data is None:
        return train_data, valid_data
    threshold = (trainer.config.get('threshold') or {}).get(context.overall_field)
    trainer.cold_coverage['selection'] = getattr(valid_data.dataset, '_cold_coverage_record',
                                                context.coverage(valid_data.dataset.inter_feat, threshold))
    view = warm_dataset(valid_data.dataset, context)
    if view is not valid_data.dataset:
        view._cold_coverage_record = trainer.cold_coverage['selection']
        view._cold_evaluation_strategy = 'warm_only'
        valid_data = get_dataloader(trainer.config, 'evaluation')(
            trainer.config, view, getattr(valid_data, 'sampler', None), shuffle=False)
    # Each child creates its own warm view from the unchanged physical split.
    # A loader may already have sorted its private Dataset; never publish that
    # order (or its filtered membership) back into the parent split references.
    return train_data, valid_data
