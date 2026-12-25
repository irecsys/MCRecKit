"""Classify native configuration keys by the component that consumes them."""

from mcreckit.utils.argument_list import dataset_arguments, general_arguments
TRAINER = set('epochs train_batch_size learner learning_rate neg_sampling eval_step '
              'stopping_step early_stopping_enabled clip_grad_norm weight_decay loss_decimal_place '
              'train_neg_sample_args adam_eps adam_betas amsgrad valid_prediction'.split())
EVALUATION = set('eval_args repeatable eval_type cv_protocol cv_valid_ratio metrics topk '
                 'valid_metric valid_metric_bigger eval_batch_size metric_decimal_place '
                 'eval_neg_sample_args cold_start_strategy _cold_start_contract seed reproducibility'.split())
DATA = set(dataset_arguments) | set('dataset data_path criteria_missing_strategy '
                                    'criteria_missing_values deduplicate_interactions'.split())
SYSTEM = (set(general_arguments) - DATA - EVALUATION) | set(
    'use_tensorboard save_pth state log_wandb wandb_project worker num_workers'.split())
def group(key):
    """Identify which part of the configuration owns a native key.

    Args:
        key (str): Native setting name.

    Returns:
        str: One of model, trainer, evaluation, data or system.
    """
    if key in TRAINER:
        return 'trainer'
    if key in EVALUATION:
        return 'evaluation'
    if key in DATA:
        return 'data'
    if key in SYSTEM or key.startswith('_checkpoint'):
        return 'system'
    return 'model'
