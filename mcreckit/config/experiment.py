"""Read global execution settings and derive training and validation policies."""

from pathlib import Path

import yaml


def system_policy():
    """Read the global system settings from system.yaml.

    Returns:
        dict: Parsed execution defaults.

    Raises:
        OSError: The settings file cannot be read.
    """
    path = Path(__file__).resolve().parents[2] / 'config/system.yaml'
    return yaml.safe_load(path.read_text())


def train_policy():
    """Read the training settings from train.yaml.

    Returns:
        dict: Gradient schedule and dataset batch sizes.

    Raises:
        OSError: The settings file cannot be read.
    """
    path = Path(__file__).resolve().parents[2] / 'config/train.yaml'
    return yaml.safe_load(path.read_text())


def gradient_training_policy(document=None):
    """Validate and copy the global gradient policy.

    Args:
        document (dict or None): Parsed policy document. When omitted, use the corresponding
            global file. Default is None.

    Returns:
        dict: Validated gradient settings.

    Raises:
        ValueError: The schedule or early-stopping fields violate the training policy.
    """
    document = train_policy() if document is None else document
    gradient = document['gradient']
    if not isinstance(gradient, dict) or set(gradient) != {'epochs', 'early_stopping'}:
        raise ValueError('invalid gradient training definition')
    early = gradient['early_stopping']
    if (not isinstance(early, dict) or set(early) != {'enabled', 'stopping_step', 'eval_step'}
            or type(early['enabled']) is not bool):
        raise ValueError('early_stopping requires enabled bool, stopping_step and eval_step')
    value = dict(epochs=gradient['epochs'], stopping_step=early['stopping_step'], eval_step=early['eval_step'])
    if (not isinstance(value, dict) or set(value) != {'epochs', 'stopping_step', 'eval_step'}
            or any(type(v) is not int or v <= 0 for v in value.values())):
        raise ValueError('invalid global fixed gradient training policy')
    return dict(value)


def formal_torch_threads(policy=None, document=None):
    """Resolve the fixed PyTorch thread count.

    Args:
        policy (dict or None): Execution settings to check against the fixed four-thread policy.
            Default is None.
        document (dict or None): Parsed policy document. When omitted, use the corresponding
            global file. Default is None.

    Returns:
        int: Number of intra-operation threads.

    Raises:
        ValueError: The count is invalid or conflicts with the supplied policy.
    """
    document = system_policy() if document is None else document
    value = document['runtime']['torch_threads']
    if type(value) is not int or value != 4:
        raise ValueError('formal torch_threads contract requires 4')
    if policy is not None and policy['torch_threads'] != value:
        raise ValueError('execution torch_threads differs from global fixed policy')
    return value


def formal_reproducibility(config=None, document=None):
    """Check that reproducibility is enabled globally and for this run.

    Args:
        config (MCConfig or dict or None): Resolved field names, model options and execution
            settings. Default is None.
        document (dict or None): Parsed policy document. When omitted, use the corresponding
            global file. Default is None.

    Returns:
        bool: True after validation.

    Raises:
        ValueError: Either settings source disables reproducibility.
    """
    document = system_policy() if document is None else document
    if document['reproducibility'] is not True:
        raise ValueError('formal reproducibility must remain true')
    if config is not None and config.get('reproducibility', True) is not True:
        raise ValueError('formal reproducibility cannot be overridden to false')
    return document['reproducibility']


def gradient_schedule_defaults(document, algorithm, dataset):
    """Select the shared training schedule for a model and dataset.

    Args:
        document (dict): Parsed policy document. When omitted, use the corresponding global
            file.
        algorithm (str): Selected model or recipe name.
        dataset (str): Dataset key, itm, opentable or yahoo13.

    Returns:
        dict: Shared gradient settings, or an empty mapping for OMOMany.

    Raises:
        ValueError: The document or batch-size map is invalid.
        KeyError: No batch size exists for the dataset.
    """
    if algorithm == 'OMOMany':
        return {}
    policy = document
    if set(policy) != {'gradient', 'interaction_batch_size'}:
        raise ValueError('unknown global training policy field')
    for unit in ('interaction_batch_size',):
        values = policy[unit]
        if (not isinstance(values, dict) or set(values) != {'itm', 'opentable', 'yahoo13'}
                or any(type(v) is not int or v <= 0 for v in values.values())):
            raise ValueError('invalid global ' + unit)
    shared = dict(gradient_training_policy(document),
                  early_stopping_enabled=policy['gradient']['early_stopping']['enabled'],
                  train_batch_size=policy['interaction_batch_size'][dataset])
    result = {'shared': shared}


    return result


def root_validation_fields(rule):
    """Translate a metric and optimization direction to native validation fields.

    Args:
        rule (dict): Mapping with metric and direction. Use maximize for larger-is-better and
            minimize for error metrics.

    Returns:
        dict: Metric name and a boolean indicating whether larger values win.

    Raises:
        ValueError: The metric, cutoff or direction is invalid or contradictory.
    """
    from recbole.evaluator.register import metric_types, smaller_metrics
    if not isinstance(rule, dict) or set(rule) != {'metric', 'direction'}:
        raise ValueError('root validation requires one complete metric/direction definition')
    metric, direction = rule['metric'], rule['direction']
    if not isinstance(metric, str) or direction not in ('maximize', 'minimize'):
        raise ValueError('invalid root validation metric/direction')
    parts = metric.lower().split('@')
    if (parts[0] not in metric_types or len(parts) > 2
            or (len(parts) == 2 and (not parts[1].isdigit() or int(parts[1]) <= 0))):
        raise ValueError('unknown root validation metric')
    bigger = direction == 'maximize'
    if bigger != (parts[0] not in smaller_metrics):
        raise ValueError('root validation direction conflicts with RecBole metric semantics')
    return {'valid_metric': metric, 'valid_metric_bigger': bigger}


def apply_root_validation(config, rule):
    """Check the derived validation direction and bind the root metric in place.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        rule (dict): Mapping with metric and direction. Use maximize for larger-is-better and
            minimize for error metrics.

    Returns:
        None.

    Raises:
        ValueError: The requested selection rule conflicts with the derived direction.
    """
    fields = root_validation_fields(rule)
    if any(config.get(k) != value for k, value in fields.items()):
        raise ValueError('native root validation conflicts with eval metric/direction owner')
    for key, value in fields.items():
        config[key] = value
