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


def gradient_schedule_defaults(document, algorithm, dataset, datasets=None):
    """Select the shared training schedule for a model and dataset.

    Args:
        document (dict): Parsed train.yaml with interaction batch sizes and, for IndAE,
            a separate mapping of user batch sizes.
        algorithm (str): Selected model or recipe name.
        dataset (str): Selected key in data.yaml.
        datasets (collection of str or None): Keys declared in the active data.yaml.
            Defaults to the keys in the source tree's data.yaml.

    Returns:
        dict: Shared gradient settings and, for IndAE, a user batch size
            for the criterion stage. OMOMany returns an empty mapping.

    Raises:
        ValueError: The document or batch-size map is invalid.
    """
    if datasets is None:
        path = Path(__file__).resolve().parents[2] / 'config/data.yaml'
        datasets = yaml.safe_load(path.read_text())['datasets']
    policy = document
    if not isinstance(policy, dict) or set(policy) - {
            'gradient', 'interaction_batch_size', 'ae_user_batch_size'}:
        raise ValueError('unknown global training policy field')
    for unit, count in (('interaction_batch_size', 'rows'),
                        ('ae_user_batch_size', 'users with observations')):
        values = policy.get(unit, {})
        if not isinstance(values, dict):
            raise ValueError(f'train.{unit} must map dataset names to positive integers in train.yaml')
        for key, size in values.items():
            if key not in datasets:
                raise ValueError(f'train.{unit}.{key} refers to an unknown dataset. '
                                 f'Define datasets.{key} in data.yaml first.')
            if type(size) is not int or size <= 0:
                raise ValueError(f'train.{unit}.{key} must be a positive integer')
        if dataset not in values and (unit == 'interaction_batch_size' or algorithm == 'CombRP_Ind_AE'):
            path = f'train.{unit}.{dataset}'
            raise ValueError(
                f'Missing {path}. Set {unit}.{dataset} in train.yaml or use '
                f'"{path}: <positive integer>" under overrides in the run file. '
                f'Divide the number of fold 0 FIT {count} by 10 and choose the nearest '
                'power of two by absolute distance.'
            )
    if algorithm == 'OMOMany':
        return {}
    if 'gradient' not in policy:
        raise ValueError('Missing gradient in train.yaml')
    shared = dict(gradient_training_policy(document),
                  early_stopping_enabled=policy['gradient']['early_stopping']['enabled'],
                  train_batch_size=policy['interaction_batch_size'][dataset])
    result = {'shared': shared}
    if algorithm == 'CombRP_Ind_AE':
        result['criteria_model'] = {'train_batch_size': policy['ae_user_batch_size'][dataset]}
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
