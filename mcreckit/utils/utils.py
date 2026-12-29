"""Look up activations, recommenders and trainers by name."""

# @Time : 2024/10/24
# @Author : Yong Zheng


import importlib


from recbole.utils.utils import get_model as recbole_get_model
from sklearn.feature_selection import mutual_info_classif
from mcreckit.utils import MCModelType


def get_activation(name='linear'):
    """Construct a rating output transformation by name.

    Args:
        name (str): Activation name, one of linear, identity, relu, leakyrelu, sigmoid or
            softmax. None selects linear. Default is 'linear'.

    Returns:
        torch.nn.Module: Requested activation, using dimension one for softmax.

    Raises:
        ValueError: The activation name is unknown.
    """
    from torch import nn
    options = {'linear': nn.Identity, 'identity': nn.Identity, 'relu': nn.ReLU,
               'leakyrelu': nn.LeakyReLU, 'sigmoid': nn.Sigmoid,
               'softmax': lambda: nn.Softmax(dim=1)}
    key = 'linear' if name is None else str(name).lower()
    if key not in options:
        raise ValueError(f'Unsupported output activation {name}')
    return options[key]()


def get_criteria_activations(config, default='linear'):
    """Read the criterion output activation, falling back to the root settings.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        default (str): Fallback activation from the names supported by get_activation. Default
            is 'linear'.

    Returns:
        torch.nn.Module: Configured rating activation.

    Raises:
        ValueError: The activation name is unknown.
    """
    return (get_activation((config.get('criteria_model') or config).get('output_activation', default)))


def get_overall_activations(config, default='linear'):
    """Read the overall output activation, falling back to the root settings.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        default (str): Fallback activation from the names supported by get_activation. Default
            is 'linear'.

    Returns:
        torch.nn.Module: Configured rating activation.

    Raises:
        ValueError: The activation name is unknown.
    """
    return get_activation((config.get('overall_model') or config).get('output_activation', default))


def get_model(model_name):
    """Resolve a model class locally and fall back to RecBole lookup.

    Args:
        model_name (str): Recommender class name.

    Returns:
        type: Recommender class for the supplied name.

    Raises:
        ValueError: A corresponding model cannot be resolved.
    """
    if model_name == 'AE':
        from mcreckit.model.general_recommender.ae import AE
        return AE
    model_file_name = model_name.lower()
    module_path = 'mcreckit.model.multi_criteria_recommender.' + model_file_name
    if importlib.util.find_spec(module_path):
        module = importlib.import_module(module_path)
        if not hasattr(module, model_name):
            raise ValueError(f'Unknown model {model_name} in {module_path}')
        return getattr(module, model_name)
    return recbole_get_model(model_name)


def get_trainer(model_type, model_name):
    """Select a named trainer or the fallback for a model family.

    Args:
        model_type (MCModelType): Family used when no model-specific trainer is defined.
        model_name (str): Recommender class name.

    Returns:
        type: Trainer class appropriate for the recommender.
    """
    try:
        if model_name == 'MONeuMF':
            model_name = 'JointRP'
        return getattr(importlib.import_module('mcreckit.trainer'), model_name + 'Trainer')
    except AttributeError:
        if model_type == MCModelType.KNOWLEDGE:
            return getattr(importlib.import_module('recbole.trainer'), 'KGTrainer')
        elif model_type == MCModelType.TRADITIONAL:
            return getattr(importlib.import_module('recbole.trainer'), 'TraditionalTrainer')
        elif model_type == MCModelType.MULTICRITERIA:
            # add new MultiCriteriaTrainer
            return getattr(importlib.import_module('mcreckit.trainer'), 'MultiCriteriaTrainer')
        else:
            return getattr(importlib.import_module('mcreckit.trainer'), 'Trainer')


def read_yaml(yaml_file):
    """Resolve a V2 hybrid run and separate ensemble weights and child models.

    Args:
        yaml_file (str or Path): V2 run file referring to a hybrid recipe.

    Returns:
        tuple: Remaining settings, ranking weights and child definitions.

    Raises:
        KeyError: A required ensemble key is absent.
    """
    from mcreckit.config.v2 import resolve
    root = resolve(yaml_file).native.copy()
    return root, root.pop("ranking_weight"), root.pop("sub_models")


def set_information_gain_order(dataset, config):
    """Order criterion labels using mutual information with the target.

    Args:
        dataset (Dataset): Initialized interaction dataset with shared ID mappings.
        config (MCConfig or dict): Resolved field names, model options and execution settings.

    Returns:
        list: Ordered field names.
    """

    label_mutual_score = {}
    if config['LABEL_FIELD']:
        rating_label = config['LABEL_FIELD']
    else:
        rating_label = config['RATING_FIELD']

    feature = dataset[config['MULTI_LABEL_FIELD']]
    target = dataset[rating_label]

    # calculate mutual information
    feature_score = mutual_info_classif(feature, target)

    # assign to dictionary
    for label, score in zip(config['MULTI_LABEL_FIELD'], feature_score):
        label_mutual_score[label] = score

    label_mutual_score = dict(sorted(label_mutual_score.items(), key=lambda item: item[1], reverse=True))

    return list(label_mutual_score.keys())
