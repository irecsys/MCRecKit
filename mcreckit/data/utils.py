"""Select datasets, samplers and data loaders for a training fold."""

# @Time : 2024/10/24
# @Author : David Wang, Yong Zheng, Qin Ruan

import copy
from logging import getLogger

from recbole.data import KnowledgeBasedDataLoader, FullSortEvalDataLoader, NegSampleEvalDataLoader, TrainDataLoader
from recbole.sampler import RepeatableSampler, KGSampler
from recbole.utils import EvaluatorType, set_color

from mcreckit.data.dataloader.user_rating_dataloader import UserRatingTrainDataLoader
from mcreckit.data.dataloader.general_dataloader import LabeledRankingEvalDataLoader


from mcreckit.sampler import MCSampler
from mcreckit.utils import MCModelType
from recbole.data.utils import create_dataset as recbole_create_dataset, save_split_dataloaders


def create_dataset(config):
    """Choose the dataset implementation required by the model and fields.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.

    Returns:
        Dataset: Initialized dataset for the selected recommendation task.
    """
    model_type = config['MODEL_TYPE']

    if model_type == MCModelType.MULTICRITERIA:
        from .dataset import MultiCriteriaDataset
        return MultiCriteriaDataset(config)

    # Supported pointwise leaf APIs use the ordinary RecBole Dataset, with
    # the same global cleaning as their composite parents. Never reuse an
    # unversioned, already-filtered RecBole pickle to bypass new cleaning.
    import recbole.data.dataset as rb_datasets
    if (getattr(model_type, 'name', None) in ('GENERAL', 'CONTEXT', 'TRADITIONAL', 'DECISIONTREE')
            and not hasattr(rb_datasets, config['model'] + 'Dataset')):
        from .dataset.cleaning import CleanedDataset
        return CleanedDataset(config)
    return recbole_create_dataset(config)


def create_samplers(config, dataset, built_datasets):
    """Build history-aware samplers for the three phases of a fold.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        dataset (Dataset): Initialized interaction dataset with shared ID mappings.
        built_datasets (sequence): Fold datasets in training, validation and test order.

    Returns:
        tuple: Training, validation and test samplers, with None for unused samplers.
    """
    phases = ['train', 'valid', 'test']
    train_neg_sample_args = config['train_neg_sample_args']  # for rating data: {'strategy': 'none'}

    # Labeled ranking needs histories even when no negatives are drawn.
    eval_neg_sample_args = config['eval_neg_sample_args']

    # Rating evaluation can leave the evaluation samplers unset.
    sampler = None
    train_sampler, valid_sampler, test_sampler = None, None, None

    # create training sampler
    if train_neg_sample_args['strategy'] != 'none':
        if not config['repeatable']:
            sampler = MCSampler(phases, built_datasets, train_neg_sample_args['distribution'])
        else:
            sampler = RepeatableSampler(phases, dataset, train_neg_sample_args['distribution'])
        train_sampler = sampler.set_phase('train')

    # create evaluation sampler
    if eval_neg_sample_args['strategy'] != 'none':
        if sampler is None:
            if not config['repeatable']:
                sampler = MCSampler(phases, built_datasets, eval_neg_sample_args['distribution'])
            else:
                sampler = RepeatableSampler(phases, dataset, eval_neg_sample_args['distribution'])
        else:
            sampler.set_distribution(eval_neg_sample_args['distribution'])
        valid_sampler = sampler.set_phase(
            'valid')  # Training and validation history.
        test_sampler = sampler.set_phase(
            'test')  # Cumulative history across the three splits.

    # for ranking evaluation
    elif config['eval_type'] == EvaluatorType.RANKING:
        sampler = MCSampler(phases, built_datasets, eval_neg_sample_args['distribution'],
                            neg_sampling=config['neg_sampling'])
        valid_sampler = sampler.set_phase('valid')
        test_sampler = sampler.set_phase('test')

    return train_sampler, valid_sampler, test_sampler


def data_preparation(config, dataset, split_data, use_criteria_model=False, save=False):
    """Construct phase loaders for a single dataset split.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        dataset (Dataset): Initialized interaction dataset with shared ID mappings.
        split_data (sequence): Single fold of training, validation and test datasets.
        use_criteria_model (bool): Compatibility flag. Loader selection uses the resolved model
            type. Default is False.
        save (bool): Request persistence of the prepared loaders. Default is False.

    Returns:
        tuple: Training, validation and test loaders.
    """
    model_type = config['MODEL_TYPE']
    config = copy.deepcopy(config)

    built_datasets = copy.deepcopy(split_data)
    physical_datasets = list(built_datasets)
    from .cold_views import protocol_datasets
    built_datasets = protocol_datasets(config, built_datasets)

    logger = getLogger()

    train_dataset, valid_dataset, test_dataset = built_datasets

    # Preserve the existing physical-split history contract. For FIT-warm
    # users/items its intersection is exactly the same as filtered histories.
    train_sampler, valid_sampler, test_sampler = create_samplers(config, dataset, physical_datasets)

    if model_type != MCModelType.KNOWLEDGE:
        train_data = get_dataloader(config, 'train')(config, train_dataset, train_sampler, shuffle=True)
    else:
        kg_sampler = KGSampler(dataset, config['train_neg_sample_args']['distribution'])
        train_data = get_dataloader(config, 'train')(config, train_dataset, train_sampler, kg_sampler, shuffle=True)

    valid_data = get_dataloader(config, 'evaluation')(config, valid_dataset, valid_sampler, shuffle=False)
    test_data = get_dataloader(config, 'evaluation')(config, test_dataset, test_sampler, shuffle=False)

    logger.info(
        set_color('[Training]: ', 'pink') + set_color('train_batch_size', 'cyan') + ' = ' +
        set_color(f'[{config["train_batch_size"]}]', 'yellow') + set_color(' negative sampling', 'cyan') + ': ' +
        set_color(f'[{config["neg_sampling"]}]', 'yellow')
    )
    logger.info(
        set_color('[Evaluation]: ', 'pink') + set_color('eval_batch_size', 'cyan') + ' = ' +
        set_color(f'[{config["eval_batch_size"]}]', 'yellow') + set_color(' eval_args', 'cyan') + ': ' +
        set_color(f'[{config["eval_args"]}]', 'yellow')
    )
    if save:
        save_split_dataloaders(config, dataloaders=(train_data, valid_data, test_data))

    return train_data, valid_data, test_data


def _full_sort_loader(config, dataset, sampler, shuffle=False):
    """Honor designated validation targets without changing full-sort test labels.

    Args:
        config (MCConfig or dict): Resolved ranking settings.
        dataset (Dataset): Validation or test interactions for one fold.
        sampler (Sampler): Phase-specific user histories.
        shuffle (bool): Request shuffling. Default is False.

    Returns:
        FullSortEvalDataLoader: A loader that uses validation targets when present.

    Raises:
        ValueError: A nonempty validation set has no eligible ranking users.
    """
    loader = (LabeledRankingEvalDataLoader if hasattr(dataset, '_topn_validation_items')
              else FullSortEvalDataLoader)
    return loader(config, dataset, sampler, shuffle=shuffle)


def get_dataloader(config, phase):
    """Select the loader class for a task and execution phase.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        phase (str): Training uses train. Other phases select an evaluation loader.

    Returns:
        callable or None: Loader constructor for a recognized combination, otherwise None.
    """


    model_type = config['MODEL_TYPE']
    if phase == 'train':
        if config['model'] == 'AE' or (config['model'] == 'CriteriaRP' and config.get('GENERAL_MODEL') == 'AE'):
            return UserRatingTrainDataLoader
        if model_type != MCModelType.KNOWLEDGE:
            return TrainDataLoader
        else:
            return KnowledgeBasedDataLoader
    else:  # for evaluation and testing phases based on config['eval_neg_sample_args']['strategy']
        eval_strategy = config['eval_neg_sample_args']['strategy']
        if config['eval_args']['mode'] == 'labeled' and config['eval_type'] == EvaluatorType.RANKING:
            return LabeledRankingEvalDataLoader
        elif eval_strategy in {'none', 'by'} and config['eval_type'] == EvaluatorType.VALUE:


            return NegSampleEvalDataLoader
        elif eval_strategy == 'full':
            if config['eval_args'].get('split', {}).get('valid_strategy', 'ratio') != 'ratio':
                return _full_sort_loader
            return FullSortEvalDataLoader
