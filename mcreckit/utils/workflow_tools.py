# @Time   : 2022/01/19
# @Author : David Wang

"""Coordinate training, evaluation and result reporting across folds."""

import copy
import shutil
import time
import gc
import json
import math
import os
from logging import getLogger
from contextlib import contextmanager
from numbers import Real

import numpy as np
import torch

from multiprocessing import Pool

from recbole.utils import EvaluatorType
from recbole.utils import init_seed
from mcreckit.data.dataloader.general_dataloader import LabeledRankingEvalDataLoader
from mcreckit.data.utils import data_preparation
from mcreckit.utils import MCModelType, get_model, get_trainer
from mcreckit.utils.logger import (init_logger, warn_criteria_parallel_disabled,
                                  fold_log_directory, fold_logging)
from mcreckit.utils.checkpoint import checkpoint_run_id
from mcreckit.config.cv import validate_training_protocol


class EvaluationFailure(ValueError):
    """Add fold or stage context to an unusable evaluation."""


def validate_metrics(result):
    """Check a nonempty nested result for numeric values, allowing NaN only for AUC.

    Args:
        result (dict): Metric mapping, optionally nested by output.

    Returns:
        dict: Original validated mapping.

    Raises:
        EvaluationFailure: A metric is missing, nonnumeric or unexpectedly nonfinite.
    """
    if not isinstance(result, dict) or not result:
        raise EvaluationFailure('missing or empty evaluation metrics')
    for key, value in result.items():
        if isinstance(value, dict):
            validate_metrics(value)
        elif key.lower() == 'auc' and isinstance(value, Real) and math.isnan(value):
            continue
        elif isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise EvaluationFailure(f'invalid evaluation metric {key}: {value!r}')
    return result


@contextmanager
def fold_context(config, fold, stage):
    """Attach configuration, fold and stage information to failures.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        fold (int): Zero-based fold index.
        stage (str): Name of the operation used in error messages.

    Returns:
        ContextManager: Scope around one workflow stage.

    Raises:
        EvaluationFailure: The enclosed operation raises an exception.
    """
    try:
        yield
    except Exception as error:
        raise EvaluationFailure(
            f'config={config.get("config_file_list", config.get("model"))}, '
            f'protocol={config.get("cv_protocol", "inner_valid")}, '
            f'fold={fold}, stage={stage}: {error}') from error


def require_evaluation_loader(valid, test):
    # Empty test is a protocol placeholder in legacy CV/two-way splits.
    """Require evaluable users in the test split or the validation fallback.

    Args:
        valid (DataLoader): Evaluation loader for the corresponding split.
        test (DataLoader): Evaluation loader for the corresponding split.

    Returns:
        None.

    Raises:
        EvaluationFailure: The selected evaluation loader is empty.
    """
    target = test if test.dataset.inter_num > 0 else valid
    if not target or target.dataset.inter_num == 0:
        raise EvaluationFailure('required evaluation split is empty or has no evaluable users')


def process_run(args):
    """Train and evaluate one fold under its own logging context.

    Args:
        args (dict): Fold configuration, loaders, logger, fold identifier and execution options.

    Returns:
        tuple: Training output, evaluation metrics, selected epochs and criterion metrics with
            an attached criterion report.

    Raises:
        EvaluationFailure: A training or evaluation step fails.
    """
    config = args['config']
    directory = args.get('fold_log_dir') or fold_log_directory(args['logger'], checkpoint_run_id(config))
    with fold_logging(config, args['fold_id'], directory):
        with fold_context(config, args['fold_id'], 'training/evaluation'):
            require_evaluation_loader(args['valid_data_loader'], args['test_data_loader'])
            return _process_run(args)


def _process_run(args):
    """Initialize a fold predictor, fit it and collect final metrics."""

    config = args['config']
    train_data_loader = args['train_data_loader']
    valid_data_loader = args['valid_data_loader']
    test_data_loader = args['test_data_loader']
    dataset = args['dataset']
    fold_id = args['fold_id']
    logger = args['logger']
    # The parent announces once before CV workers start, including with spawn.
    if args.get('criteria_parallel_disabled_notice_logged'):
        logger._mcreckit_criteria_parallel_disabled_warned = True
    saved = args['saved']
    load_best_model = args['load_best_model']

    # get model
    init_seed(config['seed'], True)
    model = get_model(config['model'])(config, train_data_loader.dataset).to(config['device'])

    # get trainer
    if config['MODEL_TYPE'] == MCModelType.MULTICRITERIA:
        trainer_obj = get_trainer(config['MODEL_TYPE'], config['model']) \
            (config, model,
             built_datasets=[train_data_loader.dataset, valid_data_loader.dataset, test_data_loader.dataset],
             fold_id=fold_id)
    else:
        trainer_obj = get_trainer(config['MODEL_TYPE'], config['model']) \
            (config, model,
             built_datasets=[train_data_loader.dataset, valid_data_loader.dataset, test_data_loader.dataset],
             fold_id=fold_id)

    # run model training
    logger.info(f'Start training process for fold #{fold_id} ...')
    train_valid_data_loader = copy.deepcopy(valid_data_loader)
    training_results = trainer_obj.fit(train_data_loader, train_valid_data_loader, saved=saved, show_progress=False,
                                       verbose=False)

    # Evaluate the test split or use validation when the fold has no test loader.
    test_result = None
    best_epoch_id = 0
    criteria_results = None
    if test_data_loader or isinstance(training_results, dict):

        # check if new data loaders are needed
        # For CombRP model where underlying model evaluation metric has different type than overall evaluation metrics
        eval_strategy = config['eval_neg_sample_args']['strategy']
        if eval_strategy == 'none' and config['eval_type'] == EvaluatorType.RANKING and \
                not isinstance(valid_data_loader, LabeledRankingEvalDataLoader):
            # create data loader
            train_data_loader, valid_data_loader, test_data_loader = \
                data_preparation(config, dataset=dataset, split_data=args['split_data_list'],
                                 use_criteria_model=False)

        if test_data_loader:
            eval_output = trainer_obj.evaluate(test_data_loader, load_best_model=load_best_model,
                                               show_progress=False)
            if eval_output is None:
                raise EvaluationFailure('test evaluate() returned no result')
            test_result, best_epoch_id = eval_output

        elif isinstance(training_results, dict):
            eval_output = trainer_obj.evaluate(valid_data_loader, load_best_model=load_best_model,
                                               show_progress=False)
            if eval_output is None:
                raise EvaluationFailure('validation evaluate() returned no result')
            test_result, best_epoch_id = eval_output

        try:
            criteria_results = trainer_obj.criteria_results
        except AttributeError:
            criteria_results = None

    from mcreckit.criterion_metrics import emit_test_report, _FoldTrainingResult
    criterion_report = emit_test_report(trainer_obj, *args.get('criterion_test_domain', (None, None)))

    torch.cuda.empty_cache()
    del model, trainer_obj
    gc.collect()

    return _FoldTrainingResult((training_results, test_result, best_epoch_id, criteria_results), criterion_report)


def run_model_training_parallel(dataset, config, logger, saved=True, load_best_model=True, progress=None):
    """Train CV folds in worker processes and collect their results.

    Args:
        dataset (Dataset): Initialized interaction dataset with shared ID mappings.
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        logger (logging.Logger): Destination for run messages.
        saved (bool): Allow checkpoint writes during fitting. Default is True.
        load_best_model (bool): Request restoration of the selected weights before evaluation.
            Default is True.
        progress (Callable or None): Callback receiving completed and total fold counts. Default
            is None.

    Returns:
        tuple: Fold results and criterion evaluation results.

    Raises:
        EvaluationFailure: A fold lacks a usable evaluation.
    """
    checkpoint_run_id(config)  # Set once in the parent before any fold copies/spawn.
    validate_training_protocol(config)


    built_data_list = dataset.build()
    if not isinstance(built_data_list[0], list) and len(built_data_list) == 3:
        built_data_list = [built_data_list]
    from mcreckit.criterion_metrics import test_rows
    criterion_domains = [test_rows(parts, config) for parts in built_data_list]

    if progress:
        progress(0, len(built_data_list))

    # use eval_data as test_data for hybrid model if there is no test data
    save_training_result = True
    if config['sub_models'] and built_data_list[0][2].inter_num == 0:
        save_training_result = False
        for i in range(len(built_data_list)):
            # assign validation data to testing data
            built_data_list[i][2] = built_data_list[i][1]

    # prepare data
    def parallel_criteria(value):
        """Detect parallel criterion fitting requests in nested configuration values."""
        if isinstance(value, dict):
            return (value.get('model') == 'CriteriaRP' and bool(value.get('parallel'))) or any(
                parallel_criteria(child) for child in value.values())
        if isinstance(value, (list, tuple)):
            return any(parallel_criteria(child) for child in value)
        return False

    # Emit in the parent so parallel folds cannot duplicate the warning. No
    # configuration, scheduling, training or RNG state is changed.
    if parallel_criteria(getattr(config, 'final_config_dict', config)):
        warn_criteria_parallel_disabled(logger)
    args = {'config': copy.deepcopy(config),
            'fold_log_dir': fold_log_directory(logger, checkpoint_run_id(config)),
            'criteria_parallel_disabled_notice_logged': getattr(logger, '_mcreckit_criteria_parallel_disabled_warned', False)}
    args_list = []
    fold_id = 0
    for train_data, valid_data, test_data in built_data_list:
        # create data loader for training and evaluation
        with fold_context(config, fold_id, 'data preparation'):
            train_data_loader, valid_data_loader, test_data_loader = \
                data_preparation(config, dataset=dataset, split_data=[train_data, valid_data, test_data],
                                 use_criteria_model=True)


        args['train_data_loader'] = train_data_loader
        args['valid_data_loader'] = valid_data_loader
        args['test_data_loader'] = test_data_loader
        args['split_data_list'] = [train_data, valid_data, test_data]
        args['criterion_test_domain'] = criterion_domains[fold_id]
        args['dataset'] = dataset
        args['fold_id'] = fold_id
        args['logger'] = logger
        args['saved'] = saved
        args['load_best_model'] = load_best_model

        args_list.append(copy.deepcopy(args))
        fold_id += 1

    # build multi processing pool and start parallel run
    # pool = ThreadPool()
    # pool.close()
    # pool.join()

    num_processes = config['eval_args']['split']['num_processes']
    with Pool(processes=num_processes) as pool:
        result_pool = pool.map(process_run, args_list)

    # collect training results
    training_result_list = []
    criteria_evaluation_result_list = []
    for i, result in enumerate(result_pool):
        training_results = result[0]
        test_result = result[1]
        best_epoch_id = result[2]
        criteria_evaluation_results = result[3]

        if training_results and not isinstance(training_results, dict) and save_training_result:
            logger.info(f'Evaluation results for fold #{i} at epoch #{best_epoch_id}:')
            logger.info(training_results)
            training_result_list.append(training_results)
        else:
            if isinstance(training_results, dict):
                logger.info(f"Training results for fold #{i} at epoch #{best_epoch_id}")
                logger.info(training_results)
            logger.info(f'Test results for fold #{i} at epoch #{best_epoch_id}:')
            logger.info(test_result)
            with fold_context(config, i, 'collect evaluation'):
                training_result_list.append(validate_metrics(test_result))

        criteria_evaluation_result_list.append(criteria_evaluation_results)
        if progress:
            progress(i + 1, len(built_data_list))

    from mcreckit.criterion_metrics import emit_cv_mean
    emit_cv_mean([getattr(result, 'criterion_report', None) for result in result_pool])

    return training_result_list, criteria_evaluation_result_list


def _disable_model_parallel(config_dict):
    """Propagate explicit serial execution to nested model settings."""
    config_dict['parallel'] = False
    for key in ('criteria_model', 'overall_model'):
        child = config_dict.get(key)
        if isinstance(child, dict):
            _disable_model_parallel(child)
    for child in config_dict.get('sub_models') or []:
        _disable_model_parallel(child)


def run_model_training(dataset, config, show_progress=True, saved=True, load_best_model=False, run_serial=False,
                       progress=None, publish_best=True, publication=None, fold_results=None):
    """Resolve fold execution, combine metrics and publish the run outputs.

    Args:
        dataset (Dataset): Initialized interaction dataset with shared ID mappings.
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        show_progress (bool): Display batch progress during processing. Default is True.
        saved (bool): Allow checkpoint writes during fitting. Default is True.
        load_best_model (bool): Request restoration of the selected weights before evaluation.
            Default is False.
        run_serial (bool): Force sequential training even when parallel CV is configured.
            Default is False.
        progress (Callable or None): Callback receiving completed and total fold counts. Default
            is None.
        publish_best (bool): Permit immediate updating of the best-log index. Default is True.
        publication (list or None): Optional output list receiving log paths and comparison
            values. Default is None.
        fold_results (list or None): Optional output list receiving one metrics mapping per
            fold. Default is None.

    Returns:
        dict: Aggregated results prepared for output.

    Raises:
        EvaluationFailure: No usable fold results are available.
    """
    validate_training_protocol(config)

    if run_serial:
        _disable_model_parallel(config.final_config_dict)

    # logger initialization
    log_handler, log_path = init_logger(config)
    logger = getLogger()

    # Set up the run log before processing folds.
    if len(logger.handlers) == 1:
        logger.addHandler(log_handler)

    logger.info(config)

    if torch.cuda.is_available():
        logger.info('GPU is available ')
        logger.info(f'Number of GPUs: {torch.cuda.device_count()}')
        logger.info(f'GPU device name: {torch.cuda.get_device_name(0)}')
        logger.info(f'Currently selected GPU device index: {torch.cuda.current_device()}')
        if config['use_gpu'] is None:
            logger.info("GPU is not used based on 'use_gpu' setting")
    else:
        logger.info('GPU is not available')

    start_time = time.time()

    if run_serial:
        if 'CV' in config['eval_args']['split']:
            logger.info('Run cross validation model training in serial ...')
        else:
            logger.info('Run model training in serial ...')

        training_result_list, criteria_result_list = \
            run_model_training_serial(dataset, config, logger, show_progress=show_progress, saved=saved,
                                      load_best_model=load_best_model, progress=progress)

    elif 'CV' in config['eval_args']['split']:
        if config['eval_args']['split']['parallel']:
            logger.info('Run cross validation model training in parallel by using multiprocessing ...')

            training_result_list, criteria_result_list = run_model_training_parallel(dataset, config, logger, saved=saved,
                                                                                 load_best_model=load_best_model, progress=progress)
        else:
            logger.info('Run model training in serial ...')

            training_result_list, criteria_result_list = \
                run_model_training_serial(dataset, config, logger, show_progress=show_progress, saved=saved,
                                          load_best_model=load_best_model, progress=progress)

    else:
        logger.info('Run model training in serial ...')
        training_result_list, criteria_result_list = \
            run_model_training_serial(dataset, config, logger, show_progress=show_progress, saved=saved,
                                      load_best_model=load_best_model, progress=progress)

    # calculate average if N fold
    if not training_result_list:
        raise EvaluationFailure('No valid fold results; refusing zero-filled metrics')
    for result in training_result_list:
        validate_metrics(result)

    if fold_results is not None:
        for fold, metrics in enumerate(training_result_list):
            row = dict(metrics)
            if config['eval_type'].name == 'RANKING':
                row.update(calculate_f1_score(row))
            fold_results.append(dict(fold=fold, **row))
    average_metric = calculate_average_metrics(training_result_list)

    # print out results
    if len(training_result_list) > 1:
        logger.info(f'{len(training_result_list)} fold training and evaluation average:')
    else:
        logger.info('Training and evaluation results:')

    for label in average_metric:
        if config['eval_type'].name == 'RANKING':
            f1_score = calculate_f1_score(average_metric[label])
            average_metric[label].update(f1_score)

        logger.info(f"{label}: {average_metric[label]}")

    # calculate average criteria rating for N fold
    if None not in criteria_result_list:
        average_criteria_metric = {}
        criteria_results_dict = {}
        for label in criteria_result_list[0].keys():
            criteria_results_dict[label] = list()

        # construct list of evaluation results for each criteria label
        for result in criteria_result_list:
            for label in criteria_results_dict.keys():
                criteria_results_dict[label].append(result[label])

        # calculate average for each criteria
        for label in criteria_results_dict:
            average_criteria_metric[label] = calculate_average_metrics(criteria_results_dict[label])['output']

        # output to log file
        logger.info(f"{len(training_result_list)} fold Criteria metric average:")
        for label in average_criteria_metric:
            logger.info(f"{label}: {str(average_criteria_metric[label])}")

    # print out major training/evaluation settings
    setting_keys = ['epochs', 'stopping_step', 'train_batch_size', 'dropout_prob', 'learning_rate',
                    'eval_batch_size']

    logger.info('Key training parameters:')
    logger.info({key: config[key] for key in setting_keys})

    logger.info(f'Total running time: {time.time() - start_time} seconds')

    # update log file name
    log_handler.close()
    logger.removeHandler(log_handler)

    # get best metric

    validation_metric = config['valid_metric'].lower()
    """
    if config['eval_type'].name == 'RANKING':
        top_k = validation_metric.split('@')[1]
        saved_metrics = [f"{metric.lower()}@{top_k}" for metric in config['metrics']]
    else:
        saved_metrics = [metric.lower() for metric in config['metrics']]
    """

    if 'output' in average_metric:
        best_metric_value = average_metric['output'][validation_metric]

        # get results of metrics to be saved
        save_results = average_metric['output']
    else:
        # multi output
        average_output = np.zeros((len(average_metric), len(list(average_metric.values())[0])))
        for i, label in enumerate(average_metric):
            for j, metric in enumerate(average_metric[label]):
                average_output[i, j] = average_metric[label][metric]

        best_metric_value = np.NaN
        # get average across all labels
        for j, metric in enumerate(list(average_metric.values())[0]):
            if metric == validation_metric:
                best_metric_value = round(average_output[:, j].mean(), 5)
                break
        # get results of metrics to be saved
        save_results = dict([(metric, value) for metric, value in zip(list(list(average_metric.values())[0].keys()),
                                                                      average_output.mean(axis=0))])

    log_file_name = f"{log_path[:-4]}-{validation_metric}={best_metric_value}.log"
    shutil.move(log_path, log_file_name)

    print(f'Running log saved in {log_file_name}')

    # calculate f1 score for ranking metrics
    if config['eval_type'].name == 'RANKING':
        save_results.update(calculate_f1_score(save_results))

    validate_metrics(save_results)
    if publication is not None:
        publication.append((log_file_name, best_metric_value))
    if publish_best:
        update_best_log(config, log_file_name, best_metric_value)
    return save_results


def run_model_training_serial(dataset, config, logger, show_progress=True, saved=True, load_best_model=False,
                              progress=None):
    """Execute the configured splits sequentially in the current process.

    Args:
        dataset (Dataset): Initialized interaction dataset with shared ID mappings.
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        logger (logging.Logger): Destination for run messages.
        show_progress (bool): Display batch progress during processing. Default is True.
        saved (bool): Allow checkpoint writes during fitting. Default is True.
        load_best_model (bool): Request restoration of the selected weights before evaluation.
            Default is False.
        progress (Callable or None): Callback receiving completed and total fold counts. Default
            is None.

    Returns:
        tuple: Fold results and criterion evaluation results.

    Raises:
        EvaluationFailure: A fold has no usable evaluation result.
    """
    # split data set into training, validation and testing datasets
    checkpoint_run_id(config)  # Set once in the parent before any fold copies/spawn.
    validate_training_protocol(config)


    built_data_list = dataset.build()
    if not isinstance(built_data_list[0], list) and len(built_data_list) == 3:
        built_data_list = [built_data_list]
    from mcreckit.criterion_metrics import test_rows, emit_test_report, emit_cv_mean
    criterion_domains = [test_rows(parts, config) for parts in built_data_list]

    if progress:
        progress(0, len(built_data_list))

    # use eval_data as test_data for hybrid model if there is no test data
    save_training_result = True
    if config['sub_models']:
        save_training_result = False
        if built_data_list[0][2].inter_num == 0:
            for i in range(len(built_data_list)):
                # assign validation data to testing data
                built_data_list[i][2] = built_data_list[i][1]

    # run model for each fold in data set
    training_result_list = []
    criteria_evaluation_result_list = []
    criterion_reports = []
    fold_idx = 0
    for train_data, valid_data, test_data in built_data_list:

        with fold_context(config, fold_idx, 'data preparation/training/evaluation'):
            fold_config = copy.deepcopy(config)


            # create data loader for training and evaluation
            train_data_loader, valid_data_loader, test_data_loader = \
                data_preparation(fold_config, dataset=dataset, split_data=[train_data, valid_data, test_data],
                                 use_criteria_model=True)

            require_evaluation_loader(valid_data_loader, test_data_loader)
            if len(built_data_list) > 1:
                logger.info(f'Training and evaluating model with data fold #{fold_idx} ...')

            # get model
            init_seed(config['seed'], True)
            model = get_model(fold_config['model'])(fold_config, train_data_loader.dataset).to(fold_config['device'])

            # get trainer
            trainer_obj = get_trainer(fold_config['MODEL_TYPE'], fold_config['model']) \
                (fold_config, model, built_datasets=[train_data, valid_data, test_data], fold_id=fold_idx)

            # run model training
            logger.info(f'Start training process fold #{fold_idx}...')
            train_valid_data_loader = copy.deepcopy(valid_data_loader)
            training_results = trainer_obj.fit(train_data_loader, train_valid_data_loader, saved=saved,
                                               show_progress=show_progress, verbose=False)

            if training_results and not isinstance(training_results, dict) and save_training_result:
                logger.info(f'Best training results fold #{fold_idx}:')
                logger.info(training_results)
                training_result_list.append(training_results)

            # Evaluate the trained model on the available split.
            # For CombRP model where underlying model evaluation metric has different type than overall evaluation metrics
            if test_data_loader or isinstance(training_results, dict):

                logger.info(f'Start testing process fold #{fold_idx} ...')
                if test_data_loader:
                    eval_output = trainer_obj.evaluate(test_data_loader, load_best_model=load_best_model,
                                                       show_progress=show_progress)
                    if eval_output is None:
                        raise EvaluationFailure('test evaluate() returned no result')
                    test_result, best_epoch_id = eval_output
                else:
                    # need a separate evaluation with validation data even no test data loader available
                    logger.info(f'Training result for fold #{fold_idx}:')
                    logger.info(training_results)
                    print('')
                    eval_output = trainer_obj.evaluate(valid_data_loader, load_best_model=load_best_model,
                                                       show_progress=show_progress)
                    if eval_output is None:
                        raise EvaluationFailure('validation evaluate() returned no result')
                    test_result, best_epoch_id = eval_output

                logger.info(f'Test results fold #{fold_idx} at epoch #{best_epoch_id}:')
                logger.info(test_result)
                training_result_list.append(validate_metrics(test_result))
            elif not (training_results and not isinstance(training_results, dict) and save_training_result):
                raise EvaluationFailure('fold produced no evaluation result')

            try:
                criteria_eval_results = trainer_obj.criteria_results
            except AttributeError:
                criteria_eval_results = None

            criterion_reports.append(emit_test_report(trainer_obj, *criterion_domains[fold_idx]))
            criteria_evaluation_result_list.append(criteria_eval_results)
            if progress:
                progress(fold_idx + 1, len(built_data_list))
            fold_idx += 1

            # release GPU memory
            del model, trainer_obj, training_results, train_data_loader, valid_data_loader, test_data_loader, fold_config, \
                train_valid_data_loader
            gc.collect()
            torch.cuda.empty_cache()

    emit_cv_mean(criterion_reports)

    return training_result_list, criteria_evaluation_result_list


def calculate_average_metrics(train_results, decimal_place=5):
    """Compute an equally weighted mean across folds for each output and metric.

    Args:
        train_results (list): Nonempty list of metric dictionaries in the same output and metric
            order.
        decimal_place (int): Number of decimal places to retain after averaging. Default is 5.

    Returns:
        dict: Rounded means by output label, using output for an ungrouped result.
    """
    from .metric_aggregation import calculate_average_metrics as aggregate
    return aggregate(train_results, decimal_place)


def algorithm_name(config):


    """Derive the report name from the root and its configured child models.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.

    Returns:
        str: Algorithm identifier for logs and results.
    """
    def value(key, source=config):
        """Read an optional component of the algorithm name."""
        return source[key] if key in source else None

    model = value('model')
    criteria = value('criteria_model') or {}
    criteria_model = value('model', criteria)


    if model == 'CombRP' and criteria_model:
        if criteria_model == 'CriteriaRP':
            return f"CombRP_Ind_{value('GENERAL_MODEL', criteria)}"
        return f'CombRP_{criteria_model}'
    if model == 'CriteriaSort':
        parts = [model, criteria_model, value('sorting_algorithm'), value('sub_sort')]
        return '_'.join(str(part) for part in parts if part)
    return model


def update_best_log(config, newlog, metric_value):
    """Update the best-log index when the run improves the comparison metric.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        newlog (str or Path): Completed run log to retain if the metric improves.
        metric_value (float): Current score used for comparing logs.

    Returns:
        None.

    Raises:
        OSError: The log or index cannot be accessed.
    """
    dataset = config['dataset']
    # the log file name carries the lower-cased valid_metric, see run_model_training()
    metric = config['valid_metric'].lower()
    algorithm = algorithm_name(config)

    folder_best = './log/best/'
    os.makedirs(folder_best, exist_ok=True)
    index_file = folder_best + 'index.json'
    index = {}
    if os.path.exists(index_file):
        with open(index_file) as f:
            index = json.load(f)
    # forget logs removed by hand
    index = {file: entry for file, entry in index.items() if os.path.exists(folder_best + file)}

    # compare which log file is better
    ranking = config['eval_type'] == EvaluatorType.RANKING

    def is_better(value, other):
        """Compare scores in the direction appropriate to the requested metric."""
        if math.isnan(other):
            return not math.isnan(value)
        return value > other if ranking else value < other

    # only logs of exactly the same dataset, algorithm and metric are compared
    group = {'dataset': dataset, 'algorithm': algorithm, 'metric': metric}
    oldlog, oldvalue = None, None
    for file, entry in index.items():
        if any(entry.get(key) != group[key] for key in group):
            continue
        if oldlog is None or is_better(entry['value'], oldvalue):
            oldlog, oldvalue = file, entry['value']

    newlog_filename = os.path.basename(newlog)
    metric_value = float(metric_value)

    if oldlog is None or is_better(metric_value, oldvalue):
        shutil.copyfile(newlog, folder_best + newlog_filename)
        index[newlog_filename] = dict(group, value=metric_value)
        if oldlog is not None and oldlog != newlog_filename:
            os.remove(folder_best + oldlog)
            del index[oldlog]
            if oldvalue == 0 or math.isnan(oldvalue):
                print(f'Better results! previous best: {oldvalue}, best log saved in {folder_best}')
            else:
                impro = abs(metric_value - oldvalue) / abs(oldvalue)
                print('Better results! improvement: {:.2%}'.format(impro) + ', best log saved in ' + folder_best)
    with open(index_file, 'w') as f:
        json.dump(index, f, indent=1, sort_keys=True)
    return


def calculate_f1_score(metric_values):
    """Compute F1 where both precision and recall are present for a cutoff.

    Args:
        metric_values (dict): Lowercase precision and recall keys with a cutoff suffix.

    Returns:
        dict: Five-place F1 values, with zero for a zero denominator.
    """

    # get precision and recall for each top k
    precision_recall = {}
    for metric in metric_values:
        if '@' not in metric:
            continue

        top_k = metric.split('@')[1]

        if metric.split('@')[0] in ['precision', 'recall']:
            if top_k in precision_recall:
                precision_recall[top_k].update({metric: metric_values[metric]})
            else:
                precision_recall[top_k] = {metric: metric_values[metric]}

    # calculate f1 for each top k
    f1_list = dict()
    for top_k in precision_recall:
        precision, recall = None, None
        for metric in precision_recall[top_k]:
            if metric.split('@')[0] == 'precision':
                precision = metric_values[metric]
            elif metric.split('@')[0] == 'recall':
                recall = metric_values[metric]

        if precision is not None and recall is not None:
            denom = precision + recall
            f1_score = 0.0 if denom == 0 else round(2 * (precision * recall) / denom, 5)
            f1_list.update({f"f1@{top_k}": f1_score})

    return f1_list
