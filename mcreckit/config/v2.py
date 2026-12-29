"""Resolve a V2 run document and its referenced settings into a native configuration."""



import copy
import hashlib
from dataclasses import dataclass
from pathlib import Path

import yaml

from .cv import SPLIT_OPTIONS, validate_cv_protocol

SCHEMA = 'MCRecKit.config.v2'
SCHEDULE = ('epochs', 'train_batch_size', 'stopping_step', 'eval_step')
MODELS = {'CombRP_Ind_AE': 'CombRP',
 'CombRP_Ind_NeuMF': 'CombRP',
 'CombRP_MONeuMF': 'CombRP',
 'CriteriaSort': 'CriteriaSort',
 'HybridRP': 'HybridRP',
 'MCTF': 'MCTF',
 'OMOMany': 'OMOMany'}
COMPONENT_IDENTITIES = {
 'CombRP_Ind_AE': {'criteria_model': {'model': 'CriteriaRP', 'GENERAL_MODEL': 'AE'},
                   'overall_model': {'model': 'OverallRP'}},
 'CombRP_Ind_NeuMF': {'criteria_model': {'model': 'CriteriaRP'}, 'overall_model': {'model': 'OverallRP'}},
 'CombRP_MONeuMF': {'criteria_model': {'model': 'MONeuMF'}, 'overall_model': {'model': 'OverallRP'}},
 'CriteriaSort': {'criteria_model': {'model': 'MONeuMF'}}}
MODEL_KEYSETS = {
 'CombRP_Ind_AE': {'': ['clip_grad_norm',
                        'criteria_model',
                        'learner',
                        'model',
                        'neg_sampling',
                        'overall_model',
                        'validation',
                        'weight_decay'],
                   'criteria_model': ['GENERAL_MODEL',
                                      'actfun_hidden',
                                      'actfun_output',
                                      'adam_betas',
                                      'adam_eps',
                                      'amsgrad',
                                      'bias_init',
                                      'clip_grad_norm',
                                      'decoder',
                                      'duplicate_policy',
                                      'elu_alpha',
                                      'encoder_hidden_size',
                                      'init_uniform_high',
                                      'init_uniform_low',
                                      'learner',
                                      'learning_rate',
                                      'loss_reduction',
                                      'model',
                                      'neg_sampling',
                                      'parallel',
                                      'reg_scope',
                                      'reg_weight',
                                      'validation',
                                      'weight_decay'],
                   'overall_model': ['clip_grad_norm',
                                     'dropout_prob',
                                     'learner',
                                     'learning_rate',
                                     'mlp_embedding_size',
                                     'mlp_hidden_size',
                                     'model',
                                     'neg_sampling',
                                     'validation',
                                     'weight_decay']},
 'CombRP_Ind_NeuMF': {'': ['clip_grad_norm',
                           'criteria_model',
                           'learner',
                           'model',
                           'neg_sampling',
                           'overall_model',
                           'validation',
                           'weight_decay'],
                      'criteria_model': ['GENERAL_MODEL',
                                         'clip_grad_norm',
                                         'dropout_prob',
                                         'learner',
                                         'learning_rate',
                                         'mf_embedding_size',
                                         'mf_pretrain_path',
                                         'mf_train',
                                         'mlp_embedding_size',
                                         'mlp_hidden_size',
                                         'mlp_pretrain_path',
                                         'mlp_train',
                                         'model',
                                         'neg_sampling',
                                         'parallel',
                                         'use_pretrain',
                                         'validation',
                                         'weight_decay',
                                         'output_activation'],
                      'overall_model': ['clip_grad_norm',
                                        'dropout_prob',
                                        'learner',
                                        'learning_rate',
                                        'mlp_embedding_size',
                                        'mlp_hidden_size',
                                        'model',
                                        'neg_sampling',
                                        'validation',
                                        'weight_decay',
                                        'output_activation']},
 'CombRP_MONeuMF': {'': ['clip_grad_norm',
                         'criteria_model',
                         'learner',
                         'model',
                         'neg_sampling',
                         'overall_model',
                         'validation',
                         'weight_decay'],
                    'criteria_model': ['clip_grad_norm',
                                       'criteria_weights',
                                       'dropout_prob',
                                       'learner',
                                       'learning_rate',
                                       'mf_embedding_size',
                                       'mf_pretrain_path',
                                       'mf_train',
                                       'mlp_embedding_size',
                                       'mlp_hidden_size',
                                       'mlp_pretrain_path',
                                       'mlp_train',
                                       'model',
                                       'neg_sampling',
                                       'use_pretrain',
                                       'validation',
                                       'weight_decay',
                                       'output_activation'],
                    'overall_model': ['clip_grad_norm',
                                      'dropout_prob',
                                      'learner',
                                      'learning_rate',
                                      'mlp_embedding_size',
                                      'mlp_hidden_size',
                                      'model',
                                      'neg_sampling',
                                      'validation',
                                      'weight_decay',
                                      'output_activation']},
 'CriteriaSort': {'': ['clip_grad_norm',
                       'criteria_model',
                       'error_margin',
                       'learner',
                       'model',
                       'neg_sampling',
                       'sorting_algorithm',
                       'sub_sort',
                       'po_strategy',
                       'validation',
                       'weight_decay',
                       'epsilon',
                       'dominance_k',
                       'local_sort',
                       'criteria_weight',
                       'fitness_functions',
                       'overall_model',
                       'sorting_label'],
                  'criteria_model': ['clip_grad_norm',
                                     'criteria_weights',
                                     'dropout_prob',
                                     'error_margin',
                                     'learner',
                                     'learning_rate',
                                     'mf_embedding_size',
                                     'mf_pretrain_path',
                                     'mf_train',
                                     'mlp_embedding_size',
                                     'mlp_hidden_size',
                                     'mlp_pretrain_path',
                                     'mlp_train',
                                     'model',
                                     'neg_sampling',
                                     'sorting_algorithm',
                                     'sub_sort',
                                     'use_pretrain',
                                     'validation',
                                     'weight_decay',
                                     'output_activation'],
                  'overall_model': ['clip_grad_norm',
                                    'dropout_prob',
                                    'learner',
                                    'learning_rate',
                                    'mlp_embedding_size',
                                    'mlp_hidden_size',
                                    'model',
                                    'neg_sampling',
                                    'validation',
                                    'weight_decay',
                                    'output_activation']},
 'HybridRP': {'': ['model', 'sub_models', 'ranking_weight', 'neg_sampling']},
 'MCTF': {'': ['clip_grad_norm',
               'lambda_reg',
               'latent_dims',
               'learner',
               'learning_rate',
               'mf_embedding_size',
               'model',
               'neg_sampling',
               'validation',
               'weight_decay',
               'init_std']},
 'OMOMany': {'': ['clip_grad_norm',
                  'k_neighbors',
                  'learner',
                  'learning_rate',
                  'model',
                  'neg_sampling',
                  'validation',
                  'weight_decay',
                  'similarity_type',
                  'owa_quantifier']}}
VALIDATION = {'metrics', 'valid_metric', 'valid_prediction', 'topk',
              'eval_batch_size', 'metric_decimal_place', 'mode'}
DERIVED = {'device', 'MODEL_TYPE', 'MODEL_INPUT_TYPE', 'eval_type',
           'valid_metric_bigger', 'train_neg_sample_args', 'eval_neg_sample_args',
           '_cold_start_contract', '_checkpoint_run_id', 'time_id', 'config_file_list'}

MODEL_PARAMETERS = frozenset(key for roles in MODEL_KEYSETS.values()
                             for fields in roles.values() for key in fields)
RUN_KEYS = {'schema', 'config_root', 'dataset', 'model', 'task', 'seed',
            'reproducibility', 'split', 'runtime', 'training', 'overrides', 'provenance'}


def _mapping(value, where):
    """Require a mapping at the named configuration location."""
    if not isinstance(value, dict):
        raise ValueError('V2 mapping required: ' + where)
    return value


def _unknown(value, allowed, where):
    """Reject keys outside the schema for this section."""
    extra = set(_mapping(value, where)) - set(allowed)
    if extra:
        raise ValueError('V2 unknown/wrong owner at ' + where + ': ' + str(sorted(extra)))


def _deep(base, update):
    """Recursively merge copied configuration mappings."""
    out = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _overlay(tree, writes):
    """Apply dotted overrides without competing writes."""
    paths = list(writes)
    if any(p in ('run.schema', 'run.config_root', 'run.overrides') for p in paths):
        raise ValueError('V2 cannot override input schema/source location')
    for path in paths:
        if not isinstance(path, str) or not path or any(not p for p in path.split('.')):
            raise ValueError('V2 invalid typed override path')
        if any(p != path and p.startswith(path + '.') for p in paths):
            raise ValueError('V2 overlapping override writers: ' + path)
        parts = path.split('.')
        if parts[0] not in tree:
            raise ValueError('V2 unknown owner: ' + parts[0])
        node = tree
        for part in parts[:-1]:
            if part not in node:
                node[part] = {}
            node = _mapping(node[part], path)
        node[parts[-1]] = copy.deepcopy(writes[path])


def schedule(run, algorithm):
    """Expand role-specific schedule settings for the selected algorithm.

    Args:
        run (dict): Run settings containing the role schedule.
        algorithm (str): Selected model or recipe name.

    Returns:
        dict: Effective schedule entries by training role.

    Raises:
        ValueError: A role or schedule setting is invalid for this model.
    """
    training = run.get('training', {})
    _mapping(training, 'run.training')


    roles = ('criteria_model', 'overall_model') if MODELS[algorithm] == 'CombRP' else ('shared',)
    _unknown(training, {'shared', *roles}, 'run.training')
    for role, block in training.items():
        _unknown(block, (*SCHEDULE, 'early_stopping_enabled'), 'run.training.' + role)
    shared = training.get('shared', {})
    result = {}
    for role in roles:
        effective = dict(shared)
        if role != 'shared':
            effective.update(training.get(role, {}))
        missing = set(SCHEDULE) - set(effective)
        if missing:
            raise ValueError('V2 missing required schedule before native config: ' + role + ': ' + str(sorted(missing)))
        for key, value in effective.items():
            if key == 'early_stopping_enabled':
                if type(value) is not bool:
                    raise ValueError('early_stopping_enabled must be bool')
                continue
            if type(value) is not int or value < (0 if key in ('stopping_step', 'eval_step') else 1):
                raise ValueError('V2 invalid schedule integer: ' + role + '.' + key)
        result[role] = effective
    return result


def _model(node, where='model', algorithm=None, role=''):
    """Validate model keys and their placement for this role."""
    from .fields import group
    _mapping(node, where)
    for key, value in node.items():
        if algorithm is not None and key not in MODEL_KEYSETS[algorithm].get(role, []):
            raise ValueError('V2 unknown/inactive parameter for ' + algorithm + ': ' + where + '.' + key)
        if key in ('criteria_model', 'overall_model'):
            _model(value, where + '.' + key, algorithm, key if not role else role + '.' + key)
        elif key == 'validation':
            _unknown(value, VALIDATION, where + '.validation')
        elif key not in MODEL_PARAMETERS or key in SCHEDULE or key in DERIVED or group(key) not in ('model', 'trainer'):
            raise ValueError('V2 wrong model owner: ' + where + '.' + key)
        elif key in ('train_neg_sample_args', 'loss_decimal_place'):
            raise ValueError('V2 derived/I-O field in model: ' + key)


def _flatten_model(node, final, child=False):
    """Convert a validated recipe into native model settings."""
    result = {k: copy.deepcopy(v) for k, v in node.items()
              if k not in ('validation', 'criteria_model', 'overall_model')}
    validation = node.get('validation', {})
    if not child and node.get('model') == 'MCTF':
        # These two scalar roots own independent epoch VALUE / final RANKING
        # channels. Never merge their metric lists in RecBole's configurator.
        if validation.get('valid_metric', 'RMSE').lower() != 'rmse':
            raise ValueError('MCTF epoch selection requires raw RMSE')
        if validation.get('valid_prediction', 'raw') != 'raw':
            raise ValueError('MCTF epoch selection requires raw predictions')
        if set(m.lower() for m in validation.get('metrics', ['RMSE'])) - {'rmse', 'mae'}:
            raise ValueError('MCTF epoch channel only admits rating errors')
        # The two channels share the native evaluation budget. Explicit
        # declarations must agree; never silently drop an internal setting.
        for owner in (validation, final):
            if 'eval_batch_size' in owner:
                size = owner['eval_batch_size']
                if type(size) is not int or size <= 0:
                    raise ValueError('V2 eval_batch_size must be a positive integer')
        for key in ('eval_batch_size', 'metric_decimal_place', 'topk'):
            if key in validation and validation[key] != final.get(key):
                raise ValueError('V2 current root lifecycle cannot express distinct internal/final ' + key)
        if validation.get('mode', 'labeled') != 'labeled':
            raise ValueError('MCTF epoch channel requires labeled VALID')
        if 'eval_batch_size' in final:
            result['eval_batch_size'] = final['eval_batch_size']
        result['valid_metric'] = final['valid_metric']
        # Preserve the ordinary native root input ABI: Trainer owns the raw
        # epoch channel, while the final evaluator remains a ranking task.
        return result
    if not child and validation.get('mode', final.get('mode')) != final.get('mode'):
        raise ValueError('V2 current root lifecycle cannot express distinct internal/final mode')
    for k, v in validation.items():
        if k == 'mode':
            continue
        # Root metrics serve the unchanged final evaluator; internal root
        # selection must be expressible by that existing native lifecycle.
        if child or k in ('valid_metric', 'valid_prediction'):
            result[k] = copy.deepcopy(v)
        elif k in final and v != final[k]:
            raise ValueError('V2 current root lifecycle cannot express distinct internal/final ' + k)
    if not child:
        result.setdefault('valid_metric', final['valid_metric'])
    return result


SORTERS = frozenset("""
    FastNonDominatedSort OverallRatingRanking WeightedSumRanking AverageRanking
    AverageRankRanking BestRankRanking CrowdingDistanceRanking MaximumRanking
    FavourRelationRanking GlobalDetriment ProfitGain DistanceBestSolution
    LayeringRanking PreferenceOrderRanking KDominance EpsilonDominance
""".split())


def unsupported(feature):
    """Reject a retired option with a migration reference.

    Args:
        feature (str): Name of the retired feature.

    Returns:
        None: This call always raises.

    Raises:
        ValueError: Always raised to identify the unsupported feature.
    """
    raise ValueError(f"{feature} is unsupported. See MIGRATION.md for alternatives.")


def _validate_options(model, data):
    """Check activation, optimization and sorting choices for the selected model."""
    import math
    from mcreckit.utils.utils import get_activation

    for node in (model, model.get('criteria_model', {}), model.get('overall_model', {})):
        if node.get('model') == 'CriteriaRP' and node.get('use_pretrain'):
            unsupported('Direct loading of pretrained weights')
        if node.get('parallel'):
            unsupported('Per-criterion threading')
        if 'output_activation' in node:
            get_activation(node['output_activation'])
    if model['model'] == 'MCTF' and str(model.get('learner')).lower() != 'sgd':
        unsupported('MCTF with optimizers other than SGD')
    if model['model'] == 'OMOMany':
        if (model.get('similarity_type', 'OS') not in ('OS', 'CRS') or
                model.get('owa_quantifier', 'many') not in ('most', 'least', 'many')):
            raise ValueError('Select OS or CRS and most, least or many')
    if model['model'] != 'CriteriaSort':
        return
    primary, sub = model.get('sorting_algorithm'), model.get('sub_sort')
    if model.get('local_sort') is True:
        local_methods = ('AverageRankRanking', 'BestRankRanking', 'CrowdingDistanceRanking',
                         'DistanceBestSolution', 'LayeringRanking')
        if primary != 'FastNonDominatedSort' or sub not in local_methods:
            raise ValueError(
                'local_sort: true requires FastNonDominatedSort with one of these sub_sort methods: '
                + ', '.join(local_methods) + '. See CHANGELOG.md.'
            )
    if primary not in SORTERS or (sub is not None and sub not in SORTERS):
        raise ValueError('Unknown sorting_algorithm or sub_sort')
    if sub and (primary != 'FastNonDominatedSort' or sub == primary):
        raise ValueError('Use a different sub_sort under FastNonDominatedSort')
    if type(model.get('local_sort', False)) is not bool:
        raise ValueError('local_sort must be boolean')
    active = {primary, sub}
    if 'PreferenceOrderRanking' in active:
        if model.setdefault('po_strategy', 'k_z') not in ('k', 'k_z'):
            raise ValueError('po_strategy must be k or k_z')
    elif 'po_strategy' in model:
        raise ValueError('po_strategy requires PreferenceOrderRanking as primary or secondary sort')
    if 'OverallRatingRanking' in active:
        if (model.get('overall_model') or {}).get('model') != 'OverallRP':
            raise ValueError('OverallRatingRanking requires overall_model with model OverallRP')
    labels = data['MULTI_LABEL_FIELD']
    selected = model.get('sorting_label') or labels
    if not isinstance(selected, list) or len(set(selected)) != len(selected) or not set(selected) <= set(labels):
        raise ValueError('sorting_label must select distinct criterion names')

    def number(x):
        """Accept only finite built-in integers or floats."""
        return type(x) in (int, float) and math.isfinite(x)

    for key, algo in [('epsilon', 'EpsilonDominance'), ('dominance_k', 'KDominance'),
                      ('error_margin', 'FastNonDominatedSort')]:
        if key in model or (algo in active and key != 'error_margin'):
            value = model.get(key)
            if not number(value) or value < 0:
                raise ValueError(f'{key} must be finite and nonnegative')
    if 'WeightedSumRanking' in active or 'criteria_weight' in model:
        weights = model.get('criteria_weight')
        if (not isinstance(weights, list) or len(weights) != len(labels)
                or not all(number(x) and x >= 0 for x in weights)
                or sum(weights[labels.index(k)] for k in selected) <= 0):
            raise ValueError('criteria_weight needs nonnegative weights and positive selected mass')
    if 'LayeringRanking' in active or 'fitness_functions' in model:
        functions = model.get('fitness_functions')
        if not isinstance(functions, list) or not functions:
            raise ValueError('LayeringRanking requires fitness_functions')
        for entry in functions:
            _unknown(entry, {'func', 'params'}, 'fitness_functions')
            name, params = entry.get('func'), entry.get('params')
            allowed = {'lp_norm': {'weight', 'p'}, 'pbi_norm': {'weight', 'theta'},
                       'tchebycheff_norm': {'weight'}}
            if name not in allowed or not isinstance(params, dict) or set(params) != allowed[name]:
                raise ValueError('Invalid fitness_functions name or parameters')
            weights = params['weight']
            if (not isinstance(weights, list) or len(weights) != len(selected)
                    or not all(number(v) and v > 0 for v in weights)
                    or not math.isclose(sum(weights), 1.0, rel_tol=1e-6)
                    or not number(params.get('p', 1)) or params.get('p', 1) < 1
                    or not number(params.get('theta', 1)) or params.get('theta', 1) <= 0):
                raise ValueError('Invalid fitness weight, p or theta')


def _check_recipe_fields(model, presets, dataset, prefix):
    """Require explicit values for recipe settings supplied only by dataset presets."""
    def leaves(node, path=''):
        """Yield dotted leaf names without splitting lists of widths or weights."""
        for key, value in node.items():
            if isinstance(value, dict):
                yield from leaves(value, path + key + '.')
            elif value is not None:
                yield path + key

    required = {key for preset in presets.values() for key in leaves(preset)}
    # Named presets may omit weight decay to inherit the optimizer default.
    # A new dataset without a preset must make this choice explicitly.
    if dataset in presets:
        required = {key for key in required if key.split('.')[-1] != 'weight_decay'}
    missing = sorted(required.difference(leaves(model)))
    if missing:
        fields = ', '.join(f'{prefix}.{key}: <value>' for key in missing)
        raise ValueError(f'Missing recipe settings for dataset {dataset}. Set these keys '
                         f'under overrides in the run file: {fields}')


def _assemble(owners, datasets, presets, prefix):
    """Combine resolved documents into native fields and an effective schedule."""
    from .fields import DATA, SYSTEM
    run = copy.deepcopy(owners['run']); _unknown(run, RUN_KEYS, 'run')
    algorithm = run['model']; data = copy.deepcopy(owners['data'])
    system = copy.deepcopy(owners['system']); final = copy.deepcopy(owners['eval']); model = owners['model']
    from .experiment import gradient_schedule_defaults, formal_reproducibility, formal_torch_threads
    if 'training' in system:
        raise ValueError('training policy belongs to train.yaml, not system.yaml')
    if 'train' in owners:
        defaults = gradient_schedule_defaults(owners['train'], algorithm, run['dataset'], datasets)
        run['training'] = _deep(defaults, run.get('training', {}))
    _check_recipe_fields(model, presets, run['dataset'], prefix)
    if owners.get('experiment'):
        from .experiment import root_validation_fields
        final['valid_metric'] = root_validation_fields(
            owners['experiment']['root_validation'])['valid_metric']
    if 'reproducibility' in system:
        formal_reproducibility(document=system)
        # Keep the native input's historical absence; RecBole resolves it to true.
        # Explicit run.reproducibility still follows the existing guard below.
        system.pop('reproducibility')
    if 'torch_threads' in system.get('runtime', {}):
        formal_torch_threads(document=system)
        system['runtime'].pop('torch_threads')
    # Ownership changes only: the native ABI below is unchanged.
    if 'seed' in system:
        run.setdefault('seed', system.pop('seed'))
    run['runtime'] = _deep(system.pop('runtime', {}), run.get('runtime', {}))
    shared_split = _mapping(owners.get('experiment', {}).get('split', {}), 'protocol.split')
    run_split = _mapping(run.get('split', {}), 'run.split')
    run['split'] = _deep(shared_split, run_split)
    # The shared ratio default also applies to files that predate this option.
    # Do not turn it into a request for inner validation on a holdout or legacy
    # run. An explicit run value must still pass the protocol checks below.
    if 'valid_strategy' not in run_split and run['split'].get('valid_strategy') == 'ratio':
        del run['split']['valid_strategy']

    _unknown(system, SYSTEM - DERIVED, 'system')
    for field in ('checkpoint_dir', 'dataset_save_path', 'dataloaders_save_path'):
        value = system.get(field)
        if value is not None:
            destination = Path(value)
            if (destination.is_absolute() or destination.parts[:1] != ('saved',)
                    or '..' in destination.parts
                    or not destination.resolve().is_relative_to(Path('saved').resolve())):
                raise ValueError(f'{field} must be relative to saved/. See MIGRATION.md.')
    _unknown(data, DATA - DERIVED, 'data')
    _unknown(final, {'enabled', 'metrics', 'topk', 'mode', 'eval_batch_size',
                     'metric_decimal_place', 'cold_start_strategy', 'repeatable', 'valid_metric'}, 'eval')
    if final.get('enabled', True) is not True:
        raise ValueError('V2 final task is not admitted for execution: ' + run['task'])
    required_final = {'metrics', 'mode', 'eval_batch_size', 'metric_decimal_place'}
    if run['task'] == 'topn':
        required_final.add('topk')
    elif run['task'] == 'rating_prediction':
        if MODELS[algorithm] not in ('CombRP', 'MCTF'):
            raise ValueError('Pure ranking models do not support rating_prediction')
        metrics = {s.upper() for s in final['metrics']}
        if not {'RMSE', 'MAE'} <= metrics <= {'RMSE', 'MAE', 'AUC'} or final['valid_metric'] != 'RMSE':
            raise ValueError('Rating prediction requires RMSE and MAE with optional AUC and RMSE validation')
    else:
        raise ValueError('Unknown evaluation task')
    if required_final - set(final):
        raise ValueError('V2 missing explicit final evaluation field: ' + str(sorted(required_final-set(final))))
    criteria = model.get('criteria_model', {})
    if criteria.get('GENERAL_MODEL') == 'AE' and algorithm != 'CombRP_Ind_AE':
        raise ValueError('Select the CombRP_Ind_AE recipe for the AE predictor')
    if algorithm == 'CombRP_Ind_AE':
        if criteria.get('learner') != 'adam' or criteria.get('neg_sampling') is not None:
            raise ValueError('AE requires Adam and no negative sampling')
    _validate_options(model, data)
    _model(model, algorithm=algorithm)
    if model.get('model') != MODELS[algorithm]:
        raise ValueError('V2 model identity does not match selected algorithm')
    expected_roles = {'criteria_model', 'overall_model'} if MODELS[algorithm] == 'CombRP' else {'criteria_model'} if MODELS[algorithm] == 'CriteriaSort' else set()
    if algorithm == 'CriteriaSort' and 'overall_model' in model:
        expected_roles.add('overall_model')
    actual_roles = {k for k in ('criteria_model', 'overall_model') if k in model}
    if actual_roles != expected_roles:
        raise ValueError('V2 model component identity mismatch')
    for role, identity in COMPONENT_IDENTITIES.get(algorithm, {}).items():
        if any(model[role].get(k) != v for k, v in identity.items()):
            raise ValueError('V2 fixed component/variant identity mismatch: ' + role)


    effective_schedule = schedule(run, algorithm)  # before entering RecBole


    if not isinstance(data.get('MULTI_LABEL_FIELD'), list) or not data['MULTI_LABEL_FIELD'] or len(set([data.get('LABEL_FIELD'), *data['MULTI_LABEL_FIELD']])) != len(data['MULTI_LABEL_FIELD']) + 1:
        raise ValueError('V2 invalid canonical rating field order')
    split = run.get('split', {}); runtime = run.get('runtime', {})
    _unknown(split, {'type', 'folds', 'ratios', 'protocol', 'valid_ratio', 'group_by', 'order',
                     *SPLIT_OPTIONS}, 'run.split')
    _unknown(runtime, {'cv_parallel', 'num_processes'}, 'run.runtime')
    if split.get('type') in ('LS', 'leave_one_out', 'ls'):
        unsupported('Leave-one-out splitting')
    if split.get('type') == 'cv':
        folds = split.get('folds')
        if type(folds) is not int or folds < 2:
            raise ValueError('V2 CV folds must be integer >=2')
        split_args = {'CV': folds, 'parallel': runtime.get('cv_parallel', False),
                      'num_processes': runtime.get('num_processes', 1)}
    elif split.get('type') == 'holdout':
        ratios = split.get('ratios')
        import math
        if isinstance(ratios, list) and len(ratios) == 2:
            unsupported('Two-way holdout without validation')
        if not isinstance(ratios, list) or len(ratios) not in (2, 3) or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0 for x in ratios) or sum(ratios) <= 0:
            raise ValueError('V2 holdout requires explicit finite native ratios')
        split_args = {'RS': copy.deepcopy(ratios)}
    else:
        raise ValueError('V2 unknown split type')


    # Keep split controls together so that every component inherits the same
    # evaluation settings without overwriting its training seed.
    split_args.update({key: split[key] for key in SPLIT_OPTIONS if key in split})
    if 'reproducibility' in run and run['reproducibility'] is not True:
        raise ValueError('V2 current workflow has fixed reproducible seeding; False is not an effective toggle')
    if type(runtime.get('cv_parallel', False)) is not bool or type(runtime.get('num_processes', 1)) is not int or runtime.get('num_processes', 1) < 1:
        raise ValueError('V2 invalid CV runtime controls')
    root = _flatten_model(model, final)
    root.update(copy.deepcopy(system))
    root.update(data)
    if run['task'] == 'rating_prediction':
        root['rating_prediction'] = True
    root.update({k: copy.deepcopy(v) for k, v in final.items() if k not in ('enabled', 'mode')})
    root.update({'seed': run['seed'], 'cv_protocol': split['protocol'],
                 'cv_valid_ratio': split['valid_ratio'],
                 'eval_args': {'split': split_args, 'group_by': split['group_by'],
                               'order': split['order'], 'mode': final['mode']}})
    if any(key in split for key in SPLIT_OPTIONS):
        validate_cv_protocol(root)
        # The historical native configuration has no strategy key.
        if split_args.get('valid_strategy') == 'ratio':
            del split_args['valid_strategy']
        elif split_args.get('valid_strategy') == 'positive_loo':
            split_args.setdefault('loo_cold_policy', 'keep')
    if 'reproducibility' in run:
        root['reproducibility'] = run['reproducibility']
    if expected_roles:


        for k in ('epochs', 'train_batch_size', 'stopping_step', 'eval_step', 'early_stopping_enabled'):
            if k in run.get('training', {}).get('shared', {}):
                root[k] = run['training']['shared'][k]
    else:
        root.update(effective_schedule['shared'])
    for role in expected_roles:
        child = _flatten_model(model[role], final, child=True)
        child.update(copy.deepcopy(system)); child.update({k: copy.deepcopy(v) for k, v in data.items() if k != 'data_path'})
        child.update({k: copy.deepcopy(root[k]) for k in ('seed', 'cv_protocol', 'cv_valid_ratio', 'eval_args')})
        for k in ('topk', 'eval_batch_size', 'metric_decimal_place'):
            if k not in child and k in final:
                child[k] = copy.deepcopy(final[k])
        child['eval_args']['mode'] = model[role].get('validation', {}).get('mode', final['mode'])
        child.update(effective_schedule[role if MODELS[algorithm] == 'CombRP' else 'shared'])
        root[role] = child
    return root, effective_schedule


@dataclass
class ResolvedV2:
    """Hold the native settings and provenance of a resolved V2 run.

    Args:
        native (dict): Native settings passed to the configuration adapter.
        owners (dict): Resolved settings grouped by source document.
        files (list): Source document identities and paths.
        effective_schedule (dict): Final training options by model role.
        overrides (dict): Dotted setting paths mapped to replacement values.
    """
    native: dict
    owners: dict
    files: list
    effective_schedule: dict
    overrides: dict

    def provenance(self):
        """Describe the resolved schema, inputs and effective options.

        Returns:
            dict: Configuration provenance with file paths reduced to base names.
        """
        return {'schema': SCHEMA, 'files': [dict(f, path=Path(f['path']).name) for f in self.files],
                'owners': copy.deepcopy(self.owners),
                'effective_schedule': copy.deepcopy(self.effective_schedule),
                'overrides': copy.deepcopy(self.overrides)}


def resolve(path, loader=yaml.SafeLoader, overrides=None):
    """Load a run, expand referenced model recipes and apply permitted overrides.

    The shared ``protocol.split.valid_strategy`` in ``config/eval.yaml`` defaults
    to ``ratio``. A run can override it with ``split.valid_strategy`` or a dotted
    ``run.split.valid_strategy`` override. The inherited default preserves
    holdout and legacy CV. Explicit run strategies require ``inner_valid`` CV.
    The native split omits the default strategy to preserve cache identity.

    Args:
        path (str or Path): File or directory path for this operation.
        loader (type): YAML loader class used to parse the run documents. Default is
            yaml.SafeLoader.
        overrides (dict or None): Dotted setting paths mapped to replacement values. Default is
            None.

    Returns:
        ResolvedV2: Native configuration and the inputs used to derive it.

    Raises:
        ValueError: A document, reference, setting or override fails V2 validation.
        OSError: A referenced file cannot be read.
        yaml.YAMLError: A document cannot be parsed.
    """
    files = []
    class UniqueLoader(loader):
        """Detect duplicate mapping keys while loading V2 documents."""
        pass
    def unique(parser, node, deep=False):
        """Construct one YAML mapping and reject repeated keys."""
        result = {}
        for kn, vn in node.value:
            key = parser.construct_object(kn, deep=deep)
            if key in result:
                raise ValueError('V2 duplicate YAML key: ' + str(key))
            result[key] = parser.construct_object(vn, deep=deep)
        return result
    UniqueLoader.add_constructor('tag:yaml.org,2002:map', unique)
    def read(p):
        """Load and record the identity of a referenced document."""
        p = Path(p).resolve(); raw = p.read_bytes()
        doc = yaml.load(raw, Loader=UniqueLoader)
        _mapping(doc, str(p))
        files.append({'path': str(p), 'sha256': hashlib.sha256(raw).hexdigest()})
        return doc
    path = Path(path).resolve(); run = read(path)
    if run.get('schema') != SCHEMA:
        unsupported('Old configuration format')
    _unknown(run, RUN_KEYS, 'run')
    writes = copy.deepcopy(run.pop('overrides', {})); _mapping(writes, 'run.overrides')
    for key, value in (overrides or {}).items():
        if key in writes:
            raise ValueError('V2 multiple override writers: ' + key)
        writes[key] = value
    # Descriptor changes select inputs before loading the selected owners.
    for key in ('dataset', 'model', 'task'):
        if 'run.' + key in writes:
            run[key] = copy.deepcopy(writes['run.' + key])
    root = (path.parent / run.get('config_root', '.')).resolve()
    data_all = read(root / 'data.yaml'); eval_all = read(root / 'eval.yaml')
    _unknown(data_all, {'datasets'}, 'data document'); _unknown(eval_all, {'tasks', 'protocol'}, 'eval document')
    global_root = (root / 'data.yaml').resolve().parent
    system = read(root / 'system.yaml')


    protocol = copy.deepcopy(eval_all.get('protocol', {}))
    _unknown(protocol, {'split', 'root_validation'}, 'experiment protocol')
    if run.get('model') not in MODELS:
        raise ValueError('V2 unknown model identity')
    datasets = _mapping(data_all.get('datasets'), 'data.yaml datasets')
    dataset = run.get('dataset')
    if not isinstance(dataset, str) or not dataset or dataset not in datasets:
        raise ValueError(f'V2 unknown dataset {dataset}. Define datasets.{dataset} in data.yaml first.')
    if dataset in ('.', '..') or '/' in dataset or '\\' in dataset:
        raise ValueError('Use a single directory name as the dataset key in data.yaml')
    if run.get('task') not in eval_all.get('tasks', {}):
        raise ValueError('V2 unknown task')

    def recipe_settings(name):
        """Read and validate dataset presets for both direct and nested recipes."""
        doc = read(root / 'models' / (name + '.yaml'))
        presets = _mapping(doc.pop('dataset_overrides', {}), 'model.dataset_overrides')
        for key, override in presets.items():
            if key not in datasets:
                raise ValueError(f'V2 unknown dataset override {key}. Define it in data.yaml first.')
            _model(override, 'model.dataset_overrides', algorithm=name)
        return _deep(doc, presets.get(dataset, {})), presets

    model, dataset_overrides = recipe_settings(run['model'])
    final = copy.deepcopy(eval_all['tasks'][run['task']])
    if 'root_validation' in final:
        protocol['root_validation'] = final.pop('root_validation')
    final_overrides = final.pop('dataset_overrides', {})
    _mapping(final_overrides, 'eval.dataset_overrides')
    if set(final_overrides) - set(data_all['datasets']):
        raise ValueError('unknown evaluation dataset override')
    for override in final_overrides.values():
        _mapping(override, 'eval.dataset_overrides entry')
        _unknown(override, {'eval_batch_size'}, 'eval.dataset_overrides entry')
    final = _deep(final, final_overrides.get(run['dataset'], {}))
    if protocol:
        from .experiment import root_validation_fields
        if {'valid_metric', 'valid_metric_bigger'} & set(final):
            raise ValueError('native validation fields are derived; use eval.protocol.root_validation')
        final['valid_metric'] = root_validation_fields(protocol['root_validation'])['valid_metric']
    else:
        # Historical V2 documents keep their model-owned root declaration.
        final['valid_metric'] = model.get('validation', {}).get('valid_metric', 'Recall@10')
        if model['model'] == 'MCTF':
            final['valid_metric'] = 'Recall@10'
    owners = {'system': system, 'data': copy.deepcopy(data_all['datasets'][run['dataset']]),
              'eval': final, 'model': model, 'run': run, 'experiment': protocol}


    if protocol:
        owners['train'] = read(global_root / 'train.yaml')
        derived = {'valid_metric', 'valid_metric_bigger'}
        if ({'eval.' + key for key in derived} & set(writes)
                or (isinstance(writes.get('eval'), dict) and derived & set(writes['eval']))):
            raise ValueError('native validation fields are derived; use eval.protocol.root_validation')
    _overlay(owners, writes)

    if _mapping(owners['data'], 'data').get('dataset') != dataset:
        raise ValueError(f'Set datasets.{dataset}.dataset to {dataset} in data.yaml. '
                         'Use run.dataset to select a different dataset.')

    def expand(section, presets, ancestors=(), prefix='model'):
        """Expand nested recipe references while checking for cycles."""
        import math
        identity = section['run']['model']
        if identity in ancestors:
            raise ValueError('Circular sub_models reference')
        children_settings = {}
        if identity == 'HybridRP' and 'component_overrides' in section['model']:
            section = copy.deepcopy(section)
            children_settings = section['model'].pop('component_overrides')
        native, effective = _assemble(section, datasets, presets, prefix)
        if identity != 'HybridRP':
            return native, effective
        children = section['model'].get('sub_models')
        weights = section['model'].get('ranking_weight')
        if (not isinstance(children, list) or not children or not isinstance(weights, list)
                or len(weights) != len(children)
                or not all(type(w) in (int, float) and math.isfinite(w) and w >= 0 for w in weights)
                or sum(weights) <= 0):
            raise ValueError('ranking_weight must give each sub_model a nonnegative weight with positive total')
        if any(not isinstance(name, str) or name not in MODELS for name in children):
            raise ValueError('Each sub_models entry must name a known model recipe')
        _unknown(children_settings, children, prefix + '.component_overrides')
        native['sub_models'] = []
        for recipe in children:
            if recipe in ancestors + (identity,):
                raise ValueError('Circular sub_models reference')
            component = copy.deepcopy(section)
            component['run']['model'] = recipe
            child_prefix = prefix + '.component_overrides.' + recipe
            child_model, child_presets = recipe_settings(recipe)
            changes = _mapping(children_settings.get(recipe, {}), child_prefix)
            component['model'] = _deep(child_model, changes)
            child, _ = expand(component, child_presets, ancestors + (identity,), child_prefix)
            child.pop('data_path', None)
            native['sub_models'].append(child)
        return native, effective

    native, effective = expand(owners, dataset_overrides)
    native.setdefault('data_path', str(Path(__file__).resolve().parents[2] / 'dataset'))
    return ResolvedV2(native, owners, files, effective, writes)


def native_configuration_identity(config, files, serial, resolved):
    """Fingerprint the inputs and resolved settings of one execution.

    Args:
        config (MCConfig or dict): Resolved field names, model options and execution settings.
        files (sequence): Input files in resolution order.
        serial (bool): Whether execution forces sequential folds.
        resolved (dict): Native settings with transient run identifiers removed.

    Returns:
        dict: Input identities and a digest of the resolved configuration.
    """
    import json
    from mcreckit.utils.run_status import _plain
    inputs = copy.deepcopy(config._v2_resolved.files)
    for source in inputs:
        source['path'] = Path(source['path']).name
    return {'inputs': inputs,
            'resolved_sha256': hashlib.sha256(json.dumps(_plain(resolved), sort_keys=True).encode()).hexdigest(),
            'serial': serial, 'cv_protocol': config.get('cv_protocol', 'inner_valid')}
