"""Measure individual rating fields on observed rows using selected predictors."""

import copy
from dataclasses import dataclass
from functools import singledispatch
import random

import numpy as np
import torch

from .cold_evaluation import selected_bundle, state_fingerprint
from .config.cold_start import cold_start_policy


from .model.multi_criteria_recommender.combrp import CombRP
from .model.multi_criteria_recommender.criteriarp import CriteriaRP
from .model.multi_criteria_recommender.criteriasort import CriteriaSort
from .model.multi_criteria_recommender.hybridrp import HybridRP
from .model.multi_criteria_recommender.mctf import MCTF
from .model.multi_criteria_recommender.moneumf import MONeuMF
from .utils.metric_aggregation import calculate_average_metrics
from .config.cv import uses_best_selection
from recbole.model.general_recommender.neumf import NeuMF
from .model.general_recommender.ae import AE

_REPORT_BATCH_SIZE = 256


@dataclass(frozen=True)
class CriterionSource:
    """Associate a selected predictor with a role that produces criterion ratings.

    Args:
        model (torch.nn.Module): Recommender whose configuration and parameters apply.
        trainer (Trainer): Trainer holding the model and its selected prediction state.
        path (str): Component path within the selected predictor tree.
        kind (str): Source type, independent or joint.
        rating_api (str): Rating method to invoke, such as predict or predict_raw.
    """
    model: object
    trainer: object
    path: str
    kind: str
    # The parent's existing rating API, not a user-selectable metric mode.
    rating_api: str = 'predict'

    @property
    def fields(self):
        """Exclude the overall label from the ordered criterion fields.

        Returns:
            tuple: Criterion field names in prediction order.
        """
        overall = self.trainer.coverage_context.overall_field
        return tuple(f for f in self.model.criteria_label if f != overall)


@singledispatch
def criterion_sources(model, trainer, path='root', rating_api='predict'):
    """Find rating-producing components by dispatching on model type.

    Args:
        model (torch.nn.Module): Recommender whose configuration and parameters apply.
        trainer (Trainer): Trainer holding the model and its selected prediction state.
        path (str): Component path within the selected predictor tree. Default is 'root'.
        rating_api (str): Rating method to invoke, such as predict or predict_raw. Default is
            'predict'.

    Returns:
        list: CriterionSource entries, empty for unsupported outputs.

    Raises:
        NotImplementedError: An independent predictor lacks rating semantics.
    """
    return []


@criterion_sources.register(CriteriaRP)
def _independent(model, trainer, path='root', rating_api='predict'):
    """Require a rating-compatible independent AE or NeuMF predictor for each criterion."""
    leaf = model.general_model
    if not (isinstance(leaf, AE) or
            (isinstance(leaf, NeuMF) and isinstance(leaf.sigmoid, torch.nn.Identity)
             and isinstance(leaf.loss, torch.nn.MSELoss))):
        raise NotImplementedError('criterion report requires an explicit rating-semantic independent leaf')
    return [CriterionSource(model, trainer, path, 'independent', rating_api)]


@criterion_sources.register(MONeuMF)
def _joint(model, trainer, path='root', rating_api='predict'):
    """Register the shared multi-output predictor as a rating source."""
    return [CriterionSource(model, trainer, path, 'joint', rating_api)]


@singledispatch
def pending_criterion_roles(model, path='root'):
    """Collect component paths awaiting a criterion reporting policy.

    Args:
        model (torch.nn.Module): Recommender whose configuration and parameters apply.
        path (str): Component path within the selected predictor tree. Default is 'root'.

    Returns:
        list: Paths of unresolved roles among the active model components.
    """
    return []


@pending_criterion_roles.register(MCTF)
def _pending_tensor(model, path='root'):
    """Identify the tensor reconstruction role lacking a criterion report."""
    return [path + '.criterion_reconstruction']


@pending_criterion_roles.register(CombRP)
@pending_criterion_roles.register(CriteriaSort)
def _pending_composite(model, path='root'):
    """Forward unresolved reporting roles from the criterion stage."""
    return pending_criterion_roles(model.criteria_model, path + '.criteria_model')


@pending_criterion_roles.register(HybridRP)
def _pending_hybrid(model, path='root'):
    """Collect unresolved roles from positively weighted children."""
    return [role for slot, (child, weight) in enumerate(zip(model.sub_model, model.ranking_weight))
            if weight for role in pending_criterion_roles(child, path + f'.children[{slot}]')]


@criterion_sources.register(CombRP)
def _combined(model, trainer, path='root', rating_api='predict'):
    """Locate the criterion predictor inside a combined rating model."""
    return criterion_sources(model.criteria_model, trainer.criteria_trainer,
                             path + '.criteria_model', 'predict')


@criterion_sources.register(CriteriaSort)
def _sorted(model, trainer, path='root', rating_api='predict'):
    """Locate the raw criterion predictions used for sorting."""
    return criterion_sources(model.criteria_model, trainer.criteria_trainer,
                             path + '.criteria_model', 'predict_raw')


@criterion_sources.register(HybridRP)
def _hybrid(model, trainer, path='root', rating_api='predict'):
    """Collect sources from the active ensemble slots."""
    result = []
    for slot, (child, child_trainer, weight) in enumerate(zip(
            model.sub_model, trainer.sub_model_trainer, model.ranking_weight)):
        if weight:
            result.extend(criterion_sources(child, child_trainer, path + f'.children[{slot}]'))
    return result


def _rng_state():
    """Fingerprint active random generator states without drawing samples."""
    return {'python': state_fingerprint(random.getstate()),
            'numpy': state_fingerprint(np.random.get_state()),
            'torch_cpu': state_fingerprint(torch.get_rng_state()),
            'cuda': [state_fingerprint(x) for x in torch.cuda.get_rng_state_all()]
                    if torch.cuda.is_available() else []}


def _modes(trainer):
    """Snapshot training flags for the trainer's model components."""
    result = {}
    for source in criterion_sources(trainer.model, trainer):
        models = [source.model]


        result[source.path] = [[m.training for m in model.modules()] for model in models]
    return result


def _source_state(source, field):
    """Describe the selected state for one predictor and field."""
    model, trainer = source.model, source.trainer
    if source.kind == 'independent':
        state = model.trained_weights[field]
        auxiliary = getattr(model, 'trained_histories', {}).get(field)
        epoch = trainer.best_model_state.get('epoch', {}).get(field)


    else:
        state, auxiliary = model.state_dict(), model.other_parameter()
        prediction = getattr(trainer, '_cold_checkpoint_prediction', None)
        epoch = prediction['epoch'] if prediction is not None else trainer.best_model_state.get('epoch')
    return {'parameters': state_fingerprint(state), 'auxiliary': state_fingerprint(auxiliary)}, epoch


def _native_predictions(source, rows):
    """Read predictions from copies of selected models without mutating the originals."""
    model = copy.deepcopy(source.model)
    model.eval()
    fields = source.fields
    result = {f: [] for f in fields}
    context = source.trainer.coverage_context
    uid, iid = context.user_field, context.item_field


    if source.kind == 'independent':
        for field in fields:
            leaf = copy.deepcopy(model.general_model)
            leaf.load_state_dict(model.trained_weights[field])
            leaf.eval()
            if isinstance(leaf, AE):
                leaf.LABEL = field
                leaf.load_other_parameter(copy.deepcopy(model.trained_histories[field]))
                users, inverse = torch.unique(rows[uid], sorted=True, return_inverse=True)
                dense = leaf.reconstruct_users(users.to(model.device))
                value = dense[inverse.to(model.device), (rows[iid].long() - 1).to(model.device)]
                result[field] = [value.detach().cpu()]
            else:
                for start in range(0, len(rows), _REPORT_BATCH_SIZE):
                    chunk = copy.deepcopy(rows[start:start + _REPORT_BATCH_SIZE]).to(model.device)
                    result[field].append(leaf.predict(chunk).detach().cpu())
        if source.rating_api == 'predict' and model.eval_mode == 'labeled':
            result = {f: [torch.clamp(x, model.min_rating_value, model.max_rating_value) for x in values]
                      for f, values in result.items()}
    else:
        for start in range(0, len(rows), _REPORT_BATCH_SIZE):
            chunk = rows[start:start + _REPORT_BATCH_SIZE]
            value = model.forward(chunk[uid].to(model.device), chunk[iid].to(model.device))
            # Joint normal rating boundary, before any overall/Pareto fusion.
            if source.kind == 'joint' and source.rating_api == 'predict' and model.eval_mode == 'labeled':
                value = model.clamp(value)
            for field in fields:
                result[field].append(value[:, model.criteria_label.index(field)].detach().cpu())
    return {f: torch.cat(values) if values else torch.empty(0) for f, values in result.items()}


class PendingCriterionReportDecision(NotImplementedError):
    """Signal that the cleaning policy lacks a defined criterion report."""


class NoCriterionTestObservations(ValueError):
    """Signal an empty observation set for a requested field or fold."""


def criterion_test_report(trainer, physical_test_rows, provenance='independent_test'):
    """Evaluate selected rating predictors on the original evaluation rows.

    Args:
        trainer (Trainer): Trainer holding the model and its selected prediction state.
        physical_test_rows (Interaction): Original evaluation rows before filtering by coverage.
        provenance (str): Label describing the source of the evaluation rows. Default is
            'independent_test'.

    Returns:
        dict: Per-role and per-field error and observation statistics.

    Raises:
        PendingCriterionReportDecision: Imputed ratings lack observation provenance.
        NoCriterionTestObservations: A required field has no observations.
        FloatingPointError: Predictions contain nonfinite values.
        RuntimeError: Reporting changes selected state or random generator state.
    """
    config = trainer.config
    cold_start_policy(config)
    sources = [source for source in criterion_sources(trainer.model, trainer) if source.fields]
    if not sources:
        return None
    if not uses_best_selection(config):
        split = (config.get('eval_args') or {}).get('split') or {}
        protocol = ('legacy' if 'CV' in split and config.get('cv_protocol') == 'legacy'
                    else 'benchmark' if config.get('benchmark_filename') else next(iter(split), 'unknown'))
        return {'availability': 'unavailable', 'protocol': protocol,
                'source_state': 'current/last', 'required_state': 'immutable_best',
                'original_task_metrics': 'unchanged',
                'reason': 'this protocol evaluates current/last state and does not restore an '
                          'immutable selected/best state required by the criterion-report contract'}
    if config.get('criteria_missing_strategy', 'drop_interaction') == 'fill_overall':
        raise PendingCriterionReportDecision('fill_overall criterion TEST report is pending '
                                             'user compatibility decision; no target semantics selected')
    before = {'selected_bundle': selected_bundle(trainer), 'rng': _rng_state(), 'modes': _modes(trainer)}
    rows = copy.deepcopy(physical_test_rows)
    rows['__criterion_test_ordinal'] = torch.arange(len(rows), dtype=torch.long)
    strategy = config.get('cold_start_strategy', 'warm_only')
    missing = config.get('criteria_missing_strategy', 'drop_interaction')
    records = []
    with torch.no_grad():
        for source in sources:
            ctx = source.trainer.coverage_context
            warm = ctx.warm_mask(rows)
            domain = rows[warm] if strategy == 'warm_only' else rows
            native = ctx.warm_mask(domain)
            ratings = _native_predictions(source, domain[native]) if bool(native.any()) else {}
            for field in source.fields:
                dtype = ratings[field].dtype if ratings else next(source.model.parameters()).dtype
                if strategy == 'mean_fallback':
                    prediction = ctx.means(domain, (field,), dtype=dtype, device='cpu')[:, 0]
                    if ratings:
                        prediction[native.cpu()] = ratings[field]
                else:
                    prediction = ratings.get(field, torch.empty(0, dtype=dtype))
                target = domain[field].detach().cpu()
                legal = torch.isfinite(target)
                if not torch.isfinite(prediction[legal]).all():
                    raise FloatingPointError(f'nonfinite criterion TEST prediction: {source.path}/{field}')
                error = prediction[legal].double() - target[legal].double()
                n = int(legal.sum())
                if not n:
                    raise NoCriterionTestObservations(
                        f'criterion TEST N=0: fold={trainer.fold_id}, '
                        f'predictor={source.path}, criterion={field}; user decision required')
                native_n = int((native.cpu() & legal).sum())
                sae, sse = float(error.abs().sum()), float(error.square().sum())
                state, epoch = _source_state(source, field)
                gt = {f: domain[f].detach().cpu()[legal] for f in
                      (ctx.user_field, ctx.item_field, '__criterion_test_ordinal', field)}
                records.append({'predictor_path': source.path,
                                'predictor_class': type(source.model).__name__,
                                'criterion_field': field, 'phase': 'TEST',


                                'n': n, 'native_n': native_n, 'fallback_n': n - native_n,
                                'sum_abs_error': sae, 'sum_squared_error': sse,
                                'mae': sae / n,
                                'rmse': float(np.sqrt(sse / n)),
                                'fit_fingerprint': ctx.fit_fingerprint,
                                'ordered_test_gt_fingerprint': state_fingerprint(gt),
                                'vocab_fingerprint': ctx.vocab_fingerprint,
                                'selected_state': state, 'selected_epoch': epoch})
    after = {'selected_bundle': selected_bundle(trainer), 'rng': _rng_state(), 'modes': _modes(trainer)}
    if before != after:
        raise RuntimeError('criterion TEST reporting changed selected state or RNG')
    return {'dataset': config['dataset'],
                  'root_model': type(trainer.model).__name__, 'fold': trainer.fold_id,
                  'phase': 'TEST', 'selection_strategy': 'warm_only',
                  'cold_start_strategy': strategy, 'criteria_missing_strategy': missing,
                  'target_derived_imputation': missing == 'fill_overall',
                  'test_provenance': provenance, 'criteria': records,
                  'source_protection': {'before': state_fingerprint(before),
                                        'after': state_fingerprint(after),
                                        'selected_state_rng_modes_unchanged': True}}


def test_rows(split, config):
    """Copy the physical evaluation rows and identify their source.

    Args:
        split (sequence): Dataset partitions in training, validation and test order.
        config (MCConfig or dict): Resolved field names, model options and execution settings.

    Returns:
        tuple: Interaction rows and provenance, or two nulls when no split applies.
    """
    if not hasattr(split[2], 'inter_feat'):
        # Lightweight workflow doubles have no observation domain to report.
        # Preserve their original evaluation/failure behavior, not a fake N=0.
        return None, None
    if len(split[2].inter_feat):
        return copy.deepcopy(split[2].inter_feat), 'independent_test'
    if config.get('cv_protocol') == 'legacy' and 'CV' in config['eval_args']['split']:
        return copy.deepcopy(split[1].inter_feat), 'legacy_outer_test_also_used_for_selection'
    request = config['eval_args']['split']
    if 'CV' in request or ('RS' in request and len(request['RS']) >= 3 and request['RS'][2] > 0):
        # A requested TEST partition that happens to be empty is a real N=0
        # boundary, distinct from a two-way train/validation-only workflow.
        return copy.deepcopy(split[2].inter_feat), 'independent_test'
    return None, None


def emit_test_report(trainer, rows, provenance):
    """Log the fold's criterion report when a compatible source is available.

    Args:
        trainer (Trainer): Trainer holding the model and its selected prediction state.
        rows (Interaction): Observed rating rows for the report.
        provenance (str): Label describing the source of the evaluation rows.

    Returns:
        dict or None: Report or policy notice when applicable.

    Raises:
        NoCriterionTestObservations: A required criterion has no observations.
    """
    if rows is None:
        return None
    try:
        report = criterion_test_report(trainer, rows, provenance)
    except PendingCriterionReportDecision:
        # Stop this reporting path without changing the already-approved primary
        # fill+warm task. This is a WIP pending marker, not approval of F1/F2/F3.
        print('Criterion TEST reporting \u2014 PENDING USER DECISION: fill_overall compatibility', flush=True)
        return {'pending': 'fill_overall criterion-report compatibility', 'fold': trainer.fold_id}
    if report is None:
        return None
    if report.get('availability') == 'unavailable':
        print('Criterion Prediction Metrics \u2014 unavailable', flush=True)
        print(f"protocol={report['protocol']} source_state={report['source_state']} "
              f"required_state={report['required_state']} original_task_metrics=unchanged", flush=True)
        print('reason=' + report['reason'], flush=True)
        return report
    print(f'Criterion Prediction Metrics \u2014 TEST (fold={trainer.fold_id})', flush=True)
    for item in report['criteria']:

        print(f"[Criterion TEST] pipeline={report['root_model']} predictor={item['predictor_path']} "
              f"criterion={item['criterion_field']} MAE={item['mae']} RMSE={item['rmse']} "
              f"N={item['n']} native={item['native_n']} fallback={item['fallback_n']}", flush=True)
    return report


def emit_cv_mean(fold_reports):
    """Combine compatible criterion reports with equal weight per fold.

    Args:
        fold_reports (sequence): Criterion reports in fold order with matching field schemas.

    Returns:
        dict or None: Mean report, availability notice or no report.

    Raises:
        ValueError: Availability or field schemas differ across folds.
        NoCriterionTestObservations: A fold or field has no usable observations.
    """
    folds = [report for report in fold_reports if report is not None]
    if not folds:
        return None
    if len(folds) != len(fold_reports):
        raise NoCriterionTestObservations('criterion TEST report missing a fold; cannot skip folds')
    if any('pending' in report for report in folds):
        return {'pending': 'criterion report compatibility decision'}
    unavailable = [report for report in folds if report.get('availability') == 'unavailable']
    if unavailable:
        if len(unavailable) != len(folds):
            raise ValueError('cannot mix available and unavailable criterion TEST folds')
        return dict(unavailable[0])
    keys = [(x['predictor_path'], x['criterion_field']) for x in folds[0]['criteria']]
    if any([(x['predictor_path'], x['criterion_field']) for x in f['criteria']] != keys for f in folds):
        raise ValueError('criterion TEST schemas differ across folds')
    summary = []
    for index, (path, field) in enumerate(keys):
        entries = [f['criteria'][index] for f in folds]
        if any(not x['n'] for x in entries):
            raise NoCriterionTestObservations(f'criterion TEST N=0 in CV: {path}/{field}')
        values = [{'mae': x['mae'], 'rmse': x['rmse']} for x in entries]
        metrics = calculate_average_metrics(values)['output']
        summary.append(dict(predictor_path=path, criterion_field=field,

                            folds=len(entries), **metrics))
    result = {'dataset': folds[0]['dataset'],
                    'root_model': folds[0]['root_model'], 'phase': 'TEST',
                    'cold_start_strategy': folds[0]['cold_start_strategy'],
                    'criteria_missing_strategy': folds[0]['criteria_missing_strategy'],
                    'target_derived_imputation': folds[0]['target_derived_imputation'],
                    'fold_aggregation': 'existing VALUE unweighted mean; decimal_place=5',
                    'folds': folds, 'cv_summary': summary}
    if len(folds) > 1:
        print('Criterion Prediction Metrics \u2014 TEST CV Mean', flush=True)
        for row in summary:
            print(f"predictor={row['predictor_path']} criterion={row['criterion_field']} "
                  f"MAE_mean={row['mae']} RMSE_mean={row['rmse']}", flush=True)
    return result


class _FoldTrainingResult(tuple):
    """Attach a criterion report to the four-element training result."""
    def __new__(cls, original, criterion_report=None):
        """Construct a tuple with the associated reporting metadata."""
        value = super().__new__(cls, original)
        value.criterion_report = criterion_report
        return value

    def __getnewargs__(self):
        """Keep the report attached when serializing a fold result."""
        return tuple(self), self.criterion_report
