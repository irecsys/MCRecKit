"""Keep selected model state fixed across warm and cold evaluation views."""

from functools import wraps
from pathlib import Path
import hashlib
import json
import copy

import numpy as np
import torch

from .cold_prediction import prediction_scope, _SCOPE


def state_fingerprint(value):
    """Hash nested state including array values, shapes and data types.

    Args:
        value (object): Value or nested state to inspect or convert.

    Returns:
        str: Hexadecimal digest for comparing two snapshots.
    """
    digest = hashlib.sha256()
    def visit(v):
        """Visit a nested state element in the current traversal."""
        if torch.is_tensor(v):
            a = v.detach().cpu().contiguous().numpy()
            digest.update(str(a.dtype).encode()); digest.update(str(a.shape).encode()); digest.update(a.tobytes())
        elif isinstance(v, np.ndarray):
            a = np.ascontiguousarray(v)
            digest.update(str(a.dtype).encode()); digest.update(str(a.shape).encode()); digest.update(a.tobytes())
        elif isinstance(v, dict):
            for key in sorted(v, key=str):
                digest.update(str(key).encode()); visit(v[key])
        elif isinstance(v, (tuple, list)):
            for child in v:
                visit(child)
        else:
            digest.update(repr(v).encode())
    visit(value)
    return digest.hexdigest()


def selected_bundle(trainer):
    """Collect selected parameters and auxiliary state for each trainer path.

    Args:
        trainer (Trainer): Trainer holding the model and its selected prediction state.

    Returns:
        dict: Model identity and prediction state by path, including per-criterion weights.
    """
    result, seen = {}, set()
    def visit(current, path):
        """Visit a nested state element in the current traversal."""
        if id(current) in seen:
            return
        seen.add(id(current))
        model = current.model
        parameters = dict(model.state_dict())
        # CriteriaRP swaps its reusable general-model workspace per criterion.
        # Its authoritative selected predictor is the immutable per-label state

        from .model.multi_criteria_recommender.criteriarp import CriteriaRP
        for prefix, child in model.named_modules():
            if isinstance(child, CriteriaRP):
                key = prefix + '.' if prefix else ''
                parameters = {k: v for k, v in parameters.items()
                              if not k.startswith(key + 'general_model.')}
                parameters[key + 'selected_criteria_weights'] = child.trained_weights
                if hasattr(child, 'trained_histories'):
                    parameters[key + 'selected_criteria_histories'] = child.trained_histories

        prediction_source = getattr(current, '_cold_checkpoint_prediction', None)
        result[path] = {'class': type(model).__name__,
                        'epochs': (prediction_source['epoch'] if prediction_source is not None
                                   else current.best_model_state.get('epoch')),
                        'parameters': state_fingerprint(parameters),
                        'runtime_state_dict': state_fingerprint(model.state_dict()),
                        'auxiliary': state_fingerprint(model.other_parameter())}
        for name in ('general_trainer', 'criteria_trainer', 'overall_trainer',
                     'criteria_model_trainer', 'sub_model_trainer'):
            children = getattr(current, name, None)
            if isinstance(children, dict):
                children = children.items()
            elif isinstance(children, (tuple, list)):
                children = enumerate(children)
            else:
                children = [(0, children)] if children is not None else []
            for key, child in children:
                if child is not None:
                    visit(child, path + '/' + name + '/' + str(key))
    visit(trainer, 'root')
    return result


def protocol_evaluation(function):
    """Wrap evaluation in the fold's selection or final prediction policy.

    Args:
        function (Callable): Method to wrap without changing its calling convention.

    Returns:
        Callable: Evaluator with the original call signature and return value.

    Raises:
        ValueError: Cold evaluation lacks the actual training coverage context.
    """
    @wraps(function)
    def wrapped(trainer, eval_data, *args, **kwargs):
        """Apply the active evaluation policy and restore the caller's context."""
        context = getattr(trainer, 'coverage_context', None)
        if context is None:
            context = getattr(getattr(eval_data, 'dataset', None), '_fold_coverage', None)
        if context is None:
            config = getattr(trainer, 'config', {})
            dataset = getattr(eval_data, 'dataset', None)
            if (config.get('_cold_start_contract') is not None or 'cold_start_strategy' in config) and hasattr(dataset, 'field2id_token'):
                built = getattr(trainer, 'built_datasets', None)
                if not built or not hasattr(built[0], 'inter_feat'):
                    raise ValueError('cold-start evaluation requires the actual FIT coverage context; use fit/data_preparation or provide actual FIT in built_datasets')
                from .data.coverage import FoldCoverageContext
                context = FoldCoverageContext.from_dataset(built[0], config)
        if context is None:
            return function(trainer, eval_data, *args, **kwargs)
        from .config.cold_start import cold_start_policy
        contract = cold_start_policy(trainer.config)
        inherited = _SCOPE.get()
        strategy = ('warm_only' if trainer._cold_selecting else
                    inherited[1] if inherited is not None else contract['evaluation_strategy'])
        if strategy != contract['evaluation_strategy']:
            effective = dict(getattr(trainer.config, 'final_config_dict', trainer.config))
            effective['cold_start_strategy'] = strategy
            cold_start_policy(effective)
        trainer.coverage_context = context
        threshold = (trainer.config.get('threshold') or {}).get(context.overall_field)
        coverage = getattr(eval_data.dataset, '_cold_coverage_record', None)
        if coverage is None:
            physical = getattr(eval_data.dataset, '_cold_physical_heldout', eval_data.dataset)
            coverage = context.coverage(physical.inter_feat, threshold)
        if not trainer._cold_selecting:
            trainer.cold_coverage['evaluation'] = coverage
        if strategy == 'mean_fallback':
            physical = getattr(eval_data.dataset, '_cold_physical_heldout', None)
            if physical is not None:
                from .data.utils import get_dataloader
                view = physical.copy(copy.deepcopy(physical.inter_feat))
                view._fold_coverage = context
                view._cold_evaluation_strategy = 'mean_fallback'
                view._cold_coverage_record = coverage
                eval_data = get_dataloader(trainer.config, 'evaluation')(
                    trainer.config, view, getattr(eval_data, 'sampler', None), shuffle=False)
        if strategy == 'warm_only':
            from .data.coverage import warm_dataset
            from .data.utils import get_dataloader
            view = warm_dataset(eval_data.dataset, context)
            if view is not eval_data.dataset:
                view._cold_coverage_record = coverage
                eval_data = get_dataloader(trainer.config, 'evaluation')(
                    trainer.config, view, getattr(eval_data, 'sampler', None), shuffle=False)
        previous = trainer._cold_evaluation_strategy
        trainer._cold_evaluation_strategy = strategy
        outermost = trainer._cold_evaluation_depth == 0
        if outermost and not trainer._cold_selecting:
            trainer._cold_fallback_counts = dict.fromkeys(trainer._cold_fallback_counts, 0)
            trainer._cold_selected_on_entry = selected_bundle(trainer)
            trainer._cold_selected_before_evaluation = None
            if getattr(trainer.eval_type, 'name', None) == 'VALUE':
                for key, mask in zip(trainer._cold_fallback_counts, context.categories(eval_data.dataset.inter_feat)):
                    trainer._cold_fallback_counts[key] = int(mask.sum())
        trainer._cold_evaluation_depth += 1
        try:
            with prediction_scope(context, strategy):
                result = function(trainer, eval_data, *args, **kwargs)
        finally:
            trainer._cold_evaluation_depth -= 1
            trainer._cold_evaluation_strategy = previous
        if outermost and not trainer._cold_selecting:
            from .utils.run_status import atomic_write
            metadata = dict(context.metadata(strategy), coverage=trainer.cold_coverage,
                            prediction_state_provenance=getattr(trainer, '_cold_checkpoint_prediction', None),
                            selected_bundle_on_entry=trainer._cold_selected_on_entry,
                            selected_bundle_before_evaluation=trainer._cold_selected_before_evaluation,
                            selected_bundle=selected_bundle(trainer),

                            fallback_counts=trainer._cold_fallback_counts)
            trainer.cold_protocol_metadata = metadata
            file = Path('log/results') / ('run-' + trainer._checkpoint_run_id + '-fold-' + str(trainer.fold_id) +
                                         '-' + str(trainer.config['model']) + '-evaluation-' + strategy + '-cold-start.json')
            atomic_write(file, json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False))
            trainer.logger.info('Cold-start protocol: %s', json.dumps(metadata, ensure_ascii=False, allow_nan=False))
        return result
    return wrapped


def capture_selected_before_prediction(trainer):
    """Record selected state after restoration and before the first final prediction.

    Args:
        trainer (Trainer): Trainer holding the model and its selected prediction state.

    Returns:
        None.
    """
    if (getattr(trainer, '_cold_evaluation_depth', 0) > 0
            and not trainer._cold_selecting
            and trainer._cold_selected_before_evaluation is None):
        trainer._cold_selected_before_evaluation = selected_bundle(trainer)
