"""Route rating predictions through the active fold's cold-start policy."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

import torch

_SCOPE = ContextVar('mcreckit_cold_prediction', default=None)
_ROWS = ContextVar('mcreckit_cold_prediction_rows', default=None)
# Explicitly audited pointwise leaves. A LABEL attribute alone does not prove
# that an arbitrary HybridRP child returns a rating rather than a fused score.
_SCALAR_RATING_LEAVES = frozenset((
    'recbole.model.general_recommender.neumf.NeuMF',
    'mcreckit.model.general_recommender.ae.AE',

))


@contextmanager
def prediction_scope(coverage, strategy):
    """Temporarily bind the active fold statistics and cold-start strategy.

    Args:
        coverage (FoldCoverageContext): Statistics computed only from the training partition.
        strategy (str): Final evaluation policy, warm_only or mean_fallback.

    Returns:
        ContextManager: Scope that restores the preceding policy on exit.
    """
    token = _SCOPE.set((coverage, strategy))
    try:
        yield
    finally:
        _SCOPE.reset(token)


def _source(interaction, coverage):
    """Recover the source IDs associated with a rating prediction."""
    if not torch.is_tensor(interaction) and coverage.user_field in interaction and coverage.item_field in interaction:
        return interaction
    source = _ROWS.get()
    if source is None or len(source) != len(interaction):
        raise ValueError('rating adapter requires explicit source user/item row identity')
    return source


def rating_adapter(role):

    """Adapt a rating method for warm rows and optional mean substitution.

    Args:
        role (str): Output role, scalar for one label, vector for several or composite for
            delegation.

    Returns:
        Callable: Decorator preserving the prediction method's arguments.

    Raises:
        ValueError: The wrapped prediction cannot identify source rows or the requested rating
            role.
    """
    def decorate(function):
        """Capture the output role for a rating method."""
        @wraps(function)
        def wrapped(model, interaction, *args, **kwargs):
            """Apply the active evaluation policy and restore the caller's context."""
            scope = _SCOPE.get()
            if scope is None:
                return function(model, interaction, *args, **kwargs)
            coverage, strategy = scope
            source = _source(interaction, coverage)
            token = _ROWS.set(source)
            try:
                actual = role
                if actual == 'composite':
                    return function(model, interaction, *args, **kwargs)
                if actual not in ('scalar', 'vector'):
                    raise ValueError('unknown cold prediction output role')
                warm = coverage.warm_mask(source)
                # Padding is a non-candidate placeholder, not a cold entity.
                # Retaining its old native batch position protects no-cold math.
                users = source[coverage.user_field].detach().cpu().numpy()
                warm_user = torch.as_tensor(coverage.user_seen[users].copy(), device=warm.device)
                native = warm | ((source[coverage.item_field] == 0) & warm_user)
                if bool(native.all()):
                    return function(model, interaction, *args, **kwargs)
                if strategy != 'mean_fallback':
                    raise ValueError('warm_only native prediction received a cold interaction')
                fields = tuple(model.criteria_label) if actual == 'vector' else (getattr(model, 'LABEL', coverage.overall_field),)
                fields = tuple(coverage.overall_field if f is None else f for f in fields)
                prediction = None
                if bool(native.any()):
                    rows_token = _ROWS.set(source[native])
                    try:
                        prediction = function(model, interaction[native], *args, **kwargs)
                    finally:
                        _ROWS.reset(rows_token)
                dtype = prediction.dtype if prediction is not None else next(model.parameters(), torch.empty(0)).dtype
                device = prediction.device if prediction is not None else source[coverage.user_field].device
                result = coverage.means(source, fields, dtype=dtype, device=device)
                if actual == 'scalar':
                    result = result[:, 0]
                if prediction is not None:
                    if actual == 'scalar' and prediction.ndim == 2 and prediction.shape[1] == 1:
                        prediction = prediction[:, 0]
                    result[native.to(result.device)] = prediction
                return result
            finally:
                _ROWS.reset(token)
        wrapped._cold_rating_role = role
        return wrapped
    return decorate


def protocol_predict(model, interaction, raw=False, ranking=False):
    # Ranking is a separate boundary: vector raw APIs may have a composite
    # public prediction (JointRP), so never bypass their sorting composition.
    """Select the available prediction interface and apply the active rating policy.

    Args:
        model (torch.nn.Module): Recommender whose configuration and parameters apply.
        interaction (Interaction): Aligned user and item rows with any required rating fields on
            the model device.
        raw (bool): Request predictions before rating clipping where available. Default is
            False.
        ranking (bool): Request scalar ranking scores where supported. Default is False.

    Returns:
        torch.Tensor: One score per row or a matrix with one column per output field.

    Raises:
        ValueError: Fallback cannot establish the rating field or would replace a probability.
    """
    function = getattr(model, 'predict_raw', model.predict) if raw else model.predict
    if ranking:
        function = getattr(model, 'predict_rank', getattr(model, 'predict_raw', model.predict))
    if hasattr(function, '_cold_rating_role') or _SCOPE.get() is None:
        return function(interaction)
    # Ordinary pointwise leaf APIs have a scalar field-specific rating output.
    identity = type(model).__module__ + '.' + type(model).__name__
    if identity not in _SCALAR_RATING_LEAVES or getattr(model, 'LABEL', None) is None:
        raise ValueError('cold adapter cannot prove the leaf rating field identity')
    if identity == 'recbole.model.general_recommender.neumf.NeuMF' and _SCOPE.get()[1] == 'mean_fallback':
        if not isinstance(getattr(model, 'sigmoid', None), torch.nn.Identity) or not isinstance(getattr(model, 'loss', None), torch.nn.MSELoss):
            raise ValueError('mean_fallback requires a proven rating role: raw NeuMF probability output is unsupported; CriteriaRP Identity/MSE adaptation is required')
    return rating_adapter('scalar')(lambda m, rows: function(rows))(model, interaction)


@contextmanager
def _candidate_rows(indices):
    # Constant-score scaling calls protocol_clamp. Its warm/cold decisions
    # must follow the same subset and row order as the compact scores.
    """Temporarily restrict cold-prediction metadata to the selected rows."""
    scope, source = _SCOPE.get(), _ROWS.get()
    if scope is None or scope[1] != 'mean_fallback' or source is None:
        yield
        return
    token = _ROWS.set(source[indices.to(source[scope[0].user_field].device)])
    try:
        yield
    finally:
        _ROWS.reset(token)


def protocol_clamp(values, lower, upper):
    """Clip native ratings while preserving applicable fallback means.

    Args:
        values (torch.Tensor): Prediction values on the active device.
        lower (float): Inclusive lower rating limit.
        upper (float): Inclusive upper rating limit.

    Returns:
        torch.Tensor: Ratings on the input device with unchanged shape.
    """
    scope, source = _SCOPE.get(), _ROWS.get()
    if scope is None or scope[1] != 'mean_fallback' or source is None:
        return torch.clamp(values, min=lower, max=upper)
    warm = scope[0].warm_mask(source).to(values.device)
    if bool(warm.all()):
        return torch.clamp(values, min=lower, max=upper)
    result = values.clone()
    result[warm] = torch.clamp(values[warm], min=lower, max=upper)
    return result


def candidate_coupled(model):
    """Check whether prediction depends on other candidates in the same batch.

    Args:
        model (torch.nn.Module): Recommender whose configuration and parameters apply.

    Returns:
        bool: True for candidate-dependent scoring.
    """
    return (type(model).__name__ in ('CriteriaSort', 'HybridRP')
            or getattr(model, 'sorting_weight', 0) > 0)
