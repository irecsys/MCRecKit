"""Scope history masks and score transformations to eligible candidates."""

from contextlib import contextmanager

from mcreckit.cold_prediction import _candidate_rows


def valid_candidate_mask(interaction, user_field, item_field, history=None):
    """Exclude padding item zero and each user's recorded history.

    Args:
        interaction (Interaction): Aligned user and item rows with any required rating fields on
            the model device.
        user_field (str): Interaction field holding user IDs.
        item_field (str): Interaction field holding item IDs.
        history (dict or None): User IDs mapped to previously seen item IDs. Default is None.

    Returns:
        torch.Tensor: Boolean eligibility mask on the item ID device.
    """
    import torch
    users = interaction[user_field].detach().cpu().tolist()
    items = interaction[item_field]
    valid = [item != 0 and item not in (history or {}).get(user, ())
             for user, item in zip(users, items.detach().cpu().tolist())]
    return torch.tensor(valid, dtype=torch.bool, device=items.device)


@contextmanager
def evaluation_candidates(model, interaction, history_index):
    """Install batch history on nested sorters and restore it even after errors.

    Args:
        model (torch.nn.Module): Recommender whose configuration and parameters apply.
        interaction (Interaction): Input batch with one user identifier per row.
        history_index (tuple): Batch user-row and item-ID tensors identifying history, or None.

    Returns:
        ContextManager: Scope of the supplied batch history.
    """
    sorters, seen = [], set()

    def visit(sorter):
        """Visit a nested state element in the current traversal."""
        if sorter is None or id(sorter) in seen:
            return
        seen.add(id(sorter))
        sorters.append(sorter)
        visit(getattr(sorter, 'sub_sort_algorithm', None))

    for child in model.modules():
        sorter = getattr(child, 'sorting_algorithm', None)
        mixed = 0 < getattr(child, 'sorting_weight', 0) < 1
        if sorter is not None and (sorter.uses_candidate_history or mixed or hasattr(child, '_candidate_mask')):
            visit(sorter)
    if not sorters:
        yield
        return
    users = interaction[model.USER_ID].detach().cpu().tolist()
    history = {}
    if history_index is not None:
        rows, items = history_index
        for row, item in zip(rows.tolist(), items.tolist()):
            history.setdefault(int(users[row]), set()).add(int(item))
    history = {user: frozenset(items) for user, items in history.items()}
    missing = object()
    previous = [(sorter, getattr(sorter, 'candidate_history', missing)) for sorter in sorters]
    try:
        for sorter in sorters:
            sorter.setCandidateHistory(history)
        yield
    finally:
        for sorter, value in previous:
            if value is missing:
                sorter.__dict__.pop('candidate_history', None)
            else:
                sorter.candidate_history = value


def fns_candidate_mask(model, interaction):
    """Find the effective mask for an active dominance-based score path.

    Args:
        model (torch.nn.Module): Recommender whose configuration and parameters apply.
        interaction (Interaction): Aligned user and item rows with any required rating fields on
            the model device.

    Returns:
        torch.Tensor or None: Eligible positions or None if masking is unnecessary.
    """
    return _score_mask(model, interaction, fns_only=True)


def _score_mask(model, interaction, *, fns_only=False):
    # Nested hybrids must discard a candidate placeholder before rescaling.
    """Find an active eligible-candidate mask, descending through weighted children."""
    if not fns_only and hasattr(model, '_candidate_mask'):
        return model._candidate_mask(interaction)
    sorter = getattr(model, 'sorting_algorithm', None)
    active = type(model).__name__ == 'CriteriaSort' or getattr(model, 'sorting_weight', 0) > 0
    if active and getattr(sorter, 'requires_valid_candidates', False):
        return sorter.valid_candidate_mask(interaction)
    for weight, child in zip(getattr(model, 'ranking_weight', ()), getattr(model, 'sub_model', ())):
        if weight > 0:
            mask = _score_mask(child, interaction, fns_only=fns_only)
            if mask is not None:
                return mask
    return None


def scale_fns_scores(model, interaction, scores, scale=None):
    """Restrict score scaling to eligible rows when a model exposes a mask.

    Args:
        model (torch.nn.Module): Recommender whose configuration and parameters apply.
        interaction (Interaction): Aligned user and item rows with any required rating fields on
            the model device.
        scores (torch.Tensor): Score values aligned with the supplied observations.
        scale (Callable or None): Score transformation to apply to eligible positions. Default
            is None.

    Returns:
        torch.Tensor: Scaled scores with the original shape.
    """
    import torch
    scale = scale or model.min_max_scale
    mask = _score_mask(model, interaction)
    if mask is None:
        return scale(scores)
    result = torch.zeros_like(scores)
    mask = mask.to(scores.device)
    if mask.any():
        with _candidate_rows(mask):
            result[mask] = scale(scores[mask])
    return result

def candidate_groups(interaction, user_field, item_field, history=None, layers=None):
    """Gather eligible indices by user and optional score layer.

    Args:
        interaction (Interaction): Aligned user and item rows with any required rating fields on
            the model device.
        user_field (str): Interaction field holding user IDs.
        item_field (str): Interaction field holding item IDs.
        history (dict or None): User IDs mapped to previously seen item IDs. Default is None.
        layers (array-like or None): Optional score per row for subdividing each user's
            candidates. Default is None.

    Returns:
        Iterable: Lists of row indices in first-seen group order.
    """
    users = interaction[user_field].detach().cpu().tolist()
    items = interaction[item_field].detach().cpu().tolist()
    levels = layers.detach().cpu().tolist() if layers is not None else None
    groups = {}
    for index, (user, item) in enumerate(zip(users, items)):
        if item == 0 or item in (history or {}).get(user, ()):
            continue
        key = (user, levels[index]) if levels is not None else user
        groups.setdefault(key, []).append(index)
    return groups.values()


def normalize_candidate_scores(scores, interaction, user_field, item_field, history=None):
    """Scale eligible scores per user to the unit interval, with zero for constants and excluded rows.

    Args:
        scores (torch.Tensor): Score values aligned with the supplied observations.
        interaction (Interaction): Aligned user and item rows with any required rating fields on
            the model device.
        user_field (str): Interaction field holding user IDs.
        item_field (str): Interaction field holding item IDs.
        history (dict or None): User IDs mapped to previously seen item IDs. Default is None.

    Returns:
        torch.Tensor: Normalized scores on the input device in the original shape.

    Raises:
        ValueError: Lengths differ or an eligible score is nonfinite.
    """
    import torch
    flat = scores.reshape(-1)
    if len(flat) != len(interaction):
        raise ValueError('scores and interaction lengths must match')
    normalized = torch.zeros_like(flat)
    for indices in candidate_groups(interaction, user_field, item_field, history):
        values = flat[indices]
        if not torch.isfinite(values).all():
            raise ValueError('effective candidate scores must be finite')
        lower, upper = values.min(), values.max()
        if upper != lower:
            normalized[indices] = (values - lower) / (upper - lower)
    return normalized.reshape_as(scores)
