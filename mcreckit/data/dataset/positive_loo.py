"""Sample validation rows from one outer training fold using local random streams."""

from collections import Counter

import numpy as np


EXTRA_STREAM = 0x9E3779B9


def positive_loo_rows(row_ids, users, items, positive, seed, cold_policy):
    """Choose at most one eligible row per user without removing a user's last row.

    Args:
        row_ids (numpy.ndarray): Unique integer row IDs in the outer training fold.
        users (numpy.ndarray): Internal user IDs aligned with row_ids.
        items (numpy.ndarray): Internal item IDs aligned with row_ids.
        positive (numpy.ndarray): Boolean eligibility mask aligned with row_ids.
        seed (int): Local random seed from 0 through 2**32 - 1.
        cold_policy (str): Use ``keep`` for the first shuffled choice or ``redraw``
            to skip choices that would remove the last occurrence of an item.

    Returns:
        numpy.ndarray: Chosen physical row IDs in ascending internal user order.
        Users with fewer than two rows or no admissible choice are absent.

    Raises:
        ValueError: The cold policy or random seed is invalid.
    """
    if cold_policy not in ('keep', 'redraw'):
        raise ValueError(f'run.split.loo_cold_policy={cold_policy!r} must be keep or redraw')
    rng = np.random.RandomState(seed)
    # Canonical row order also lets the cache replay an unordered complement.
    order = np.lexsort((row_ids, users))
    boundaries = np.flatnonzero(np.diff(users[order])) + 1
    preferences = []
    for indices in np.split(order, boundaries):
        if len(indices) < 2:
            continue
        choices = indices[positive[indices]]
        if choices.size:
            rng.shuffle(choices)
            preferences.append(choices)

    if cold_policy == 'keep':
        picked = [choices[0] for choices in preferences]
    else:
        # Count every remaining row, including rows of ineligible users.
        remaining = Counter(items.tolist())
        chosen = {}
        for i in rng.permutation(len(preferences)):
            for pos in preferences[i]:
                item = items[pos]
                if remaining[item] > 1:
                    remaining[item] -= 1
                    chosen[i] = pos
                    break
        picked = [chosen[i] for i in sorted(chosen)]
    return row_ids[np.asarray(picked, dtype=np.int64)]


def validation_roles(row_ids, users, items, positive, seed, strategy, cold_policy):
    """Draw the Top-N targets and the complete set of rating validation rows.

    Args:
        row_ids (numpy.ndarray): Unique physical row IDs of one outer training fold.
        users (numpy.ndarray): Internal user IDs aligned with row_ids.
        items (numpy.ndarray): Internal item IDs aligned with row_ids.
        positive (numpy.ndarray): Boolean mask for ratings at or above the overall
            threshold, aligned with row_ids.
        seed (int): Fold seed from 0 through 2**32 - 1.
        strategy (str): ``positive_loo``, ``rating_loo`` or ``positive_plus_rating``.
        cold_policy (str): ``keep`` or ``redraw`` for positive-only sampling.
            Both strategies that draw arbitrary ratings require ``redraw``.

    Returns:
        tuple: Two arrays of physical row IDs. The first contains at most one
        positive per user. The second includes the first and any rating-only
        rows, even if those rows also reach the relevance threshold.

    Raises:
        ValueError: The strategy, cold policy or random seed is invalid.
    """
    if strategy not in ('positive_loo', 'rating_loo', 'positive_plus_rating'):
        raise ValueError(f'Unknown leave-one-out validation strategy: {strategy!r}')
    if strategy != 'positive_loo' and cold_policy != 'redraw':
        raise ValueError(f'{strategy} requires run.split.loo_cold_policy=redraw')
    eligible = np.ones_like(positive, dtype=bool) if strategy == 'rating_loo' else positive
    first = positive_loo_rows(row_ids, users, items, eligible, seed, cold_policy)
    if strategy == 'rating_loo':
        return first[np.isin(first, row_ids[positive])], first
    if strategy == 'positive_loo':
        return first, first

    # Eligibility uses the original user count, even if no safe positive was
    # available. Recount items after all first draws, then debit each second
    # draw immediately. This handles repeated items within and across users.
    _, inverse, counts = np.unique(users, return_inverse=True, return_counts=True)
    remaining = ~np.isin(row_ids, first)
    second = positive_loo_rows(
        row_ids[remaining], users[remaining], items[remaining], counts[inverse[remaining]] >= 3,
        (int(seed) + EXTRA_STREAM) % (2**32), 'redraw')
    return first, np.concatenate((first, second))
