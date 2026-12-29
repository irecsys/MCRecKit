"""Validation eligibility, collision handling and deterministic local sampling."""

import numpy as np
import pytest

from mcreckit.data.dataset.positive_loo import EXTRA_STREAM, positive_loo_rows, validation_roles


def test_only_eligible_users_get_a_positive():
    """A single observation stays in training and the threshold is inclusive."""
    users = np.array([1, 2, 2, 3, 3, 4, 4, 4])
    items = np.arange(8)
    ratings = np.array([5, 3, 1, 4, 1, 2, 4, 5])
    row_ids = items + 100
    for seed in range(16):
        top, valid = validation_roles(row_ids, users, items, ratings >= 4, seed, 'positive_loo', 'keep')
        assert len(top) == 2 and top[0] == 103 and top[1] in (106, 107)
        np.testing.assert_array_equal(top, valid)


def test_competing_users_redraw_from_live_counts():
    """Only one shared occurrence may leave training. A unique first choice has a fallback."""
    users = np.repeat([1, 2, 3, 4], 2)
    items = np.array([1, 2, 1, 3, 4, 5, 4, 6])
    positive = np.array([True, False, True, False, True, True, False, False])
    rows = np.arange(len(users))
    for seed in range(32):
        keep = positive_loo_rows(rows, users, items, positive, seed, 'keep')
        safe = positive_loo_rows(rows, users, items, positive, seed, 'redraw')
        assert set(users[keep]) == {1, 2, 3}
        assert len(safe) == 2 and 4 in safe and len(set(safe) & {0, 2}) == 1
        assert set(items[np.setdiff1d(rows, safe)]) == set(items)
        reverse = positive_loo_rows(rows[::-1], users[::-1], items[::-1], positive[::-1], seed, 'redraw')
        np.testing.assert_array_equal(safe, reverse)


def test_second_pass_cannot_remove_last_occurrence_even_for_one_user():
    """Two individually safe draws of the same item are not jointly safe."""
    users = np.array([1, 1, 1])
    items = np.array([7, 7, 8])
    rows = np.arange(3)
    positive = np.ones(3, dtype=bool)
    for seed in range(20):
        top, valid = validation_roles(rows, users, items, positive, seed, 'positive_plus_rating', 'redraw')
        assert top.tolist() in ([0], [1])
        np.testing.assert_array_equal(valid, top)


def test_original_user_counts_and_rating_only_users():
    """A missing safe positive does not disqualify a user with three observations."""
    users = np.array([1, 1, 1, 2, 2, 3, 4, 4, 4])
    items = np.array([1, 2, 3, 2, 3, 5, 5, 2, 3])
    positive = np.array([True, False, False, False, False, True, False, False, False])
    for seed in range(12):
        top, valid = validation_roles(np.arange(9), users, items, positive, seed,
                                      'positive_plus_rating', 'redraw')
        assert not len(top)
        np.testing.assert_array_equal(users[valid], [1, 4])
        assert not positive[valid].any()


@pytest.mark.parametrize('seed', [0, 1, 99, 2**32 - 1])
def test_both_draws_are_canonical_and_use_separate_streams(seed):
    """Verify exact role order, the independent second stream and all cross-pass counts."""
    users = np.repeat(np.arange(1, 41), np.tile([1, 2, 3, 4, 5], 8))
    rows = np.arange(len(users))
    items = 1 + rows % 17
    positive = (rows % 3 != 2) & (users % 4 != 0)

    def draw(strategy, order):
        return validation_roles(order, users[order], items[order], positive[order], seed, strategy, 'redraw')

    one, first = draw('positive_loo', rows)
    rank, rating = draw('rating_loo', rows)
    top, valid = draw('positive_plus_rating', rows)
    np.testing.assert_array_equal(one, first)
    np.testing.assert_array_equal(top, one)
    np.testing.assert_array_equal(rank, rating[positive[rating]])
    np.testing.assert_array_equal(valid[:len(top)], top)
    remaining = np.setdiff1d(rows, top)
    eligible = np.bincount(users)[users[remaining]] >= 3
    second = positive_loo_rows(remaining, users[remaining], items[remaining], eligible,
                               (seed + EXTRA_STREAM) % (2**32), 'redraw')
    np.testing.assert_array_equal(valid[len(top):], second)
    assert len(set(users[second])) == len(second)
    assert len(set(valid)) == len(valid)
    assert (np.bincount(users[valid], minlength=41)[np.bincount(users) < 2] == 0).all()
    assert (np.bincount(users[valid], minlength=41)[np.bincount(users) == 2] <= 1).all()
    for strategy, left, right in [('positive_loo', one, first), ('rating_loo', rank, rating),
                                  ('positive_plus_rating', top, valid)]:
        a, b = draw(strategy, np.random.RandomState(34).permutation(rows))
        np.testing.assert_array_equal(a, left)
        np.testing.assert_array_equal(b, right)
        assert len(set(users[left])) == len(left)
        assert positive[left].all()
        fit = np.setdiff1d(rows, right)
        assert set(users[fit]) == set(users)
        assert set(items[fit]) == set(items)


@pytest.mark.parametrize('strategy,policy', [('bad', 'redraw'), ('positive_loo', 'skip'),
                                             ('rating_loo', 'keep'), ('positive_plus_rating', 'keep')])
def test_sampler_rejects_incompatible_arguments(strategy, policy):
    """Direct sampler calls must also reject unknown or unsafe modes."""
    array = np.arange(3)
    with pytest.raises(ValueError):
        validation_roles(array, array, array, array > 0, 5, strategy, policy)
