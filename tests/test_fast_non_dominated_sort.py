"""FastNonDominatedSort.

Rank Score(u, i) = number of items that item i dominates in user u's candidate list
(Zheng & Wang, IEEE Access 2022, Eq. 6-7); with sub sorting,
HybridScore = Score_major + Score_sub with Score_sub in [0, 1) (Zheng & Wang, arXiv:2306.11233, Eq. 15).
"""
import numpy as np
import pytest
import torch
from recbole.data.interaction import Interaction

from mcreckit.model.pareto_sort import FastNonDominatedSort, OverallRatingRanking

N_ITEMS = 5

# Hand-built example, two criteria per item, one candidate list per user (all users share the same items,
# as in full-sort evaluation).
# user 1: T1 dominates all others -> 4; T2 and T5 dominate T3 and T4 and are incomparable -> 2 each;
#         T4 dominates T3 -> 1; T3 dominates nothing -> 0.
# user 2: two identical items do not dominate each other.
USER1 = [[5, 5], [4, 3], [2, 2], [3, 2], [3, 5]]
USER2 = [[1, 1], [1, 1], [2, 1], [3, 3], [2, 2]]
EXPECTED_COUNTS = [4, 2, 0, 1, 2] + [0, 0, 2, 4, 3]


class _Config(dict):
    """Mimic RecBole Config: missing keys read as None."""

    def __getitem__(self, key):
        return self.get(key)


def make_config(**kwargs):
    config = _Config(topk=[10], device=torch.device('cpu'), USER_ID_FIELD='user_id', ITEM_ID_FIELD='item_id',
                     MULTI_LABEL_FIELD=['c1', 'c2'], error_margin=0, sub_sort=None)
    config.update(kwargs)
    return config


def make_batch(user_ratings):
    num_users = len(user_ratings)
    num_items = len(user_ratings[0])
    interaction = Interaction({
        'user_id': torch.arange(1, num_users + 1).repeat_interleave(num_items),
        'item_id': torch.arange(1, num_items + 1).repeat(num_users),
    })
    ratings = torch.tensor(np.concatenate(user_ratings), dtype=torch.float32)
    return interaction, ratings


def test_cpu_path_counts_dominated_items():
    sorter = FastNonDominatedSort(make_config())
    interaction, ratings = make_batch([USER1, USER2])
    counts = sorter.sort_algorithm(interaction, ratings)
    assert np.asarray(counts).tolist() == EXPECTED_COUNTS


def test_sort_scales_counts_by_batch_size():
    sorter = FastNonDominatedSort(make_config())
    interaction, ratings = make_batch([USER1, USER2])
    scores = sorter.sort(interaction, ratings)
    assert torch.allclose(scores.double(), torch.tensor(EXPECTED_COUNTS, dtype=torch.float64) / len(ratings))


def test_torch_path_matches_hand_example():
    sorter = FastNonDominatedSort(make_config())
    interaction, ratings = make_batch([USER1, USER2])
    assert sorter.non_dominated_sort_gpu(interaction, ratings).tolist() == EXPECTED_COUNTS


def test_cpu_path_matches_torch_path_on_random_ratings():
    rng = np.random.RandomState(0)
    users = [rng.randint(1, 6, size=(30, 4)) for _ in range(4)]
    sorter = FastNonDominatedSort(make_config(MULTI_LABEL_FIELD=['c1', 'c2', 'c3', 'c4']))
    interaction, ratings = make_batch(users)
    cpu = np.asarray(sorter.sort_cpu(interaction, ratings))
    gpu = np.asarray(sorter.non_dominated_sort_gpu(interaction, ratings))
    np.testing.assert_array_equal(cpu, gpu)


def _assert_major_then_sub_order(scores, counts, sub_scores, num_items):
    """Within each user: more dominated items ranks higher; equal counts are ordered by the sub score."""
    for start in range(0, len(scores), num_items):
        for i in range(start, start + num_items):
            for j in range(start, start + num_items):
                if counts[i] > counts[j] or (counts[i] == counts[j] and sub_scores[i] > sub_scores[j]):
                    assert scores[i] > scores[j], (i, j)


def test_sub_sort_only_breaks_ties():
    sorter = FastNonDominatedSort(make_config(sub_sort='AverageRanking'))
    interaction, ratings = make_batch([USER1, USER2])
    scores = sorter.sort(interaction, ratings).tolist()
    # user 1: T5 (avg 4.0) above T2 (avg 3.5) though both dominate two items; T4 (avg 2.5) stays below them
    assert [i for i in sorted(range(N_ITEMS), key=lambda i: -scores[i])] == [0, 4, 1, 3, 2]
    # the integer part is still the Pareto rank score
    assert [int(s * len(ratings)) for s in scores] == EXPECTED_COUNTS
    _assert_major_then_sub_order(scores, EXPECTED_COUNTS, ratings.mean(dim=1).tolist(), N_ITEMS)


def test_sub_sort_on_random_ratings():
    rng = np.random.RandomState(1)
    users = [rng.randint(1, 6, size=(20, 3)) for _ in range(3)]
    sorter = FastNonDominatedSort(make_config(MULTI_LABEL_FIELD=['c1', 'c2', 'c3'], sub_sort='AverageRanking'))
    interaction, ratings = make_batch(users)
    counts = np.asarray(sorter.sort_cpu(interaction, ratings)).tolist()
    scores = sorter.sort(interaction, ratings).tolist()
    _assert_major_then_sub_order(scores, counts, ratings.mean(dim=1).tolist(), 20)


def test_overall_rating_ranking_prefers_higher_overall():
    sorter = OverallRatingRanking(make_config())
    interaction, ratings = make_batch([USER1])
    overall = torch.tensor([1.0, 5.0, 3.0, 2.0, 4.0])
    scores = sorter.sort(interaction, ratings, overall)
    assert scores.argsort(descending=True).tolist() == [1, 4, 2, 3, 0]
    assert scores.min() >= 0 and scores.max() < 1


@pytest.mark.parametrize('sub_sort', ['OverallRatingRanking'])
def test_overall_rating_sub_sort_breaks_ties_by_overall(sub_sort):
    sorter = FastNonDominatedSort(make_config(sub_sort=sub_sort))
    interaction, ratings = make_batch([USER1])
    overall = torch.tensor([5.0, 4.0, 1.0, 2.0, 3.0])
    scores = sorter.sort(interaction, ratings, overall).tolist()
    # T2 and T5 both dominate two items; T2 has the higher overall rating
    assert scores[1] > scores[4]
    _assert_major_then_sub_order(scores, EXPECTED_COUNTS[:N_ITEMS], overall.tolist(), N_ITEMS)


@pytest.mark.parametrize('margin,values,expected', [
    (0., [[5.,4.5],[4.5,5.]], [0,0]),
    (.5, [[5.,4.5],[4.5,5.]], [1,1]),  # relaxed mutual dominance
    (.5, [[5.,5.],[4.5,4.5]], [1,0]),  # shifted equality alone is not strict
    (.5, [[5.,5.],[5.,5.]], [0,0]),  # identical originals never dominate
    (1., [[-3.,-2.],[-2.5,-2.5]], [1,1]),
])
def test_additive_g_definition_is_independent_and_strict(margin, values, expected):
    sorter = FastNonDominatedSort(make_config(error_margin=margin))
    interaction, ratings = make_batch([values])
    assert sorter.sort_cpu(interaction,ratings).tolist() == expected
    assert sorter.non_dominated_sort_gpu(interaction,ratings).tolist() == expected


@pytest.mark.parametrize('margin',[0.,.1,.5,2.])
def test_additive_g_cpu_torch_parity_on_fractional_and_duplicate_values(margin):
    rng = np.random.RandomState(35)
    users = [rng.uniform(-3,7,(17,2)).astype(np.float32) for _ in range(2)]
    users[0][2] = users[0][1]
    sorter = FastNonDominatedSort(make_config(error_margin=margin))
    interaction, ratings = make_batch(users)
    np.testing.assert_array_equal(sorter.sort_cpu(interaction,ratings),
                                  sorter.non_dominated_sort_gpu(interaction,ratings))


@pytest.mark.parametrize('margin',[-.1,float('inf'),float('nan')])
def test_additive_g_rejects_invalid_margins(margin):
    with pytest.raises(ValueError,match='additive'):
        FastNonDominatedSort(make_config(error_margin=margin))
