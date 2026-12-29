"""Small counterexamples for explicit Pareto methods; no large datasets."""
import numpy as np
import pytest
import torch
from recbole.data import Interaction
from mcreckit.model.pareto_sort import DistanceBestSolution
from test_fast_non_dominated_sort import make_config, make_batch


def test_distance_prefers_ideal_and_does_not_share_ideals_between_users():
    sorter = DistanceBestSolution(make_config())
    interaction, values = make_batch([[[5,5],[4,4],[1,1]], [[2,2],[1,1],[0,0]]])
    scores = sorter.sort(interaction, values)
    assert scores.tolist() == pytest.approx([0,-2**.5,-32**.5,0,-2**.5,-8**.5])
    assert scores[:3].argsort(descending=True).tolist() == [0,1,2]
    np.testing.assert_allclose(scores.numpy(), sorter.sort_gpu(values.numpy(), 3))
    np.testing.assert_allclose(scores[:3], sorter.cpu_sort_algorithm(values[:3].numpy()))


def test_distance_local_groups_padding_and_masked_history():
    sorter = DistanceBestSolution(make_config())
    interaction = Interaction({'user_id':torch.tensor([1,2,1,2,1,1]),
                               'item_id':torch.tensor([1,1,2,2,0,3])})
    values = torch.tensor([[4.,4.],[2,2],[1,1],[1,1],[100,100],[99,99]])
    sorter.setCandidateHistory({1:{3}})
    scores = sorter.sort(interaction, values)
    assert scores.tolist() == pytest.approx([0,0,-18**.5,-2**.5,0,0])
    assert sorter.sort(interaction,values,dominated_scores=torch.arange(6)).eq(0).all()
    single, ratings = make_batch([[[1,1]]])
    assert sorter.sort(single, ratings).tolist() == [0.]
    empty = Interaction({'user_id':torch.tensor([],dtype=torch.long),'item_id':torch.tensor([],dtype=torch.long)})
    assert sorter.sort(empty,torch.empty(0,2)).numel() == 0


def test_crowding_is_per_user_and_boundary_strictly_above_finite():
    from mcreckit.model.pareto_sort import CrowdingDistanceRanking
    sorter = CrowdingDistanceRanking(make_config())
    a = [[1,1],[2,2],[3,3],[4,4]]
    b = [[1,4],[2,3],[3,2],[4,1]]
    single, values = make_batch([a])
    together, all_values = make_batch([a,b])
    expected = sorter.sort(single, values)
    assert torch.equal(expected, sorter.sort(together, all_values)[:4])
    assert expected[0] == expected[-1] == 1.
    assert 0 <= expected[1] < expected[0] and expected[1] == expected[2]
    # Reordering a batch cannot mix candidate populations.
    order = torch.tensor([0,4,1,5,2,6,3,7])
    shuffled = sorter.sort(together[order], all_values[order])
    assert torch.equal(shuffled[order.argsort()], sorter.sort(together,all_values))


@pytest.mark.parametrize('values', [[[1.,1.]], [[1.,1.],[5.,5.]], [[3.,3.]]*4])
def test_crowding_all_boundary_and_all_equal_remain_finite(values):
    from mcreckit.model.pareto_sort import CrowdingDistanceRanking
    sorter = CrowdingDistanceRanking(make_config())
    interaction, ratings = make_batch([values])
    scores = sorter.sort(interaction, ratings)
    assert torch.isfinite(scores).all() and scores.unique().numel() == 1
    if len(values) <= 2:assert scores.eq(1).all()


def test_crowding_local_interface_and_candidate_mask():
    from mcreckit.model.pareto_sort import CrowdingDistanceRanking, FastNonDominatedSort
    sorter = CrowdingDistanceRanking(make_config())
    interaction, values = make_batch([[[1,1],[2,2],[3,3],[4,4]]])
    sorter.setCandidateHistory({1:{4}})
    scores = sorter.sort(interaction, values, dominated_scores=torch.tensor([0,0,1,1]))
    assert scores.tolist() == [1,1,1,0]
    root = FastNonDominatedSort(make_config(sub_sort='CrowdingDistanceRanking',local_sort=True))
    assert root.uses_candidate_history
    assert torch.isfinite(root.sort(interaction,values)).all()
    empty = Interaction({'user_id':torch.tensor([],dtype=torch.long),'item_id':torch.tensor([],dtype=torch.long)})
    assert sorter.sort(empty,torch.empty(0,2)).numel() == 0


def fitness_functions(count):
    return [{'func':'lp_norm','params':{'p':2,'weight':[.5,.5]}} for _ in range(count)]


@pytest.mark.parametrize('count', [1,2,3,5])
def test_layering_handles_any_k_and_assigns_all_candidates(count):
    from mcreckit.model.pareto_sort import LayeringRanking
    sorter = LayeringRanking(make_config(fitness_functions=fitness_functions(count)))
    values = np.array([[5,5],[4,4],[3,3],[2,2],[1,1]])
    # Repeated winners must be removed once per layer, not once per column.
    assert sorter.cpu_sort_algorithm(values).tolist() == [4,3,2,1,0]
    interaction, ratings = make_batch([values.tolist(), [[2,2],[1,1],[0,0],[-1,-1],[-2,-2]]])
    assert sorter.sort(interaction,ratings).tolist() == [4,3,2,1,0]*2
    assert sorter.sort_gpu(ratings.numpy(),5).tolist() == [4,3,2,1,0]*2


def test_layering_collects_union_before_removal_and_ties_by_item_id():
    from mcreckit.model.pareto_sort import LayeringRanking
    config = make_config(fitness_functions=[{'func':'lp_norm','params':{'p':1,'weight':[.99,.01]}},
                                           {'func':'lp_norm','params':{'p':1,'weight':[.01,.99]}}])
    sorter = LayeringRanking(config)
    assert sorter.cpu_sort_algorithm(np.array([[5,1],[1,5],[3,3],[1,1]])).tolist() == [2,2,1,0]
    data = Interaction({'user_id':torch.ones(3,dtype=torch.long),'item_id':torch.tensor([9,1,5])})
    scores = sorter.sort(data,torch.ones(3,2))
    assert scores.tolist() == [0,2,1]
    order = torch.tensor([2,0,1])
    assert torch.equal(sorter.sort(data[order],torch.ones(3,2))[order.argsort()],scores)


def test_pbi_projection_has_zero_perpendicular_cost_on_weight_ray():
    from mcreckit.model.pareto_sort import MultiCriteriaSort
    assert MultiCriteriaSort.pbi_norm(np.array([[4.,4.]]),np.array([5.,5.]),[.5,.5],5).tolist() \
        == pytest.approx([2**.5])


@pytest.mark.parametrize('functions', [[],[{'func':'lp_norm','params':{'p':0,'weight':[.5,.5]}}],
    [{'func':'pbi_norm','params':{'theta':5,'weight':[1.]}}]])
def test_layering_rejects_invalid_fitness_configuration(functions):
    from mcreckit.model.pareto_sort import LayeringRanking
    with pytest.raises(ValueError):LayeringRanking(make_config(fitness_functions=functions))


def test_true_ar_mr_use_competition_ranks_and_preserve_raw_compatibility(caplog):
    import logging
    from mcreckit.model.pareto_sort import AverageRanking, MaximumRanking, AverageRankRanking, BestRankRanking
    interaction, values = make_batch([[[5,5],[5,4],[4,4]]])
    assert AverageRankRanking.criterion_ranks(values.numpy()).tolist() == [[1,1],[1,2],[3,2]]
    assert AverageRankRanking(make_config()).sort(interaction,values).tolist() == [-2,-3,-5]
    assert BestRankRanking(make_config()).sort(interaction,values).tolist() == [-1,-1,-2]
    with caplog.at_level(logging.INFO):
        avg, maximum = AverageRanking(make_config()), MaximumRanking(make_config())
    assert torch.equal(avg.sort(interaction,values,None),values.mean(dim=1))
    assert torch.equal(maximum.sort(interaction,values,None),values.max(dim=1).values)
    assert 'raw mean' in caplog.text and 'raw maximum' in caplog.text
    # The raw mean and rank sum are different methods, not a sign correction.
    data, outliers = make_batch([[[100,1],[2,2],[1,3]]])
    assert avg.sort(data,outliers,None).unique().numel() == 2
    assert AverageRankRanking(make_config()).sort(data,outliers).unique().numel() == 1


@pytest.mark.parametrize('name',['AverageRankRanking','BestRankRanking'])
def test_rank_methods_are_per_user_local_and_exclude_history(name):
    import mcreckit.model.pareto_sort as methods
    sorter = getattr(methods,name)(make_config())
    data, values = make_batch([[[5,5],[5,4],[4,4]], [[1,1],[2,2],[3,3]]])
    single = sorter.sort(data[:3],values[:3])
    assert torch.equal(single,sorter.sort(data,values)[:3])
    sorter.setCandidateHistory({1:{1}})
    filtered = sorter.sort(data,values)
    # After masking item1, the remaining user1 ranks are (1,1)/(2,1).
    # MR legitimately ties both at best rank1; AR sums distinguish them.
    expected_scores = {'AverageRankRanking': [0,-2,-3,-6,-4,-2],
                       'BestRankRanking': [0,-1,-1,-3,-2,-1]}
    assert filtered.tolist() == expected_scores[name]
    levels = torch.arange(len(values))
    expected = -values.shape[1] if name == 'AverageRankRanking' else -1
    local = sorter.sort(data,values,dominated_scores=levels)
    assert local[1:].eq(expected).all()


def test_gd_retains_equation_13_gain_direction_instead_of_prose_detriment():
    from mcreckit.model.pareto_sort import GlobalDetriment
    sorter = GlobalDetriment(make_config())
    interaction, values = make_batch([[[5,1],[4,4],[3,3]]])
    # Positive gains: A=(1+2), B=(3+2), C=(2+0). High is good.
    assert sorter.cpu_sort_algorithm(values.numpy()).tolist() == [3,5,2]
    assert sorter.sort(interaction,values,None).tolist() == [3,5,2]


def test_global_detriment_rewards_total_leads():
    """The gain and deficit conventions select A and B, respectively."""
    from mcreckit.model.pareto_sort import GlobalDetriment

    method = GlobalDetriment(make_config())
    rows, scores = make_batch([[[5, 1], [3, 3], [2, 2]]])
    gains = method.sort(rows, scores, None)
    assert gains.tolist() == [5, 4, 1]
    assert method.cpu_sort_algorithm(scores.numpy()).tolist() == gains.tolist()
    deficits = (scores[None, :, :] - scores[:, None, :]).clamp_min(0).sum(dim=(1, 2))
    assert deficits.tolist() == [3, 2, 5]
    assert gains.argmax().item() == 0
    assert deficits.argmin().item() == 1
