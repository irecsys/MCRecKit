"""Interpretation of Drechsler2001 pp157-159."""
import numpy as np
import pytest
from mcreckit.model.pareto_sort import FavourRelationGraph


def graph(values, favor='bigger'):
    g = FavourRelationGraph(np.asarray(values), favor)
    g.get_fr_ranks()
    return g


def test_paper_example_4_1():
    g = graph([(8,7,1),(1,9,6),(7,0,9),(1,1,2),(2,1,1)], 'smaller')
    assert {frozenset(c) for c in g.scc_list} == {frozenset([0,1,2]),frozenset([3]),frozenset([4])}
    assert 4 not in g.graph[3] and 3 not in g.graph[4]
    assert g.scc_levels[g._component_labels].tolist() == [2,2,2,1,1]
    assert g.calculate_criteria_rank().tolist() == [1,1,1,2,2]


@pytest.mark.parametrize('n', [1,2,7,100])
def test_identical_vectors_share_first_layer(n):
    g = graph(np.ones((n,4)))
    assert g.scc_levels.tolist() == [1] * n
    assert g.calculate_criteria_rank().tolist() == [1] * n
    assert all(not edges for edges in g.graph.values())


@pytest.mark.parametrize('n', [1,2,17])
def test_total_order_has_one_layer_per_vector_and_is_permutation_invariant(n):
    values = np.arange(n)[:,None].repeat(3, axis=1)
    expected = np.arange(1,n+1)
    assert np.array_equal(graph(values).calculate_criteria_rank(), expected)
    permutation = np.random.RandomState(4).permutation(n)
    assert np.array_equal(graph(values[permutation]).calculate_criteria_rank(), expected[permutation])


def test_bigger_equals_negated_smaller():
    values = np.random.RandomState(2024).randint(-5,6,(101,7))
    a, b = graph(values), graph(-values, 'smaller')
    assert a.graph == b.graph
    assert np.array_equal(a.calculate_criteria_rank(), b.calculate_criteria_rank())


def test_overlapping_cycles_form_one_maximal_component():
    g = FavourRelationGraph(np.zeros((5,2)))
    g.graph = {0:[1],1:[2],2:[0,3],3:[4],4:[2]}
    g.partition_graph(); g.perform_level_sorting()
    assert g.scc_list == [{0,1,2,3,4}]
    assert g.calculate_criteria_rank().tolist() == [1]*5
