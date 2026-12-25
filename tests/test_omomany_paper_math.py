"""Approved OMO-Many mathematics; references never call product math helpers."""
from conftest import case
import copy
import math

import numpy as np
import pytest
import torch
from recbole.data.interaction import Interaction

from mcreckit.model.multi_criteria_recommender.omomany import OMOMany


class TinyDataset:
    def num(self, field):
        return 4 if field == 'user_id' else 6


@pytest.fixture
def cfg():
    c = case('omo', 'itm', config_dict={'use_gpu': False})
    c['MULTI_LABEL_FIELD'] = ['c1', 'c2', 'c3', 'c4']
    c['k_neighbors'] = 2
    return c


def model(cfg, fields=4):
    cfg = copy.deepcopy(cfg)
    cfg['MULTI_LABEL_FIELD'] = [f'c{i+1}' for i in range(fields)]
    return OMOMany(cfg, TinyDataset())


def observations():
    return Interaction({
        'user_id': torch.tensor([1, 1, 1, 2, 2, 2, 3, 3, 3]),
        'item_id': torch.tensor([1, 2, 3, 1, 2, 4, 1, 3, 4]),
        'rating': torch.tensor([1., 5., 3., 3., 4., 2., 2., 4., 5.]),
        'c1': torch.tensor([1., 2., 3., 4., 5., 1., 3., 5., 2.]),
        'c2': torch.tensor([4., 5., 2., 1., 3., 4., 2., 1., 5.]),
        'c3': torch.tensor([5., 1., 4., 2., 3., 5., 1., 4., 3.]),
        'c4': torch.tensor([3., 4., 1., 5., 2., 3., 5., 2., 4.]),
    })


def reference(rows):
    """Scalar-loop independent full pipeline with the unchanged project conventions."""
    overall = np.zeros((4, 6), dtype=np.float64)
    observed = np.zeros((4, 6), dtype=bool)
    aggregate = np.zeros((4, 6), dtype=np.float64)
    weights = [0., .4, .5, .1]  # Eq.9 Many, independently evaluated for C=4.
    for k in range(len(rows)):
        u, i = int(rows['user_id'][k]), int(rows['item_id'][k])
        overall[u, i] = float(rows['rating'][k])
        observed[u, i] = True
        values = sorted([(float(rows[f'c{j}'][k]) - 1) / (4 + 1e-9)
                         for j in range(1, 5)], reverse=True)
        aggregate[u, i] = sum(w * v for w, v in zip(weights, values))
    adf, pncr, med = (np.zeros((4, 4)) for _ in range(3))
    for u in range(4):
        for v in range(4):
            common = [i for i in range(6) if observed[u, i] and observed[v, i]]
            pncr[u, v] = math.exp(-(6 - len(common)) / 6)
            adf[u, v] = (sum(math.exp(-abs(overall[u, i] - overall[v, i]) /
                                       max(overall[u, i], overall[v, i])) for i in common) /
                          len(common)) if common else 0.
            med[u, v] = 1 / (1 + math.sqrt(sum((aggregate[u, i] - aggregate[v, i]) ** 2
                                              for i in range(6))))
    means = overall.sum(1) / (observed.sum(1) + 1e-9)
    fused = pncr * adf * med
    predictions = []
    for u, i in [(1, 4), (2, 3), (3, 2)]:
        sims = [fused[u, v] if overall[v, i] > 0 else 0 for v in range(4)]
        neighbors = sorted(range(4), key=lambda v: -sims[v])[:2]
        predictions.append(means[u] + sum(sims[v] * (overall[v, i] - means[v])
                                         for v in neighbors if overall[v, i] > 0) /
                           (sum(abs(sims[v]) for v in neighbors) + 1e-9))
    return overall, observed, aggregate, adf, pncr, med, fused, predictions


@pytest.mark.parametrize('left,right,expected', [
    ([3.], [3.], 1.),
    ([1.], [3.], math.exp(-2/3)),
    ([1., 5.], [3., 4.], (math.exp(-2/3) + math.exp(-1/5)) / 2),
])
def test_adf_per_item_then_mean_and_symmetry(cfg, left, right, expected):
    m = model(cfg)
    m.rating_matrix = torch.zeros(4, 6)
    m.interaction_mask = torch.zeros(4, 6, dtype=torch.bool)
    n = len(left)
    m.rating_matrix[1, 1:n+1] = torch.tensor(left)
    m.rating_matrix[2, 1:n+1] = torch.tensor(right)
    m.interaction_mask[1:3, 1:n+1] = True
    count = m.interaction_mask.float() @ m.interaction_mask.float().T
    actual = m._adf(count)
    assert float(actual[1, 2]) == pytest.approx(expected, rel=1e-7)
    assert torch.equal(actual, actual.T)
    assert float(actual[0, 1]) == 0.  # preserve zero-overlap behavior.
    assert float(actual[1, 1]) == 1.
    os = m._overall_similarity()
    assert float(os[1, 2]) == pytest.approx(math.exp(-(6-n)/6) * expected, rel=2e-7)
    if n == 2:
        old = math.exp(-(2+1)/2) * (2/6)
        assert abs(float(actual[1, 2]) - old) > .5


@pytest.mark.parametrize('count,expected', [(3, [1/15, 2/3, 4/15]),
                                            (4, [0, .4, .5, .1]),
                                            (7, [0, 0, 9/35, 2/7, 2/7, 6/35, 0])])
def test_fixed_many_weights_for_all_formal_criterion_counts(cfg, count, expected):
    m = model(cfg, count)
    np.testing.assert_allclose(m.owa_weights.cpu(), expected, rtol=1e-6, atol=1e-8)
    assert m.similarity_type == 'OS' and m.owa_quantifier == 'many'


TABLE2 = [[.8, 1/3, 0, .7], [0, 0, 1/3, .1], [.4, 1/6, 0, 1],
          [1, .5, 1, 0], [.2, 1, 1/3, .8]]
# Printed six-place aggregates, copied independently from paper PDF9 Table2.
PRINTED = {'most': [.75, .216667, .7, 1., .9],
           'many': [.446667, .04, .243333, .65, .506667],
           'least': [.166667, 0, .083333, .25, .266667]}


@pytest.mark.parametrize('quantifier', ['most', 'many', 'least'])
def test_all_15_table2_aggregates_generic_helper_only(cfg, quantifier):
    m = model(cfg)
    values = torch.tensor(TABLE2).sort(dim=1, descending=True).values
    result = (values * m._get_owa_weights(quantifier)).sum(1)
    assert [f'{v:.6f}' for v in result.tolist()] == [f'{v:.6f}' for v in PRINTED[quantifier]]
    assert m.owa_quantifier == 'many'  # helper examples never change the consumer.


def test_tiny_full_pipeline_independent_scalar_reference(cfg):
    m = model(cfg); rows = observations()
    overall, observed, g, adf, pncr, med, fused, predicted = reference(rows)
    m.calculate_loss(rows)
    np.testing.assert_array_equal(m.rating_matrix, overall)
    np.testing.assert_array_equal(m.interaction_mask, observed)
    np.testing.assert_allclose(m.agg_rating_matrix, g, rtol=2e-7, atol=3e-8)
    count = m.interaction_mask.float() @ m.interaction_mask.float().T
    np.testing.assert_allclose(m._adf(count), adf, rtol=2e-7, atol=1e-8)
    np.testing.assert_allclose(m._overall_similarity(), pncr * adf, rtol=2e-7, atol=1e-8)
    np.testing.assert_allclose(m.total_similarity, fused, rtol=3e-7, atol=1e-8)
    query = Interaction({'user_id': torch.tensor([1, 2, 3]), 'item_id': torch.tensor([4, 3, 2])})
    np.testing.assert_allclose(m.predict(query).detach(), predicted, rtol=3e-7)
    assert m.predict(query[:1]).shape == (1,)
    # Actual Many consumer must be invariant to permutation of criterion identities.
    permuted = copy.deepcopy(rows)
    for i, j in enumerate([3, 1, 4, 2], 1):
        permuted[f'c{i}'] = rows[f'c{j}']
    other = model(cfg); other.calculate_loss(permuted)
    assert torch.equal(m.agg_rating_matrix, other.agg_rating_matrix)
    assert torch.equal(m.predict(query), other.predict(query))


@pytest.mark.parametrize('key,value', [('owa_quantifier', None), ('similarity_type', 0),
    ('similarity', 'CRS'), ('quantifier', 'most'), ('owa_type', 'least'),
    ('aggregation', 'TOPSIS'), ('version', 1), ('adf_version', 'prose'), ('owa_version', 2)])
def test_wrong_named_variants_and_version_switches_fail(cfg, key, value):
    cfg[key] = value
    with pytest.raises(ValueError, match='Unknown|Unsupported'):
        model(cfg)


@pytest.mark.parametrize('dataset', ['itm', 'opentable', 'yahoo13'])
def test_default_configs_have_one_algorithm_identity(dataset):
    cfg = case('omo', dataset)
    m = model(cfg, len(cfg['MULTI_LABEL_FIELD']))
    assert m.similarity_type == 'OS' and m.owa_quantifier == 'many'
    assert cfg['RATING_RANGE'][0] > 0


def test_fit_state_heldout_label_mutation_and_complete_aux_restore(cfg):
    m = model(cfg); m.calculate_loss(observations())
    aux = copy.deepcopy(m.other_parameter())
    query = Interaction({'user_id': torch.tensor([1, 2, 3]), 'item_id': torch.tensor([4, 3, 2]),
                         'rating': torch.tensor([1., 2., 3.]),
                         **{f'c{i}': torch.tensor([1., 2., 3.]) for i in range(1, 5)}})
    prediction = m.predict(query).detach().clone()
    changed = copy.deepcopy(query)
    changed['rating'] = torch.tensor([99., -100., 0.])
    for i in range(1, 5): changed[f'c{i}'] = torch.tensor([-999., 1000., 0.])
    assert torch.equal(m.predict(changed), prediction)
    assert all(torch.equal(aux[k], m.other_parameter()[k]) for k in m.prediction_state_fields)
    restored = model(cfg); restored.load_state_dict(m.state_dict()); restored.load_other_parameter(aux)
    assert torch.equal(restored.predict(query), prediction)
    # Repeated complete FIT remains the unchanged generic lifecycle.
    m.calculate_loss(observations())
    assert not hasattr(m, 'diff_matrix')
    assert torch.equal(m.predict(query), prediction)
