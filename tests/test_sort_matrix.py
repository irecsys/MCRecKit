"""Test sort matrix in the release configuration."""

import pytest
from conftest import RUN
from mcreckit.config.v2 import resolve, SORTERS


@pytest.mark.parametrize('name', sorted(SORTERS))
def test_sort_options(name):
    edits = {'model.sorting_algorithm':name}
    if name == 'OverallRatingRanking':
        edits['model.overall_model'] = resolve(RUN / 'itm_MONeuMF.yaml').owners['model']['overall_model']
    if name == 'WeightedSumRanking':
        edits['model.criteria_weight'] = [1,1,1]
    if name == 'LayeringRanking':
        edits['model.fitness_functions'] = [{'func':'lp_norm','params':{'p':2,'weight':[.2,.4,.4]}}]
    if name == 'KDominance':
        edits['model.dominance_k'] = .4
    if name == 'EpsilonDominance':
        edits['model.epsilon'] = .1
    if name == 'FastNonDominatedSort':
        edits.update({'model.error_margin':.01,'model.sub_sort':'AverageRankRanking','model.local_sort':True})
    cfg = resolve(RUN / 'itm_CriteriaSort.yaml', overrides=edits)
    for key, value in edits.items():
        if key != 'model.overall_model':
            assert cfg.native[key.split('.')[1]] == value


@pytest.mark.parametrize('key,value', [('sorting_algorithm','OverallRatingRanking'), ('epsilon', -1),
    ('criteria_weight',[.1]), ('criteria_weight',[0,0,0]), ('sub_sort','Unknown'), ('local_sort',1),
    ('dominance_k',float('inf')), ('error_margin', True), ('fitness_functions',[])])
def test_sort_invalid(key, value):
    with pytest.raises(ValueError, match='overall_model' if value == 'OverallRatingRanking' else None):
        resolve(RUN / 'itm_CriteriaSort.yaml', overrides={'model.'+key:value})


LOCAL_METHODS = (
    'AverageRankRanking', 'BestRankRanking', 'CrowdingDistanceRanking',
    'DistanceBestSolution', 'LayeringRanking',
)


def _secondary_options(name, local):
    edits = {'model.sub_sort': name, 'model.local_sort': local}
    if name == 'LayeringRanking':
        edits['model.fitness_functions'] = [
            {'func': 'lp_norm', 'params': {'p': 2, 'weight': [.2, .4, .4]}}
        ]
    elif name == 'OverallRatingRanking':
        edits['model.overall_model'] = resolve(RUN / 'itm_MONeuMF.yaml').owners['model']['overall_model']
    elif name == 'WeightedSumRanking':
        edits['model.criteria_weight'] = [1, 1, 1]
    elif name == 'KDominance':
        edits['model.dominance_k'] = .4
    elif name == 'EpsilonDominance':
        edits['model.epsilon'] = .1
    return edits


@pytest.mark.parametrize('name', LOCAL_METHODS)
def test_local_sort_accepts_grouped_methods(name):
    cfg = resolve(RUN / 'itm_CriteriaSort.yaml', overrides=_secondary_options(name, True))
    assert cfg.native['local_sort'] is True
    assert cfg.native['sub_sort'] == name


@pytest.mark.parametrize('name', sorted(SORTERS.difference(LOCAL_METHODS)) + [None, 'Unknown'])
def test_local_sort_rejects_other_methods_at_load_time(name):
    with pytest.raises(ValueError) as exc:
        resolve(RUN / 'itm_CriteriaSort.yaml', overrides=_secondary_options(name, True))
    message = str(exc.value)
    assert 'local_sort' in message and 'sub_sort' in message and 'CHANGELOG.md' in message
    assert all(method in message for method in LOCAL_METHODS)


@pytest.mark.parametrize('name', sorted(SORTERS - {'FastNonDominatedSort'}) + [None])
def test_global_sort_keeps_all_secondary_choices(name):
    cfg = resolve(RUN / 'itm_CriteriaSort.yaml', overrides=_secondary_options(name, False))
    assert cfg.native['local_sort'] is False
    assert cfg.native['sub_sort'] == name


@pytest.mark.parametrize('name', ['FastNonDominatedSort', 'Unknown'])
def test_global_sort_still_rejects_recursive_or_unknown_secondary_method(name):
    with pytest.raises(ValueError, match='sub_sort'):
        resolve(RUN / 'itm_CriteriaSort.yaml', overrides=_secondary_options(name, False))


@pytest.mark.parametrize('local', [False, True])
def test_secondary_method_still_requires_fast_non_dominated_sort(local):
    edits = _secondary_options('AverageRankRanking', local)
    edits['model.sorting_algorithm'] = 'AverageRanking'
    with pytest.raises(ValueError, match='FastNonDominatedSort'):
        resolve(RUN / 'itm_CriteriaSort.yaml', overrides=edits)
