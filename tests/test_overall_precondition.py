"""Test overall precondition in the release configuration."""

from conftest import case
import pytest
from mcreckit.model.multi_criteria_recommender.criteriasort import CriteriaSort
from mcreckit.model.abstract_recommender import MultiCriteriaRecommender


@pytest.mark.parametrize('field', ['sorting_algorithm', 'sub_sort'])
def test_overall_ranking_fails_at_construction_with_clear_configuration_error(monkeypatch, field):
    # No dataset/model work is needed to test the configuration precondition.
    config = case('CriteriaSort', 'itm')
    config[field] = 'OverallRatingRanking'
    config['overall_model'] = None
    monkeypatch.setattr(MultiCriteriaRecommender, '__init__', lambda self, config, dataset: None)
    with pytest.raises(ValueError, match='OverallRatingRanking requires overall_model'):
        CriteriaSort(config, None)
