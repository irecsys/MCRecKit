"""Test cold real fit statistics in the release configuration."""

from recbole.utils import init_seed
import pytest
from conftest import case, DATASETS
from mcreckit.data.utils import create_dataset


@pytest.mark.parametrize('dataset', DATASETS)
def test_clean_fit_is_disjoint_and_contains_unique_pairs(dataset):
    config = case('mct', dataset)
    init_seed(config["seed"], True)
    train, valid, test = create_dataset(config).build()[0]
    def pairs(d):
        return list(zip(d.inter_feat['user_id'].tolist(), d.inter_feat['item_id'].tolist()))
    fit = pairs(train)
    assert len(fit) == len(set(fit))
    assert set(fit).isdisjoint(pairs(valid) + pairs(test))
    assert len(fit) == {'itm': 3447, 'opentable': 4201, 'opentable2': 4201, 'yahoo13': 45698}[dataset]
