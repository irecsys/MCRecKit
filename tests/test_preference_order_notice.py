"""Check the process-scoped compatibility notice without changing ranking results."""

import logging
import warnings

import pytest
import torch
from recbole.data import Interaction

from mcreckit.config.v2 import SORTERS
from mcreckit.model import pareto_sort
from test_fast_non_dominated_sort import make_config


NAME = 'PreferenceOrderRanking'
PREFIX = NAME + ' has a known issue'


def create(name, secondary=False):
    config = make_config(sub_sort=name if secondary else None, local_sort=False,
                         criteria_weight=[.5, .5], dominance_k=.4, epsilon=.1,
                         fitness_functions=[{'func': 'lp_norm', 'params': {'p': 2, 'weight': [.5, .5]}}])
    cls = pareto_sort.FastNonDominatedSort if secondary else getattr(pareto_sort, name)
    return cls(config)


@pytest.fixture
def notices(monkeypatch, caplog):
    monkeypatch.setattr(pareto_sort, '_preference_notices', {})
    with warnings.catch_warnings(record=True) as caught, caplog.at_level(logging.WARNING, logger=pareto_sort.__name__):
        warnings.simplefilter('always')

        def messages():
            return ([str(w.message) for w in caught if w.category is UserWarning and
                     str(w.message).startswith(PREFIX)],
                    [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and
                     r.getMessage().startswith(PREFIX)])

        yield messages


@pytest.mark.parametrize('secondary_first', [False, True])
def test_either_role_warns_once_across_instances(secondary_first, notices):
    create(NAME, secondary_first)
    alerts, logs = notices()
    assert len(alerts) == 1 and alerts == logs
    assert 'CHANGELOG.md' in alerts[0] and 'FastNonDominatedSort' in alerts[0]
    create(NAME, not secondary_first)
    create(NAME, secondary_first)
    assert notices() == (alerts, logs)


def test_new_process_gets_its_own_notice(monkeypatch, notices):
    create(NAME)
    parent = pareto_sort.os.getpid()
    monkeypatch.setattr(pareto_sort, 'os', type('Child', (), {'getpid': staticmethod(lambda: parent + 1)}))
    create(NAME, True)
    create(NAME)
    alerts, logs = notices()
    assert len(alerts) == 2 and alerts == logs


@pytest.mark.parametrize('name', sorted(SORTERS - {NAME}))
def test_other_sorters_are_silent(name, notices):
    create(name)
    assert notices() == ([], [])


@pytest.mark.parametrize('better,expected', [([1., 1., 5.], [0., 0.]), ([5., 1., 1.], [0., 2.])])
def test_prefix_results_remain_compatible(better, expected, notices):
    rows = Interaction({'user_id': torch.tensor([1, 1]), 'item_id': torch.tensor([1, 2])})
    values = torch.tensor([[1., 1., 1.], better])
    for _ in range(2):
        method = pareto_sort.PreferenceOrderRanking(make_config(MULTI_LABEL_FIELD=['a', 'b', 'c']))
        scores = method.sort(rows, values, None)
        assert torch.equal(scores, torch.tensor(expected, dtype=torch.float64))
