"""Test update best log in the release configuration."""

import json
from pathlib import Path
import pytest
from recbole.utils import EvaluatorType
from mcreckit.utils.workflow_tools import update_best_log


@pytest.mark.parametrize('ranking', [True, False])
def test_best_log_comparison_direction(ranking):
    cfg = dict(dataset='itm', model='CombRP', valid_metric='Recall@10' if ranking else 'RMSE',
               eval_type=EvaluatorType.RANKING if ranking else EvaluatorType.VALUE)
    for i, val in enumerate([.5,.3,.9,.6]):
        path = Path(f'log-{i}.txt')
        path.write_text(str(val))
        update_best_log(cfg, str(path), val)
    index = json.loads(Path('log/best/index.json').read_text())
    assert list(index) == ['log-2.txt' if ranking else 'log-1.txt']
