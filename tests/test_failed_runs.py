"""Test failed runs in the release configuration."""

import json
import pytest
from pathlib import Path
from mcreckit.utils.run_status import RunStatus, valid_csv


@pytest.mark.parametrize('content', ['','fold,rmse\n','fold,rmse\n0,a','fold,auc\n0,inf',
                                    'fold,x,x\n0,1,1','fold,mae\n0,NaN','fold,mae\n2,0.4',
                                    'fold,mae\n0,0.3,0.2'])
def test_bad_csv_never_published(content):
    assert not valid_csv(content)
    status = RunStatus('abcdef', {})
    status.progress(1, 1)
    with pytest.raises(ValueError):
        status.succeed('log/results/bad.csv', content)
    assert not Path('log/results/bad.csv').exists()


def test_incomplete_and_failed_status():
    status = RunStatus('ab', {})
    status.progress(1, 2)
    with pytest.raises(ValueError, match='incomplete'):
        status.succeed('log/results/x.csv', 'fold,rmse\n0,1')
    status.fail(RuntimeError('incomplete'))
    assert json.loads(status.path.read_text())['status'] == 'failed'
    assert not Path('log/results/x.csv').exists()


def test_auc_nan_is_a_valid_result():
    status = RunStatus('ff', {})
    status.progress(1, 1)
    status.succeed('log/results/valid.csv', 'fold,rmse,auc\n0,1,NaN')
    assert json.loads(status.path.read_text())['status'] == 'succeeded'
    assert Path('log/results/valid.csv').read_text().endswith('NaN')
