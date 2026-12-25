"""Test serial override in the release configuration."""

import sys
import run_config
from conftest import RUN


def test_serial_overrides_cv_without_changing_folds(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['run_config.py', str(RUN / 'itm_IndNeuMF.yaml'), '--serial'])
    monkeypatch.setattr(run_config, 'create_dataset', lambda cfg: object())
    def observe(dataset, config, **kw):
        split = config['eval_args']['split']
        assert split['parallel'] is False and split['CV'] == 5 and kw['run_serial']
        kw['progress'](5, 5)
        kw['fold_results'].extend({'fold': i, 'recall@10': .1} for i in range(5))
    monkeypatch.setattr(run_config, 'run_model_training', observe)
    run_config.main()
