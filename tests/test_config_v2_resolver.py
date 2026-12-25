"""Test config V2 resolver in the release configuration."""

import pytest
from conftest import RUN
from mcreckit.config.v2 import resolve


@pytest.mark.parametrize('key, value', [
    ('run.dataset', 'unknown'), ('run.model', 'unknown'), ('run.task', 'unknown'),
    ('run.schema', ''), ('run.config_root', ''), ('run.split.folds', 1),
    ('run.runtime.cv_parallel', 'yes'), ('run.runtime.num_processes', 0),
    ('run.training.shared.epochs', 0), ('run.training.shared.train_batch_size', -1),
    ('run.training.shared.stopping_step', -1), ('run.training.shared.eval_step', False),
    ('run.reproducibility', False), ('run.split.type', 'unknown'), ('run..name', 1),
    ('other.name', 1), ('model.unknown', None), ('eval.valid_metric', 'Recall@20')])
def test_reject_invalid_edits(key, value):
    with pytest.raises(ValueError):
        resolve(RUN / 'itm_IndNeuMF.yaml', overrides={key: value})


def test_repeated_yaml_key_is_rejected(tmp_path):
    p = tmp_path / 'bad.yaml'
    p.write_text('dataset: itm\ndataset: yahoo13\n')
    with pytest.raises(ValueError, match='duplicate'):
        resolve(p)


def test_no_overlapping_override():
    with pytest.raises(ValueError, match='overlapping'):
        resolve(RUN / 'itm_MCTF.yaml', overrides={'model': {}, 'model.learner': 'sgd'})
