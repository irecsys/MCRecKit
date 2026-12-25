"""frozen clocks cannot alias runs, folds, stages or criterion checkpoints."""
from conftest import case, ROOT, recipe
import copy
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from mcreckit.data import create_dataset
from mcreckit.data.utils import data_preparation
from mcreckit.trainer.trainer import Trainer
from mcreckit.utils import get_model, get_trainer
from mcreckit.utils.checkpoint import checkpoint_run_id


@pytest.mark.parametrize('template', ['mct', 'CombRP_Ind_NeuMF',
                                      'CombRP_MONeuMF', 'CriteriaSort'])
def test_same_second_fold_stage_and_criterion_paths_are_disjoint(tmp_path, monkeypatch, template):
    root = ROOT
    monkeypatch.chdir(tmp_path)
    cfg = case(template, 'itm', config_dict={
        'data_path': str(root / 'dataset'), 'use_gpu': False, 'use_tensorboard': False,
        **({'learner':'sgd','weight_decay':0.,'lambda_reg':.01,'learning_rate':recipe('mct')['learning_rate']} if template=='mct' else {}),
        'time_id': 'fixed-run', 'checkpoint_dir': str(tmp_path / 'saved'), 'epochs': 1,
        'eval_args': {'split': {'CV': 2, 'parallel': False}, 'group_by': 'user', 'order': 'RO', 'mode': 'labeled'},
        **({'sub_sort': 'OverallRatingRanking',
            'overall_model': case('CombRP_Ind_NeuMF', 'itm')['overall_model']}
           if template == 'CriteriaSort' else {}),
    })
    dataset = create_dataset(cfg)
    built = dataset.build()

    def fake_fit(self, *args, **kwargs):
        # Fit is irrelevant to file identity; still create the real per-label trainers.
        self.best_model_state = {'epoch': 0, 'state_dict': copy.deepcopy(self.model.state_dict())}
        return {'rmse': 1.0}

    monkeypatch.setattr(Trainer, 'fit', fake_fit)
    names = []
    for fold in (0, 1):
        config = copy.deepcopy(cfg)
        model = get_model(config['model'])(config, built[fold][0])
        trainer = get_trainer(config['MODEL_TYPE'], config['model'])(
            config, model, built_datasets=built[fold], fold_id=fold)
        trainers = [trainer]
        if hasattr(trainer, 'criteria_trainer'):
            trainers.append(trainer.criteria_trainer)
            assert trainer.criteria_trainer.fold_id == fold
            assert trainer.criteria_trainer.built_datasets == built[fold]
            if hasattr(trainer.criteria_trainer, 'general_trainer'):
                train, valid, _ = data_preparation(config, dataset, built[fold], use_criteria_model=True)
                trainer.criteria_trainer.fit(train, valid, saved=True)
                trainers.extend(trainer.criteria_trainer.general_trainer.values())
                assert len(trainer.criteria_trainer.general_trainer) == 3
        if getattr(trainer, 'overall_trainer', None):
            trainers.append(trainer.overall_trainer)
            assert trainer.overall_trainer.fold_id == fold
        trainers.extend(getattr(trainer, 'criteria_model_trainer', []))
        for stage in trainers:
            name = Path(stage.saved_model_file).name
            assert f'__fold-{fold}__' in name
            assert name.startswith('run-fixed-run__')
            assert '__stage-' in name and '__label-' in name
            assert name.endswith('.pth') and len(name.encode()) <= 255
            assert stage.saved_model_file == stage.construct_saved_model_file() or '__criterion-' in name
            names.append(stage.saved_model_file)
    assert len(names) == len(set(names)), names


def test_direct_base_trainers_save_distinct_files_without_consuming_training_rng(tmp_path, monkeypatch):
    config = case('mct', 'itm', config_dict={
        'use_gpu': False, 'use_tensorboard': False, 'checkpoint_dir': str(tmp_path),
        'cv_protocol': 'legacy', 'early_stopping_enabled': False})  # Path-only current files do not claim a validation best.
    config['model'] = 'tiny'
    config.final_config_dict.pop('criteria_model', None)
    model = torch.nn.Linear(1, 1)
    model.other_parameter = lambda: None
    python_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state().clone()
    checkpoint_run_id(config)
    trainers = [Trainer(config, model, fold_id=0, caller='same-stage') for _ in range(2)]
    for t in trainers:
        t._save_checkpoint(0, state_role='current')
    assert len({t.saved_model_file for t in trainers}) == 2
    assert all(Path(t.saved_model_file).exists() for t in trainers)
    assert random.getstate() == python_state
    current = np.random.get_state()
    assert current[0] == numpy_state[0] and np.array_equal(current[1], numpy_state[1])
    assert current[2:] == numpy_state[2:]
    assert torch.equal(torch.get_rng_state(), torch_state)
    run_id = trainers[0]._checkpoint_run_id
    assert trainers[1]._checkpoint_run_id == run_id
    config['time_id'] = 'second-run'
    other = Trainer(config, model, fold_id=0, caller='same-stage')
    assert other._checkpoint_run_id == 'second-run'
    assert other.saved_model_file not in {t.saved_model_file for t in trainers}


def test_resume_reads_old_checkpoint_but_keeps_new_run_write_identity(tmp_path, monkeypatch):
    config = case('mct', 'itm', config_dict={
        'use_gpu': False, 'use_tensorboard': False, 'checkpoint_dir': str(tmp_path), 'time_id': 'old-run',
        'cv_protocol': 'legacy', 'early_stopping_enabled': False})
    config['model'] = 'tiny'
    config.final_config_dict.pop('criteria_model', None)
    model = torch.nn.Linear(1, 1)
    model.other_parameter = lambda: None
    model.load_other_parameter = lambda value: None
    old = Trainer(config, model, fold_id=0)
    old._save_checkpoint(0, state_role='current')
    old_bytes = Path(old.saved_model_file).read_bytes()
    loaded = []

    real_load = torch.load
    def load(path, **kwargs):
        # Observe identity while exercising the actual safe file, not a fabricated state.
        loaded.append(path)
        assert kwargs['weights_only'] is True
        return real_load(path, **kwargs)
    monkeypatch.setattr(torch, 'load', load)
    current_config = copy.deepcopy(config)
    current_config['time_id'] = 'current-run'
    current = Trainer(current_config, model, fold_id=1)
    destination = current.saved_model_file
    current.resume_checkpoint(old.saved_model_file)
    assert loaded == [old.saved_model_file]
    assert current.start_epoch == 1
    assert current.saved_model_file == destination and 'run-current-run' in destination
    current._save_checkpoint(1, state_role='current')
    assert Path(destination).exists() and destination != old.saved_model_file
    assert Path(old.saved_model_file).read_bytes() == old_bytes
