"""CP-B1--B4: reject incomplete parent files, preserve real child/active workflows."""
from conftest import cpu_config, recipe
import copy

import pytest
import torch
from recbole.utils import init_seed

from mcreckit.data import create_dataset
from mcreckit.data.utils import data_preparation
from mcreckit.utils import get_model, get_trainer
from test_safe_checkpoint_leaves import equal_state


KINDS = ['CriteriaRP', 'CombRP', 'CriteriaSort', 'CriteriaSortOverall', 'HybridRP']


@pytest.fixture(scope='module', autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(4)
    yield
    torch.set_num_threads(old)


def build(kind, folder, saved):
    template = {'CriteriaRP': 'CombRP_Ind_NeuMF',
                'CombRP': 'CombRP_Ind_NeuMF', 'CriteriaSortOverall': 'CriteriaSort',
                'HybridRP': 'mct'}.get(kind, kind)
    source = recipe(template)
    if kind == 'CriteriaRP':
        child = source.pop('criteria_model')
        source.pop('overall_model')
        source.update(child)
    if kind == 'CriteriaSortOverall':
        source.update(sub_sort='OverallRatingRanking', overall_model=recipe('CombRP_Ind_NeuMF')['overall_model'])
    if kind == 'HybridRP':
        source.update(model='HybridRP', ranking_weight=[1, 0, 1], sub_models=[
            {'model': 'MCTF', 'latent_dims': 4, 'epochs': 1},
            {'model': 'MCTF', 'latent_dims': 4, 'epochs': 1},
            {'model': 'OMOMany', 'epochs': 1}])
    if kind == 'HybridRP':
        for slot in source['sub_models']:
            if slot['model']=='MCTF':
                slot.update(learner='sgd', weight_decay=0., lambda_reg=.01, learning_rate=recipe('mct')['learning_rate'])
    source.update(use_tensorboard=False, show_progress=False,
                  print_loss=False, epochs=1, checkpoint_dir=str(folder / 'saved'))
    source['eval_args']['split'] = {'RS': [.8, .1, .1]}
    for key in ('criteria_model', 'overall_model'):
        if key in source:
            source[key]['epochs'] = 1
    config = cpu_config(source)
    init_seed(config['seed'], True)
    dataset = create_dataset(config)
    parts = dataset.build()
    model = get_model(config['model'])(config, parts[0])
    trainer = get_trainer(config['MODEL_TYPE'], config['model'])(config, model, parts, fold_id=0)
    train, valid, test = data_preparation(config, dataset, parts, use_criteria_model=True)
    trainer.fit(train, valid, saved=saved, verbose=False, show_progress=False)
    return trainer, test, folder


def descendants(trainer):
    children = []
    for name in ('criteria_trainer', 'overall_trainer'):
        child = getattr(trainer, name, None)
        if child is not None:
            children.append(child)
    children.extend(getattr(trainer, 'general_trainer', {}).values())
    children.extend(getattr(trainer, 'criteria_model_trainer', []))
    children.extend(getattr(trainer, 'sub_model_trainer', []))
    return [trainer] + [node for child in children for node in descendants(child)]


def snapshot(trainer, data):
    return copy.deepcopy({
        'trainers': [{
            'state': t.model.state_dict(), 'aux': t.model.other_parameter(),
            'optimizer': None if t.optimizer is None else t.optimizer.state_dict(),
            'best': t.best_model_state, 'epoch': t.start_epoch, 'step': t.cur_step,
            'training': t.model.training,
        } for t in descendants(trainer)],
        'data': data.dataset.inter_feat.interaction, 'label': data.dataset.label_field,
        'bank': getattr(trainer.model, 'trained_weights', None),
    })


@pytest.fixture(scope='module', params=KINDS)
def trained(request, tmp_path_factory):
    return build(request.param, tmp_path_factory.mktemp('parent-' + request.param), True)


@pytest.mark.parametrize('operation', [
    'evaluate', 'evaluate-load-false', 'evaluate-empty-path', 'resume_checkpoint',
    'load_trusted_legacy_checkpoint', 'resume_trusted_legacy_checkpoint',
    'evaluate_trusted_legacy_checkpoint',
])
def test_parent_disk_rejected_before_io_or_any_state_mutation(trained, operation, monkeypatch):
    trainer, data, folder = trained
    before = snapshot(trainer, data)
    def forbidden_io(*args, **kwargs):
        pytest.fail('parent checkpoint guard must precede all disk reads')
    monkeypatch.setattr(torch, 'load', forbidden_io)
    path = folder / 'nonexistent-parent.pth'
    with pytest.raises(NotImplementedError) as error:
        if operation.startswith('evaluate-') or operation == 'evaluate':
            trainer.evaluate(data, model_file='' if operation == 'evaluate-empty-path' else path,
                             load_best_model=operation != 'evaluate-load-false')
        elif operation == 'evaluate_trusted_legacy_checkpoint':
            trainer.evaluate_trusted_legacy_checkpoint(data, path)
        else:
            getattr(trainer, operation)(path)
    message = str(error.value)
    assert type(trainer).__name__ in message
    assert 'complete composite parent checkpoint restore/resume is not supported' in message
    assert 'Child/leaf checkpoint APIs remain supported' in message
    assert 'in-memory best/bank workflows are unaffected' in message
    equal_state(before, snapshot(trainer, data))


def test_saved_true_still_writes_safe_child_files_and_evaluates(trained):
    trainer, data, folder = trained
    files = sorted(folder.rglob('*.pth'))
    # CriteriaRP has an unused workspace optimizer, not a saved leaf (CP-B2).
    leaves = [t for t in descendants(trainer)[1:]
              if t.optimizer is not None and not hasattr(t, 'general_trainer')]
    if type(trainer).__name__ == 'CriteriaRPTrainer':
        leaves = list(trainer.general_trainer.values())
    if type(trainer).__name__ == 'HybridRPTrainer':
        leaves = [t for i, t in enumerate(trainer.sub_model_trainer)
                  if trainer.model.ranking_weight[i] != 0]
    assert len(files) == len(leaves) > 0
    for leaf in leaves:
        payload = torch.load(leaf.saved_model_file, weights_only=True)
        assert payload['format'] == 'MCRecKit.single_leaf' and payload['format_version'] == 1
        assert payload['current']['state_dict']
        # Actual leaf loader remains callable even with a composite parent.
        checkpoint = leaf._load_checkpoint_file(leaf.saved_model_file)
        leaf._load_prediction_state(checkpoint['current'])
    result, epochs = trainer.evaluate(data, load_best_model=False)
    assert result
    # No explicit parent file: existing default evaluation remains available.
    again, _ = trainer.evaluate(data)
    equal_state(result, again)
    if type(trainer).__name__ == 'HybridRPTrainer':
        assert list(epochs) == ['slot_0', 'slot_2']
        assert epochs['slot_0']['model_name'] == 'MCTF'
        assert epochs['slot_2']['model_name'] == 'OMOMany'


@pytest.mark.parametrize('kind', KINDS)
@pytest.mark.parametrize('saved', [False, None])
def test_without_disk_fit_and_active_evaluate_stay_supported(kind, saved, tmp_path):
    trainer, data, folder = build(kind, tmp_path, saved)
    result, _ = trainer.evaluate(data, load_best_model=False)
    assert result
    assert not list(folder.rglob('*.pth'))
