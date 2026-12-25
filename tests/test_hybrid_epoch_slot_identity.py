"""CP-A6: epoch identity follows original Hybrid slots, independently of model names."""
from conftest import cpu_config, recipe
import copy

import numpy as np
import pytest
import torch
from recbole.utils import init_seed

from mcreckit.data import create_dataset
from mcreckit.data.utils import data_preparation
from mcreckit.utils import get_model, get_trainer


def assert_exact(left, right):
    if torch.is_tensor(left):
        assert torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        assert left.dtype == right.dtype and np.array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_exact(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right) and len(left) == len(right)
        for a, b in zip(left, right):
            assert_exact(a, b)
    else:
        assert left == right


@pytest.mark.parametrize('names,epochs,weights', [
    (['MCTF', 'OMOMany', 'MCTF'], [3, 4, 7], [1, 1, 1]),
    (['MCTF', 'MCTF', 'MCTF'], [2, 5, 9], [1, 1, 1]),
    (['MCTF', 'OMOMany'], [3, 4], [1, 1]),
    (['MCTF', 'OMOMany', 'MCTF'], [3, None, 7], [1, 0, 1]),
], ids=['repeated-type', 'all-same-type', 'distinct-types', 'zero-slot-keeps-index'])
def test_real_hybrid_evaluate_preserves_slot_epochs_and_predictions(names, epochs, weights, tmp_path, monkeypatch):
    """Real models/fit/evaluate; known epoch metadata is injected after one actual epoch."""
    old_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        source = recipe('mct')
        source.update(model='HybridRP', use_tensorboard=False, show_progress=False,
                      epochs=1, checkpoint_dir=str(tmp_path / 'saved'), ranking_weight=weights,
                      sub_models=[{'model': name, 'epochs': 1, 'latent_dims': 4 + i}
                                  for i, name in enumerate(names)])
        for slot in source['sub_models']:
            if slot['model']=='MCTF':
                slot.update(learner='sgd', weight_decay=0., lambda_reg=.01, learning_rate=recipe('mct')['learning_rate'])
        source['eval_args']['split'] = {'RS': [.8, .1, .1]}
        config = cpu_config(source)
        init_seed(config['seed'], True)
        dataset = create_dataset(config)
        parts = dataset.build()
        model = get_model(config['model'])(config, parts[0])
        trainer = get_trainer(config['MODEL_TYPE'], config['model'])(config, model, parts, fold_id=0)
        train, valid, test = data_preparation(config, dataset, parts, use_criteria_model=True)
        calls = [0] * len(names)
        for i, child in enumerate(trainer.sub_model_trainer):
            original_fit = child.fit

            def observed_fit(*args, _index=i, _fit=original_fit, **kwargs):
                calls[_index] += 1
                return _fit(*args, **kwargs)

            monkeypatch.setattr(child, 'fit', observed_fit)
        trainer.fit(train, valid, saved=False, verbose=False, show_progress=False)
        assert calls == [int(weight != 0) for weight in weights]
        assert len({id(child) for child in model.sub_model}) == len(names)
        assert list(model.sub_model) == [child.model for child in trainer.sub_model_trainer]
        assert trainer.sub_model_name == [cfg['model'] for cfg in trainer.sub_model_config] == names

        for child, epoch, weight in zip(trainer.sub_model_trainer, epochs, weights):
            if weight:
                assert child.best_model_state['epoch'] == 0
                child.best_model_state['epoch'] = epoch
            else:
                assert not child.best_model_state

                def must_not_predict(*args, **kwargs):
                    pytest.fail('zero-weight slot must not predict')

                monkeypatch.setattr(child.model, 'predict', must_not_predict)

        batch = copy.deepcopy(parts[2].inter_feat[:32])

        def snapshot():
            model.eval()
            slots = []
            with torch.no_grad():
                for child, weight in zip(trainer.sub_model_trainer, weights):
                    optimizer = child.optimizer
                    slots.append({
                        'model_id': id(child.model), 'trainer_id': id(child),
                        'state': copy.deepcopy(child.model.state_dict()),
                        'aux': copy.deepcopy(child.model.other_parameter()),
                        'optimizer_id': id(optimizer),
                        'optimizer_parameters': [id(p) for group in optimizer.param_groups for p in group['params']],
                        'optimizer_state': copy.deepcopy(optimizer.state_dict()),
                        'prediction': child.model.predict(copy.deepcopy(batch)).clone() if weight else None,
                    })
                return slots, model.predict(copy.deepcopy(batch)).clone(), list(calls)

        before = snapshot()
        evaluated = trainer.evaluate(test, load_best_model=False, show_progress=False)
        assert isinstance(evaluated, tuple) and len(evaluated) == 2
        result, metadata = evaluated
        assert result
        expected = {f'slot_{i}': {'model_name': name, 'epoch': epoch}
                    for i, (name, epoch, weight) in enumerate(zip(names, epochs, weights)) if weight}
        assert metadata == expected
        assert list(metadata) == list(expected)
        assert_exact(before, snapshot())
    finally:
        torch.set_num_threads(old_threads)
