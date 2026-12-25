"""spawn workers own isolated fold files and restore logging state."""
import logging
import multiprocessing
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from mcreckit.utils.logger import fold_logging, fold_log_directory


def spawn_worker(directory, fold):
    config = {'time_id': 'a' * 32, 'state': 'info'}
    for index in range(2):
        current = fold * 2 + index
        with fold_logging(config, current, directory):
            logging.info('message for fold %s\nsecond line', current)


def test_real_spawn_and_reused_worker_handlers_are_isolated(tmp_path):
    context = multiprocessing.get_context('spawn')
    processes = [context.Process(target=spawn_worker, args=(str(tmp_path), fold)) for fold in range(2)]
    for process in processes:process.start()
    for process in processes:
        process.join(60)
        assert process.exitcode == 0
    for fold in range(4):
        text = (tmp_path / f'run-{"a" * 32}__fold-{fold}.log').read_text()
        assert f'message for fold {fold}' in text
        assert all(line.startswith(f'[fold={fold}] ') for line in text.splitlines())
        assert text.count('message for fold') == 1


def test_parent_logging_and_random_states_are_restored_even_on_error(tmp_path):
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    py, np_state, tensor_state = random.getstate(), np.random.get_state(), torch.get_rng_state().clone()
    with pytest.raises(ValueError, match='expected test error'):
        with fold_logging({'time_id': 'b' * 32, 'state': 'info'}, 7, str(tmp_path)):
            logging.info('before error')
            raise ValueError('expected test error')
    assert root.handlers == handlers and root.level == level
    assert random.getstate() == py and torch.equal(torch.get_rng_state(), tensor_state)
    after = np.random.get_state()
    assert np_state[0] == after[0] and np_state[2:] == after[2:]
    np.testing.assert_array_equal(np_state[1], after[1])
    text = (tmp_path / f'run-{"b" * 32}__fold-7.log').read_text()
    assert 'expected test error' in text
    assert all(line.startswith('[fold=7] ') for line in text.splitlines())


def test_fold_directory_uses_parent_file_location(tmp_path):
    logger = logging.getLogger('fold-directory-test')
    handler = logging.FileHandler(tmp_path / 'parent.log'); logger.addHandler(handler)
    try:
        assert Path(fold_log_directory(logger, 'abc')) == tmp_path / 'folds' / 'abc'
    finally:
        logger.removeHandler(handler);handler.close()


def test_process_run_installs_and_closes_fold_handler(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from mcreckit.utils import workflow_tools

    config = {'time_id': 'c' * 32, 'state': 'info'}
    loader = SimpleNamespace(dataset=SimpleNamespace(inter_num=1))
    args = {'config': config, 'fold_id': 2, 'logger': logging.getLogger(),
            'fold_log_dir': str(tmp_path), 'valid_data_loader': loader, 'test_data_loader': loader}
    def training(received):
        assert received is args
        logging.info('actual process wrapper reached training')
        return 'unchanged result'
    monkeypatch.setattr(workflow_tools, '_process_run', training)
    original = logging.getLogger().handlers[:]
    assert workflow_tools.process_run(args) == 'unchanged result'
    assert logging.getLogger().handlers == original
    text = (tmp_path / f'run-{"c" * 32}__fold-2.log').read_text()
    assert '[fold=2]' in text and 'actual process wrapper reached training' in text


def test_handler_state_restores_even_if_close_raises(tmp_path, monkeypatch):
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    with pytest.raises(OSError, match='simulated close failure'):
        with fold_logging({'time_id': 'd' * 32, 'state': 'info'}, 0, str(tmp_path)):
            handler = root.handlers[0]
            close = handler.close
            def failing_close():
                close()
                raise OSError('simulated close failure')
            monkeypatch.setattr(handler, 'close', failing_close)
    assert root.handlers == handlers and root.level == level


def test_minimal_dict_configuration_uses_info_default(tmp_path):
    with fold_logging({'_checkpoint_run_id': 'e' * 32}, 1, str(tmp_path)):
        logging.info('INFO default without optional state key')
    text = (tmp_path / f'run-{"e" * 32}__fold-1.log').read_text()
    assert 'INFO default' in text
