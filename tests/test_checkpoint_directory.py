"""Shared checkpoint roots are idempotent; payload ownership remains per Trainer."""
from conftest import case
import errno
import json
import multiprocessing
import os
from pathlib import Path

import pytest
import torch
from recbole.data import Interaction

from mcreckit.trainer.trainer import Trainer
from mcreckit.utils.checkpoint import ensure_checkpoint_dir
from mcreckit.utils.checkpoint_io import load_safe_checkpoint


class ScalarModel(torch.nn.Module):
    """One real trainable parameter for exercising Trainer fit/save/resume."""
    def __init__(self, value):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([float(value)]))

    def calculate_loss(self, batch):
        return ((self.weight - batch['target']) ** 2).mean()

    def other_parameter(self):
        return None

    def load_other_parameter(self, value):
        assert value is None


def _config(root):
    return case('omo', 'itm', config_dict={
        'use_gpu': False, 'use_tensorboard': False, 'show_progress': False,
        'checkpoint_dir': str(root), 'time_id': 'shared-run', 'epochs': 1,
        'cv_protocol': 'legacy', 'eval_step': 0, 'metrics': ['RMSE'],
        'valid_metric': 'RMSE', 'eval_args': {'split': {'CV': 2, 'parallel': False}, 'mode': 'labeled'},
    })


def _worker(root, barrier, index, report, boundary, saved):
    if boundary:
        config = _config(root)
        model = ScalarModel(index + 1)
    if barrier is not None:
        assert not Path(root).exists()
        barrier.wait(timeout=90)
    if boundary:
        trainer = Trainer(config, model, fold_id=index, caller='atomic-checkpoint-test')
        before = model.weight.detach().clone()
        trainer.fit([Interaction({'target': torch.tensor([0.])})], saved=saved,
                    verbose=False, show_progress=False)
        assert not torch.equal(model.weight, before)  # real optimizer step executed
        path = Path(trainer.saved_model_file)
        assert path.parent == Path(root)
        assert path == Path(trainer.construct_saved_model_file())
        assert path.exists() is saved
        result = {'path': str(path), 'fold': index, 'saved': saved,
                  'weight': model.weight.detach().tolist(),
                  'instance': trainer._checkpoint_instance_id,
                  'identity': trainer._checkpoint_identity()}
        if saved:
            payload = load_safe_checkpoint(path)
            assert payload['identity'] == trainer._checkpoint_identity()
            assert torch.equal(payload['current']['state_dict']['weight'], model.weight)
            # Resume actual file without changing the destination namespace.
            fresh = Trainer(config, ScalarModel(-1), fold_id=index, caller='atomic-checkpoint-test')
            destination = fresh.saved_model_file
            fresh.resume_checkpoint(str(path))
            assert fresh.saved_model_file == destination != str(path)
            assert fresh.start_epoch == 1
            assert torch.equal(fresh.model.weight, model.weight)
            result['resumed'] = True
    else:
        ensure_checkpoint_dir(root)
        result = {}
    stat = os.stat(root)
    result.update(pid=os.getpid(), root=str(root), inode=stat.st_ino, filesystem=stat.st_dev)
    Path(report).write_text(json.dumps(result))


def _spawn_pair(tmp_path, boundary, saved):
    ctx = multiprocessing.get_context('spawn')
    barrier = ctx.Barrier(2)
    root = tmp_path / 'checkpoints'
    reports = [tmp_path / f'worker-{i}.json' for i in range(2)]
    if boundary:
        for i, report in enumerate(reports):
            _worker(str(root), None, i, str(report), boundary, saved)
        return root, [json.loads(p.read_text()) for p in reports]
    workers = [ctx.Process(target=_worker, args=(str(root), barrier, i, str(reports[i]),
                                               boundary, saved)) for i in range(2)]
    for worker in workers:
        worker.start()
    try:
        for worker in workers:
            worker.join(timeout=120)
        assert [worker.exitcode for worker in workers] == [0, 0]
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join()
    records = [json.loads(p.read_text()) for p in reports]
    assert len({r['pid'] for r in records}) == 2
    assert len({(r['root'], r['filesystem'], r['inode']) for r in records}) == 1
    assert root.is_dir()
    return root, records


def test_absent_existing_and_repeated_directory(tmp_path):
    root = tmp_path / 'parent' / 'checkpoints'
    ensure_checkpoint_dir(root)
    inode = root.stat().st_ino
    for _ in range(3):
        ensure_checkpoint_dir(root)
        assert root.is_dir() and root.stat().st_ino == inode


def test_regular_file_is_not_a_directory(tmp_path):
    target = tmp_path / 'checkpoints'
    target.write_text('retain this file')
    with pytest.raises(FileExistsError):
        ensure_checkpoint_dir(target)
    assert target.read_text() == 'retain this file'


def test_invalid_parent_propagates(tmp_path):
    parent = tmp_path / 'file'
    parent.write_text('retain parent')
    with pytest.raises(NotADirectoryError):
        ensure_checkpoint_dir(parent / 'checkpoints')
    assert parent.read_text() == 'retain parent'


@pytest.mark.parametrize('number', [errno.EACCES, errno.EIO, errno.EROFS])
def test_syscall_errors_are_not_swallowed(tmp_path, monkeypatch, number):
    # Root can bypass permission bits; inject the actual syscall error instead.
    failure = OSError(number, os.strerror(number), str(tmp_path / 'checkpoints'))
    def denied(*args, **kwargs):
        raise failure
    monkeypatch.setattr(os, 'mkdir', denied)
    with pytest.raises(OSError) as caught:
        ensure_checkpoint_dir(tmp_path / 'checkpoints')
    assert caught.value is failure
    assert caught.value.errno == number


def test_two_spawn_helper_creators(tmp_path, record_property):
    root, records = _spawn_pair(tmp_path, boundary=False, saved=False)
    assert list(root.iterdir()) == []
    record_property('spawn_evidence', json.dumps(records))


@pytest.mark.parametrize('saved', [False, True])
def test_two_serial_real_trainers_shared_root_payload_ownership(tmp_path, saved, record_property):
    root, records = _spawn_pair(tmp_path, boundary=True, saved=saved)
    paths = [r['path'] for r in records]
    assert len(set(paths)) == 2
    assert {r['fold'] for r in records} == {0, 1}
    assert {r['identity']['run_id'] for r in records} == {'shared-run'}
    assert len({r['instance'] for r in records}) == 2
    files = list(root.glob('*.pth'))
    assert len(files) == (2 if saved else 0)
    for record in records:
        path = Path(record['path'])
        assert f'__fold-{record["fold"]}__' in path.name
        assert path.name.endswith(f'__{record["instance"]}.pth')
        if saved:
            payload = load_safe_checkpoint(path)
            assert payload['identity'] == record['identity']
            assert payload['current']['state_dict']['weight'].tolist() == record['weight']
            assert record['resumed']
    record_property('spawn_evidence', json.dumps(records))
