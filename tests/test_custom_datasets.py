"""Load documented dataset options and train on a disposable ratings table."""

import csv
import math
from pathlib import Path
import random
import re
import shutil
from tempfile import TemporaryDirectory

import pytest
import yaml
from recbole.utils import init_seed

from mcreckit.config import MCConfig
from mcreckit.config.v2 import resolve
from mcreckit.data.utils import create_dataset
from mcreckit.utils.workflow_tools import run_model_training


def _write(path, document):
    """Save one configuration document in the temporary project."""
    path.write_text(yaml.safe_dump(document, sort_keys=False))


@pytest.fixture
def project(tmp_path, source_root, monkeypatch):
    """Register the example schema under a new name with no preset or batch entry."""
    guide = (source_root / 'docs/DATASETS.md').read_text()
    schema, batches, run, ae, hybrid = [
        yaml.safe_load(block) for block in re.findall(r'```yaml\n(.*?)```', guide, re.S)
    ]
    with TemporaryDirectory(dir=tmp_path) as folder, monkeypatch.context() as patch:
        patch.chdir(folder)
        root = Path(folder)
        config = root / 'config'
        shutil.copytree(source_root / 'config', config)
        data = yaml.safe_load((config / 'data.yaml').read_text())
        data['datasets']['tiny'] = dict(schema['itm_copy'], dataset='tiny')
        _write(config / 'data.yaml', data)
        path = config / 'run/tiny.yaml'
        run['dataset'] = 'tiny'
        run['overrides'] = {'system.use_gpu': False, 'data.data_path': str(root / 'dataset')}
        yield path, run, batches['overrides'], ae['overrides'], hybrid['overrides']


def _ratings(path):
    """Generate 1,200 observations, 10 duplicate rows and 10 missing ratings."""
    rng = random.Random(2024)
    rows = []
    for user in range(60):
        for item in rng.sample(range(30), 20):
            rows.append([user, item, *(rng.randint(1, 5) for _ in range(4))])
    path.parent.mkdir(parents=True)
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['user_id:token', 'item_id:token', 'rating:float',
                         'app:float', 'data:float', 'ease:float'])
        writer.writerows(rows + rows[:10] + [r[:-1] + [''] for r in rows[10:20]])


def test_custom_data_trains_and_evaluates(project):
    path, run, *_ = project
    data = Path('dataset/tiny/tiny.inter')
    _ratings(data)
    run['overrides']['train.interaction_batch_size.tiny'] = 64
    _write(path, run)
    config = MCConfig(config_file_list=[str(path)])
    assert config['dataset'] == 'tiny' and config['train_batch_size'] == 64
    assert config['epochs'] == 1 and config['device'].type == 'cpu'
    assert config['MULTI_LABEL_FIELD'] == ['app', 'data', 'ease']
    init_seed(config['seed'], True)
    dataset = create_dataset(config)
    assert dataset.inter_num == 1200
    rows = []
    run_model_training(dataset, config, saved=False, show_progress=False, run_serial=True,
                       publish_best=False, fold_results=rows)
    assert [row['fold'] for row in rows] == list(range(5))
    for row in rows:
        assert len(row) == 21 and 'recall@10' in row
        assert all(math.isfinite(value) for value in row.values())


def test_only_selected_batches_and_explicit_data_overrides(project):
    path, run, batches, ae, hybrid = project
    train_path = path.parents[1] / 'train.yaml'
    train = yaml.safe_load(train_path.read_text())
    train['interaction_batch_size'] = {'tiny': 64}
    train.pop('ae_user_batch_size')
    _write(train_path, train)
    run['overrides']['data.threshold.rating'] = 5
    _write(path, run)
    assert resolve(path).native['threshold'] == {'rating': 5}

    run['model'] = 'CombRP_Ind_AE'
    run['overrides'].update(ae)
    run['overrides']['train.ae_user_batch_size.tiny'] = 8
    _write(path, run)
    cfg = resolve(path).native
    assert cfg['criteria_model']['train_batch_size'] == 8
    assert cfg['criteria_model']['encoder_hidden_size'] == [14, 9, 7, 6]
    assert cfg['overall_model']['train_batch_size'] == 64

    run['model'] = 'HybridRP'
    run['overrides'] = {**hybrid, **{k.replace('itm_copy', 'tiny'): v for k, v in batches.items()}}
    _write(path, run)
    children = resolve(path).native['sub_models']
    assert [m['criteria_model']['learning_rate'] for m in children] == [0.0005, 0.01]
    assert [m['criteria_model']['mlp_hidden_size'][0] for m in children] == [64, 256]


@pytest.mark.parametrize('model, unit, count', [
    ('MCTF', 'interaction_batch_size', 'rows'),
    ('CombRP_Ind_AE', 'ae_user_batch_size', 'users with observations'),
])
def test_missing_batch_explains_placement_and_calculation(project, model, unit, count):
    path, run, *_ = project
    run['model'] = model
    if model == 'CombRP_Ind_AE':
        run['overrides']['train.interaction_batch_size.tiny'] = 64
    _write(path, run)
    with pytest.raises(ValueError) as error:
        resolve(path)
    for text in (f'train.{unit}.tiny', 'train.yaml', 'overrides', 'fold 0 FIT', count,
                 'by 10', 'nearest power of two', 'absolute distance'):
        assert text in str(error.value)


@pytest.mark.parametrize('unit', ['interaction_batch_size', 'ae_user_batch_size'])
@pytest.mark.parametrize('bad', [0, -1, 1.5, False, '32', None])
def test_batches_require_positive_integers(project, unit, bad):
    path, run, *_ = project
    run['overrides']['train.interaction_batch_size.tiny'] = 64
    run['overrides'][f'train.{unit}.tiny'] = bad
    _write(path, run)
    with pytest.raises(ValueError, match=rf'train\.{unit}\.tiny.*positive integer'):
        resolve(path)


@pytest.mark.parametrize('unit', ['interaction_batch_size', 'ae_user_batch_size'])
def test_undeclared_batch_key(project, unit):
    path, run, *_ = project
    run['overrides']['train.interaction_batch_size.tiny'] = 64
    run['overrides'][f'train.{unit}.unknown'] = 8
    _write(path, run)
    with pytest.raises(ValueError, match=rf'train\.{unit}\.unknown.*data.yaml'):
        resolve(path)


@pytest.mark.parametrize('recipe, name', [
    ('CombRP_Ind_NeuMF', 'criteria_model.dropout_prob'),
    ('CombRP_Ind_AE', 'criteria_model.encoder_hidden_size'),
    ('CombRP_MONeuMF', 'overall_model.learning_rate'),
    ('CriteriaSort', 'criteria_model.mf_embedding_size'),
    ('HybridRP', 'component_overrides.CriteriaSort.criteria_model.criteria_weights'),
    ('OMOMany', 'k_neighbors'),
])
def test_missing_recipe_key_points_to_run_override(project, recipe, name):
    path, run, *_ = project
    run['model'] = recipe
    run['overrides'].update({'train.interaction_batch_size.tiny': 64,
                             'train.ae_user_batch_size.tiny': 8})
    _write(path, run)
    with pytest.raises(ValueError) as error:
        resolve(path)
    assert 'overrides' in str(error.value)
    assert f'model.{name}: ' in str(error.value)


def test_hybrid_rejects_unknown_child(project):
    path, run, *_ = project
    run['model'] = 'HybridRP'
    run['overrides'].update({'train.interaction_batch_size.tiny': 64,
                             'model.component_overrides.MCTF.learning_rate': 0.01})
    _write(path, run)
    with pytest.raises(ValueError, match='component_overrides.*MCTF'):
        resolve(path)


def test_dataset_selector_must_match_registered_directory(project):
    path, run, *_ = project
    run['overrides']['data.dataset'] = 'itm'
    _write(path, run)
    with pytest.raises(ValueError, match=r'datasets\.tiny\.dataset'):
        resolve(path)


def test_data_root_wins_over_upstream_sample_directory(project):
    path, run, *_ = project
    data_path = path.parents[1] / 'data.yaml'
    data = yaml.safe_load(data_path.read_text())
    data['datasets']['ml-100k'] = dict(data['datasets']['tiny'], dataset='ml-100k')
    _write(data_path, data)
    run['dataset'] = 'ml-100k'
    run['overrides']['train.interaction_batch_size.ml-100k'] = 64
    _write(path, run)
    config = MCConfig(config_file_list=[str(path)])
    assert Path(config['data_path']) == Path.cwd() / 'dataset/ml-100k'


def test_hybrid_requires_recipe_names_before_resolving_overrides(project):
    path, run, *_ = project
    run['model'] = 'HybridRP'
    run['overrides'].update({'train.interaction_batch_size.tiny': 64,
                             'model.sub_models': [{'model': 'MCTF'}, 'CriteriaSort']})
    _write(path, run)
    with pytest.raises(ValueError, match='sub_models entry'):
        resolve(path)
