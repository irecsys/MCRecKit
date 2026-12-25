"""Test V1 options in the release configuration."""

import torch
import pytest
from conftest import RUN, case
from test_omomany_paper_math import observations, model
from mcreckit.config import MCConfig
from mcreckit.config.v2 import resolve
from mcreckit.utils.utils import get_activation, get_model
from mcreckit.model.pareto_sort import FavourRelationGraph, MultiCriteriaSort


@pytest.mark.parametrize('kind', ['OS', 'CRS'])
@pytest.mark.parametrize('quantifier', ['most', 'least', 'many'])
def test_omo_choices(kind, quantifier):
    cfg = case('omo', config_dict={'similarity_type': kind, 'owa_quantifier': quantifier, 'k_neighbors': 2})
    m = model(cfg)
    assert m.similarity_type == kind and m.owa_quantifier == quantifier
    m.calculate_loss(observations())
    assert torch.isfinite(m.predict(observations())).all()


@pytest.mark.parametrize('name', ['linear','identity','leakyrelu','relu','softmax','sigmoid'])
def test_activation(name):
    values = torch.tensor([[-1., 2.]])
    expected = {'linear': values, 'identity': values, 'leakyrelu': torch.nn.functional.leaky_relu(values),
                'relu': values.relu(), 'softmax': values.softmax(1), 'sigmoid': values.sigmoid()}
    assert torch.equal(get_activation(name)(values), expected[name])
    cfg = resolve(RUN / 'itm_MONeuMF.yaml', overrides={'model.criteria_model.output_activation': name})
    assert cfg.native['criteria_model']['output_activation'] == name


@pytest.mark.parametrize('name', ['IndNeuMF','MONeuMF','MCTF'])
def test_rating_metrics_and_direction(name):
    cfg = MCConfig(config_file_list=[str(RUN / f'itm_{name}.yaml')], config_dict={
        'overrides': {'run.task':'rating_prediction', 'eval.metrics':['RMSE','MAE','AUC']}})
    assert set(cfg['metrics']) == {'RMSE','MAE','AUC'}
    assert cfg['valid_metric'].lower() == 'rmse' and cfg['valid_metric_bigger'] is False


@pytest.mark.parametrize('name', ['CriteriaSort','OMO','Hybrid'])
def test_ranking_only(name):
    with pytest.raises(ValueError, match='ranking'):
        resolve(RUN / f'itm_{name}.yaml', overrides={'run.task':'rating_prediction'})


@pytest.mark.parametrize('name,key,value', [
    ('MCTF', 'model.learner', 'adam'), ('IndNeuMF', 'run.split.type', 'LS'),
    ('IndNeuMF', 'model.criteria_model.use_pretrain', True)])
def test_dropped_options_have_actionable_errors(name, key, value):
    with pytest.raises(ValueError, match='MIGRATION.md'):
        resolve(RUN / f'itm_{name}.yaml', overrides={key:value})


def test_old_split():
    with pytest.raises(ValueError, match='MIGRATION.md'):
        resolve(RUN / 'itm_MCTF.yaml', overrides={'run.split.type':'holdout','run.split.ratios':[.8,.2]})


def test_multiple_files():
    with pytest.raises(ValueError, match='MIGRATION.md'):
        MCConfig(config_file_list=['one.yaml','two.yaml'])


def test_old_sort_internals():
    with pytest.raises(NotImplementedError, match='MIGRATION.md'):
        FavourRelationGraph.dfs(None, 0, 1)
    with pytest.raises(NotImplementedError, match='MIGRATION.md'):
        MultiCriteriaSort.sort_cuda_kernel(None, None, None, None)


def test_general_model_lookup():
    cfg = resolve(RUN / 'itm_IndNeuMF.yaml', overrides={'model.criteria_model.GENERAL_MODEL':'NeuMF'})
    assert get_model(cfg.native['criteria_model']['GENERAL_MODEL']).__name__ == 'NeuMF'


def test_hybrid_child_recipes():
    cfg = resolve(RUN / 'itm_Hybrid.yaml').native
    assert [child['model'] for child in cfg['sub_models']] == ['CriteriaSort', 'CombRP']
    assert cfg['ranking_weight'] == [.6, .4]
    assert cfg['neg_sampling'] is None
    assert all(child['neg_sampling'] is None for child in cfg['sub_models'])


@pytest.mark.parametrize('key, value', [('ranking_weight', [1]), ('ranking_weight', [0,0]),
                                         ('sub_models', ['HybridRP','CriteriaSort'])])
def test_hybrid_validation(key, value):
    with pytest.raises(ValueError, match='ranking_weight|Circular'):
        resolve(RUN / 'itm_Hybrid.yaml', overrides={'model.' + key: value})


def test_retired_training_interfaces():
    from mcreckit.trainer import CriteriaRPTrainer
    for method in (CriteriaRPTrainer.process_fit, CriteriaRPTrainer.parallel_fit):
        with pytest.raises(NotImplementedError, match='MIGRATION.md'):
            method(None)


@pytest.mark.parametrize('path', ['../saved', 'saved/../data', 'unrelated'])
def test_output_directories_are_relative(path):
    with pytest.raises(ValueError, match='saved'):
        resolve(RUN / 'itm_IndNeuMF.yaml', overrides={'system.checkpoint_dir':path})
