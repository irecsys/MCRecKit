"""secondary evaluation means re-evaluating the same selected object, with no second fit."""
from conftest import case, recipe
import copy
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from recbole.utils import init_seed
from recbole.model.general_recommender.neumf import NeuMF

from mcreckit.cold_evaluation import (selected_bundle, protocol_evaluation,
                                     capture_selected_before_prediction)
from mcreckit.cold_prediction import prediction_scope, protocol_predict
from mcreckit.cold_prediction import _SCOPE
from mcreckit.data.utils import create_dataset, data_preparation
from mcreckit.utils import get_model, get_trainer
from test_cold_start_protocols import FitDataset, coverage, four_pairs

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('name', ['CombRP_Ind_AE', 'CombRP_Ind_NeuMF',
                                 'CombRP_MONeuMF', 'CriteriaSort', 'mct', 'omo'])
def test_same_selected_object_restores_full_physical_heldout_without_fit(name, tmp_path, monkeypatch):
    cfg = case(name, config_dict={'use_tensorboard': False,
        'data_path': str(ROOT / 'dataset'), 'cold_start_strategy': 'warm_only',
        **({'learner':'sgd','weight_decay':0.,'lambda_reg':.01,'learning_rate':recipe('mct')['learning_rate']} if name=='mct' else {})})
    monkeypatch.chdir(tmp_path)
    torch.set_num_threads(4)
    init_seed(cfg['seed'], True)
    root = create_dataset(cfg)
    parts = list(root.build()[0])
    # User-wise splitting can leave every positive warm. Reserve one positive
    # user's complete history outside FIT to exercise real cold prediction.
    user, rating = cfg['USER_ID_FIELD'], cfg['RATING_FIELD']
    heldout = parts[2].inter_feat
    chosen = heldout[user][heldout[rating] >= cfg['threshold'][rating]][0]
    fit = parts[0].inter_feat
    parts[0] = parts[0].copy(fit[fit[user] != chosen])
    raw_test = copy.deepcopy(parts[2].inter_feat)
    train, valid, test = data_preparation(cfg, root, parts, use_criteria_model=True)
    model = get_model(cfg['model'])(cfg, train.dataset)
    t = get_trainer(cfg['MODEL_TYPE'], cfg['model'])(cfg, model, parts, fold_id=0)
    t.fit(train, valid, saved=False, verbose=False, show_progress=False)
    actual = [0]
    original = t.eval_collector.eval_batch_collect
    def collect(scores, interaction, pu, pi):
        actual[0] += pi.numel()
        return original(scores, interaction, pu, pi)
    monkeypatch.setattr(t.eval_collector, 'eval_batch_collect', collect)
    primary = t.evaluate(test, load_best_model=False)
    expected = t.coverage_context.coverage(raw_test, cfg['threshold'][cfg['RATING_FIELD']])
    assert actual[0] == expected['positive_warm_rows']
    assert expected['positive_total_rows'] > actual[0]
    before = selected_bundle(t)
    ctx = t.coverage_context
    def no_fit(*args, **kwargs):
        pytest.fail('Secondary evaluation must not fit again')
    monkeypatch.setattr(t, 'fit', no_fit)
    t.config['cold_start_strategy'] = 'mean_fallback'
    assert t.config['_cold_start_contract']['evaluation_strategy'] == 'mean_fallback'
    actual[0] = 0
    secondary = t.evaluate(test, load_best_model=False)
    assert secondary
    assert actual[0] == expected['positive_total_rows']
    assert selected_bundle(t) == before
    assert t.coverage_context is ctx
    assert t.cold_protocol_metadata['selection_strategy'] == 'warm_only'
    assert t.cold_protocol_metadata['evaluation_strategy'] == 'mean_fallback'
    assert sum(v for k, v in t.cold_protocol_metadata['fallback_counts'].items() if k != 'warm_warm') > 0
    # The caller's original warm loader remains usable and unchanged.
    t.config['cold_start_strategy'] = 'warm_only'
    assert t.evaluate(test, load_best_model=False) == primary
    files = list(Path('log/results').glob('*-cold-start.json'))
    assert len(files) == 2
    assert any('-evaluation-warm_only-' in p.name for p in files)
    assert any('-evaluation-mean_fallback-' in p.name for p in files)


@pytest.mark.parametrize('rating_adapted', [False, True])
def test_neumf_probability_output_cannot_be_guessed_as_rating_mean_role(rating_adapted):
    model = NeuMF.__new__(NeuMF)
    torch.nn.Module.__init__(model)
    model.LABEL = 'rating'
    model.sigmoid = torch.nn.Identity() if rating_adapted else torch.nn.Sigmoid()
    model.loss = torch.nn.MSELoss() if rating_adapted else torch.nn.BCELoss()
    def never_native(rows):
        pytest.fail('all cold rows must bypass native NeuMF')
    model.predict = never_native
    pairs = four_pairs()[1:]
    with prediction_scope(coverage(), 'mean_fallback'):
        if not rating_adapted:
            with pytest.raises(ValueError, match='proven rating role'):
                protocol_predict(model, pairs)
        else:
            assert torch.equal(protocol_predict(model, pairs), torch.tensor([4.5, 4., 4.]))


def test_capture_selected_identity_is_after_checkpoint_restore_before_forward(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.p = torch.nn.Parameter(torch.tensor(0.))
        def other_parameter(self):
            return {}
    t = SimpleNamespace(model=Model(), best_model_state={}, coverage_context=coverage(),
        config={'model': 'Model', 'threshold': {'rating': 3}, 'cold_start_strategy': 'warm_only'},
        _cold_selecting=False, _cold_evaluation_strategy=None, _cold_evaluation_depth=0,
        _cold_checkpoint_prediction=None, cold_coverage={},
        _cold_fallback_counts=dict.fromkeys(['warm_warm', 'cold_user_only', 'cold_item_only', 'cold_both'], 0),
        eval_type=SimpleNamespace(name='VALUE'), logger=logging.getLogger('restore-order'),
        _checkpoint_run_id='restore-order', fold_id=0)
    @protocol_evaluation
    def evaluate(current, loader):
        with torch.no_grad():
            current.model.p.fill_(9.)
        current._cold_checkpoint_prediction = {'epoch': 7, 'state_role': 'best'}
        capture_selected_before_prediction(current)
        return {'ok': True}
    evaluate(t, SimpleNamespace(dataset=FitDataset()))
    meta = t.cold_protocol_metadata
    assert meta['selected_bundle_on_entry']['root']['parameters'] != meta['selected_bundle_before_evaluation']['root']['parameters']
    assert meta['selected_bundle_before_evaluation']['root']['epochs'] == 7
    assert meta['selected_bundle_before_evaluation'] == meta['selected_bundle']
    assert meta['prediction_state_provenance'] == {'epoch': 7, 'state_role': 'best'}


def test_real_dataset_evaluation_cannot_silently_bypass_missing_fit_context():
    t = SimpleNamespace(config={'cold_start_strategy': 'mean_fallback'}, built_datasets=None)
    @protocol_evaluation
    def evaluate(current, loader):
        pytest.fail('a real cold-protocol API must not fall through to untrained native evaluation')
    with pytest.raises(ValueError, match='actual FIT coverage context'):
        evaluate(t, SimpleNamespace(dataset=FitDataset()))


@pytest.mark.parametrize('initial,key,value', [
    ({'criteria_missing_strategy': 'fill_overall', 'cold_start_strategy': 'warm_only'},
     'cold_start_strategy', 'mean_fallback'),
    ({'criteria_missing_strategy': 'drop_interaction', 'cold_start_strategy': 'mean_fallback'},
     'criteria_missing_strategy', 'fill_overall'),
])
def test_runtime_unsupported_combination_is_rejected_atomically(initial, key, value):
    cfg = case('omo', 'itm', config_dict=initial)
    before = copy.deepcopy(cfg.final_config_dict)
    with pytest.raises(ValueError, match='Unsupported combination'):
        cfg[key] = value
    assert cfg.final_config_dict == before


def test_nested_child_final_inherits_mean_view_but_selection_stays_warm(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('mcreckit.data.utils.get_dataloader', lambda cfg, phase:
        lambda config, dataset, sampler, shuffle=False: SimpleNamespace(dataset=dataset))
    class EvalData(FitDataset):
        def copy(self, interaction):
            result = EvalData(); result.inter_feat = interaction
            return result
    class Model(torch.nn.Module):
        def other_parameter(self):
            return {}
    data = EvalData(); data.inter_feat = four_pairs()
    t = SimpleNamespace(model=Model(), best_model_state={}, coverage_context=coverage(),
        config={'model': 'child', 'threshold': {'rating': 3}, 'cold_start_strategy': 'warm_only'},
        _cold_selecting=False, _cold_evaluation_strategy=None, _cold_evaluation_depth=0,
        _cold_checkpoint_prediction=None, cold_coverage={},
        _cold_fallback_counts=dict.fromkeys(['warm_warm', 'cold_user_only', 'cold_item_only', 'cold_both'], 0),
        eval_type=SimpleNamespace(name='VALUE'), logger=logging.getLogger('child-scope'),
        _checkpoint_run_id='child-scope', fold_id=0)
    @protocol_evaluation
    def evaluate(current, loader):
        capture_selected_before_prediction(current)
        return len(loader.dataset.inter_feat), _SCOPE.get()[1]
    with prediction_scope(t.coverage_context, 'mean_fallback'):
        assert evaluate(t, SimpleNamespace(dataset=data)) == (4, 'mean_fallback')
        assert t.cold_protocol_metadata['evaluation_strategy'] == 'mean_fallback'
        t._cold_selecting = True
        assert evaluate(t, SimpleNamespace(dataset=data)) == (1, 'warm_only')


def test_selection_view_keeps_parent_physical_split_references_and_row_order(monkeypatch):
    from mcreckit.data.cold_views import selection_inputs
    from test_cold_start_protocols import config
    class Data(FitDataset):
        def copy(self, interaction):
            result = Data(); result.inter_feat = interaction
            return result
    fit = Data()
    physical = Data(); physical.inter_feat = four_pairs()
    # A ranking loader may sort its private Dataset; that view must never
    # replace the physical split later supplied to another child loader.
    sorted_view = physical.copy(physical.inter_feat[torch.tensor([3, 2, 1, 0])])
    before = {k: v.clone() for k, v in physical.inter_feat.interaction.items()}
    parts = [fit, physical, physical]
    trainer = SimpleNamespace(config=config(), built_datasets=parts, cold_coverage={})
    monkeypatch.setattr('mcreckit.data.utils.get_dataloader', lambda cfg, phase:
        lambda cfg, dataset, sampler, shuffle=False: SimpleNamespace(dataset=dataset))
    train = SimpleNamespace(dataset=fit)
    _, valid = selection_inputs(trainer, train, SimpleNamespace(dataset=sorted_view, sampler=None))
    assert len(valid.dataset.inter_feat) == 1
    assert trainer.coverage_context.warm_mask(valid.dataset.inter_feat).all()
    assert trainer.built_datasets is parts
    assert trainer.built_datasets[1] is physical
    assert trainer.built_datasets[2] is physical
    for key, value in before.items():
        assert torch.equal(physical.inter_feat[key], value)
