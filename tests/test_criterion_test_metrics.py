"""TEST-only field-rating known answers; no recommendation-performance assertions."""
import copy
import json
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from recbole.data import Interaction

from mcreckit import criterion_metrics as cm
from mcreckit.cold_evaluation import selected_bundle, state_fingerprint
from mcreckit.model.multi_criteria_recommender.combrp import CombRP
from mcreckit.model.multi_criteria_recommender.criteriarp import CriteriaRP
from mcreckit.model.multi_criteria_recommender.criteriasort import CriteriaSort
from mcreckit.model.multi_criteria_recommender.hybridrp import HybridRP
from mcreckit.model.multi_criteria_recommender.jointrp import JointRP
from mcreckit.model.multi_criteria_recommender.mctf import MCTF
from mcreckit.model.multi_criteria_recommender.moneumf import MONeuMF
from mcreckit.model.multi_criteria_recommender.omomany import OMOMany
from mcreckit.model.multi_criteria_recommender.overallrp import OverallRP
from test_cold_start_protocols import FitDataset, coverage, four_pairs, config as data_config
from test_moneumf_batch1_shape import leaf_config


def settings(**extra):
    cfg = dict(leaf_config(criteria_count=2), **data_config())
    cfg.update(dataset='known-answer', seed=2024, MULTI_LABEL_FIELD=['c1', 'c2'],
               cold_start_strategy='warm_only', criteria_missing_values=[],
               time_id='aabbcc', eval_args={'mode': 'labeled', 'split': {'CV': 2}})
    cfg.update(extra)
    return cfg


def tensor_model():
    model = MCTF(settings(latent_dims=1, learner="sgd", weight_decay=0., lambda_reg=0.), FitDataset())
    with torch.no_grad():
        model.core_tensor.fill_(1)
        model.U.weight.fill_(1)
        model.I.weight.fill_(1)
        model.R.weight[:, 0] = torch.tensor([4.5, 2., 4.])
    return model


def vector_model():
    model = MONeuMF(settings(), FitDataset())
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.predict_layer.bias[:] = torch.tensor([2., 4.])
    return model


def trainer(model=None, cfg=None, **extra):
    cfg = cfg or settings()
    result = SimpleNamespace(model=vector_model() if model is None else model,
                             config=cfg, fold_id=0, coverage_context=coverage(),
                             best_model_state={'epoch': 2})
    result.__dict__.update(extra)
    return result


def rows():
    result = four_pairs()
    result['c1'] = torch.tensor([1., 1., 1., 1.])
    result['c2'] = torch.tensor([1., 1., 1., 1.])
    return result


def byfield(report):
    return {x['criterion_field']: x for x in report['criteria']}


@pytest.mark.parametrize('strategy', ['warm_only', 'mean_fallback'])
def test_math_domains_and_native_fallback_counts(strategy):
    tr = trainer(cfg=settings(cold_start_strategy=strategy))
    record = cm.criterion_test_report(tr, rows())
    fields = byfield(record)
    # c1 native=2, cold-user FIT item mean=2.5, cold-item user mean=2,
    # both global=2; targets are1. c2 native=4, item=4.5,user=4,global=4.
    expected = {'c1': [2., 2.5, 2., 2.], 'c2': [4., 4.5, 4., 4.]}
    for f, values in expected.items():
        error = np.asarray(values[:1] if strategy == 'warm_only' else values) - 1
        out = fields[f]
        assert out['n'] == (1 if strategy == 'warm_only' else 4)
        assert out['native_n'] == 1
        assert out['fallback_n'] == (0 if strategy == 'warm_only' else 3)
        assert out['n'] == out['native_n'] + out['fallback_n']
        assert out['sum_abs_error'] == np.abs(error).sum()
        assert out['sum_squared_error'] == (error ** 2).sum()
        assert out['mae'] == np.abs(error).mean()
        assert out['rmse'] == np.sqrt((error ** 2).mean())


def test_all_cold_never_calls_native_and_does_not_read_target_for_means(monkeypatch):
    tr = trainer(cfg=settings(cold_start_strategy='mean_fallback'))
    test = rows()[1:]
    monkeypatch.setattr(cm, '_native_predictions', lambda *a: pytest.fail('cold native forward'))
    first = cm.criterion_test_report(tr, test)
    test['c1'][:] = 900
    second = cm.criterion_test_report(tr, test)
    a, b = byfield(first)['c1'], byfield(second)['c1']
    assert a['native_n'] == b['native_n'] == 0
    assert a['fallback_n'] == b['fallback_n'] == 3
    assert a['fit_fingerprint'] == b['fit_fingerprint']
    assert a['sum_abs_error'] == 3.5
    assert b['sum_abs_error'] == 2693.5


def test_duplicate_physical_rows_are_separate_and_ranking_positive_not_required():
    test = Interaction({'u': torch.tensor([1, 1]), 'i': torch.tensor([1, 1]),
                        'rating': torch.tensor([1., 1.]),
                        'c1': torch.tensor([1., 4.]), 'c2': torch.tensor([3., 7.])})
    out = byfield(cm.criterion_test_report(trainer(), test))
    assert out['c1']['n'] == 2
    assert out['c1']['sum_abs_error'] == 3
    assert out['c1']['sum_squared_error'] == 5
    assert out['c2']['n'] == 2
    assert out['c2']['sum_squared_error'] == 10
    assert '__criterion_test_ordinal' not in test


def test_test_gt_mutation_cannot_change_selected_state_order_rng_or_modes():
    tr = trainer()
    tr.model.train()
    before = selected_bundle(tr)
    rng = cm._rng_state()
    first = cm.criterion_test_report(tr, rows())
    changed = rows(); changed['c1'][:] = 900
    second = cm.criterion_test_report(tr, changed)
    assert selected_bundle(tr) == before
    assert cm._rng_state() == rng
    assert tr.model.training
    assert byfield(first)['c1']['mae'] != byfield(second)['c1']['mae']
    assert byfield(first)['c2']['mae'] == byfield(second)['c2']['mae']


def test_drop_internal_object_determinism_without_public_schema():
    tr = trainer()
    report = cm.criterion_test_report(tr, rows())
    assert report['phase'] == 'TEST'
    assert report['target_derived_imputation'] is False
    assert 'schema_version' not in report and 'content_hash' not in report
    assert json.dumps(report, sort_keys=True) == json.dumps(cm.criterion_test_report(tr, rows()), sort_keys=True)
    assert '/tmp/' not in json.dumps(report)


def test_fill_criterion_reporting_is_pending_without_redefining_primary_task(capsys):
    tr = trainer(cfg=settings(criteria_missing_strategy='fill_overall'))
    before = selected_bundle(tr)
    with pytest.raises(cm.PendingCriterionReportDecision, match='pending'):
        cm.criterion_test_report(tr, rows())
    pending = cm.emit_test_report(tr, rows(), 'independent_test')
    assert 'pending' in pending and 'criteria' not in pending
    assert 'PENDING USER DECISION' in capsys.readouterr().out
    assert selected_bundle(tr) == before


def test_fill_mean_remains_config_fail_fast():
    tr = trainer(cfg=settings(criteria_missing_strategy='fill_overall', cold_start_strategy='mean_fallback'))
    with pytest.raises(ValueError, match='Unsupported combination'):
        cm.criterion_test_report(tr, rows())


@pytest.mark.parametrize('cls', [OMOMany, OverallRP, JointRP])
def test_no_rating_capability_does_not_fabricate_metrics(cls):
    model = cls.__new__(cls); torch.nn.Module.__init__(model)
    assert cm.criterion_test_report(trainer(model), rows()) is None


class PrefixStage(torch.nn.Module):
    def __init__(self, value, prior=False, forbidden=False):
        super().__init__(); self.value = torch.nn.Parameter(torch.tensor(float(value)))
        self.prior, self.forbidden = prior, forbidden
    def predict(self, interaction):
        assert not self.forbidden, 'overall stage must not enter criterion report'
        if self.prior:
            return interaction['PREDICTED_LABEL'] + self.value
        return self.value.expand(len(interaction))
    def other_parameter(self):
        return {}


@pytest.mark.parametrize('batch_size', [1, 3])
def test_moneumf_schema_excludes_overall_in_middle(batch_size):
    cfg = settings(MULTI_LABEL_FIELD=['c2', 'rating', 'c1'], criteria_weights=[1, 1, 1])
    model = MONeuMF(cfg, FitDataset())
    with torch.no_grad():
        for p in model.parameters():p.zero_()
        model.predict_layer.bias[:] = torch.tensor([4., 99., 2.])
    tr = trainer(model, cfg=cfg)
    data = rows()[:1].repeat(batch_size)
    report = cm.criterion_test_report(tr, data)
    assert [x['criterion_field'] for x in report['criteria']] == ['c2', 'c1']
    assert all(x['n'] == batch_size for x in report['criteria'])
    assert byfield(report)['c2']['mae'] == 3 and byfield(report)['c1']['mae'] == 1


@pytest.mark.parametrize('parent', [CombRP, CriteriaSort])
def test_pipeline_child_attribution_and_native_consumption_boundary(parent):
    child = independent_trainer()
    # Both bank predictions below lower bound: Comb uses clamp, Sort consumes raw.
    with torch.no_grad():
        for value in child.model.trained_weights.values():value['predict_layer.bias'].fill_(-2)
    model = parent.__new__(parent); torch.nn.Module.__init__(model); model.criteria_model = child.model
    tr = trainer(model); tr.criteria_trainer = child
    report = cm.criterion_test_report(tr, rows()[:1])
    assert all(x['predictor_path'] == 'root.criteria_model' for x in report['criteria'])
    assert byfield(report)['c1']['mae'] == (0 if parent is CombRP else 3)


def test_hybrid_preserves_original_slot_and_does_not_fuse_criterion_outputs():
    first, third = independent_trainer(), trainer()
    omo = OMOMany.__new__(OMOMany); torch.nn.Module.__init__(omo)
    for name in omo.prediction_state_fields:
        setattr(omo, name, torch.zeros(1))
    model = HybridRP.__new__(HybridRP); torch.nn.Module.__init__(model)
    model.sub_model = torch.nn.ModuleList([first.model, omo, third.model]); model.ranking_weight = [1, 1, 1]
    tr = trainer(model); tr.sub_model_trainer = [first, trainer(omo), third]
    report = cm.criterion_test_report(tr, rows()[:1])
    assert {x['predictor_path'] for x in report['criteria']} == {
        'root.children[0]', 'root.children[2]'}
    assert len(report['criteria']) == 4


def test_mctf_remains_pending_and_public_scalar_parameters_unchanged():
    tr = trainer(tensor_model()); data = rows()[:1]
    before = tr.model.predict(data).detach().clone()
    params = state_fingerprint(tr.model.state_dict())
    report = cm.criterion_test_report(tr, data)
    assert torch.equal(before, tr.model.predict(data))
    # scalar is the directly supervised Overall cell, never criteria mean.
    output = tr.model.forward(data['u'], data['i'])
    assert torch.equal(before, output[:, 0])
    assert not torch.equal(before, output[:, 1:].mean(-1))
    assert state_fingerprint(tr.model.state_dict()) == params
    assert report is None
    assert cm.criterion_sources(tr.model, tr) == []
    assert cm.pending_criterion_roles(tr.model) == ['root.criterion_reconstruction']


def test_test_domain_never_substitutes_validation_for_missing_test():
    part = lambda data: SimpleNamespace(inter_feat=data)
    fit, valid, test = part(rows()[:1]), part(rows()[1:]), part(rows()[:1])
    domain, source = cm.test_rows([fit, valid, test], settings())
    assert len(domain) == 1 and source == 'independent_test'
    test.inter_feat = rows()[:0]
    cfg = settings(eval_args={'split': {'RS': [.8, .2]}, 'mode': 'labeled'})
    assert cm.test_rows([fit, valid, test], cfg) == (None, None)
    # Legacy outer-test has a documented physical role despite valid slot name.
    domain, source = cm.test_rows([fit, valid, test], settings(cv_protocol='legacy'))
    assert len(domain) == 3 and source == 'legacy_outer_test_also_used_for_selection'


def test_console_internal_fold_objects_and_exact_cv_mean(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    tr = trainer(); test = rows()[:1]
    first = cm.emit_test_report(tr, test, 'independent_test')
    tr.fold_id = 1; second = cm.emit_test_report(tr, test, 'independent_test')
    result = cm.emit_cv_mean([first, second])
    text = capsys.readouterr().out
    for token in ('Criterion Prediction Metrics \u2014 TEST', 'TEST CV Mean', 'criterion=c1', 'MAE=', 'RMSE=', 'N=', 'MAE_mean=', 'RMSE_mean='):
        assert token in text
    assert [x['criterion_field'] for x in result['cv_summary']] == ['c1', 'c2']
    assert result['cv_summary'][0]['mae'] == 1
    assert result['cv_summary'][1]['rmse'] == 3
    assert len(result['folds']) == 2
    assert all(x['phase'] == 'TEST' for f in result['folds'] for x in f['criteria'])
    assert not list(tmp_path.rglob('*'))


def test_shared_aggregation_preserves_mean_of_folds_not_pooled():
    from mcreckit.utils.workflow_tools import calculate_average_metrics as original
    values = [{'mae': 1., 'rmse': 2.}, {'mae': 3., 'rmse': 4.}]
    assert cm.calculate_average_metrics(values) == original(values) == {'output': {'mae': 2., 'rmse': 3.}}


def test_zero_observations_stops_and_never_returns_zero_or_skips_fold():
    tr = trainer()
    with pytest.raises(cm.NoCriterionTestObservations, match='N=0'):
        cm.criterion_test_report(tr, rows()[1:])
    valid = cm.criterion_test_report(tr, rows()[:1])
    zero = copy.deepcopy(valid); zero['criteria'][0]['n'] = 0
    with pytest.raises(cm.NoCriterionTestObservations, match='N=0'):
        cm.emit_cv_mean([valid, zero])
    with pytest.raises(cm.NoCriterionTestObservations, match='missing a fold'):
        cm.emit_cv_mean([valid, None])


def test_parallel_internal_result_preserves_original_tuple_and_transient_report():
    original = ('training', 'test', 2, None)
    result = cm._FoldTrainingResult(original, {'fold': 0, 'criteria': []})
    assert tuple(result) == original and len(result) == 4
    restored = pickle.loads(pickle.dumps(result))
    assert tuple(restored) == original
    assert restored.criterion_report == result.criterion_report


def test_no_physical_row_table_does_not_replace_original_workflow_failures():
    part = SimpleNamespace(inter_num=1)
    assert cm.test_rows([part, part, part], settings()) == (None, None)


def test_empty_requested_test_partition_is_not_silently_omitted():
    part = lambda data: SimpleNamespace(inter_feat=data)
    domain, provenance = cm.test_rows([part(rows()), part(rows()), part(rows()[:0])], settings())
    assert len(domain) == 0 and provenance == 'independent_test'
    with pytest.raises(cm.NoCriterionTestObservations, match='N=0'):
        cm.criterion_test_report(trainer(), domain)


def test_joint_overall_only_schema_has_no_criterion_observation_role():
    cfg = settings(MULTI_LABEL_FIELD=['rating'], criteria_weights=[1])
    model = MONeuMF(cfg, FitDataset())
    assert cm.criterion_test_report(trainer(model, cfg=cfg), rows()) is None


@pytest.mark.parametrize('source', ['MON', 'CombRP', 'CriteriaSort'])
def test_legacy_capability_remains_eligible_but_numeric_report_is_unavailable(source, monkeypatch, capsys):
    tr = trainer()
    if source in ('CombRP', 'CriteriaSort'):
        child = tr
        parent = CombRP if source == 'CombRP' else CriteriaSort
        model = parent.__new__(parent); torch.nn.Module.__init__(model)
        model.criteria_model = child.model
        tr = trainer(model); tr.criteria_trainer = child
    capability = [(s.path, s.kind, s.fields) for s in cm.criterion_sources(tr.model, tr)]
    tr.config = copy.deepcopy(tr.config); tr.config['cv_protocol'] = 'legacy'
    before = selected_bundle(tr); rng = cm._rng_state(); modes = cm._modes(tr)
    monkeypatch.setattr(cm, '_native_predictions', lambda *a: pytest.fail('legacy criterion forward'))
    monkeypatch.setattr(cm, '_source_state', lambda *a: pytest.fail('legacy best-epoch attribution'))
    monkeypatch.setattr(cm, 'selected_bundle', lambda *a: pytest.fail('legacy report snapshot'))
    report = cm.emit_test_report(tr, rows(), 'legacy_outer_test_also_used_for_selection')
    assert [(s.path, s.kind, s.fields) for s in cm.criterion_sources(tr.model, tr)] == capability
    assert report['availability'] == 'unavailable' and report['protocol'] == 'legacy'
    assert set(report) == {'availability', 'protocol', 'source_state', 'required_state',
                           'original_task_metrics', 'reason'}
    assert report['source_state'] == 'current/last' and report['required_state'] == 'immutable_best'
    assert selected_bundle(tr) == before and cm._rng_state() == rng and cm._modes(tr) == modes
    assert cm.emit_cv_mean([report, report]) == report
    text = capsys.readouterr().out
    assert text.count('Criterion Prediction Metrics \u2014 unavailable') == 1
    assert 'protocol=legacy' in text and 'original_task_metrics=unchanged' in text
    assert all(token not in text for token in ('MAE', 'RMSE', 'N=', 'best_epoch', 'CV Mean'))


@pytest.mark.parametrize('cls', [OMOMany, MCTF])
def test_legacy_has_no_unavailability_warning_for_ineligible_or_pending_model(cls, capsys):
    model = cls.__new__(cls); torch.nn.Module.__init__(model)
    tr = trainer(model, cfg=settings(cv_protocol='legacy'))
    assert cm.emit_test_report(tr, rows(), 'legacy_outer_test_also_used_for_selection') is None
    assert capsys.readouterr().out == ''
    assert cm.pending_criterion_roles(model) == (['root.criterion_reconstruction'] if cls is MCTF else [])


def test_availability_never_averages_only_the_available_folds():
    formal = cm.criterion_test_report(trainer(), rows()[:1])
    unavailable = cm.criterion_test_report(trainer(cfg=settings(cv_protocol='legacy')), rows())
    with pytest.raises(ValueError, match='cannot mix available and unavailable'):
        cm.emit_cv_mean([formal, unavailable])


def test_formal_holdout_best_contract_remains_available_and_fill_remains_pending():
    cfg = settings(eval_args={'split': {'RS': [.8, .1, .1]}, 'mode': 'labeled'})
    report = cm.criterion_test_report(trainer(cfg=cfg), rows()[:1])
    assert report['phase'] == 'TEST' and byfield(report)['c1']['mae'] == 1
    cfg['criteria_missing_strategy'] = 'fill_overall'
    with pytest.raises(cm.PendingCriterionReportDecision):
        cm.criterion_test_report(trainer(cfg=cfg), rows())


def test_real_legacy_fit_keeps_current_parameters_and_creates_no_report_snapshot(tmp_path, monkeypatch):
    from test_inner_validation import scripted_trainer
    tr = scripted_trainer(tmp_path, monkeypatch, protocol='legacy', model=vector_model())
    monkeypatch.setattr(tr, '_capture_cv_best', lambda *a: pytest.fail('legacy-only best snapshot'))
    def train_epoch(*a, **k):
        with torch.no_grad():
            tr.model.predict_layer.bias.add_(1)
        return 0.
    monkeypatch.setattr(tr, '_train_epoch', train_epoch)
    tr.fit(object(), object(), saved=False, verbose=False)
    tr.coverage_context = coverage()
    assert tr.model.predict_layer.bias.tolist() == [5., 7.]
    assert tr.best_model_state['state_dict']['predict_layer.bias'].data_ptr() == tr.model.predict_layer.bias.data_ptr()
    before = state_fingerprint((tr.model.state_dict(), tr.best_model_state, sorted(tr.__dict__)))
    report = cm.criterion_test_report(tr, rows())
    assert report['availability'] == 'unavailable'
    assert 'selected_epoch' not in report and 'selected_state' not in report and 'criteria' not in report
    assert state_fingerprint((tr.model.state_dict(), tr.best_model_state, sorted(tr.__dict__))) == before
    assert not list(tmp_path.glob('*.pth'))


def independent_trainer(general='NeuMF'):
    cfg = settings(GENERAL_MODEL=general)
    model = CriteriaRP(cfg, FitDataset())
    for field, value in [('c1', 2), ('c2', 4)]:
        with torch.no_grad():
            for p in model.general_model.parameters():
                p.zero_()
            model.general_model.predict_layer.bias.fill_(value)
        model.trained_weights[field] = copy.deepcopy(model.general_model.state_dict())
    # Active workspace intentionally disagrees with the authoritative bank.
    with torch.no_grad():
        for p in model.general_model.parameters():
            p.fill_(99)
    tr = trainer(model, cfg=cfg); tr.best_model_state['epoch'] = {'c1': 1, 'c2': 2}
    return tr


def test_independent_selected_bank_and_single_row():
    tr = independent_trainer()
    before = state_fingerprint(tr.model.state_dict())
    result = byfield(cm.criterion_test_report(tr, rows()[:1]))
    assert result['c1']['mae'] == 1 and result['c2']['mae'] == 3
    assert result['c1']['selected_epoch'] == 1 and result['c2']['selected_epoch'] == 2
    assert state_fingerprint(tr.model.state_dict()) == before
