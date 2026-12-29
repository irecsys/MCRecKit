"""Exercise optional V2 validation policies at the configuration boundary."""

import shutil

import pytest
import yaml

from conftest import RUN
from mcreckit.config import MCConfig
from mcreckit.config.v2 import resolve
from mcreckit.model.multi_criteria_recommender.mctf import MCTF


def _native(**options):
    """Resolve the public dotted overrides without constructing a dataset."""
    return resolve(RUN / 'itm_IndNeuMF.yaml',
                   overrides={'run.split.' + k: v for k, v in options.items()}).native


@pytest.mark.parametrize('strategy,policy', [
    ('positive_loo', 'keep'), ('positive_loo', 'redraw'),
    ('rating_loo', 'redraw'), ('positive_plus_rating', 'redraw'),
])
@pytest.mark.parametrize('seed', [0, 4294967293])
def test_run_section_and_overrides_reach_all_hybrid_components(tmp_path, strategy, policy, seed):
    """Direct run settings and dotted overrides must reach the same nested components."""
    options = dict(seed=seed, valid_strategy=strategy, loo_cold_policy=policy)
    run = RUN / 'itm_Hybrid.yaml'
    document = yaml.safe_load(run.read_text())
    document.update(config_root=str(RUN.parent), split=options)
    path = tmp_path / 'run.yaml'
    path.write_text(yaml.safe_dump(document))
    from_file = resolve(path).native
    assert from_file == resolve(run, overrides={'run.split.' + k: v for k, v in options.items()}).native
    config = MCConfig(config_file_list=[str(path)], config_dict={'overrides': {'system.use_gpu': False}})

    def check(node):
        """Check nested roles without treating the split seed as the model seed."""
        assert node['seed'] == 2024
        for key, value in options.items():
            assert node['eval_args']['split'][key] == value
        for field in ('criteria_model', 'overall_model'):
            if field in node:
                check(node[field])
        for child in node.get('sub_models', []):
            check(child)

    check(config.final_config_dict)


def test_configuration_defaults_are_canonical():
    """An explicit default must resolve like an omitted setting."""
    assert _native() == _native(valid_strategy='ratio')
    assert _native(valid_strategy='positive_loo') == _native(valid_strategy='positive_loo',
                                                            loo_cold_policy='keep')
    assert _native(seed=0)['eval_args']['split']['seed'] == 0


def test_shared_ratio_is_explicit_and_preserves_existing_splits(tmp_path):
    """The bundled default must behave like an older document without a strategy."""
    config = tmp_path / 'config'
    shutil.copytree(RUN.parent, config)
    path = config / 'eval.yaml'
    doc = yaml.safe_load(path.read_text())
    assert doc['protocol']['split'].pop('valid_strategy') == 'ratio'
    path.write_text(yaml.safe_dump(doc))
    for changes in ({}, {'run.split.protocol': 'legacy'},
                    {'run.split.type': 'holdout', 'run.split.ratios': [0.7, 0.2, 0.1]}):
        before = resolve(config / 'run/itm_IndNeuMF.yaml', overrides=changes)
        current = resolve(RUN / 'itm_IndNeuMF.yaml', overrides=changes)
        assert current.native == before.native
        assert current.owners['experiment']['split']['valid_strategy'] == 'ratio'
        assert 'valid_strategy' not in current.native['eval_args']['split']


@pytest.mark.parametrize('strategy,policy', [
    ('ratio', None), ('positive_loo', None), ('positive_loo', 'keep'),
    ('positive_loo', 'redraw'), ('rating_loo', 'redraw'), ('positive_plus_rating', 'redraw'),
])
def test_shared_yaml_strategy_matches_run_and_dotted_overrides(tmp_path, strategy, policy):
    """Check every supported policy using actual YAML at all three configuration levels."""
    config = tmp_path / 'config'
    shutil.copytree(RUN.parent, config)
    path = config / 'eval.yaml'
    shared = yaml.safe_load(path.read_text())
    run = config / 'run/itm_Hybrid.yaml'
    original = yaml.safe_load(run.read_text())
    options = {'valid_strategy': strategy}
    if policy is not None:
        options['loo_cold_policy'] = policy
    shared['protocol']['split'].update(options)
    path.write_text(yaml.safe_dump(shared))
    expected = resolve(run).native

    shutil.copyfile(RUN.parent / 'eval.yaml', path)
    run.write_text(yaml.safe_dump(dict(original, split=options)))
    assert resolve(run).native == expected
    dotted = {'run.split.' + key: value for key, value in options.items()}
    run.write_text(yaml.safe_dump(dict(original, overrides=dotted)))
    assert resolve(run).native == expected

    split = expected['eval_args']['split']
    assert split.get('valid_strategy', 'ratio') == strategy
    assert split.get('loo_cold_policy') == (policy or ('keep' if strategy == 'positive_loo' else None))


@pytest.mark.parametrize('options', [
    {'type': 'holdout', 'ratios': [0.7, 0.2, 0.1]}, {'protocol': 'legacy'},
])
def test_explicit_run_strategy_still_requires_inner_validation(options):
    """Only the inherited default may be ignored outside inner validation."""
    with pytest.raises(ValueError, match='run.split.valid_strategy=.*ratio.*inner_valid'):
        _native(valid_strategy='ratio', **options)


@pytest.mark.parametrize('value', [None, True, False, -1, 4294967294, 1.5, '0', []])
def test_invalid_seed_names_its_value_and_range(value):
    """An invalid partition seed must be actionable without opening a dataset."""
    with pytest.raises(ValueError) as error:
        _native(seed=value)
    assert f'run.split.seed={value!r}' in str(error.value)
    assert '4294967293' in str(error.value)


@pytest.mark.parametrize('value', [None, False, 'loo', 'RATIO', [], {}])
def test_strategy_error_lists_the_choices(value):
    """Report the unsupported value and all four available strategies."""
    with pytest.raises(ValueError) as error:
        _native(valid_strategy=value)
    assert f'run.split.valid_strategy={value!r}' in str(error.value)
    for name in ('ratio', 'positive_loo', 'rating_loo', 'positive_plus_rating'):
        assert name in str(error.value)


@pytest.mark.parametrize('strategy', ['rating_loo', 'positive_plus_rating'])
@pytest.mark.parametrize('value', ['<missing>', None, 'keep', False, 'unknown'])
def test_rating_draw_requires_explicit_redraw(strategy, value):
    """A missing or unsafe redraw policy must fail at resolution time."""
    options = {} if value == '<missing>' else {'loo_cold_policy': value}
    with pytest.raises(ValueError) as error:
        _native(valid_strategy=strategy, **options)
    for text in ('run.split.loo_cold_policy', str(value), strategy, 'redraw'):
        assert text in str(error.value)


@pytest.mark.parametrize('policy', ['redraw', 'keep', None])
@pytest.mark.parametrize('options', [{}, {'valid_strategy': 'ratio'}])
def test_ratio_rejects_a_cold_policy(policy, options):
    """Reject irrelevant cold policies even when the strategy is implicit."""
    with pytest.raises(ValueError, match='run.split.loo_cold_policy=.*ratio'):
        _native(**options, loo_cold_policy=policy)


@pytest.mark.parametrize('value', [None, True, 'retry', [], {}])
def test_positive_loo_policy_must_be_keep_or_redraw(value):
    """Positive-only sampling accepts exactly two cold policies."""
    with pytest.raises(ValueError, match='run.split.loo_cold_policy=.*keep or redraw'):
        _native(valid_strategy='positive_loo', loo_cold_policy=value)


@pytest.mark.parametrize('options,key', [
    (dict(seed=7), 'seed'), (dict(valid_strategy='positive_loo'), 'valid_strategy'),
    (dict(valid_strategy='positive_plus_rating', loo_cold_policy='redraw'), 'valid_strategy'),
])
def test_cv_controls_rejected_in_holdout(options, key):
    """Do not silently discard CV options in a holdout run."""
    with pytest.raises(ValueError, match='run.split.' + key):
        _native(type='holdout', ratios=[0.7, 0.2, 0.1], **options)


def test_no_inner_draw_in_legacy_cv():
    """A validation strategy needs a separate validation partition."""
    with pytest.raises(ValueError, match='inner_valid'):
        _native(protocol='legacy', valid_strategy='positive_loo')


@pytest.mark.parametrize('value', [None, True, float('inf'), float('nan')])
def test_leave_one_out_requires_a_defined_overall_threshold(value):
    """Sampling requires a finite overall threshold even for arbitrary rating draws."""
    with pytest.raises(ValueError, match='threshold.*finite'):
        resolve(RUN / 'itm_IndNeuMF.yaml', overrides={
            'data.threshold.rating': value, 'run.split.valid_strategy': 'positive_loo'})


def test_split_options_are_part_of_model_semantics():
    """Retain split options in checkpoint compatibility comparisons."""
    run = RUN / 'itm_MCTF.yaml'
    before = MCTF._config_semantics(resolve(run).native)
    assert MCTF._config_semantics(resolve(run, overrides={'run.split.valid_strategy': 'ratio'}).native) == before
    for option in ({'run.split.seed': 123}, {'run.split.valid_strategy': 'positive_loo'}):
        assert MCTF._config_semantics(resolve(run, overrides=option).native) != before
