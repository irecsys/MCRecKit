"""safe, shallow literal conversion shared by every MCConfig caller."""
from conftest import case
import builtins

import pytest

from mcreckit.config import MCConfig


def convert(values):
    return MCConfig.__new__(MCConfig)._convert_config_dict(values)


@pytest.mark.parametrize('previous', ['rating', 'food', 'arbitrary', 'True', '10'])
@pytest.mark.parametrize('reverse', [False, True])
def test_minimal_label_identity_is_independent_of_key_order_and_previous_value(previous, reverse):
    entries = [('RATING_FIELD', previous), ('LABEL_FIELD', 'value')]
    if reverse:
        entries.reverse()
    assert convert(dict(entries))['LABEL_FIELD'] == 'value'


@pytest.mark.parametrize('name', [
    'value', 'key', 'param', 'config_dict', 'self', 'metric_types', 'dataset_arguments',
    'general_arguments', 'smaller_metrics', '__name__', '__file__', 'int', 'float',
    'list', 'dict', 'set', 'tuple', 'rating', 'NeuMF',
])
def test_namespace_names_stay_literal(name):
    assert convert({'prefix': 'rating', 'name': name})['name'] == name


@pytest.mark.parametrize('raw, expected', [
    ('10', 10), ('0.001', .001), ('True', True), ('False', False),
    ('true', True), ('false', False), ('TRUE', True), ('FALSE', False),
    ('None', None), ('[1,2]', [1, 2]), ('(1,2)', (1, 2)), ("{'x':1}", {'x': 1}),
    ("'value'", 'value'), ('-2', -2),
])
def test_approved_literal_types(raw, expected):
    actual = convert({'option': raw})['option']
    assert type(actual) is type(expected)
    assert actual == expected


@pytest.mark.parametrize('raw', ['{1,2}', 'set()', "b'x'", '1+2j', '1/2', '2**-3', 'value+1'])
def test_rejected_types_and_expressions_are_not_evaluated(raw):
    actual = convert({'option': raw})['option']
    assert type(actual) is str and actual == raw


def test_expression_cannot_call_python(tmp_path):
    marker = tmp_path / 'executed'
    expression = f"__import__('pathlib').Path({str(marker)!r}).write_text('unsafe')"
    assert convert({'option': expression})['option'] == expression
    assert not marker.exists()


@pytest.mark.parametrize('typed', [10, .001, True, False, None, [1, 'value'],
                                    (1, 'value'), {'label': 'value'}])
def test_typed_objects_are_preserved_by_identity(typed):
    values = {'option': typed}
    assert convert(values) is values
    assert values['option'] is typed


def test_container_members_are_not_recursively_converted():
    criteria = ['food', 'service', 'ambience', 'value']
    nested = {'number': '10', 'boolean': 'false', 'list': ['value', 'None']}
    result = convert({'MULTI_LABEL_FIELD': criteria, 'criteria_model': nested,
                      'text_container': "['value', '10', 'false']"})
    assert result['MULTI_LABEL_FIELD'] is criteria
    assert result['MULTI_LABEL_FIELD'] == ['food', 'service', 'ambience', 'value']
    assert result['criteria_model'] is nested
    assert nested == {'number': '10', 'boolean': 'false', 'list': ['value', 'None']}
    assert result['text_container'] == ['value', '10', 'false']


def test_real_mcconfig_dictionary_entry_preserves_criterion_field():
    config = case('omo', 'opentable', config_dict={'LABEL_FIELD': 'value'})
    assert config['LABEL_FIELD'] == 'value'


def test_config_conversion_never_calls_python_eval(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('unsafe eval invoked')
    with monkeypatch.context() as patch:
        patch.setattr(builtins, 'eval', forbidden)
        actual = convert({'LABEL_FIELD': 'value', 'number': '10', 'expression': '1/2'})
    assert actual == {'LABEL_FIELD': 'value', 'number': 10, 'expression': '1/2'}
