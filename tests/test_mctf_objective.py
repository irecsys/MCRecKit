"""C0R structure known answers, independent of performance/recipe selection."""
import copy
import itertools

import numpy as np
import pytest
import torch
from recbole.data import Interaction

from mcreckit.cold_prediction import protocol_predict
from mcreckit.model.multi_criteria_recommender.mctf import MCTF


class Ratings:
    field2id_token = {'u': np.array(['PAD', 'Alice', 'Bob']),
                      'i': np.array(['PAD', 'Hotel42', 'Hotel43', 'Hotel44'])}

    def __init__(self):
        self.inter_feat = rows()
        self.inter_feat['price'] = torch.tensor([3., 2.])

    def num(self, field):
        return len(self.field2id_token[field])


def settings(**extra):
    result = dict(USER_ID_FIELD='u', ITEM_ID_FIELD='i', NEG_PREFIX='neg_', device='cpu',
                  eval_args={'mode': 'labeled', 'split': {'CV': 5, 'parallel': False,
                                                        'num_processes': 0}},
                  LABEL_FIELD='rating', MULTI_LABEL_FIELD=['food', 'service'],
                  RATING_RANGE=[1, 5], sorting_algorithm=None, latent_dims=2,
                  seed=9, learner='sgd', learning_rate=.01, weight_decay=0., lambda_reg=0.)
    result.update(extra)
    return result


def rows():
    # Deliberately reverse insertion order of labels.
    return Interaction({'service': torch.tensor([3., 2.]), 'food': torch.tensor([5., 4.]),
                        'rating': torch.tensor([4., 1.]), 'u': torch.tensor([1, 2]),
                        'i': torch.tensor([1, 3])})


def known_model():
    model = MCTF(settings(), Ratings()).double()
    with torch.no_grad():
        model.core_tensor.copy_(torch.arange(1, 9).reshape(2, 2, 2))
        model.U.weight.copy_(torch.tensor([[0., 0.], [1., 2.], [3., -1.]]))
        model.I.weight.copy_(torch.tensor([[0., 0.], [2., 1.], [1., -1.], [3., 2.]]))
        model.R.weight.copy_(torch.tensor([[1., 2.], [-1., 1.], [2., -1.]]))
    return model


def test_canonical_order_overall_index_and_supervision():
    model = known_model()
    assert model.rating_type_fields == ('rating', 'food', 'service')
    assert model.overall_index == 0 and model.num_rating_types == 3
    assert torch.equal(model.supervision(rows()), torch.tensor([[4., 5., 3.], [1., 4., 2.]]))


@pytest.mark.parametrize('batch', [1, 2])
def test_tucker_independent_manual_sum_each_rating_type(batch):
    model = known_model()
    data = rows()[:batch]
    expected = torch.zeros(batch, 3, dtype=torch.float64)
    # Independent scalar definition, including non-diagonal full core entries.
    for b, r, x, y, z in itertools.product(range(batch), range(3), range(2), range(2), range(2)):
        expected[b, r] += (model.core_tensor[x, y, z].item()
            * model.U.weight[data['u'][b], x].item()
            * model.I.weight[data['i'][b], y].item() * model.R.weight[r, z].item())
    actual = model.forward(data['u'], data['i'])
    assert actual.shape == (batch, 3)
    assert torch.equal(actual, expected)
    assert torch.equal(model.predict(data), expected[:, 0])


def test_overall_readout_is_not_criteria_mean_and_needs_only_ids():
    model = MCTF(settings(latent_dims=1, MULTI_LABEL_FIELD=['food', 'service', 'price']), Ratings())
    with torch.no_grad():
        model.core_tensor.fill_(1); model.U.weight.fill_(1); model.I.weight.fill_(1)
        model.R.weight[:, 0] = torch.tensor([4.5, 5., 2.5, 3.])
    data = Interaction({'u': torch.tensor([1]), 'i': torch.tensor([1])})
    assert model.forward(data['u'], data['i']).tolist() == [[4.5, 5., 2.5, 3.]]
    assert model.predict(data).item() == 4.5
    assert model.predict(data).item() != model.forward(data['u'], data['i'])[:, 1:].mean().item()
    assert torch.equal(protocol_predict(model, data), model.predict(data))


def test_joint_loss_and_direct_overall_gradient():
    model = known_model()
    data = rows()
    expected = ((model.forward(data['u'], data['i'])
                 - torch.tensor([[4., 5., 3.], [1., 4., 2.]])) ** 2).sum() / 2
    assert torch.equal(model.calculate_loss(data), expected)
    model.calculate_loss(data).backward()
    before = model.R.weight.grad.clone()
    model.zero_grad()
    changed = copy.deepcopy(data); changed['rating'] += 2
    assert model.calculate_loss(changed) != expected
    model.calculate_loss(changed).backward()
    assert not torch.equal(model.R.weight.grad[0], before[0])
    assert torch.equal(model.R.weight.grad[1:], before[1:])
    assert torch.count_nonzero(model.core_tensor.grad) > 0
    assert torch.count_nonzero(model.U.weight.grad) > 0
    assert torch.count_nonzero(model.I.weight.grad) > 0


def test_synthetic_predicted_label_cannot_shadow_observed_joint_targets():
    model = known_model(); data = rows()
    expected = model.calculate_loss(data)
    data['unrelated_prediction'] = torch.full((2, 2), 123.)
    assert torch.equal(model.calculate_loss(data), expected)


@pytest.mark.parametrize('field', ['rating', 'food', 'service'])
@pytest.mark.parametrize('value', [float('nan'), float('inf')])
def test_nonfinite_supervision_fails_closed(field, value):
    data = rows(); data[field][0] = value
    with pytest.raises(ValueError, match='finite retained'):
        known_model().calculate_loss(data)


def test_missing_supervision_fails_instead_of_imputation():
    data = rows(); del data.interaction['rating']
    with pytest.raises(ValueError, match='observed Overall'):
        known_model().calculate_loss(data)


def test_zero_is_observed_not_missing():
    data = rows(); data['rating'][0] = 0.
    assert known_model().supervision(data)[0, 0] == 0.


@pytest.mark.parametrize('fields', [['rating', 'food'], ['food', 'food'], ['food', '']])
def test_ambiguous_rating_types_rejected(fields):
    with pytest.raises(ValueError, match='distinct'):
        MCTF(settings(MULTI_LABEL_FIELD=fields), Ratings())


@pytest.mark.parametrize('rank', [0, False, -1, 1.5, '2'])
def test_invalid_rank_not_truthy_fallback(rank):
    with pytest.raises(ValueError, match='positive integer'):
        MCTF(settings(latent_dims=rank), Ratings())


def test_full_sort_overall_and_pairwise_evaluator_correspondence():
    model = known_model()
    users = torch.tensor([1, 2])
    full = model.full_sort_predict(Interaction({'u': users})).reshape(2, 4)
    pairs = Interaction({'u': users.repeat_interleave(4), 'i': torch.arange(4).repeat(2)})
    assert torch.equal(full.reshape(-1), protocol_predict(model, pairs))
    assert torch.equal(model.full_sort_predict(Interaction({'u': users})), full.reshape(-1))


def test_deterministic_initialization_and_forward():
    torch.manual_seed(31); a = MCTF(settings(), Ratings())
    torch.manual_seed(31); b = MCTF(settings(), Ratings())
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    assert torch.equal(a.predict(rows()), b.predict(rows()))


def test_constructor_preserves_source_nested_maps_and_siblings():
    config = settings(); before = copy.deepcopy(config)
    first = MCTF(config, Ratings()); second = MCTF(config, Ratings())
    assert config == before
    assert first.core_tensor is not second.core_tensor
    assert first.R.weight.data_ptr() != second.R.weight.data_ptr()


def test_execution_worker_metadata_does_not_change_model_semantic_state():
    serial = settings()
    parallel = copy.deepcopy(serial)
    parallel['eval_args']['split'].update(parallel=True, num_processes=2)
    torch.manual_seed(29); a = MCTF(serial, Ratings())
    torch.manual_seed(29); b = MCTF(parallel, Ratings())
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    a.validate_checkpoint_config(parallel)
    assert serial['eval_args']['split'] == {'CV': 5, 'parallel': False, 'num_processes': 0}
    assert parallel['eval_args']['split'] == {'CV': 5, 'parallel': True, 'num_processes': 2}
    changed = copy.deepcopy(parallel); changed['eval_args']['split']['CV'] = 6
    with pytest.raises(ValueError, match='semantic config'):
        a.validate_checkpoint_config(changed)


def test_checkpoint_raw_roundtrip_safe_weights_only(tmp_path):
    model = known_model(); file = tmp_path / 'c0r.pth'
    torch.save({'state_dict': model.state_dict(), 'other_parameter': model.other_parameter()}, file)
    fresh = MCTF(settings(), Ratings()).double()
    state = torch.load(file, weights_only=True)
    fresh.load_state_dict(state['state_dict'])
    fresh.load_other_parameter(state['other_parameter'])
    assert torch.equal(fresh.predict(rows()), model.predict(rows()))


@pytest.mark.parametrize('damage', ['old', 'partial', 'shape', 'marker', 'extra'])
def test_old_or_partial_checkpoint_rejected_before_copy(damage):
    model = known_model(); before = copy.deepcopy(model.state_dict()); bad = copy.deepcopy(before)
    bad['core_tensor'].fill_(777)
    if damage == 'old':del bad['_c0r_contract']
    elif damage == 'partial':del bad['U.weight']
    elif damage == 'shape':bad['R.weight'] = bad['R.weight'][:2]
    elif damage == 'marker':bad['_c0r_contract'][0] = 0
    else:bad['spurious'] = torch.ones(1)
    with pytest.raises(RuntimeError, match='MCTF C0R'):
        model.load_state_dict(bad, strict=False)
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())


@pytest.mark.parametrize('change', [dict(MULTI_LABEL_FIELD=['service', 'food']),
                                   dict(learning_rate=.02), dict(seed=10)])
def test_wrong_order_or_semantic_identity_checkpoint_rejected(change):
    saved = known_model().state_dict()
    current = MCTF(settings(**change), Ratings()).double()
    with pytest.raises(RuntimeError, match='contract mismatch'):
        current.load_state_dict(saved)


def test_nested_checkpoint_does_not_bypass_contract():
    parent = torch.nn.ModuleDict({'slot': known_model()})
    bad = copy.deepcopy(parent.state_dict()); del bad['slot._c0r_contract']
    with pytest.raises(RuntimeError, match='MCTF C0R'):
        parent.load_state_dict(bad, strict=False)


def test_auxiliary_and_native_config_contract_reject_old_or_changed():
    model = known_model()
    for state in (None, {}, {'mctf_c0r_contract': {'version': 'old'}}):
        with pytest.raises(ValueError, match='checkpoint contract'):
            model.load_other_parameter(state)
    model.validate_checkpoint_config(settings())
    with pytest.raises(ValueError, match='semantic config'):
        model.validate_checkpoint_config(settings(learning_rate=.02))
