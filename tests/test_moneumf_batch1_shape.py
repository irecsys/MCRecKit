"""MONeuMF vectors retain the batch axis, independent of legal-ID membership.

Cold/global-known IDs below only probe tensor shape. This fixture implements no
cold-start policy and does not claim the model has learned those entities.
"""
import numpy as np
import pytest
import torch
from recbole.data import Interaction

from mcreckit.config import MCConfig
from mcreckit.model.multi_criteria_recommender.combrp import CombRP
from mcreckit.model.multi_criteria_recommender.criteriasort import CriteriaSort
from mcreckit.model.multi_criteria_recommender.moneumf import MONeuMF


class GlobalDataset:
    field2id_token = {
        'u': np.array(['[PAD]', 'warm-u1', 'warm-u2', 'u3', 'cold-u4', 'u5']),
        'i': np.array(['[PAD]', 'warm-i1', 'warm-i2', 'i3', 'i4', 'cold-i5', 'i6']),
    }

    def num(self, field):
        return len(self.field2id_token[field])


def leaf_config(branch='both', criteria_count=3, dropout=0.0):
    return dict(
        USER_ID_FIELD='u', ITEM_ID_FIELD='i', NEG_PREFIX='neg_', device='cpu',
        eval_args={'mode': 'labeled'}, LABEL_FIELD='rating',
        MULTI_LABEL_FIELD=[f'c{d}' for d in range(criteria_count)], RATING_RANGE=[1, 5],
        sorting_algorithm=None, mf_embedding_size=2, mlp_embedding_size=2,
        mlp_hidden_size=[2], dropout_prob=dropout,
        mf_train=branch in ('mf', 'both'), mlp_train=branch in ('mlp', 'both'),
        use_pretrain=False, mf_pretrain_path=None, mlp_pretrain_path=None,
        criteria_weights=[1] * criteria_count,
    )


def set_known_weights(model):
    """GMF=[u*i,2*u], MLP=[u+i,3]; head d=(d+1)*sum/4-1/2."""
    with torch.no_grad():
        for u in range(model.n_users):
            model.user_mf_embedding.weight[u] = torch.tensor([u, 2 * u])
            model.user_mlp_embedding.weight[u] = torch.tensor([u, 1])
        for i in range(model.n_items):
            model.item_mf_embedding.weight[i] = torch.tensor([i, 1])
            model.item_mlp_embedding.weight[i] = torch.tensor([i, 2])
        linear, = [m for m in model.mlp_layers.modules() if isinstance(m, torch.nn.Linear)]
        linear.weight.copy_(torch.tensor([[1., 0., 1., 0.], [0., 1., 0., 1.]]))
        linear.bias.zero_()
        for d in range(model.num_criteria):
            model.predict_layer.weight[d].fill_((d + 1) / 4)
        model.predict_layer.bias.fill_(-0.5)


def known_model(branch='both', criteria_count=3):
    model = MONeuMF(leaf_config(branch, criteria_count), GlobalDataset())
    set_known_weights(model)
    return model


def closed_form(users, items, branch, criteria_count):
    # Independent, binary-exact arithmetic answer, not another network forward.
    u, i = users.float(), items.float()
    total = torch.zeros_like(u)
    if branch in ('mf', 'both'):
        total += u * i + 2 * u
    if branch in ('mlp', 'both'):
        total += u + i + 3
    return total[:, None] * (torch.arange(1, criteria_count + 1).float() / 4) - 0.5


@pytest.mark.parametrize('branch', ['mf', 'mlp', 'both'])
@pytest.mark.parametrize('criteria_count', [1, 3], ids=['C1', 'C3'])
@pytest.mark.parametrize('batch_size', [1, 2, 3, 32], ids=['B1', 'B2', 'B3', 'B32'])
@pytest.mark.parametrize('pair', [(1, 1), (4, 1), (1, 5), (4, 5)],
                         ids=['warm_warm', 'cold_user_only', 'cold_item_only', 'cold_both'])
def test_vector_apis_have_closed_form_values_and_preserve_batch_axis(
        branch, criteria_count, batch_size, pair):
    model = known_model(branch, criteria_count).eval()
    users = torch.full((batch_size,), pair[0], dtype=torch.long)
    items = torch.full((batch_size,), pair[1], dtype=torch.long)
    data = Interaction({'u': users, 'i': items})
    expected = closed_form(users, items, branch, criteria_count)
    for prediction in (model.forward(users, items), model.predict_raw(data)):
        assert prediction.shape == (batch_size, criteria_count)
        assert torch.equal(prediction, expected)
    prediction = model.predict(data)
    assert prediction.shape == (batch_size, criteria_count)
    assert torch.equal(prediction, expected.clamp(1, 5))


@pytest.mark.parametrize('branch', ['mf', 'mlp', 'both'])
@pytest.mark.parametrize('criteria_count', [1, 3], ids=['C1', 'C3'])
@pytest.mark.parametrize('batch_size', [1, 2], ids=['B1', 'B2'])
def test_joint_loss_backward_is_finite_with_original_weighted_mse(
        branch, criteria_count, batch_size):
    model = known_model(branch, criteria_count).train()
    users = torch.arange(batch_size) + 1
    items = torch.ones(batch_size, dtype=torch.long)
    data = Interaction({'u': users, 'i': items,
                        **{f'c{d}': torch.ones(batch_size) for d in range(criteria_count)}})
    loss = model.calculate_loss(data)
    expected = closed_form(users, items, branch, criteria_count)
    expected_loss = sum((expected[:, d] - 1).square().mean() for d in range(criteria_count)) / criteria_count
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert torch.equal(loss, expected_loss)
    loss.backward()
    assert model.predict_layer.weight.grad is not None
    assert model.predict_layer.weight.grad.norm() > 0
    for parameter in model.parameters():
        if parameter.grad is not None:
            assert parameter.grad.shape == parameter.shape
            assert torch.isfinite(parameter.grad).all()
    for name in ('user_mf_embedding', 'item_mf_embedding'):
        assert (getattr(model, name).weight.grad is not None) == (branch in ('mf', 'both'))
    for name in ('user_mlp_embedding', 'item_mlp_embedding'):
        assert (getattr(model, name).weight.grad is not None) == (branch in ('mlp', 'both'))


def real_composite(kind):
    child = dict(leaf_config(), model='MONeuMF')
    # These are tiny test architectures; official run YAML/defaults are untouched.
    cfg = MCConfig(model=kind, config_dict={
        'dataset': 'batch-shape-fixture',
        'USER_ID_FIELD': 'u', 'ITEM_ID_FIELD': 'i', 'LABEL_FIELD': 'rating',
        'MULTI_LABEL_FIELD': ['c0', 'c1', 'c2'], 'RATING_RANGE': [1, 5],
        'use_gpu': False, 'use_tensorboard': False,
        'criteria_model': child,
        'sorting_algorithm': 'FastNonDominatedSort' if kind == 'CriteriaSort' else None,
        'sub_sort': None, 'error_margin': 0.,
        'overall_model': {'model': 'OverallRP', 'mlp_embedding_size': 0,
                          'mlp_hidden_size': [2], 'dropout_prob': 0.},
    })
    model = (CombRP if kind == 'CombRP' else CriteriaSort)(cfg, GlobalDataset()).eval()
    set_known_weights(model.criteria_model)
    if kind == 'CombRP':
        with torch.no_grad():
            linear, = [m for m in model.overall_model.mlp_layers.modules()
                       if isinstance(m, torch.nn.Linear)]
            linear.weight.zero_(); linear.weight[0].fill_(1); linear.bias.zero_()
            model.overall_model.predict_layer.weight.copy_(torch.tensor([[0.25, 0.]]))
            model.overall_model.predict_layer.bias.fill_(0.25)
    return model


@pytest.mark.parametrize('kind', ['CombRP', 'CriteriaSort'])
def test_real_composite_predict_accepts_one_warm_candidate_subset(kind):
    model = real_composite(kind)
    mixed = Interaction({'u': torch.tensor([1, 4, 1, 4]), 'i': torch.tensor([1, 1, 5, 5])})
    # Synthetic partition only. No library warm_only/mean_fallback implementation.
    subset = mixed[torch.tensor([True, False, False, False])]
    assert len(subset) == 1
    raw = model.criteria_model.predict_raw(subset)
    assert raw.shape == (1, 3)
    assert torch.equal(raw, torch.tensor([[1.5, 3.5, 5.5]]))
    predicted = model.predict(subset)
    assert predicted.shape == (1,)
    assert torch.isfinite(predicted).all()
    if kind == 'CombRP':
        assert torch.equal(predicted, torch.tensor([2.75]))
