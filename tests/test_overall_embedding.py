"""Optional rating embeddings are registered; continuous defaults stay identical."""
import io

import pytest
import torch
from recbole.data import Interaction

from mcreckit.model.multi_criteria_recommender.overallrp import OverallRP


class Dataset:
    def num(self, name):return 4


def config(size=0):
    return dict(USER_ID_FIELD='u', ITEM_ID_FIELD='i', NEG_PREFIX='neg_', device='cpu',
                eval_args={'mode': 'labeled'}, LABEL_FIELD='rating', MULTI_LABEL_FIELD=['a', 'b'],
                RATING_RANGE=[1, 5], sorting_algorithm=None, mlp_embedding_size=size,
                mlp_hidden_size=[4], dropout_prob=0., use_pretrain=False)


def test_none_and_zero_have_identical_parameters_predictions_and_rng():
    results = []
    for size in (0, None):
        torch.manual_seed(77)
        model = OverallRP(config(size), Dataset())
        results.append((model.state_dict(), model.forward(torch.tensor([[1., 3.], [2., 5.]])),
                        torch.get_rng_state()))
    for key, value in results[0][0].items():assert torch.equal(value, results[1][0][key])
    assert torch.equal(results[0][1], results[1][1])
    assert torch.equal(results[0][2], results[1][2])


def test_embeddings_optimize_serialize_and_follow_device_dtype():
    model = OverallRP(config(3), Dataset())
    expected = {f'criteria_mlp_embedding.{label}.weight' for label in ['a', 'b']}
    assert expected.issubset(dict(model.named_parameters()))
    before = {label: embedding.weight.detach().clone() for label, embedding in model.criteria_mlp_embedding.items()}
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)
    rows = Interaction({'CRITERIA_VECTOR': torch.tensor([[1.9, 4.2], [3.8, 2.1]]),
                        'rating': torch.tensor([1., 5.])})
    loss = model.calculate_loss(rows);loss.backward();optimizer.step()
    for label, embedding in model.criteria_mlp_embedding.items():
        assert embedding.weight.grad is not None
        assert not torch.equal(embedding.weight, before[label])
    buffer = io.BytesIO();torch.save(model.state_dict(), buffer);buffer.seek(0)
    restored = OverallRP(config(3), Dataset());restored.load_state_dict(torch.load(buffer, weights_only=True))
    assert torch.equal(model.forward(rows['CRITERIA_VECTOR']), restored.forward(rows['CRITERIA_VECTOR']))
    restored.to(dtype=torch.float64)
    assert all(e.weight.dtype == torch.float64 for e in restored.criteria_mlp_embedding.values())


def test_casting_preserves_truncation_not_rounding():
    model = OverallRP(config(2), Dataset());seen=[]
    handle=model.criteria_mlp_embedding['a'].register_forward_pre_hook(lambda module,args: seen.append(args[0].clone()))
    model.forward(torch.tensor([[1.9, 3.], [4.9, 2.]]));handle.remove()
    assert torch.equal(seen[0],torch.tensor([1,4],dtype=torch.int32))


@pytest.mark.parametrize('ratings', [torch.tensor([1.,2.]), torch.tensor([[1.]]),
    torch.tensor([[float('nan'),2.]]),torch.tensor([[float('inf'),2.]]),
    torch.tensor([[-1.,2.]]),torch.tensor([[6.,2.]])])
def test_invalid_shape_or_index_has_explicit_error(ratings):
    with pytest.raises(ValueError,match='criteria|finite|index'):
        OverallRP(config(2), Dataset()).forward(ratings)


@pytest.mark.parametrize('size', [-1, 1.5, True])
def test_invalid_embedding_size_rejected(size):
    with pytest.raises(ValueError,match='mlp_embedding_size'):
        OverallRP(config(size),Dataset())


def test_legacy_embedded_checkpoint_without_registered_weights_is_rejected():
    model=OverallRP(config(2),Dataset())
    state={k:v for k,v in model.state_dict().items() if not k.startswith('criteria_mlp_embedding.')}
    with pytest.raises(RuntimeError,match='criteria_mlp_embedding'):
        model.load_state_dict(state)
