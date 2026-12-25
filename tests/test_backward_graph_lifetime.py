"""free fresh batch graphs while retaining gradients through shared inputs."""
import pytest
import torch
from recbole.data import Interaction

from mcreckit.trainer.trainer import Trainer


def test_fresh_tuple_loss_needs_only_one_backward():
    weight = torch.nn.Parameter(torch.tensor(2.0))
    interaction = Interaction({'input': torch.tensor([1., 3.])})
    output = interaction['input'] * weight
    parts = ((output - 1).square().mean(), output.square().mean())
    loss = sum(parts)
    assert Trainer._needs_input_graph(loss, interaction) is False
    loss.backward()
    gradient = weight.grad.clone()
    assert torch.isfinite(gradient)
    with pytest.raises(RuntimeError, match='second time'):
        loss.backward()


def test_shared_continuous_input_keeps_upstream_gradients_across_batches():
    upstream = torch.nn.Parameter(torch.tensor([1., 2., 3., 4.]))
    cached = upstream.square()
    downstream = torch.nn.Parameter(torch.tensor(2.0))
    for epoch in range(2):
        for part in (slice(0, 2), slice(2, 4)):
            interaction = Interaction({'features': cached[part]})
            loss = (interaction['features'] * downstream).sum()
            assert Trainer._needs_input_graph(loss, interaction) is True
            loss.backward(retain_graph=Trainer._needs_input_graph(loss, interaction))
    assert torch.equal(upstream.grad, upstream.detach() * 8)
    assert downstream.grad.item() == 60


def test_integer_lookup_disconnects_shared_predicted_features():
    upstream = torch.nn.Parameter(torch.tensor([1., 2.]))
    cached = upstream.square()
    embedding = torch.nn.Embedding(8, 2)
    for _ in range(2):
        interaction = Interaction({'features': cached})
        loss = embedding(interaction['features'].int()).sum()
        assert Trainer._needs_input_graph(loss, interaction) is False
        loss.backward()
    assert upstream.grad is None
    assert embedding.weight.grad is not None


def test_unused_graph_input_does_not_force_retention():
    upstream = torch.nn.Parameter(torch.tensor([1.]))
    weight = torch.nn.Parameter(torch.tensor(3.))
    interaction = Interaction({'unused': upstream.square(), 'input': torch.tensor([2.])})
    loss = (interaction['input'] * weight).sum()
    assert Trainer._needs_input_graph(loss, interaction) is False
