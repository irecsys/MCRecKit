"""Tied users retain deterministic item ordering across batch boundaries."""
import pytest
import torch
from mcreckit.final_ranking import final_item_order


@pytest.mark.parametrize('tied', [0, 1, 8, 9, 10])
def test_complete_and_partial_ties(tied):
    scores = torch.tensor([[999., float(u) if u < tied else u + .5, float(u)] for u in range(10)])
    ids = torch.tensor([[0, 8, 1]] * 10)
    before = scores.clone()
    expected = torch.tensor([[1, 8] if u < tied else [8, 1] for u in range(10)])
    assert torch.equal(final_item_order(scores, ids, 2), expected)
    assert torch.equal(final_item_order(scores[:4], ids[:4], 2), expected[:4])
    assert torch.equal(final_item_order(scores[4:], ids[4:], 2), expected[4:])
    assert torch.equal(scores, before)


def test_single_and_empty_sets():
    values = torch.ones((2, 2))
    assert final_item_order(values, torch.tensor([[2, 0], [0, 0]]), 2).tolist() == [[2, -1], [-1, -1]]
