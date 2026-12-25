"""Current CUDA lifetime repair versus the original exact128-user arithmetic."""
import pytest
import torch
from mcreckit.model.multi_criteria_recommender.omomany import OMOMany


def original_adf(model, counts):
    sums=torch.zeros_like(counts);right=model.rating_matrix.unsqueeze(0);right_mask=model.interaction_mask.unsqueeze(0)
    for start in range(0,model.n_users,128):
        end=min(start+128,model.n_users);left=model.rating_matrix[start:end].unsqueeze(1)
        common=model.interaction_mask[start:end].unsqueeze(1)&right_mask
        maximum=torch.maximum(left,right)
        denominator=torch.where(common,maximum,torch.ones_like(maximum))
        terms=torch.exp(-torch.abs(left-right)/denominator)
        sums[start:end]=(terms*common).sum(dim=-1)
    return sums/counts.clamp_min(1)


@pytest.mark.parametrize('device',['cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable'))])
@pytest.mark.parametrize('users,items',[(137,23),(137,8193),(257,2001)])
def test_original_shapes_exact_values_and_reduced_cuda_peak(device,users,items):
    model=OMOMany.__new__(OMOMany);torch.nn.Module.__init__(model)
    model.n_users,model.n_items=users,items
    values=torch.arange(users*items,device=device).reshape(users,items)
    model.interaction_mask=values.remainder(7)!=0;model.interaction_mask[0]=False
    model.rating_matrix=(values.remainder(17).float()/4+1)*model.interaction_mask
    mask=model.interaction_mask.float();counts=mask@mask.t()
    if device=='cuda':torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    expected=original_adf(model,counts)
    if device=='cuda':
        torch.cuda.synchronize();old_peak=torch.cuda.max_memory_allocated()
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    actual=model._adf(counts)
    assert torch.equal(actual,expected)
    assert torch.isfinite(actual).all()
    assert torch.equal(actual[0],torch.zeros_like(actual[0]))
    if device=='cuda' and items>=2000:
        torch.cuda.synchronize()
        assert torch.cuda.max_memory_allocated()<old_peak
