"""Both score branches share the same effective per-user normalization domain."""
import hashlib
import torch
import pytest
from recbole.data import Interaction
from mcreckit.model.ranking_utils import normalize_candidate_scores
from mcreckit.model.multi_criteria_recommender.combrp import CombRP
from mcreckit.model.multi_criteria_recommender.jointrp import JointRP


def batch():
    return Interaction({'u':torch.tensor([1,1,1,2,2,2]),'i':torch.tensor([1,2,3,1,2,3])})


def test_normalization_is_per_user_and_invariant_to_other_users():
    data=batch()
    values=torch.tensor([0.,1.,0.,0.,100.,200.])
    expected=torch.tensor([0.,1.,0.,0.,.5,1.])
    full=normalize_candidate_scores(values,data,'u','i')
    assert torch.equal(full,expected)
    assert torch.equal(full[:3],normalize_candidate_scores(values[:3],data[:3],'u','i'))
    assert normalize_candidate_scores(torch.ones(6),data,'u','i').eq(0).all()
    assert torch.equal(full.view(-1,1),normalize_candidate_scores(values.view(-1,1),data,'u','i'))


def test_normalization_excludes_padding_history_and_empty_groups():
    data=Interaction({'u':torch.tensor([1,1,1,1,2]),'i':torch.tensor([0,1,2,3,0])})
    values=torch.tensor([float('inf'),2.,4.,1000.,float('nan')])
    assert normalize_candidate_scores(values,data,'u','i',{1:{3}}).tolist() == [0,0,1,0,0]
    empty=Interaction({'u':torch.tensor([],dtype=torch.long),'i':torch.tensor([],dtype=torch.long)})
    assert normalize_candidate_scores(torch.empty(0),empty,'u','i').numel()==0
    with pytest.raises(ValueError,match='finite'):
        normalize_candidate_scores(torch.full((6,),float('nan')),batch(),'u','i')


class Criteria(torch.nn.Module):
    def predict(self,data):return torch.tensor([[2.,2.],[3.,3.],[4.,4.]])
class Overall(torch.nn.Module):
    def predict(self,data):return torch.tensor([5.,1.,1.])
class Sorter:
    candidate_history=None
    def sort(self,*args):return torch.tensor([0.,1.,0.])


def combined(weight):
    model=CombRP.__new__(CombRP);torch.nn.Module.__init__(model)
    model.USER_ID,model.ITEM_ID='u','i'
    model.criteria_vector_name='CRITERIA_VECTOR'
    model.criteria_model,model.overall_model=Criteria(),Overall()
    model.sorting_weight,model.sorting_algorithm=weight,Sorter()
    model.min_rating_value,model.max_rating_value=1,5
    model.device=torch.device('cpu')
    return model


@pytest.mark.parametrize('weight',[0.,1.])
def test_combrp_endpoints_retain_original_values_and_hashes(weight):
    model=combined(weight);data=batch()[:3]
    sort_score=model.min_max_scale(model.sorting_algorithm.sort(data)) if weight else torch.zeros(3)
    expected=sort_score if weight==1 else weight*sort_score+(1-weight)*torch.tensor([5.,1.,1.])
    actual=model.predict(data)
    digest=lambda x:hashlib.sha256(x.numpy().tobytes()).hexdigest()
    assert torch.equal(actual,expected) and digest(actual)==digest(expected)


def test_combrp_mixes_both_normalized_branches():
    assert combined(.5).predict(batch()[:3]).tolist()==[.5,.5,0.]


def test_joint_rp_uses_same_two_branch_policy_without_changing_criteria_columns():
    model=JointRP.__new__(JointRP);torch.nn.Module.__init__(model)
    model.USER_ID,model.ITEM_ID='u','i'
    model.eval_mode,model.sorting_weight='labeled',.5
    model.sorting_algorithm=Sorter()
    model.criteria_label,model.LABEL=['a','b','rating'],'rating'
    model.min_rating_value,model.max_rating_value,model.device=1,5,torch.device('cpu')
    model.forward=lambda *args:torch.tensor([[2.,2.,5.],[3.,3.,1.],[4.,4.,1.]])
    actual=model.predict(batch()[:3])
    assert actual[:,-1].tolist()==[.5,.5,0.]
    assert torch.equal(actual[:,:2],torch.tensor([[2.,2.],[3.,3.],[4.,4.]]))


@pytest.mark.parametrize('weight',[0.,1.])
def test_joint_endpoints_preserve_native_prediction_hashes(weight):
    model=JointRP.__new__(JointRP);torch.nn.Module.__init__(model)
    model.USER_ID,model.ITEM_ID='u','i'
    model.eval_mode,model.sorting_weight='labeled',weight
    model.sorting_algorithm=Sorter()
    model.criteria_label,model.LABEL=['a','b','rating'],'rating'
    model.min_rating_value,model.max_rating_value,model.device=1,5,torch.device('cpu')
    native=torch.tensor([[2.,2.,5.],[3.,3.,1.],[4.,4.,1.]])
    model.forward=lambda *args:native.clone()
    expected=native.clone()
    if weight:expected[:,-1]=torch.tensor([1.,5.,1.])
    actual=model.predict(batch()[:3])
    assert hashlib.sha256(actual.numpy().tobytes()).digest()==hashlib.sha256(expected.numpy().tobytes()).digest()
