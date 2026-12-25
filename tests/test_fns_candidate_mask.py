"""known answers: the evaluator candidate domain precedes FNS statistics."""
import numpy as np
import pytest
import torch
from recbole.data import Interaction
from mcreckit.model.pareto_sort import FastNonDominatedSort
from mcreckit.model.ranking_utils import evaluation_candidates, scale_fns_scores
from mcreckit.model.multi_criteria_recommender.combrp import CombRP
from mcreckit.model.multi_criteria_recommender.criteriasort import CriteriaSort
from mcreckit.model.multi_criteria_recommender.hybridrp import HybridRP
from mcreckit.model.multi_criteria_recommender.jointrp import JointRP
from mcreckit.trainer.trainer import Trainer, JointRPTrainer
from test_fast_non_dominated_sort import make_config


def data(items=(1,2,3), users=None, ratings=None):
    interaction = Interaction({'user_id':torch.tensor(users if users is not None else [7]*len(items)),
                               'item_id':torch.tensor(items)})
    values = torch.tensor(ratings if ratings is not None else [[5.,1.],[3.,3.],[4.,1.]])
    return interaction, values


@pytest.mark.parametrize('items',[(1,2,3),(1,2,0)])
def test_history_and_padding_known_answer(items):
    sorter = FastNonDominatedSort(make_config())
    interaction, ratings = data(items)
    if items[-1] != 0:sorter.setCandidateHistory({7:{3}})
    assert sorter.sort_cpu(interaction,ratings).tolist() == [0,0,0]
    assert sorter.sort(interaction,ratings).tolist() == [0,0,0]


def test_history_control_common_contribution_does_not_break_ties():
    sorter = FastNonDominatedSort(make_config())
    interaction,ratings = data(ratings=[[5.,1.],[3.,3.],[1.,1.]])
    assert sorter.sort_cpu(interaction,ratings).tolist() == [1,1,0]
    assert sorter.sort_cpu(interaction,ratings,torch.tensor([True,True,False])).tolist() == [0,0,0]


def test_nonconsecutive_users_interleaved_rows_and_different_masks():
    sorter = FastNonDominatedSort(make_config());sorter.setCandidateHistory({42:{3}})
    interaction,ratings = data((1,1,2,2,3,3),[42,7,42,7,42,7],[[5.,1.],[5.,1.],[3.,3.],[3.,3.],[4.,1.],[4.,1.]])
    expected=[0,1,0,0,0,0]
    assert sorter.sort_cpu(interaction,ratings).tolist()==expected
    assert sorter.non_dominated_sort_gpu(interaction,ratings).tolist()==expected
    order=torch.tensor([5,2,0,3,1,4])
    assert sorter.sort_cpu(interaction[order],ratings[order])[order.argsort()].tolist()==expected


@pytest.mark.parametrize('sub',[None,'AverageRanking','OverallRatingRanking'])
def test_all_valid_is_exactly_the_previous_formula(sub):
    sorter=FastNonDominatedSort(make_config(sub_sort=sub))
    interaction,ratings=data(ratings=[[5.,5.],[4.,4.],[3.,3.]])
    overall=torch.tensor([3.,2.,4.]);counts=torch.tensor([2.,1.,0.],dtype=torch.float64)
    if sub:
        sub_scores=ratings.mean(dim=1) if sub=='AverageRanking' else sorter.min_max_scale(overall,.9999,0.)
        counts=counts+sorter.min_max_scale(sub_scores,.9999,0.)
    expected=counts/3
    actual=sorter.sort(interaction,ratings,overall,valid_mask=torch.ones(3,dtype=torch.bool))
    assert torch.equal(actual,expected)


@pytest.mark.parametrize('valid',[[False,False,False],[True,False,False]])
def test_empty_and_single_valid_candidate(valid):
    sorter=FastNonDominatedSort(make_config(sub_sort='CrowdingDistanceRanking',local_sort=True))
    interaction,ratings=data()
    result=sorter.sort(interaction,ratings,valid_mask=torch.tensor(valid))
    assert torch.isfinite(result).all() and result[~torch.tensor(valid)].eq(0).all()
    assert sorter.sort_cpu(interaction,ratings,torch.tensor(valid)).eq(0).all()
    if any(valid):assert result[0].item()==pytest.approx(.9999/3)
    empty=interaction[torch.tensor([],dtype=torch.long)]
    assert sorter.sort(empty,torch.empty(0,2)).numel()==0


@pytest.mark.parametrize('g,expected',[(0.,[0,0,0]),(.5,[1,1,0])])
def test_masked_additive_g_keeps_mutual_and_strict_definition(g,expected):
    sorter=FastNonDominatedSort(make_config(error_margin=g))
    interaction,ratings=data(ratings=[[5.,4.5],[4.5,5.],[100.,100.]])
    valid=torch.tensor([True,True,False])
    assert sorter.sort_cpu(interaction,ratings,valid).tolist()==expected
    assert sorter.non_dominated_sort_gpu(interaction,ratings,valid).tolist()==expected


@pytest.mark.parametrize('g',[0.,.1,.5,2.])
def test_cpu_torch_parity_with_masked_extreme_predictions(g):
    sorter=FastNonDominatedSort(make_config(error_margin=g))
    rng=np.random.RandomState(38)
    interaction,ratings=data(tuple(range(12))*2,[42]*12+[7]*12,rng.uniform(-3,7,(24,2)).astype(np.float32))
    valid=torch.tensor([True,False,True]*8);ratings[~valid]=float('nan')
    np.testing.assert_array_equal(sorter.sort_cpu(interaction,ratings,valid),sorter.non_dominated_sort_gpu(interaction,ratings,valid))
    # Row 0 is padding; use row 2, which is an actually effective item.
    ratings[2]=float('nan')
    with pytest.raises(ValueError,match='finite'):sorter.sort_cpu(interaction,ratings,valid)


@pytest.mark.parametrize('sub',['CrowdingDistanceRanking','AverageRankRanking','BestRankRanking'])
@pytest.mark.parametrize('local',[False,True])
def test_subsort_and_local_use_correct_major_group(sub,local):
    sorter=FastNonDominatedSort(make_config(sub_sort=sub,local_sort=local));sorter.setCandidateHistory({7:{3}})
    interaction,ratings=data()
    actual=sorter.sort(interaction,ratings)
    # A/B are incomparable, equal crowding boundaries / equal AR and MR ranks.
    assert actual[0]==actual[1] and actual[2]==0
    original=actual.clone();ratings[2]=torch.tensor([-1000.,1000.])
    assert torch.equal(original,sorter.sort(interaction,ratings))


@pytest.mark.parametrize('overall',[[2.,5.,999.],[-5.,-2.,-999.],[4.,4.,999.],[-2.,-2.,999.]])
def test_subsort_minmax_excludes_invalid_positive_negative_and_constant_scores(overall):
    sorter=FastNonDominatedSort(make_config(sub_sort='OverallRatingRanking'))
    interaction,ratings=data();mask=torch.tensor([True,True,False]);overall=torch.tensor(overall)
    result=sorter.sort(interaction,ratings,overall,mask)
    changed=overall.clone();changed[2]=-changed[2]
    assert torch.equal(result,sorter.sort(interaction,ratings,changed,mask))
    assert result[2]==0
    if overall[0]==overall[1]:assert result[0]==result[1]
    else:assert result[1]>result[0]


class FixedCriteria(torch.nn.Module):
    def predict(self,interaction):return torch.tensor([[5.,1.],[3.,3.],[4.,1.]])
class FixedOverall(torch.nn.Module):
    def predict(self,interaction):return torch.tensor([5.,1.,100.])


def combined(weight):
    m=CombRP.__new__(CombRP);torch.nn.Module.__init__(m)
    m.USER_ID,m.ITEM_ID='user_id','item_id';m.criteria_vector_name='CRITERIA_VECTOR'
    m.min_rating_value,m.max_rating_value,m.device=1,5,torch.device('cpu')
    m.criteria_model,m.overall_model=FixedCriteria(),FixedOverall()
    m.sorting_weight,m.sorting_algorithm=weight,FastNonDominatedSort(make_config())
    return m


@pytest.mark.parametrize('weight',[0.,.5,1.])
def test_combrp_zero_mixed_and_one_use_correct_candidate_domain(weight):
    m=combined(weight);interaction,ratings=data();batch_users=Interaction({'user_id':torch.tensor([7])})
    with evaluation_candidates(m,batch_users,(torch.tensor([0]),torch.tensor([3]))):
        if weight==0:
            def forbidden(*args,**kwargs):raise AssertionError('weight zero must not sort')
            m.sorting_algorithm.sort=forbidden
        result=m.predict(interaction)
    if weight==0:assert torch.equal(result,torch.tensor([5.,1.,100.]))
    elif weight==.5:assert torch.equal(result,torch.tensor([.5,0.,0.]))
    else:assert torch.equal(result,torch.tensor([1.,1.,0.],dtype=result.dtype))
    assert not hasattr(m.sorting_algorithm,'candidate_history')


def test_context_is_batch_scoped_nested_and_restored_on_exception():
    m=combined(.5);users=Interaction({'user_id':torch.tensor([42,7])})
    m.sub_model=torch.nn.ModuleList([combined(.5)]);child=m.sub_model[0]
    for masked_uid in (42,7):
        row=0 if masked_uid==42 else 1
        with evaluation_candidates(m,users,(torch.tensor([row]),torch.tensor([3]))):
            assert m.sorting_algorithm.candidate_history=={masked_uid:frozenset({3})}
            assert child.sorting_algorithm.candidate_history==m.sorting_algorithm.candidate_history
        assert not hasattr(m.sorting_algorithm,'candidate_history') and not hasattr(child.sorting_algorithm,'candidate_history')
    with pytest.raises(RuntimeError,match='prediction failed'):
        with evaluation_candidates(m,users,(torch.tensor([0]),torch.tensor([3]))):
            raise RuntimeError('prediction failed')
    assert not hasattr(m.sorting_algorithm,'candidate_history')


@pytest.mark.parametrize('trainer_type',[Trainer,JointRPTrainer])
def test_actual_batch_eval_sets_real_ids_and_keeps_final_mask(trainer_type):
    class Predict(torch.nn.Module):
        USER_ID,ITEM_ID='user_id','item_id'
        sorting_weight=1
        def __init__(self):
            super().__init__();self.sorting_algorithm=FastNonDominatedSort(make_config())
        def setHistory(self,h):self.history=h
        def full_sort_predict(self,interaction):raise NotImplementedError
        def predict(self,interaction):
            values=torch.tensor([[4.,1.],[5.,1.],[3.,3.],[4.,1.]])[interaction[self.ITEM_ID]]
            scores=self.sorting_algorithm.sort(interaction,values)
            return scores.unsqueeze(1) if trainer_type is JointRPTrainer else scores
    trainer=trainer_type.__new__(trainer_type);trainer.model=Predict();trainer.device=torch.device('cpu')
    trainer.tot_item_num,trainer.test_batch_size,trainer.overall_label_idx=4,100,0
    trainer.item_tensor=Interaction({'item_id':torch.arange(4)})
    for users,row in [([42,7],0),([7,42],1)]:
        batch=(Interaction({'user_id':torch.tensor(users)}),(torch.tensor([row]),torch.tensor([3])),torch.tensor([0,1]),torch.tensor([1,2]))
        _,scores,_,_=trainer._full_sort_batch_eval(batch)
        assert scores[:,0].eq(-float('inf')).all() and scores[row,3]==-float('inf')
        assert scores[row,1]==scores[row,2]
        assert scores[1-row,1]>scores[1-row,2]
        assert not hasattr(trainer.model.sorting_algorithm,'candidate_history')


def test_hybrid_and_joint_receive_context_at_actual_fns_children():
    hybrid=HybridRP.__new__(HybridRP);torch.nn.Module.__init__(hybrid)
    hybrid.USER_ID,hybrid.ITEM_ID='user_id','item_id';hybrid.min_rating_value,hybrid.max_rating_value=1,5
    hybrid.device=torch.device('cpu');hybrid.sub_model=torch.nn.ModuleList([combined(1.)]);hybrid.ranking_weight=[1.]
    interaction,ratings=data();users=Interaction({'user_id':torch.tensor([7])})
    with evaluation_candidates(hybrid,users,(torch.tensor([0]),torch.tensor([3]))):
        result=hybrid.predict(interaction)
        assert result[0]==result[1] and result[2]==0
    joint=JointRP.__new__(JointRP);torch.nn.Module.__init__(joint)
    joint.USER_ID,joint.ITEM_ID='user_id','item_id';joint.min_rating_value,joint.max_rating_value,joint.device=1,5,torch.device('cpu')
    joint.eval_mode,joint.sorting_weight='labeled',1.
    joint.criteria_label,joint.LABEL=['c1','c2','rating'],'rating'
    joint.sorting_algorithm=FastNonDominatedSort(make_config())
    joint.forward=lambda *a:torch.cat((ratings,torch.ones(3,1)),dim=1)
    with evaluation_candidates(joint,users,(torch.tensor([0]),torch.tensor([3]))):
        result=joint.predict(interaction)
        assert result[0,-1]==result[1,-1] and result[2,-1]==0


def test_criteriasort_output_scaling_ignores_invalid_zero_placeholder():
    model=CriteriaSort.__new__(CriteriaSort);torch.nn.Module.__init__(model)
    model.USER_ID,model.ITEM_ID='user_id','item_id';model.min_rating_value,model.max_rating_value=1,5
    model.sorting_weight=0;model.sorting_algorithm=FastNonDominatedSort(make_config())
    interaction,ratings=data();model.sorting_algorithm.setCandidateHistory({7:{3}})
    # The invalid 0 must not lower a constant positive valid score to the old min-max's minimum.
    assert scale_fns_scores(model,interaction,torch.tensor([.5,.5,0.])).tolist()==[1.,1.,0.]


def test_nested_context_restores_outer_and_then_original_history():
    model=combined(.5);sorter=model.sorting_algorithm;original={99:frozenset({8})}
    sorter.setCandidateHistory(original)
    users=Interaction({'user_id':torch.tensor([42,7])})
    with evaluation_candidates(model,users,(torch.tensor([0]),torch.tensor([3]))):
        assert sorter.candidate_history=={42:frozenset({3})}
        with evaluation_candidates(model,users,(torch.tensor([1]),torch.tensor([2]))):
            assert sorter.candidate_history=={7:frozenset({2})}
        assert sorter.candidate_history=={42:frozenset({3})}
    assert sorter.candidate_history is original


def test_nested_fns_subsort_receives_the_same_candidate_set():
    root=FastNonDominatedSort(make_config())
    root.sub_sort_algorithm=FastNonDominatedSort(make_config());root.local_sort=False
    root.setCandidateHistory({7:{3}})
    interaction,ratings=data()
    assert root.sort(interaction,ratings).eq(0).all()
    ratings[2]=torch.tensor([100.,-100.])
    assert root.sort(interaction,ratings).eq(0).all()
