"""Ranking retains criterion differences that rating-range clipping would erase."""
import pytest
import torch
from recbole.data import Interaction
from mcreckit.model.multi_criteria_recommender.criteriarp import CriteriaRP
from mcreckit.model.multi_criteria_recommender.criteriasort import CriteriaSort


class Criterion(torch.nn.Module):
    def predict_raw(self, data):return torch.tensor([[-3.,9.],[-2.,10.],[-1.,11.]])
    def predict(self, data):return self.predict_raw(data).clamp(1,5)


class Sorter:
    def sort(self,data,criteria,overall):
        self.criteria,self.overall=criteria.clone(),overall
        return criteria[:,0]


class Overall(torch.nn.Module):
    criteria_vector_name='CRITERIA_VECTOR'
    def predict(self,data):
        self.received=data[self.criteria_vector_name].clone()
        return torch.tensor([1.,2.,3.])


@pytest.mark.parametrize('overall',[False,True])
def test_criteria_sort_passes_unclipped_vectors_to_sorter_and_retains_rating_branch(overall):
    model=CriteriaSort.__new__(CriteriaSort);torch.nn.Module.__init__(model)
    model.criteria_model=Criterion();model.sorting_algorithm=Sorter()
    model.overall_model=Overall() if overall else None
    model.min_rating_value,model.max_rating_value,model.device=1,5,torch.device('cpu')
    data=Interaction({'user_id':torch.ones(3,dtype=torch.long),'item_id':torch.arange(1,4)})
    scores=model.predict(data)
    assert torch.equal(model.sorting_algorithm.criteria,model.criteria_model.predict_raw(data))
    assert model.criteria_model.predict(data).unique(dim=0).shape[0]==1
    assert scores.tolist()==[1.,3.,5.]
    if overall:
        assert torch.equal(model.overall_model.received,model.criteria_model.predict(data))
        assert model.sorting_algorithm.overall.tolist()==[1.,2.,3.]


def test_missing_raw_interface_is_explicit_instead_of_silently_clipping():
    model=CriteriaSort.__new__(CriteriaSort);torch.nn.Module.__init__(model)
    model.criteria_model=torch.nn.Linear(1,1)
    with pytest.raises(NotImplementedError,match='predict_raw'):
        model.predict(Interaction({'item_id':torch.tensor([1])}))


class General(torch.nn.Module):
    def __init__(self):
        super().__init__();self.weight=torch.nn.Parameter(torch.tensor(0.))
    def predict(self,data):return self.weight.expand(len(data))
    def load_other_parameter(self,history):self.history=history


@pytest.mark.parametrize('name',['NeuMF'])
def test_independent_criterion_raw_interface_preserves_native_clipped_output_and_states(name):
    model=CriteriaRP.__new__(CriteriaRP);torch.nn.Module.__init__(model)
    model.general_model,model.general_model_name=General(),name
    model.criteria_label,model.eval_mode=['a','b'],'labeled'
    model.min_rating_value,model.max_rating_value=1,5
    model.trained_weights={'a':{'weight':torch.tensor(-2.)},'b':{'weight':torch.tensor(9.)}}
    model.trained_histories={'a':{'fold':'train-a'},'b':{'fold':'train-b'}}
    data=Interaction({'item_id':torch.tensor([1,2])})
    assert model.predict(data).tolist()==[[1.,5.],[1.,5.]]
    assert model.predict_raw(data).tolist()==[[-2.,9.],[-2.,9.]]
    assert model.predict(data).tolist()==[[1.,5.],[1.,5.]]
