"""MCTF mathematical known answers, no parameter search."""
from conftest import case
import copy
from types import SimpleNamespace

import pytest
import torch
from recbole.data import Interaction

from test_mctf_objective import MCTF, Ratings, settings


def witness(lam=.2):
    dataset=SimpleNamespace(num=lambda field: 3 if field=='u' else 2)
    dataset.inter_feat=Interaction({'u':torch.tensor([1,2]),'i':torch.tensor([1,1]),
        'rating':torch.tensor([5.,2.]),'food':torch.tensor([4.,1.]),'service':torch.tensor([3.,0.])})
    model=MCTF(settings(latent_dims=1,lambda_reg=lam),dataset).double()
    with torch.no_grad():
        model.core_tensor.fill_(1)
        model.U.weight[:,0]=torch.tensor([0.,1.,1.])
        model.I.weight[:,0]=torch.tensor([0.,2.])
        model.R.weight[:,0]=torch.tensor([3.,3.,3.])
    return model,dataset.inter_feat


def gradients(model,loss):
    return torch.autograd.grad(loss,(model.core_tensor,model.U.weight,model.I.weight,model.R.weight),retain_graph=True)


def test_global_objective_and_all_analytical_gradients():
    model,data=witness()
    loss=model.calculate_loss(data)
    assert loss.item()==pytest.approx(48.8,abs=1e-12)
    assert model.fit_row_count==2 and model.fit_observation_count==6
    expected=[[[[126.]]],[[0.],[36.2],[90.2]],[[0.],[63.4]],[[10.6],[14.6],[18.6]]]
    for actual,known in zip(gradients(model,loss),expected):
        torch.testing.assert_close(actual,torch.tensor(known,dtype=torch.float64),rtol=0,atol=1e-12)


def test_lambda_zero_and_explicit_factor_penalty_no_core_l2():
    zero,data=witness(0)
    model,_=witness(.2)
    assert zero.calculate_loss(data).item()==45.5
    assert model.regularization_loss().item()==pytest.approx(3.3,abs=1e-12)
    assert (model.calculate_loss(data)-zero.calculate_loss(data)).item()==pytest.approx(3.3,abs=1e-12)
    penalty_grad=torch.autograd.grad(model.regularization_loss(),model.core_tensor,allow_unused=True)
    assert penalty_grad==(None,)


@pytest.mark.parametrize('partition',[[2],[1,1]])
def test_partition_weighted_objective_and_gradient_identity(partition):
    model,data=witness()
    start=0;parts=[]
    for size in partition:
        batch=data[start:start+size];start+=size
        parts.append((len(batch)/len(data))*model.calculate_loss(batch))
    assert start==len(data)
    reconstructed=sum(parts)
    assert reconstructed.item()==pytest.approx(48.8,abs=1e-12)
    for full,accumulated in zip(gradients(model,model.calculate_loss(data)),gradients(model,reconstructed)):
        torch.testing.assert_close(full,accumulated,rtol=0,atol=1e-12)


def test_short_final_batch_uses_actual_cells_and_same_lambda_units():
    model,data=witness()
    # Three retained rows: short final partition2+1. Explicit FIT source only.
    fit=copy.deepcopy(Ratings()); fit.inter_feat=Interaction({
        'u':torch.tensor([1,2,1]),'i':torch.tensor([1,1,3]),
        'rating':torch.tensor([5.,2.,4.]),'food':torch.tensor([4.,1.,2.]),'service':torch.tensor([3.,0.,1.])})
    model=MCTF(settings(latent_dims=1,lambda_reg=.2,train_batch_size=10000),fit).double()
    data=fit.inter_feat
    assert model.fit_observation_count==9
    full=model.calculate_loss(data)
    weighted=0
    for batch in (data[:2],data[2:]):
        residual=model.forward(batch['u'],batch['i'])-model.supervision(batch)
        expected=(9/residual.numel())*.5*residual.square().sum()+model.regularization_loss()
        torch.testing.assert_close(model.calculate_loss(batch),expected,rtol=0,atol=1e-12)
        weighted=weighted+(len(batch)/3)*model.calculate_loss(batch)
    torch.testing.assert_close(weighted,full,rtol=0,atol=1e-12)
    for a,b in zip(gradients(model,weighted),gradients(model,full)):
        torch.testing.assert_close(a,b,rtol=0,atol=1e-12)


def test_naive_half_mean_plus_penalty_is_not_the_used_objective():
    model,data=witness()
    naive=.5*(model.forward(data['u'],data['i'])-model.supervision(data)).square().mean()+model.regularization_loss()
    assert naive.item()==pytest.approx(10.883333333333333)
    assert model.calculate_loss(data).item()!=naive.item()


def test_fit_domain_independent_of_valid_test_labels_and_capacities():
    model,fit=witness()
    before=model.calculate_loss(fit).clone();before_grad=gradients(model,before)
    valid=copy.deepcopy(fit);test=copy.deepcopy(fit)
    for part in (valid,test):
        for field in model.rating_type_fields:part[field].fill_(float('nan'))
    assert model.fit_observation_count==6
    assert torch.equal(model.calculate_loss(fit),before)
    for a,b in zip(before_grad,gradients(model,model.calculate_loss(fit))):assert torch.equal(a,b)


def test_core_finite_difference_and_plain_sgd_step_known_answer():
    model,data=witness()
    loss=model.calculate_loss(data);loss.backward()
    assert model.core_tensor.grad.item()==126
    assert all(p.grad is not None and torch.count_nonzero(p.grad) for p in model.parameters())
    original=model.core_tensor.item();eps=1e-6
    with torch.no_grad():
        model.core_tensor.fill_(original+eps);plus=model.calculate_loss(data).item()
        model.core_tensor.fill_(original-eps);minus=model.calculate_loss(data).item()
        model.core_tensor.fill_(original)
    assert (plus-minus)/(2*eps)==pytest.approx(126,rel=0,abs=1e-7)
    optimizer=torch.optim.SGD(model.parameters(),lr=.01,weight_decay=0)
    optimizer.step()
    assert model.core_tensor.item()==pytest.approx(-.26,abs=1e-12)


def test_existing_seed_infrastructure_controls_nonzero_initializer():
    from recbole.utils import init_seed
    def build(seed):
        init_seed(seed,True)
        return MCTF(settings(seed=seed),Ratings())
    a=build(17);b=build(17);c=build(18)
    for (name,x),(_,y),(_,z) in zip(a.named_parameters(),b.named_parameters(),c.named_parameters()):
        assert torch.equal(x,y),name
        assert not torch.equal(x,z),name
        assert torch.count_nonzero(x),name


@pytest.mark.parametrize('change',[{'learner':'adam'},{'weight_decay':.1},{'lambda_reg':None},
    {'lambda_reg':-1},{'lambda_reg':float('nan')},{'lambda_reg':True},
    {'train_neg_sample_args':{'strategy':'by'}}])
def test_invalid_recipe_or_sampling_fails_closed(change):
    with pytest.raises(ValueError,match='MCTF Recipe B'):MCTF(settings(**change),Ratings())


def test_real_trainer_uses_plain_sgd_with_constant_explicit_lr(tmp_path):
    from mcreckit.data import create_dataset
    from mcreckit.utils import get_trainer
    config=case('mct',config_dict={'latent_dims':1,'checkpoint_dir':str(tmp_path)})
    dataset=create_dataset(config);parts=dataset.build()[0]
    model=MCTF(config,parts[0])
    trainer=get_trainer(config['MODEL_TYPE'],config['model'])(config,model,parts,fold_id=0)
    assert type(trainer.optimizer) is torch.optim.SGD
    assert not isinstance(trainer.optimizer,torch.optim.Adam)
    for group in trainer.optimizer.param_groups:
        assert group['lr']==config['learning_rate']==1e-5
        assert group['weight_decay']==0 and group['momentum']==0 and not group['nesterov']
    assert model.fit_observation_count==len(parts[0].inter_feat)*len(model.rating_type_fields)


def test_recipe_b_checkpoint_rejects_changed_penalty_fit_domain_and_old_version():
    source,data=witness(.2)
    same,_=witness(.2)
    same.load_state_dict(copy.deepcopy(source.state_dict()))
    assert torch.equal(source.predict(data),same.predict(data))
    changed,_=witness(.3)
    with pytest.raises(RuntimeError,match='semantic contract'):
        changed.load_state_dict(source.state_dict())
    partial=copy.deepcopy(source.state_dict());partial['_c0r_contract']=torch.zeros_like(partial['_c0r_contract'])
    with pytest.raises(RuntimeError,match='semantic contract'):
        same.load_state_dict(partial)
    # Same vocabulary/shapes, only a genuinely smaller FIT observation domain.
    fit=SimpleNamespace(num=lambda field: 3 if field=='u' else 2, inter_feat=data[:1])
    smaller=MCTF(settings(latent_dims=1,lambda_reg=.2),fit).double()
    with pytest.raises(RuntimeError,match='shape mismatch|semantic contract'):
        smaller.load_state_dict(source.state_dict())
