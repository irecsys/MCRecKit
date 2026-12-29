"""Rating AE: observed-mask objective, fold histories and user batching."""
import copy
import io

import numpy as np
import pytest
import torch
from recbole.data import Interaction

from mcreckit.model.general_recommender.ae import AE
from mcreckit.data.dataloader.user_rating_dataloader import UserRatingTrainDataLoader


class Dataset:
    field2id_token = {'u': np.array(['[PAD]', 'u1', 'u2', 'u3']),
                     'i': np.array(['[PAD]', 'i1', 'i2', 'i3', 'i4'])}

    def __init__(self, rows=None):
        rows=rows or {'u':[1,1,1,2], 'i':[1,1,2,3], 'a':[2.,4.,0.,5.],
                      'b':[5.,1.,1.,2.], 'rating':[1.,1.,3.,4.]}
        self.inter_feat=Interaction({k:torch.tensor(v) for k,v in rows.items()})

    def num(self, field):return len(self.field2id_token[field])


def config(**updates):
    result=dict(USER_ID_FIELD='u', ITEM_ID_FIELD='i', NEG_PREFIX='neg_', device='cpu',
        LABEL_FIELD='a', encoder_hidden_size=[3,2], decoder='direct', actfun_hidden='sigmoid',
        actfun_output='elu', elu_alpha=1., reg_weight=.001, reg_scope='all_linear_weights',
        init_uniform_low=-.05, init_uniform_high=.05, bias_init=1., loss_reduction='paper_sum',
        duplicate_policy='mean', train_neg_sample_args={'strategy':'none'}, train_batch_size=1,
        learning_rate=.001, adam_eps=1e-7, adam_betas=[.9,.999], amsgrad=False,
        weight_decay=0, learner='adam')
    result.update(updates);return result


def bound(**updates):
    dataset=Dataset();model=AE(config(**updates),dataset);model.bind_training_data(dataset)
    return model


@pytest.mark.parametrize('mode,expected',[('paper_sum',10.),('observed_mean',2.5)])
def test_only_observed_positions_contribute_even_true_zero(mode,expected):
    model=bound(loss_reduction=mode,reg_weight=0)
    output=torch.tensor([[2.,2.,1000.,-1000.]],requires_grad=True)
    model.forward=lambda ratings:output
    loss=model.calculate_loss(Interaction({'u':torch.tensor([1])}))
    assert loss.item()==expected
    loss.backward()
    assert torch.equal(output.grad[0,2:],torch.zeros(2))
    assert output.grad[0,1]!=0  # observed rating 0 must not disappear from the mask


def test_paper_sum_single_user_batches_have_unbiased_full_sum_objective():
    model=bound(reg_weight=0)
    model.forward=lambda ratings:torch.zeros_like(ratings)
    all_users=model.calculate_loss(Interaction({'u':torch.tensor([1,2])}))
    batches=[model.calculate_loss(Interaction({'u':torch.tensor([u])})) for u in [1,2]]
    assert all_users.item()==34
    assert torch.stack(batches).mean().item()==all_users.item()


def test_regularizer_includes_every_linear_weight_and_no_bias():
    model=bound(reg_weight=.25)
    model.forward=lambda ratings:ratings.clone()
    users=Interaction({'u':torch.tensor([1,2])})
    expected=.25*sum(m.weight.square().sum() for m in model.modules() if isinstance(m,torch.nn.Linear))
    assert torch.equal(model.calculate_loss(users),expected)
    for m in model.modules():
        if isinstance(m,torch.nn.Linear):m.bias.data.fill_(123.)
    assert torch.equal(model.calculate_loss(users),expected)


def test_training_fold_only_duplicate_mean_and_explicit_observation_mask():
    training=Dataset();heldout=Dataset({'u':[1], 'i':[4], 'a':[99.], 'b':[88.], 'rating':[77.]})
    model=AE(config(),heldout)  # construction may use vocabulary, never ratings
    assert model.rating_matrix is None
    model.bind_training_data(training)
    assert model.rating_matrix[1,0]==3  # (2+4)/2, not implicit CSR sum or last write
    assert model.observation_mask[1,1] and model.rating_matrix[1,1]==0
    assert not model.observation_mask[1,3] and model.rating_matrix[1,3]==0
    assert not model.observation_mask[0].nnz
    assert model.training_history['counts'].tolist()==[2,1,1]
    history=copy.deepcopy(model.training_history)
    heldout.inter_feat['a'].fill_(-500.)
    assert model.training_history['fingerprint']==history['fingerprint']
    assert np.array_equal(model.rating_matrix.toarray(),bound().rating_matrix.toarray())


@pytest.mark.parametrize('decoder,outputs',[('direct',[(4,3),(3,2),(2,4)]),
                                            ('mirror',[(4,3),(3,2),(2,3),(3,4)])])
def test_decoder_shapes_and_configured_initialization(decoder,outputs):
    model=bound(decoder=decoder)
    layers=[m for m in model.modules() if isinstance(m,torch.nn.Linear)]
    assert [(m.in_features,m.out_features) for m in layers]==outputs
    assert isinstance(model.actfun_hidden,torch.nn.Sigmoid)
    assert isinstance(model.actfun_output,torch.nn.ELU) and model.actfun_output.alpha==1.
    for layer in layers:
        assert torch.all(layer.weight>=-.05) and torch.all(layer.weight<=.05)
        assert torch.equal(layer.bias,torch.ones_like(layer.bias))
    assert model.reconstruct_users(torch.tensor([1,2])).shape==(2,4)


@pytest.mark.parametrize('decoder',['direct','mirror'])
@pytest.mark.parametrize('reduction',['paper_sum','observed_mean'])
def test_both_decoders_and_reductions_train_with_finite_gradients(decoder,reduction):
    model=bound(decoder=decoder,loss_reduction=reduction)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001,eps=1e-7)
    loss=model.calculate_loss(Interaction({'u':torch.tensor([1,2])}));loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()


def test_predict_full_sort_padding_and_checkpoint_history_roundtrip():
    model=bound().eval();users=torch.tensor([1,2])
    full=model.full_sort_predict(Interaction({'u':users})).view(2,5)
    pairs=Interaction({'u':users.repeat_interleave(5),'i':torch.arange(5).repeat(2)})
    assert torch.equal(model.predict(pairs).view(2,5),full)
    assert torch.equal(full[:,0],torch.zeros(2))
    from mcreckit.utils.checkpoint_io import encode_value, decode_value
    buffer = io.BytesIO()
    torch.save(encode_value({'state_dict': model.state_dict(), 'other_parameter': model.other_parameter()}), buffer)
    buffer.seek(0)
    checkpoint = decode_value(torch.load(buffer, weights_only=True))
    restored=AE(config(),Dataset())
    restored.load_state_dict(checkpoint['state_dict']);restored.load_other_parameter(checkpoint['other_parameter'])
    assert torch.equal(restored.full_sort_predict(Interaction({'u':users})).view(2,5),full)


def test_loader_visits_only_observed_users_once_per_epoch():
    source=Dataset({'u':[0,1,1,2,3], 'i':[1,1,2,3,0], 'a':[1.,2.,3.,4.,5.]})
    loader=UserRatingTrainDataLoader(config(),source,shuffle=True)
    assert len(loader)==2 and loader.batch_size==1
    for _ in range(2):
        assert sorted(int(u) for batch in loader for u in batch['u'])==[1,2]


def test_user_batches_are_used_only_for_ae_training():
    from mcreckit.data.utils import get_dataloader
    from recbole.data import TrainDataLoader
    from recbole.utils import EvaluatorType
    from mcreckit.utils import MCModelType
    cfg=config(model='CriteriaRP',GENERAL_MODEL='AE',MODEL_TYPE=MCModelType.MULTICRITERIA,
               eval_args={'mode':'labeled'},eval_type=EvaluatorType.VALUE,eval_neg_sample_args={'strategy':'none'})
    assert get_dataloader(cfg,'train') is UserRatingTrainDataLoader
    assert get_dataloader(cfg,'evaluation') is not UserRatingTrainDataLoader
    cfg['GENERAL_MODEL']='NeuMF'
    assert get_dataloader(cfg,'train') is TrainDataLoader


def test_criterion_prediction_switches_both_weights_and_training_histories():
    from mcreckit.model.multi_criteria_recommender.criteriarp import CriteriaRP
    cfg=config(LABEL_FIELD='rating',MULTI_LABEL_FIELD=['a','b'],GENERAL_MODEL='AE',seed=2024,
               eval_args={'mode':'labeled'},RATING_RANGE=[1,5],sorting_algorithm=None,
               actfun_hidden='identity',actfun_output='identity')
    dataset=Dataset();model=CriteriaRP(cfg,dataset);expected=[]
    interaction=Interaction({'u':torch.tensor([1]),'i':torch.tensor([1])})
    for label in ['a','b']:
        child=copy.deepcopy(model.general_model);child.LABEL=label;child.bind_training_data(dataset)
        for layer in child.modules():
            if isinstance(layer,torch.nn.Linear):layer.weight.data.fill_(.1);layer.bias.data.zero_()
        child.decoder[-1].bias.data.fill_(2.)
        model.trained_weights[label]=copy.deepcopy(child.state_dict())
        model.trained_histories[label]=copy.deepcopy(child.other_parameter())
        expected.append(child.predict(interaction))
    result=model.predict(interaction)
    assert torch.equal(result,torch.stack(expected,dim=1))
    assert result[0,0]!=result[0,1]
    assert model.general_model.training_history['label']=='b'
    assert torch.equal(result, model.predict(interaction))
    assert torch.equal(result, model.predict_raw(interaction))
    del model.trained_histories['a']
    with pytest.raises(RuntimeError, match='missing training history'):
        model.predict(interaction)


def test_optimizer_uses_configured_eps_and_betas_without_changing_base_trainer():
    from mcreckit.trainer.ae_trainer import AETrainer
    from mcreckit.trainer.trainer import Trainer
    trainer=AETrainer.__new__(AETrainer);trainer.config=config(adam_eps=3e-7,adam_betas=[.8,.95])
    trainer.learner='adam';trainer.learning_rate=.001;trainer.weight_decay=0
    optimizer=trainer._build_optimizer(bound().parameters())
    assert optimizer.param_groups[0]['eps']==3e-7
    assert optimizer.param_groups[0]['betas']==(.8,.95)
    assert AETrainer._build_optimizer is not Trainer._build_optimizer


@pytest.mark.parametrize('problem',['label','vocabulary','fingerprint','fold'])
def test_history_load_rejects_wrong_identity(problem):
    model=bound();parameter=copy.deepcopy(model.other_parameter())
    if problem=='label':parameter['rating_history']['label']='b'
    elif problem=='vocabulary':parameter['rating_history']['vocabulary_signature']='wrong'
    elif problem=='fingerprint':parameter['rating_history']['values'][0]=99.
    else:
        source=Dataset();source.inter_feat['a'][0]=99.
        different=AE(config(),source);different.bind_training_data(source)
        parameter=different.other_parameter()
    with pytest.raises(ValueError,match='history|identity'):
        model.load_other_parameter(parameter)


@pytest.mark.parametrize('parameter,value',[('decoder','wrong'),('loss_reduction','wrong'),
    ('encoder_hidden_size',[]),('actfun_output','wrong'),('duplicate_policy','sum'),
    ('reg_scope','biases'),('decoder',None)])
def test_invalid_or_missing_parameters_are_explicit(parameter,value):
    with pytest.raises(ValueError):AE(config(**{parameter:value}),Dataset())

@pytest.mark.parametrize('dataset,widths', [('itm', [14, 9, 7, 6]), ('opentable', [19, 12, 10, 8]),
                                            ('opentable2', [19, 12, 10, 8]),
                                            ('yahoo13', [196, 122, 98, 82])])
def test_recipe_parameters(dataset, widths):
    from conftest import RUN
    from mcreckit.config.v2 import resolve
    source = resolve(RUN / f'{dataset}_IndAE.yaml', overrides={'system.use_gpu': False}).native
    model=source['criteria_model']
    assert model['model']=='CriteriaRP' and model['GENERAL_MODEL']=='AE'
    assert model['encoder_hidden_size']==widths
    defaults=dict(decoder='direct',actfun_hidden='sigmoid',actfun_output='elu',elu_alpha=1.0,
        loss_reduction='paper_sum',reg_scope='all_linear_weights',reg_weight=.001,
        init_uniform_low=-.05,init_uniform_high=.05,bias_init=1.0,duplicate_policy='mean',
        learner='adam',learning_rate=.001,adam_eps=1e-7,adam_betas=[.9,.999],amsgrad=False,
        weight_decay=0.0,epochs=300,stopping_step=10,
        train_batch_size={'itm':32,'opentable':64,'opentable2':64,'yahoo13':512}[dataset],neg_sampling=None)
    assert {name:model[name] for name in defaults}==defaults
    assert source['overall_model']['model']=='OverallRP'


def test_ae_model_and_trainer_resolve_locally_without_display_aliases():
    from mcreckit.utils import get_model, get_trainer
    from mcreckit.trainer.ae_trainer import AETrainer
    from mcreckit.utils.workflow_tools import algorithm_name
    from mcreckit.utils.enum_type import MCModelType
    assert get_model('AE') is AE
    assert get_trainer(MCModelType.GENERAL, 'AE') is AETrainer
    assert AE.__name__ == 'AE' and AETrainer.__name__ == 'AETrainer'
    assert algorithm_name({'model': 'CombRP', 'criteria_model': {
        'model': 'CriteriaRP', 'GENERAL_MODEL': 'AE'}}) == 'CombRP_Ind_AE'


def test_independent_predictors_share_warm_opentable_views():
    """Exclude users without fit observations for both independent predictors."""
    from recbole.utils import init_seed
    from conftest import case
    from mcreckit.data.utils import create_dataset, data_preparation

    views = []
    for recipe in ('IndAE', 'IndNeuMF'):
        cfg = case(recipe, 'opentable')
        init_seed(cfg['seed'], True)
        dataset = create_dataset(cfg)
        parts = dataset.build()[0]
        users = set(parts[0].inter_feat['user_id'].tolist())
        cold = set(parts[2].inter_feat['user_id'].tolist()) - users
        assert len(cold) == 483 and cfg['cold_start_strategy'] == 'warm_only'
        phase_views = []
        for loader in data_preparation(cfg, dataset, parts)[1:]:
            rows = loader.dataset.inter_feat
            assert set(rows['user_id'].tolist()) <= users
            phase_views.append(sorted(zip(rows['user_id'].tolist(), rows['item_id'].tolist())))
        views.append(phase_views)
    assert views[0] == views[1]
    assert [len(rows) for rows in views[0]] == [171, 1511]
