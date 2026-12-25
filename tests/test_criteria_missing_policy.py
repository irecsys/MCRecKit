"""Known answers for the approved pre-dedup criterion missing protocol."""
from conftest import case, recipe
import copy
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from recbole.utils import init_seed

from mcreckit.config import MCConfig
from mcreckit.config.missing import validate_checkpoint_missing_policy
from mcreckit.data import create_dataset
from mcreckit.data.dataset.cleaning import clean_interactions, cleaning_identity, ordered_frame_hash
from mcreckit.utils.run_status import configuration_identity

CFG = {'MULTI_LABEL_FIELD': ['quality', 'speed'], 'USER_ID_FIELD': 'u',
       'ITEM_ID_FIELD': 'i', 'LABEL_FIELD': 'overall', 'RATING_FIELD': 'overall'}


def frame():
    return pd.DataFrame([
        ['a','x',np.nan,0.,4.,100.], ['a','x',3.,5.,2.,1.],
        ['b','y',2.,4.,0.,90.], ['b','y',-1.,3.,5.,2.],
        ['c','z',4.,2.,3.,80.], ['c','z',5.,1.,5.,3.],
        ['d','w',0.,np.nan,4.,70.],
    ], columns=['u','i','quality','speed','overall','clock'])


def test_drop_before_dedup_rows_cells_and_original_order():
    f=frame();before=f.copy(deep=True)
    out,s=clean_interactions(f,dict(CFG,criteria_missing_values=[0,-1]))
    pd.testing.assert_frame_equal(f,before)
    assert out.index.tolist()==[1,2,4]
    assert out.loc[1,'quality']==3 and out.loc[2,'overall']==0
    m=s['missing_policy']
    assert m['strategy']=='drop_interaction'
    assert m['affected_rows']==m['removed_rows']==3 and m['affected_cells']==5
    assert m['per_field_affected_cells']=={'quality':3,'speed':2}
    assert m['per_criterion_nan_rows']=={'quality':1,'speed':1}
    assert m['per_criterion_sentinel_rows']=={'quality':2,'speed':1}
    assert s['after_missing_policy']['entry_count']==4
    assert s['deduplication']['removed_rows']==1
    assert s['deduplication']['conflicting_pair_groups']==1
    assert not s['target_derived_imputation'] and m['filled_cells']==0
    assert 7-3-1==s['final']['entry_count']==3
    assert json.loads(json.dumps(s,allow_nan=False))==s
    assert s['identity']['order']==['criterion_missing_policy','deduplication','recbole_processing']


def test_fill_before_dedup_copies_only_missing_cells_and_preserves_timestamp_order():
    f=frame();before=f.copy(deep=True)
    out,s=clean_interactions(f,dict(CFG,criteria_missing_strategy='fill_overall',criteria_missing_values=[0,-1]))
    pd.testing.assert_frame_equal(f,before)
    assert out.index.tolist()==[0,2,4,6]
    assert out.loc[0,['quality','speed']].tolist()==[4.,4.]
    assert out.loc[6,['quality','speed']].tolist()==[4.,4.]
    assert out.loc[2,['quality','speed','overall']].tolist()==[2.,4.,0.]
    assert out.loc[0,'clock']==100. and out.loc[4,'clock']==80.
    m=s['missing_policy'];assert m['filled_rows']==3 and m['filled_cells']==5
    assert m['source']=='overall' and m['target_derived_imputation']
    assert m['removed_rows']==0 and s['deduplication']['removed_rows']==3
    assert m['imputation_performed'] and s['target_derived_imputation']
    assert s['final']['entry_count']==7-0-3


@pytest.mark.parametrize('values,expected', [([], [0,1,2]),([0],[1,2]),([-1],[0,2]),([0,-1],[2])])
def test_numeric_sentinels_are_only_dataset_configured(values,expected):
    f=pd.DataFrame({'u':['a','b','c','d'],'i':['x']*4,'overall':[4.]*4,
                    'quality':[0.,-1.,3.,np.nan],'speed':[5.]*4})
    out,s=clean_interactions(f,dict(CFG,criteria_missing_values=values))
    assert out.index.tolist()==expected
    assert s['missing_policy']['per_criterion_nan_rows']['quality']==1


def test_null_is_missing_without_equality_or_sentinel_nan():
    f=pd.DataFrame({'u':['a'],'i':['x'],'quality':[None],'speed':[np.nan],'overall':[4.]})
    assert not (f['speed']==np.nan).any()
    out,s=clean_interactions(f,CFG)
    assert out.empty and s['missing_policy']['affected_rows']==1
    assert s['missing_policy']['affected_cells']==2


@pytest.mark.parametrize('value',[np.nan,np.inf,-np.inf])
def test_fill_requires_finite_overall_only_on_rows_needing_fill(value):
    f=frame().iloc[:1].copy();f['overall']=value
    with pytest.raises(ValueError,match='finite original overall'):clean_interactions(f,dict(CFG,criteria_missing_strategy='fill_overall'))
    f['quality']=3.;f['speed']=4.
    out,_=clean_interactions(f,dict(CFG,criteria_missing_strategy='fill_overall'))
    assert len(out)==1


def test_overall_is_not_a_sentinel_detector_or_modified_and_fill_does_not_clamp():
    f=frame().iloc[[2]].copy()
    out,observed=clean_interactions(f,dict(CFG,MULTI_LABEL_FIELD=['quality','speed','overall'],criteria_missing_values=[0]))
    assert out.loc[2,'overall']==0
    assert observed['missing_policy']['per_criterion_zero_rows']['overall']==1
    assert observed['missing_policy']['affected_rows']==0
    f.loc[2,'quality']=np.nan
    out,s=clean_interactions(f,dict(CFG,criteria_missing_strategy='fill_overall',criteria_missing_values=[0]))
    assert out.loc[2,'quality']==out.loc[2,'overall']==0  # Exact copy even if also a sentinel.
    assert out.loc[2,'speed']==4. and s['missing_policy']['filled_cells']==1


@pytest.mark.parametrize('strategy',[None,1,True,'unknown','DROP_INTERACTION',' drop_interaction'])
def test_invalid_strategy_is_rejected(strategy):
    with pytest.raises(ValueError,match='criteria_missing_strategy'):
        MCConfig(model='OMOMany',dataset='itm',config_dict={'criteria_missing_strategy':strategy})


@pytest.mark.parametrize('values',[None,0,'zero',{},[True],[False],[np.bool_(True)],[np.nan],[np.inf],['0'],[None]])
def test_invalid_sentinel_sequence_is_rejected(values):
    with pytest.raises(ValueError,match='criteria_missing_values'):
        MCConfig(model='OMOMany',dataset='itm',config_dict={'criteria_missing_values':values})


def test_config_normalization_is_deterministic_and_does_not_mutate_caller():
    raw={'criteria_missing_values':(0.,-1,0,-1.),'arbitrary_text':'value'};before=copy.deepcopy(raw)
    cfg=MCConfig(model='OMOMany',dataset='itm',config_dict=raw)
    assert raw==before and cfg['criteria_missing_values']==[0,-1]
    assert cfg['criteria_missing_strategy']=='drop_interaction'
    assert 'criteria_missing_strategy' in str(cfg) and 'criteria_missing_values' in str(cfg)


def cfg_for(tmp_path,raw_text=None,**options):
    folder=tmp_path/'input'/'probe';folder.mkdir(parents=True,exist_ok=True)
    if raw_text is None:
        f=frame();f.columns=[n+(':token'if n in ['u','i']else':float')for n in f];raw_text=f.to_csv(index=False)
    (folder/'probe.inter').write_text(raw_text)
    return MCConfig(model='OMOMany',dataset='probe',config_dict={**CFG,'data_path':str(folder.parent),'field_separator':',','load_col':None,
      'TIME_FIELD':'clock','use_gpu':False,'use_tensorboard':False,'RATING_RANGE':[1,5],
      'threshold':None,'neg_sampling':None,'metrics':['RMSE'],'valid_metric':'RMSE',
      'cv_protocol':'legacy','eval_args':{'split':{'CV':2},'group_by':'user','order':'RO','mode':'labeled'},**options})


@pytest.mark.parametrize('token',['','NaN','NA','N/A','null'])
def test_real_loader_parses_null_tokens_before_missing_policy(tmp_path,monkeypatch,token):
    monkeypatch.chdir(tmp_path)
    raw='u:token,i:token,quality:float,speed:float,overall:float\na,x,'+token+',5,4\nb,y,3,5,4\n'
    ds=create_dataset(cfg_for(tmp_path,raw,TIME_FIELD=None))
    assert len(ds)==1 and ds.cleaning_statistics['missing_policy']['removed_rows']==1
    assert ds.cleaning_statistics['raw']['per_criterion_nan_rows']['quality']==1
    assert ds.inter_feat['quality'].tolist()==[3.]


def test_real_loader_rejects_unsupported_text_instead_of_inventing_token_rule(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw='u:token,i:token,quality:float,speed:float,overall:float\na,x,?,5,4\nb,y,3,5,4\n'
    with pytest.raises(ValueError,match='convert column'):create_dataset(cfg_for(tmp_path,raw,TIME_FIELD=None))


def test_fill_warning_once_per_run_and_real_overall_feature_surrogate(tmp_path,monkeypatch,caplog):
    monkeypatch.chdir(tmp_path)
    cfg=cfg_for(tmp_path,criteria_missing_strategy='fill_overall',criteria_missing_values=[0,-1],time_id='fill-'+str(tmp_path))
    with caplog.at_level(logging.WARNING):
        ds=create_dataset(cfg);create_dataset(copy.deepcopy(cfg))
    warnings=[r.message for r in caplog.records if 'fill_overall copies the overall target' in r.message]
    assert len(warnings)==1 and 'not the formal default' in warnings[0]
    # This is the observed feature matrix supplied to OverallRP, not model predictions.
    row=ds.inter_feat.loc[ds.inter_feat['clock']==100.]
    assert row['quality'].tolist()==row['speed'].tolist()==row['overall'].tolist()==[4.]
    stats=json.loads(Path(ds.cleaning_statistics_file).read_text())
    assert stats['target_derived_imputation'] and stats['missing_policy']['filled_cells']==5


def test_no_missing_no_duplicates_frame_and_hash_unchanged():
    f=frame().iloc[[1,2,4]].copy()
    out,s=clean_interactions(f,CFG)
    pd.testing.assert_frame_equal(out,f)
    assert ordered_frame_hash(f)==s['final']['ordered_fingerprint']
    assert s['missing_policy']['affected_cells']==0


def test_native_cv_cold_warm_and_policy_versions_cannot_share_cache(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw='u:token,i:token,quality:float,speed:float,overall:float\n'+''.join(f'{u},{i},3,4,5\n'for u in ['a','b','c']for i in range(8))
    cfg=cfg_for(tmp_path,raw,TIME_FIELD=None,threshold={'overall':3})
    init_seed(2024,True);ds=create_dataset(cfg);cold=ds.build();meta=ds._get_cv_cache_metadata(2,'u');path=ds._get_cv_cache_file(meta)
    init_seed(2024,True);warm=create_dataset(copy.deepcopy(cfg)).build()
    for f,g in zip(cold,warm):
        for a,b in zip(f,g):
            for key in a.inter_feat.interaction:assert np.array_equal(a.inter_feat[key].numpy(),b.inter_feat[key].numpy())
    for protocol in ['preserve-zero-first-pair-v2','criterion-zero-then-first-pair-v1']:
        old=copy.deepcopy(meta);old['identity']['data_cleaning']['protocol']=protocol
        assert ds._get_cv_cache_file(old)!=path and ds._load_cached_cv_indices(path,old)is None
    for extra in [{'criteria_missing_strategy':'fill_overall'},{'criteria_missing_values':[0]}]:
        changed=copy.deepcopy(meta);changed['identity']['data_cleaning']=cleaning_identity(dict(cfg.final_config_dict,**extra))
        assert ds._get_cv_cache_file(changed)!=path and ds._load_cached_cv_indices(path,changed)is None
    old=copy.deepcopy(meta);old['identity'].pop('data_cleaning')
    assert ds._load_cached_cv_indices(path,old)is None


def test_run_and_checkpoint_identity_reject_cross_policy(tmp_path):
    from conftest import RUN
    path = RUN / 'itm_OMO.yaml'
    def with_strategy(value):
        return MCConfig(config_file_list=[str(path)],config_dict={'overrides':{'data.criteria_missing_strategy':value}})
    src, target = with_strategy('drop_interaction'), with_strategy('fill_overall')
    old=configuration_identity([path],config=src);new=configuration_identity([path],config=target)
    assert old['resolved_sha256']!=new['resolved_sha256']
    cp={'config_snapshot':copy.deepcopy(src.final_config_dict)}
    validate_checkpoint_missing_policy(cp,src)
    with pytest.raises(ValueError,match='missing policy mismatch'):validate_checkpoint_missing_policy(cp,target)
    cp['config_snapshot'].pop('criteria_missing_strategy')
    with pytest.raises(ValueError,match='no criteria missing policy identity'):validate_checkpoint_missing_policy(cp,src)


@pytest.fixture(scope='module')
def real_policy_leaf(tmp_path_factory):
    """Real train/save once; all policy cases use native files and fresh models."""
    import torch
    from mcreckit.data.utils import data_preparation
    from mcreckit.utils import get_model, get_trainer
    root=Path(__file__).resolve().parents[1]
    folder=tmp_path_factory.mktemp('policy-leaf')
    previous=torch.get_num_threads();torch.set_num_threads(4)
    config=case('mct', 'itm',config_dict={
        'data_path':str(root/'dataset'),'use_gpu':False,'use_tensorboard':False,
        'show_progress':False,'print_loss':False,'epochs':1,
        'checkpoint_dir':str(folder/'saved'),
        'learner':'sgd','weight_decay':0.,'lambda_reg':.01,'learning_rate':recipe('mct')['learning_rate'],
        'eval_args':{'split':{'RS':[.8,.1,.1]},'order':'RO','group_by':'user','mode':'labeled'}})
    init_seed(config['seed'],True)
    ds=create_dataset(config);parts=ds.build()
    model=get_model(config['model'])(config,parts[0])
    leaf=get_trainer(config['MODEL_TYPE'],config['model'])(config,model,parts,fold_id=0)
    train,valid,_=data_preparation(config,ds,parts,use_criteria_model=True)
    leaf.fit(train,valid,saved=True,verbose=False,show_progress=False)
    yield leaf,parts,valid
    torch.set_num_threads(previous)


def _assert_nested_exact(a,b):
    import torch
    if torch.is_tensor(a):assert torch.is_tensor(b) and a.dtype==b.dtype and torch.equal(a,b)
    elif isinstance(a,np.ndarray):assert a.dtype==b.dtype and np.array_equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:_assert_nested_exact(a[key],b[key])
    elif isinstance(a,(list,tuple)):
        assert type(a)is type(b) and len(a)==len(b)
        for x,y in zip(a,b):_assert_nested_exact(x,y)
    else:assert a==b


def _fresh_policy_leaf(bundle,tmp_path,legacy=False):
    source,parts,_=bundle;cfg=copy.deepcopy(source.config)
    cfg['checkpoint_dir']=str(tmp_path/'fresh')
    if legacy:
        cfg['cv_protocol']='legacy';cfg['eval_args']['split']={'CV':2}
    model=type(source.model)(cfg,parts[0])
    return type(source)(cfg,model,parts,fold_id=0)


def _legacy_policy_file(bundle,path,mutation=None):
    import torch
    leaf,_,_=bundle;cfg=copy.deepcopy(leaf.config.final_config_dict)
    if mutation=='strategy':cfg['criteria_missing_strategy']='fill_overall'
    elif mutation=='sentinels':cfg['criteria_missing_values']=[0]
    elif mutation=='labels':cfg['MULTI_LABEL_FIELD']=list(reversed(cfg['MULTI_LABEL_FIELD']))
    elif mutation=='absent':
        cfg.pop('criteria_missing_strategy');cfg.pop('criteria_missing_values')
    torch.save({'config':cfg,'state_dict':copy.deepcopy(leaf.model.state_dict()),
                'other_parameter':copy.deepcopy(leaf.model.other_parameter()),
                'optimizer':copy.deepcopy(leaf._get_optimizer().state_dict()),
                'epoch':0,'cur_step':0,'best_valid_score':leaf.best_valid_score},path)


def test_real_safe_file_same_policy_evaluate_resume_and_prediction_exact(real_policy_leaf,tmp_path):
    import torch
    source,parts,valid=real_policy_leaf
    payload=torch.load(source.saved_model_file,weights_only=True)
    assert payload['format']=='MCRecKit.single_leaf' and payload['format_version']==1
    fresh=_fresh_policy_leaf(real_policy_leaf,tmp_path)
    fresh.evaluate(valid,model_file=source.saved_model_file,show_progress=False)
    _assert_nested_exact(source.model.state_dict(),fresh.model.state_dict())
    fresh.resume_checkpoint(source.saved_model_file)
    _assert_nested_exact(source._get_optimizer().state_dict(),fresh._get_optimizer().state_dict())
    batch=copy.deepcopy(parts[0].inter_feat[:16]);source.model.eval();fresh.model.eval()
    with torch.no_grad():assert torch.equal(source.model.predict(copy.deepcopy(batch)),fresh.model.predict(copy.deepcopy(batch)))
    assert fresh.start_epoch==1


@pytest.mark.parametrize('entry',['safe_evaluate','safe_resume'])
@pytest.mark.parametrize('mutation',['strategy','sentinels','labels','absent'])
def test_real_files_reject_wrong_or_unknown_policy_before_state_mutation(real_policy_leaf,tmp_path,entry,mutation):
    import torch
    source,_,valid=real_policy_leaf;path=tmp_path/'policy.pth'
    if entry.startswith('safe'):
        payload=torch.load(source.saved_model_file,weights_only=True)
        cfg=payload['config_snapshot']
        if mutation=='strategy':cfg['criteria_missing_strategy']='fill_overall'
        elif mutation=='sentinels':cfg['criteria_missing_values']=[0]
        elif mutation=='labels':cfg['MULTI_LABEL_FIELD']=list(reversed(cfg['MULTI_LABEL_FIELD']))
        else:
            cfg.pop('criteria_missing_strategy');cfg.pop('criteria_missing_values')
        torch.save(payload,path)
    else:_legacy_policy_file(real_policy_leaf,path,mutation)
    fresh=_fresh_policy_leaf(real_policy_leaf,tmp_path,legacy=entry=='trusted_resume')
    before=(copy.deepcopy(fresh.model.state_dict()),copy.deepcopy(fresh._get_optimizer().state_dict()),fresh.start_epoch,fresh.cur_step)
    with pytest.raises(ValueError,match='criteria missing policy'):
        if entry=='safe_evaluate':fresh.evaluate(valid,model_file=path,show_progress=False)
        elif entry=='safe_resume':fresh.resume_checkpoint(path)
    _assert_nested_exact(before[0],fresh.model.state_dict());_assert_nested_exact(before[1],fresh._get_optimizer().state_dict())
    assert (fresh.start_epoch,fresh.cur_step)==before[2:]
