"""Known answers for the original-first-pair protocol; numeric zero remains undecided."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from recbole.utils import init_seed

from mcreckit.config import MCConfig
from mcreckit.data import create_dataset
from mcreckit.data.dataset.cleaning import clean_interactions, cleaning_identity, CleanedDataset


CONFIG = {'MULTI_LABEL_FIELD': ['taste', 'speed'], 'USER_ID_FIELD': 'u',
          'ITEM_ID_FIELD': 'i', 'LABEL_FIELD': 'overall', 'RATING_FIELD': 'overall'}


def examples():
    # Cases A/B/C/D/E plus an independent NaN: no aggregation or NaN->0.
    return pd.DataFrame([
        ['a','x',0.,4.,5.,100.], ['a','x',3.,4.,3.,90.],
        ['b','y',4.,5.,5.,100.], ['b','y',2.,3.,1.,1.],
        ['c','z',0.,3.,4.,80.], ['c','z',0.,0.,5.,70.],
        ['d','t',0.,0.,5.,60.], ['e','v',2.,4.,0.,50.],
        ['f','w',np.nan,4.,4.,40.],
    ], columns=['u','i','taste','speed','overall','clock'])


def test_numeric_zero_preserved_before_original_first_dedup_known_answer():
    frame=examples();original=frame.copy(deep=True)
    cleaned,s=clean_interactions(frame,CONFIG)
    pd.testing.assert_frame_equal(frame,original)
    assert cleaned.index.tolist()==[0,2,4,6,7]
    assert cleaned.loc[0,'u']=='a' and cleaned.loc[0,'taste']==0
    assert cleaned.loc[2,'overall']==5 and cleaned.loc[2,'clock']==100
    assert cleaned.loc[7,'overall']==0
    assert 8 not in cleaned.index and not cleaned['taste'].isna().any()
    assert s['removed_missing_criterion_rows']==1
    assert s['removed_duplicate_rows']==3
    assert s['missing_criterion_filter']['per_criterion_zero_rows']=={'taste':4,'speed':2}
    assert s['raw']['entry_count']-1-3==s['final']['entry_count']==5
    assert s['missing_criterion_filter']['rows_with_any_zero_criterion']==4
    assert s['missing_criterion_filter']['numeric_zero_is_missing'] is False
    assert s['raw']['duplicate_pair_groups_raw']==3
    assert s['raw']['conflicting_duplicate_pair_groups_raw']==3
    assert s['deduplication']['duplicate_pair_groups']==3
    assert s['deduplication']['conflicting_pair_groups']==3
    assert s['deduplication']['conflicting_overall_pair_groups']==3
    assert s['deduplication']['conflicting_criteria_pair_groups']==3
    assert s['nan_criterion_rows_raw']=={'taste':1,'speed':0}
    assert json.loads(json.dumps(s,allow_nan=False))==s


def test_zero_valued_duplicate_pair_keeps_original_first_row():
    frame=examples().iloc[4:6]
    out,s=clean_interactions(frame,CONFIG)
    assert out.index.tolist()==[4] and s['removed_missing_criterion_rows']==0
    assert s['removed_duplicate_rows']==1 and s['deduplication']['duplicate_pair_groups']==1


def test_duplicate_conflicts_are_statistics_not_a_selection_policy():
    frame=pd.DataFrame([
        ['a','x',2.,3.,4.],['a','x',2.,3.,4.],
        ['b','y',2.,3.,4.],['b','y',2.,3.,5.],
        ['c','z',2.,3.,4.],['c','z',5.,3.,4.],
    ],columns=['u','i','taste','speed','overall'])
    out,s=clean_interactions(frame,CONFIG)
    assert out.index.tolist()==[0,2,4]
    a=s['deduplication'];assert a['duplicate_pair_groups']==3 and a['removed_rows']==3
    assert a['identical_rating_pair_groups']==1 and a['conflicting_pair_groups']==2
    assert a['conflicting_overall_pair_groups']==1 and a['conflicting_criteria_pair_groups']==1


@pytest.mark.parametrize('criteria',[['quality'],['app','data','ease'],['food','value']])
def test_schema_fields_are_configured_not_hardcoded(criteria):
    cfg=dict(CONFIG,MULTI_LABEL_FIELD=criteria)
    frame=pd.DataFrame({'u':['a','b'],'i':['x','y'],'overall':[0.,5.],
                        **{c:[3.,0. if c==criteria[-1] else 4.] for c in criteria}})
    out,s=clean_interactions(frame,cfg)
    assert out.index.tolist()==[0,1] and out.iloc[0]['overall']==0
    assert s['removed_missing_criterion_rows']==0
    assert s['missing_criterion_filter']['per_criterion_zero_rows'][criteria[-1]]==1


def test_clean_data_is_exactly_unchanged_and_dedup_has_an_explicit_opt_out():
    frame=examples().iloc[[1,2,7]].reset_index(drop=True)  # Complete rows only; NaN is now missing.
    out,s=clean_interactions(frame,CONFIG)
    pd.testing.assert_frame_equal(out,frame)
    assert s['raw_ordered_fingerprint']==s['cleaned_ordered_fingerprint']
    out,s=clean_interactions(examples(),dict(CONFIG,deduplicate_interactions=False))
    pd.testing.assert_frame_equal(out,examples().iloc[:-1])
    assert s['removed_missing_criterion_rows']==1 and s['removed_duplicate_rows']==0
    assert out.index.tolist()==list(range(8))  # Duplicate rows stay; only the NaN row is dropped.
    assert s['deduplication']['duplicate_rows_to_remove']==3


def test_overall_zero_is_preserved_even_if_also_declared_as_a_criterion():
    frame=examples().iloc[[7]]
    out,s=clean_interactions(frame,dict(CONFIG,MULTI_LABEL_FIELD=['taste','speed','overall']))
    assert len(out)==1 and s['missing_criterion_filter']['per_criterion_zero_rows']['overall']==1
    assert s['removed_missing_criterion_rows']==0


def config_for(tmp_path,frame,model='OMOMany',**options):
    folder=tmp_path/'data'/'cleaning';folder.mkdir(parents=True,exist_ok=True)
    typed=frame.copy();typed.columns=[n+(':token' if n in ['u','i'] else ':float') for n in typed.columns]
    typed.to_csv(folder/'cleaning.inter',index=False)
    return MCConfig(model=model,dataset='cleaning',config_dict={
        **CONFIG,'TIME_FIELD':'clock','field_separator':',','load_col':None,
        'data_path':str(tmp_path/'data'),'use_gpu':False,'use_tensorboard':False,
        'RATING_RANGE':[1,5],'threshold':None,'neg_sampling':None,
        'metrics':['RMSE'],'valid_metric':'RMSE','cv_protocol':'legacy',
        'eval_args':{'split':{'CV':2},'group_by':'user','order':'RO','mode':'labeled'},
        **options})


def test_dataset_hook_precedes_timestamp_dedup_and_writes_conserved_json(tmp_path,monkeypatch,capsys):
    monkeypatch.chdir(tmp_path);cfg=config_for(tmp_path,examples(),rm_dup_inter='first')
    state=torch.get_rng_state().clone();ds=create_dataset(cfg)
    assert torch.equal(state,torch.get_rng_state())
    assert cfg['deduplicate_interactions'] is True and len(ds)==5
    assert ds.cleaning_statistics['removed_missing_criterion_rows']==1
    s=json.loads(Path(ds.cleaning_statistics_file).read_text());assert s==ds.cleaning_statistics
    assert s['raw']['entry_count']-s['removed_missing_criterion_rows']-s['removed_duplicate_rows']==len(ds)
    assert s['recbole_processing']['removed_rows']==0
    row=ds.inter_feat.loc[ds.inter_feat['clock']==100.]
    assert len(row)==2 and (row['overall']==5.).all()
    assert (ds.inter_feat['taste']==0).sum()==3
    assert 1. not in ds.inter_feat['clock'].tolist()
    # Valid zero remains; criterion NaN was dropped before RecBole imputation.
    assert ds.inter_feat['taste'].isna().sum()==0
    text=capsys.readouterr().out
    assert 'Removed 1 entries because one or more criterion ratings were missing' in text
    assert 'criteria_missing_strategy=drop_interaction; criteria_missing_values=[]' in text
    assert s['missing_criterion_filter']['rows_with_any_zero_criterion']==4
    assert s['missing_criterion_filter']['per_criterion_zero_rows']=={'taste':4,'speed':2}
    assert 'Removed 3 duplicate entries' in text and 'taste: 1' in text
    assert s['missing_policy']['per_field_affected_cells']=={'taste':1,'speed':0}


def test_other_recbole_filters_are_not_counted_as_zero_or_duplicate(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    frame=pd.DataFrame([['a','x',3.,4.,1.],['b','y',3.,4.,5.]],columns=['u','i','taste','speed','overall'])
    ds=create_dataset(config_for(tmp_path,frame,val_interval={'overall':'[3,5]'}))
    s=ds.cleaning_statistics
    assert s['removed_missing_criterion_rows']==s['removed_duplicate_rows']==0
    assert s['final']['entry_count']==2
    assert s['recbole_processing']['removed_rows']==1 and s['dataset_final']['entry_count']==1


def test_cache_identity_cannot_reuse_uncleaned_or_different_cleaning_settings(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    frame=pd.DataFrame([[u,i,3.,4.,5.] for u in ['a','b','c'] for i in range(8)],
                       columns=['u','i','taste','speed','overall'])
    cfg=config_for(tmp_path,frame,threshold={'overall':3},RATING_FIELD='overall')
    init_seed(2024,True);ds=create_dataset(cfg);ds.build()
    current=ds._get_cv_cache_metadata(2,'u');path=ds._get_cv_cache_file(current)
    old=copy.deepcopy(current);old['identity'].pop('data_cleaning')
    assert ds._get_cv_cache_file(old)!=path
    assert ds._load_cached_cv_indices(path,old) is None
    changed=copy.deepcopy(current);changed['identity']['data_cleaning']['deduplicate_interactions']=False
    assert ds._get_cv_cache_file(changed)!=path and ds._load_cached_cv_indices(path,changed) is None
    changed=copy.deepcopy(current);changed['identity']['data_cleaning']['criteria']=['speed','taste']
    assert ds._get_cv_cache_file(changed)!=path
    obsolete=copy.deepcopy(current)
    obsolete['identity']['data_cleaning']['protocol']='criterion-zero-then-first-pair-v1'
    assert ds._get_cv_cache_file(obsolete)!=path
    assert ds._load_cached_cv_indices(path,obsolete) is None
    assert current['format_version']==1 and current['identity']['data_cleaning']==cleaning_identity(cfg)


@pytest.mark.parametrize('value',[None,1,'no'])
def test_dedup_config_rejects_non_boolean_value(value):
    with pytest.raises(ValueError,match='deduplicate_interactions must be a bool'):
        MCConfig(model='OMOMany',dataset='itm',config_dict={'deduplicate_interactions':value})


def test_standard_leaf_dataset_uses_same_cleaning_without_changing_base_label_contract(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    ds=create_dataset(config_for(tmp_path,examples(),'NeuMF'))
    assert isinstance(ds,CleanedDataset) and len(ds)==5
    assert ds.cleaning_statistics['removed_missing_criterion_rows']==1
    assert ds.cleaning_statistics['removed_duplicate_rows']==3
