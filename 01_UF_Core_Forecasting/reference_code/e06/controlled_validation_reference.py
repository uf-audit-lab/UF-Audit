"""E06 retrospective development-only validation-design comparison.

Fixed candidates and common subsequent windows. No calibration/test data,
no changes to the deployed point predictors or gate thresholds.
"""
from __future__ import annotations
import hashlib
import importlib.util
import json
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

BASE=Path(__import__('os').environ.get('E06_WORKSPACE_ROOT', '.')).resolve()
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'e06'
spec=importlib.util.spec_from_file_location('frozen_public_model',BASE/'modeling/src/model_public.py')
model=importlib.util.module_from_spec(spec);spec.loader.exec_module(model)
PLAN={
 'version':'E06_release_1.0','scope':'Retrospective development-only; no public calibration/test and no local October',
 'candidates':['last','mean10','PQ__full_a10','PQ__xgb_d2_n150'],
 'targets':['point30','mean30'],'outer_windows':'Last three existing forward windows in each system, not chosen from E06 errors',
 'public_outer_ranges':[[47,59],[60,72],[73,85]],'local_outer_fold_ids':[3,4,5],
 'public_fixed_prefix':'UF001-UF020 always in inner training; inner validation only UF021+; state proxy thus available before every public inner validation timestamp',
 'local_fixed_prefix':'None: the prior manual P/Q proxy was fixed before this experiment, not learned from the resampled covariates',
 'inner_fraction':.8,'designs':['random_minutes','whole_runs','acquisition_batches_purged','forward_purged'],
 'random_minutes':'Historical reconstruction diagnostic; deliberately permits shared support, never treated as an online-valid deployment split',
 'whole_runs':'Disjoint original observed run IDs; support exposure measured rather than falsely assumed absent',
 'acquisition_batches_purged':'Local real export overlap groups/public source batches; insufficient groups=NA. Purge windows beyond own acquisition span, split runs, and training windows sharing validation support.',
 'forward_purged':'Chronological 80% origin anchor; original run boundaries plus strict grid/physical history-target support purge',
 'eligibility':'Inner estimate only with >=50 fitting origins and >=1 scoreable primary complete run; unavailable estimate explicitly NA and conservative selection last',
 'matched_size':'For estimable methods within outer source/target, keep public prefix and subsample nonprefix train to common minimum with fixed RNG; validation unchanged',
 'objective':'Original complete-active-run-equal MAE on inner heldout samples; all validation coverage explicitly reported',
 'outer_reference':'Each fixed candidate fit once to the same complete allowed past pool, forecast the same subsequent window; inner-selected ID chooses that cached outer forecast',
 'same_fitted_model_reference':'Each inner-fitted candidate additionally forecasts the subsequent window without refitting, to separate same-model evaluation discrepancy from the effect of refitting on the whole past pool',
 'interpretation':'Inner minus subsequent-window error is an empirical estimation discrepancy, not a proof that all differences are caused by leakage. Matching N does not match temporal distribution.',
 'oracle':'Best of four on outer labels is a diagnostic regret reference only, never a final/deployed model selection',
 'seed':20261106,'point_models_and_thresholds_changed':False,'public_test_predictions':0,
}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
def js(p,d):
 Path(p).parent.mkdir(parents=True,exist_ok=True)
 Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf-8')
def log(event,**kw):print(json.dumps({'utc':datetime.now(timezone.utc).isoformat(),'event':event,**kw},ensure_ascii=False,default=str),flush=True)
def merge_intervals(starts,ends):
 pairs=sorted(zip(starts,ends));out=[]
 for a,b in pairs:
  if not out or a>out[-1][1]:out.append([a,b])
  else:out[-1][1]=max(out[-1][1],b)
 return np.asarray(out,dtype=np.int64).reshape(-1,2)
def ns(s):return pd.to_datetime(s).to_numpy(dtype='datetime64[ns]').astype(np.int64)
def exposure(train,val,train_a='history_start',train_b='target_end',val_a='history_start',val_b='target_end'):
 """Exact interval exposure within the same underlying observed clock block."""
 flag=np.zeros(len(val),bool)
 for block,pos in val.groupby('time_block_id',sort=False).indices.items():
  t=train.loc[train.time_block_id.eq(block)]
  if not len(t):continue
  ranges=merge_intervals(ns(t[train_a]),ns(t[train_b]))
  v=val.iloc[pos];a,b=ns(v[val_a]),ns(v[val_b])
  idx=np.searchsorted(ranges[:,0],b,side='right')-1
  good=idx>=0
  flag[np.asarray(pos)[good]]=ranges[idx[good],1]>=a[good]
 return flag
def purge_train_overlap(train,val):
 # Check all recorded-time intervals as a conservative guard at rounded bins
 # shared by adjacent source files as well as within the same clock block.
 if not len(train) or not len(val):return train.copy(),0
 ranges=merge_intervals(ns(val.history_start),ns(val.target_end))
 a,b=ns(train.history_start),ns(train.target_end)
 idx=np.searchsorted(ranges[:,0],b,side='right')-1;hit=np.zeros(len(train),bool);good=idx>=0
 hit[good]=ranges[idx[good],1]>=a[good]
 return train.loc[~hit].copy(),int(hit.sum())

def add_local_acquisitions(df):
 audit=pd.read_csv(BASE/'work/research/data/run_file_audit.csv')
 groups=[]
 for camp,rows in audit.dropna(subset=['first','last']).groupby('campaign',sort=True):
  rows=rows.copy();rows['first']=pd.to_datetime(rows['first']);rows['last']=pd.to_datetime(rows['last'])
  current=[]
  for r in rows.sort_values('first').itertuples():
   if not current or r.first>current[-1]['end']:
    current.append({'campaign':camp,'start':r.first,'end':r.last,'files':[r.pressure_file]})
   else:current[-1]['end']=max(current[-1]['end'],r.last);current[-1]['files'].append(r.pressure_file)
  for k,g in enumerate(current,1):g['acq_group_id']=f'{camp}_ACQ{k:02d}';groups.append(g)
 d=df.copy();d['acq_group_id']='';d['acq_start']=pd.NaT;d['acq_end']=pd.NaT
 for g in groups:
  mask=d.campaign.eq(g['campaign']) & d.timestamp.between(g['start'],g['end'])
  assert not d.loc[mask,'acq_group_id'].ne('').any()
  d.loc[mask,'acq_group_id']=g['acq_group_id'];d.loc[mask,'acq_start']=g['start'];d.loc[mask,'acq_end']=g['end']
 assert d.acq_group_id.ne('').all()
 return d,groups
def local_data():
 d=pd.read_csv(BASE/'work/research/data/origin_manifest.csv.gz',float_precision='round_trip')
 d=d.loc[d.campaign.isin(['A_coagulant','B_carbon'])].copy()
 for c in ['timestamp','history_start','target_end','run_start','run_end']:d[c]=pd.to_datetime(d[c])
 d['complete_run']=~d.run_left_censored & ~d.run_right_censored
 d['time_block_id']=d.block_id
 d['history_oldest_raw_timestamp']=d.history_start
 d['target_raw_timestamp']=d.target_end.where(d.future_available)
 d['point30_scoreable']=d.future_available & np.isfinite(d.point30)
 d['mean30_scoreable']=d.future_available & np.isfinite(d.mean30)
 d,groups=add_local_acquisitions(d)
 d['fixed_prefix']=False
 return d,groups
def public_data():
 d=model.load_features('train')
 b=pd.read_csv(BASE/'data_processing/data/public_batches.csv')
 starts=pd.to_datetime(b.set_index('batch_id').raw_first_time);ends=pd.to_datetime(b.set_index('batch_id').raw_last_time)
 d['acq_group_id']=d.batch_id;d['acq_start']=d.batch_id.map(starts);d['acq_end']=d.batch_id.map(ends)
 d['fixed_prefix']=d.batch_id.str[2:].astype(int).le(20)
 return d
def outer_windows(source,data):
 if source=='public':
  for k,(lo,hi) in enumerate(PLAN['public_outer_ranges'],1):
   tr,va,purge=model.forward_split(data,lo,hi)
   yield k,tr,va,{'source_window':f'UF{lo:03d}-UF{hi:03d}',**purge}
 else:
  cfg=json.loads((BASE/'work/research/config.json').read_text(encoding='utf-8'))
  for k,fold in enumerate(PLAN['local_outer_fold_ids'],1):
   start,end=map(pd.Timestamp,cfg['folds'][fold-1])
   va=data.loc[data.run_start.ge(start)&data.run_end.lt(end)&data.history_start.ge(start)&data.target_end.lt(end)].copy()
   cut=va.history_start.min()
   tr=data.loc[data.run_end.lt(start)&data.target_end.lt(cut)].copy()
   yield k,tr,va,{'source_window':f'original_fold_{fold}','start':str(start),'end':str(end)}
def own_acquisition_support(d):
 return d.history_oldest_raw_timestamp.ge(d.acq_start)&d.target_raw_timestamp.le(d.acq_end)
def inner_designs(pool,seed):
 prefix=pool.loc[pool.fixed_prefix].copy();res=pool.loc[~pool.fixed_prefix].copy().sort_values(['timestamp','sample_id'])
 rng=np.random.default_rng(seed);out={}
 def keep(name,tr,va,note):
  out[name]={'train':tr.reset_index(drop=True),'val':va.reset_index(drop=True),'note':note}
 if len(res)<2:
  for name in PLAN['designs']:keep(name,prefix,res.iloc[:0],{'unavailable':'no resampling records after fixed prefix'})
  return out
 order=rng.permutation(len(res));n=max(1,min(len(res)-1,int(.8*len(res))))
 keep('random_minutes',pd.concat([prefix,res.iloc[order[:n]]]),res.iloc[order[n:]],{'diagnostic_noncausal':True})
 for col,name in [('run_id','whole_runs'),('acq_group_id','acquisition_batches_purged')]:
  groups=res[col].drop_duplicates().to_numpy();n=max(1,min(len(groups)-1,int(.8*len(groups))))
  if len(groups)<2:
   keep(name,prefix,res.iloc[:0],{'unavailable':'fewer than two resampling groups'});continue
  order=rng.permutation(len(groups));selected=set(groups[order[:n]])
  tr=pd.concat([prefix,res.loc[res[col].isin(selected)]]);va=res.loc[~res[col].isin(selected)].copy();note={'groups':len(groups)}
  if name=='acquisition_batches_purged':
   nt,nv=len(tr),len(va);tr=tr.loc[own_acquisition_support(tr)];va=va.loc[own_acquisition_support(va)]
   note['own_batch_support_rows_removed']=nt+nv-len(tr)-len(va)
   cross=set(tr.run_id)&set(va.run_id);tr=tr.loc[~tr.run_id.isin(cross)];va=va.loc[~va.run_id.isin(cross)]
   note['runs_crossing_assignment_removed']=len(cross)
   tr,purged=purge_train_overlap(tr,va);note['shared_support_training_rows_removed']=purged
  keep(name,tr,va,note)
 cut=res.timestamp.iloc[min(len(res)-1,max(1,int(.8*len(res))))]
 tr=pd.concat([prefix,res.loc[res.run_end.lt(cut)&res.target_end.lt(cut)]])
 va=res.loc[res.run_start.ge(cut)&res.history_start.ge(cut)].copy()
 tr,purged=purge_train_overlap(tr,va)
 if len(va):
  safe=tr.target_end.lt(va.history_start.min())&tr.target_raw_timestamp.lt(va.history_oldest_raw_timestamp.min())
  purged+=int((~safe).sum());tr=tr.loc[safe]
 keep('forward_purged',tr,va,{'cut':str(cut),'purged_training':purged})
 return out
def estimate(df,target,pred):return model.score(df,target,pred,'PQ')
def train_predict(train,val,target,name,extra=None):
 desc=next(d for d in model.descriptors() if d['id']==name)
 item=model.fit(desc,train,target,support_fs='PQ')
 pred=model.predict(item,val,target)
 return pred if extra is None else (pred,model.predict(item,extra,target))
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 js(OUT/'experiment_plan.json',{**PLAN,'code_sha256':sha(__file__),'model_code_sha256':sha(BASE/'modeling/src/model_public.py'),
                              'model_protocol_sha256':sha(BASE/'modeling/protocol.json')})
 local,groups=local_data();public=public_data();js(OUT/'local_acquisition_overlap_groups.json',groups)
 estimates=[];outer_scores=[];candidate_rows=[];manifests=[];selection_predictions=[]
 for source,data in [('local',local),('public',public)]:
  for window,tr0,va0,meta in outer_windows(source,data):
   for target in PLAN['targets']:
    pool=tr0.loc[tr0.current_active & tr0[target+'_scoreable'] & model.available(tr0,'PQ')].copy().reset_index(drop=True)
    future=va0.copy().reset_index(drop=True)
    assert pool.target_end.max()<future.history_start.min()
    assert pool.target_raw_timestamp.max()<future.history_oldest_raw_timestamp.min()
    predictions={name:train_predict(pool,future,target,name) for name in PLAN['candidates']}
    future_metric={name:estimate(future,target,p) for name,p in predictions.items()}
    for name,met in future_metric.items():outer_scores.append({'source':source,'window':window,'target':target,'model':name,**meta,**met})
    log('outer_reference_fitted',source=source,window=window,target=target,train_n=len(pool),future_n=len(future))
    designs=inner_designs(pool,PLAN['seed']+window+(100 if source=='public' else 0))
    estimable={}
    for name,item in designs.items():
     a,v=item['train'],item['val'];primary=v.loc[v.complete_run]
     estimable[name]=len(a)>=50 and len(primary)>0 and primary.run_id.nunique()>0
    valid=[name for name in designs if estimable[name]]
    nonprefix_min=min((int((~designs[name]['train'].fixed_prefix).sum()) for name in valid),default=0)
    for method,item in designs.items():
     for scale in ['natural','matched_n']:
      tr,va=item['train'].copy(),item['val'].copy()
      if scale=='matched_n' and estimable[method]:
       fixed=tr.loc[tr.fixed_prefix];other=tr.loc[~tr.fixed_prefix]
       rng=np.random.default_rng(PLAN['seed']+window+41+(100 if source=='public' else 0))
       take=rng.choice(len(other),size=nonprefix_min,replace=False)
       tr=pd.concat([fixed,other.iloc[take]],ignore_index=True)
      is_ok=estimable[method] and len(tr)>=50
      overlap=exposure(tr,va) if len(va) else np.empty(0,bool)
      label_exposure=exposure(tr,va,'history_start','timestamp','target_end','target_end') if len(va) else np.empty(0,bool)
      row={'source':source,'window':window,'target':target,'design':method,'scale':scale,'estimable':is_ok,
           'fit_n':len(tr),'fit_runs':tr.run_id.nunique(),'fixed_prefix_n':int(tr.fixed_prefix.sum()),
           'validation_n':len(va),'validation_primary_n':int(va.complete_run.sum()),'validation_primary_runs':va.loc[va.complete_run,'run_id'].nunique(),
           'validation_raw_support_exposure_fraction':float(overlap.mean()) if len(overlap) else None,
           'target_point_in_training_history_fraction':float(label_exposure.mean()) if len(label_exposure) else None,
           'fraction_training_labels_not_yet_available_at_val_anchor':float(va.timestamp.le(tr.target_end.max()).mean()) if len(va) else None,
           'train_start':str(tr.history_start.min()),'train_target_end':str(tr.target_end.max()),'val_start':str(va.history_start.min()),
           'split_details':json.dumps(item['note'],ensure_ascii=False),**meta}
      inner={};same_fit_future={}
      if is_ok:
       for name in PLAN['candidates']:
        pred,extra=train_predict(tr,va,target,name,extra=future);s=estimate(va,target,pred);inner[name]=s['segment_mae']
        same_fit_future[name]=estimate(future,target,extra)['segment_mae']
        candidate_rows.append({**row,'candidate':name,**s,'same_inner_fitted_model_subsequent_mae':same_fit_future[name]})
       chosen=min(PLAN['candidates'],key=lambda name:(inner[name],PLAN['candidates'].index(name)))
      else:chosen='last'
      actual=future_metric[chosen]['segment_mae']
      finite=[s['segment_mae'] for s in future_metric.values() if s['segment_mae'] is not None]
      best=min(finite) if finite else None
      row.update({'selected':chosen,'inner_estimated_mae':inner.get(chosen),
                  'subsequent_mae':actual,'estimation_discrepancy':inner[chosen]-actual if is_ok and actual is not None else None,
                  'same_fit_subsequent_mae':same_fit_future.get(chosen),
                  'same_fit_estimation_discrepancy':inner[chosen]-same_fit_future[chosen] if is_ok and same_fit_future[chosen] is not None else None,
                  'refit_future_error_change':actual-same_fit_future[chosen] if is_ok and actual is not None and same_fit_future[chosen] is not None else None,
                  'oracle_four_candidate_mae_DIAGNOSTIC':best,'selection_regret_DIAGNOSTIC':actual-best if actual is not None and best is not None else None,
                  'selection_status':'estimated_on_inner_complete_runs' if is_ok else 'unestimable_conservative_last'})
      estimates.append(row)
      if method in ['acquisition_batches_purged','forward_purged'] and is_ok:
       assert not overlap.any(),(source,window,target,method)
       assert not set(tr.run_id)&set(va.run_id)
      manifests.append({**row,'training_ids_sha256':hashlib.sha256('\n'.join(sorted(tr.sample_id)).encode()).hexdigest(),
                        'validation_ids_sha256':hashlib.sha256('\n'.join(sorted(va.sample_id)).encode()).hexdigest()})
      selected=future[['sample_id','run_id','timestamp','current_active','complete_run',target,target+'_scoreable']].copy()
      selected['prediction']=predictions[chosen];selected['source']=source;selected['window']=window;selected['target_name']=target
      selected['design']=method;selected['scale']=scale;selected['model']=chosen
      selection_predictions.append(selected)
    pd.DataFrame(estimates).to_csv(OUT/'validation_design_results.csv',index=False,encoding='utf-8-sig')
    log('nested_comparison_complete',source=source,window=window,target=target)
 pd.DataFrame(candidate_rows).to_csv(OUT/'inner_candidate_scores.csv',index=False,encoding='utf-8-sig')
 pd.DataFrame(outer_scores).to_csv(OUT/'common_subsequent_candidate_scores.csv',index=False,encoding='utf-8-sig')
 pd.concat(selection_predictions,ignore_index=True).to_csv(OUT/'selected_subsequent_predictions.csv.gz',index=False,encoding='utf-8-sig')
 js(OUT/'split_receipts.json',manifests)
 js(OUT/'completed.json',{'plan_sha256':sha(OUT/'experiment_plan.json'),'rows':len(estimates),'outer_candidate_rows':len(outer_scores),
    'public_test_predictions':0,'calibration_used':False,'deployed_models_or_thresholds_changed':False,
    'note':'Retrospective pseudo-futures; natural/matched comparisons do not isolate every distribution or chronology factor.'})
 log('completed',comparisons=len(estimates),public_test_predictions=0)


# Archival safety: executing this reference copy must not fit or overwrite outputs.
if __name__ == '__main__':
    raise SystemExit('Reference source only. Use run.py e06-audit or e06-reconstruct-splits.')
