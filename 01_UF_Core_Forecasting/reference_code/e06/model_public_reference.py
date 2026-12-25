"""Training/calibration only; public test predictions are deliberately unavailable.

Explicit feature names, chronological batches, prequential gate labels and fixed
data hashes. State proxies are descriptive signal strata, not verified events.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

BASE = Path(__import__('os').environ.get('E06_WORKSPACE_ROOT', '.')).resolve()
ROOT = Path(__file__).resolve().parents[1]
DATA = BASE/'data_processing/data'
ALWAYS = 'always_baseline'
PP = {
    'version':'UF_model_1.0','date':'2026-11-06',
    'scope':'M01-M04 only; no public test prediction or model-error calculation; M05 joint analysis lock remains pending',
    'targets':['point30','mean30'],'primary_target':'point30',
    'public_train_batches':85,'warmup_batches':20,
    'validation_batch_ranges':[[21,33],[34,46],[47,59],[60,72],[73,85]],
    'forward_support_purge':'Within each forward fold, exclude training label windows whose grid target_end >= earliest validation history_start or physical target >= earliest validation historical observation; preserve validation origins and source batches',
    'state_proxy':'Both P and Q above separate 256-bin Otsu cuts from known minute values in UF001-UF020 only; cuts fixed across later folds',
    'state_unknown':'Nonfinite PQ or ambiguous clock; never interpreted as known inactive. Runs adjacent to unknown/block boundaries are censored.',
    'state_interpretation':'High-P/high-Q signal proxy, not verified filtration/backwash. P-only is predictor-feature-only, not a Q-free deployment.',
    'origin_scope':'Common past-PQ-complete candidates; training and primary scoring use currently active proxy. All base validation/calibration candidates receive predictions; gate outside proxy always uses the selected simple rule.',
    'future':'Future inactive/unknown and tail retained; complete observed runs define the primary estimand, with all observed runs/points reported separately',
    'feature_templates':{'P':21,'PQ':42,'PQT':63},
    'temperature_admission':'Warmup historical coverage >=95% and >=20 distinct valid current T values; 0<T<50; auxiliary only',
    'feature_windows':'Lags 0,1,2,5,10,20,30; mean/median/population-std/min/max/OLS-slope over 10,30 including t; delta1/delta10',
    'historical':['last','mean10','mean30','trend10','trend30'],
    'ridge_alpha':[0.1,10.0,1000.0],'ridge_information':['lag_only','all_causal_features'],
    'xgb_depth':[2,3],'xgb_estimators':[150,400],'learning_rate':0.03,'min_child_weight':10,'reg_lambda':10,
    'selection':'Pooled OOF complete-run-equal MAE across disjoint forward validation runs; weighted fold MAE by complete-run counts; fold-equal is prespecified sensitivity only; ties by stable candidate ID',
    'evaluation_arms':'All candidates eligible for an information arm use that arm\'s same available training/scoring support; cache equivalent fits rather than changing fit budgets',
    'empty_primary_fold':'No primary score; omit that fold equally for all comparable candidates; if no valid previous fold use predeclared last and depth2/150 defaults',
    'weights':'Each observed active run equal total weight, normalized to mean 1; fit data only',
    'scaling':'StandardScaler fit inside training-only Ridge/Logit pipelines; model loss uses run weights, as in local release',
    'gate':'L2 logistic C=1, tol=1e-4, max_iter=2000, solver=newton-cholesky; same exact feature list as corresponding full Ridge and XGB; numerical solver repair logged before calibration',
    'gate_labels':'OOF abs(ML error)<abs(simple error); fold1 fixed depth2/150 vs last; later folds choose specs only from earlier fold scores; ties label simple',
    'gate_interpretation':'Uncalibrated selection score for growing-training prequential strategy; not a reliable probability for final static models',
    'thresholds':[0.5,0.6,0.7,0.8,0.9,ALWAYS],
    'threshold_choice':'28 calibration batches only, complete-active-run-equal MAE; ties <=1e-12 prefer always baseline then larger cutoff',
    'final_fit':'Selected point predictors on all allowed training85; gates on training-only OOF labels; neither refit on calibration28',
    'matched_controls':'P at chosen PQ XGB spec and PQ at chosen PQT XGB spec, same scope/support; feature availability common-support checks',
    'local':'Reuse immutable release models/results, October already known; no relabelling as new holdout',
    'random_seed':20261104,'threads':2,
}

def now(): return datetime.now(timezone.utc).isoformat()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for x in iter(lambda:f.read(4*1024*1024),b''):h.update(x)
    return h.hexdigest()
def js(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf-8')
def log(event,**fields):
    d={'utc':now(),'event':event,**fields};print(json.dumps(d,ensure_ascii=False,default=str),flush=True)
    (ROOT/'results').mkdir(parents=True,exist_ok=True)
    with (ROOT/'results/run_log.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(d,ensure_ascii=False,default=str)+'\n')
def csv(frame,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    frame.to_csv(path,index=False,encoding='utf-8-sig',compression='infer')
def read_allowed(path,columns=None):
    pieces=[]
    for c in pd.read_csv(path,usecols=columns,chunksize=100000,float_precision='round_trip'):
        z=c.loc[c.partition.isin(['train','calibration'])].copy()
        if len(z):pieces.append(z)
    d=pd.concat(pieces,ignore_index=True)
    for c in ['timestamp','raw_timestamp','history_start','target_end','history_oldest_raw_timestamp','target_raw_timestamp']:
        if c in d:d[c]=pd.to_datetime(d[c],format='mixed')
    assert not d.partition.eq('test').any()
    return d
def columns(fs,lag_only=False):
    pre={'P':['p'],'PQ':['p','q'],'PQT':['p','q','temp']}[fs]
    suf=[f'lag{k}' for k in [0,1,2,5,10,20,30]]
    if not lag_only:
        suf += [f'{s}{w}' for w in [10,30] for s in ['mean','median','std','min','max','slope']]
        suf += ['delta1','delta10']
    return [f'{p}_{s}' for p in pre for s in suf]
def otsu(values,bins=256):
    a=np.asarray(values,float);a=a[np.isfinite(a)]
    if len(a)<2 or a.min()==a.max():raise ValueError('State proxy cannot be separated from constant warmup signal')
    hist,edges=np.histogram(a,bins=bins);centers=(edges[:-1]+edges[1:])/2
    p=hist/hist.sum();weight=np.cumsum(p);mean=np.cumsum(p*centers);overall=mean[-1]
    valid=(weight>0)&(weight<1)
    objective=np.full(len(weight),-np.inf)
    objective[valid]=(overall*weight[valid]-mean[valid])**2/(weight[valid]*(1-weight[valid]))
    k=int(np.argmax(objective))
    return {'threshold':float(edges[k+1]),'bins':bins,'tie_rule':'first maximizing split boundary',
            'warmup_n':len(a),'low_n':int((a<=edges[k+1]).sum()),'high_n':int((a>edges[k+1]).sum()),
            'between_class_variance':float(objective[k])}

def enrich_and_features(minute,cuts):
    frames=[]
    for block,g in minute.groupby('time_block_id',sort=False):
        g=g.sort_values('timestamp').reset_index(drop=True).copy();n=len(g)
        known=g.clock_valid & np.isfinite(g.pressure) & np.isfinite(g.flow)
        active=g.pressure.gt(cuts['pressure']['threshold']) & g.flow.gt(cuts['flow']['threshold'])
        state=np.where(known,np.where(active,1,0),-1)
        g['signal_state']=state;g['current_active']=state==1
        change=np.r_[True,state[1:]!=state[:-1]]
        run_number=np.cumsum(change)
        g['run_id']=[f'{block}_R{k:04d}' for k in run_number]
        starts=np.flatnonzero(change);ends=np.r_[starts[1:]-1,n-1]
        left={};right={};startmap={};endmap={}
        for start,end in zip(starts,ends):
            rid=g.run_id.iloc[start]
            left[rid]=bool(start==0 or state[start-1]<0)
            right[rid]=bool(end==n-1 or state[end+1]<0)
            startmap[rid]=g.timestamp.iloc[start];endmap[rid]=g.timestamp.iloc[end]
        g['run_start']=g.run_id.map(startmap);g['run_end']=g.run_id.map(endmap)
        g['run_left_censored']=g.run_id.map(left);g['run_right_censored']=g.run_id.map(right)
        g['elapsed_minutes']=(g.timestamp-g.run_start).dt.total_seconds()/60
        for col,pre in [('pressure','p'),('flow','q'),('temperature','temp')]:
            s=g[col].where(np.isfinite(g[col]))
            if col=='temperature':s=s.where(g.temperature_valid)
            for lag in [0,1,2,5,10,20,30]:g[f'{pre}_lag{lag}']=s.shift(lag)
            for w in [10,30]:
                r=s.rolling(w,min_periods=w)
                for stat in ['mean','median','std','min','max']:
                    g[f'{pre}_{stat}{w}']=r.std(ddof=0) if stat=='std' else getattr(r,stat)()
                weights=np.arange(w,dtype=float)-(w-1)/2
                slope=np.full(n,np.nan)
                if n>=w:slope[w-1:]=np.correlate(s.to_numpy(float),weights,mode='valid')/(weights@weights)
                g[f'{pre}_slope{w}']=slope
            g[f'{pre}_delta1']=s.diff(1);g[f'{pre}_delta10']=s.diff(10)
        # Retrospective descriptors only, never included in the feature registry.
        g['future_inactive_DIAGNOSTIC']=pd.Series(state==0).astype(int).rolling(30,min_periods=30).sum().shift(-30).gt(0)
        g['future_unknown_DIAGNOSTIC']=pd.Series(state<0).astype(int).rolling(30,min_periods=30).sum().shift(-30).gt(0)
        frames.append(g)
    return pd.concat(frames,ignore_index=True)

def forward_split(train,lo,hi):
    original=train.loc[train.batch_id.str[2:].astype(int)<lo]
    va=train.loc[train.batch_id.str[2:].astype(int).between(lo,hi)].copy().reset_index(drop=True)
    grid_cut=va.history_start.min();raw_cut=va.history_oldest_raw_timestamp.min()
    safe=original.target_end.lt(grid_cut) & original.target_raw_timestamp.lt(raw_cut)
    # This is a training-label availability/support purge, not a rule for
    # cancelling any forecast origin. Incomplete training labels cannot be fit.
    tr=original.loc[safe].copy()
    purge={'purged_scoreable_point_origins':int((original.point30_scoreable & ~safe).sum()),
           'purged_scoreable_mean_origins':int((original.mean30_scoreable & ~safe).sum()),
           'validation_history_grid_min':str(grid_cut),'validation_history_raw_min':str(raw_cut)}
    return tr,va,purge

def prepare():
    if (ROOT/'results/development_scores.csv').exists():raise RuntimeError('Cannot redefine preparation after model results; make an explicit new version')
    js(ROOT/'protocol.json',PP)
    lock=json.loads((DATA/'data_partition_lock.json').read_text(encoding='utf-8'))
    for file,key in [('public_minute.csv.gz','minute_sha256'),('public_origins.csv.gz','origins_sha256'),('model_input_contract.json','model_input_contract_sha256')]:
        assert sha(DATA/file)==lock[key]
    minute=read_allowed(DATA/'public_minute.csv.gz',columns=['batch_id','time_block_id','epoch_id','partition','timestamp','raw_timestamp','pressure','flow','temperature','temperature_valid','clock_valid','pq_finite'])
    warm=minute.loc[(minute.partition=='train') & minute.batch_id.str[2:].astype(int).le(20) & minute.clock_valid & minute.pq_finite]
    cuts={c:otsu(warm[c]) for c in ['pressure','flow']}
    cuts.update({'fit_batches':'UF001-UF020','fit_minutes':len(warm),'fit_last_observation':warm.raw_timestamp.max(),
                 'interpretation':PP['state_interpretation'],'source':'signal values only; no targets/prediction errors'})
    js(ROOT/'data/state_proxy_locked.json',cuts)
    log('warmup_state_fixed',pressure=cuts['pressure']['threshold'],flow=cuts['flow']['threshold'],minutes=len(warm))
    augmented=enrich_and_features(minute,cuts)
    origins=read_allowed(DATA/'public_origins.csv.gz')
    extra=['current_active','signal_state','run_id','run_start','run_end','run_left_censored','run_right_censored','elapsed_minutes',
           'future_inactive_DIAGNOSTIC','future_unknown_DIAGNOSTIC']+columns('PQT')
    z=origins.merge(augmented[['time_block_id','timestamp']+extra],on=['time_block_id','timestamp'],how='left',validate='one_to_one')
    assert len(z)==len(origins) and z.current_active.notna().all()
    assert np.isfinite(z[columns('PQ')].to_numpy()).all()
    assert not z.partition.eq('test').any()
    z['complete_run']=~z.run_left_censored & ~z.run_right_censored
    z['phase']=pd.cut(z.elapsed_minutes,[-1,30,120,np.inf],labels=['early_0_30','middle_31_120','late_gt120']).astype(str)
    w=z.loc[z.batch_id.str[2:].astype(int).le(20)]
    tcov=float(np.isfinite(w[columns('PQT')].to_numpy()).all(axis=1).mean())
    unique=int(w.temperature.loc[w.temperature_valid].nunique())
    fs=['P','PQ']+(['PQT'] if tcov>=.95 and unique>=20 else [])
    registry={s:{'full':columns(s),'lag_only':columns(s,True)} for s in fs}
    js(ROOT/'data/feature_registry.json',{'feature_sets':registry,'temperature_warmup_history_coverage':tcov,'temperature_warmup_distinct':unique,
               'no_automatic_dataframe_features':True,'raw_inputs':['pressure','flow','temperature'],
               'future_diagnostic_and_metadata_excluded':True})
    train=z[z.partition=='train'].copy();cal=z[z.partition=='calibration'].copy()
    csv(train,ROOT/'data/train_features.csv.gz');csv(cal,ROOT/'data/calibration_features.csv.gz')
    run_summary=augmented.groupby(['partition','run_id'],as_index=False).agg(
        signal_state=('signal_state','first'),minutes=('timestamp','size'),left=('run_left_censored','first'),right=('run_right_censored','first'))
    csv(run_summary,ROOT/'data/signal_run_registry.csv')
    coverage=[]
    for part,g in z.groupby('partition',sort=False):
        a=g[g.current_active]
        for target in PP['targets']:
            valid=a[target+'_scoreable'];p=a.loc[valid & a.complete_run]
            coverage.append({'partition':part,'target':target,'base_origins':len(g),'active_origins':len(a),'active_scoreable':int(valid.sum()),
                             'primary_origins':len(p),'primary_complete_runs':p.run_id.nunique(),'all_active_runs':a.run_id.nunique(),
                             'active_unscoreable_origins':int((~valid).sum())})
    csv(pd.DataFrame(coverage),ROOT/'results/coverage.csv')
    folds=[]
    for i,(lo,hi) in enumerate(PP['validation_batch_ranges'],1):
        tr,va,purge=forward_split(train,lo,hi)
        assert not set(tr.batch_id)&set(va.batch_id)
        assert not set(tr.run_id)&set(va.run_id)
        for target in PP['targets']:
            tt=tr[tr[target+'_scoreable']];vv=va[va[target+'_scoreable']]
            assert tt.target_end.max()<vv.history_start.min()
            assert tt.target_raw_timestamp.max()<vv.history_oldest_raw_timestamp.min()
        active=va[va.current_active & va.point30_scoreable]
        folds.append({'fold':i,'train_batch_max':lo-1,'validation_batch_min':lo,'validation_batch_max':hi,
                      'train_base_rows':len(tr),'validation_base_rows':len(va),
                      'active_point_scoreable':len(active),'primary_complete_runs':active.loc[active.complete_run,'run_id'].nunique(),
                      'train_target_max':tr.loc[tr.point30_scoreable,'target_end'].max(),'val_history_min':va.history_start.min(),
                      'shared_batches':0,'shared_runs':0,**purge})
    csv(pd.DataFrame(folds),ROOT/'data/forward_folds.csv')
    js(ROOT/'data/preparation_lock.json',{'created_utc':now(),'protocol_sha256':sha(ROOT/'protocol.json'),'script_sha256':sha(__file__),
       'data_partition_lock_sha256':sha(DATA/'data_partition_lock.json'),'state_sha256':sha(ROOT/'data/state_proxy_locked.json'),
       'feature_registry_sha256':sha(ROOT/'data/feature_registry.json'),'train_sha256':sha(ROOT/'data/train_features.csv.gz'),
       'calibration_sha256':sha(ROOT/'data/calibration_features.csv.gz'),'feature_sets':fs,
       'test_rows_in_modeling_tables':0,'model_fits':0,'public_test_predictions':0})
    log('prepared',coverage=coverage,folds=folds,feature_sets=fs)

def load_features(part):
    if part not in ['train','calibration']:raise ValueError('Test access is not implemented at this stage')
    path=ROOT/'data'/('train_features.csv.gz' if part=='train' else 'calibration_features.csv.gz')
    d=pd.read_csv(path,float_precision='round_trip')
    for col in ['timestamp','raw_timestamp','history_start','target_end','history_oldest_raw_timestamp','target_raw_timestamp','run_start','run_end']:
        d[col]=pd.to_datetime(d[col],format='mixed')
    assert d.partition.eq(part).all()
    return d
def registry():return json.loads((ROOT/'data/feature_registry.json').read_text(encoding='utf-8'))['feature_sets']
def descriptors():
    out=[{'id':k,'family':'historical','fs':'P','params':{}} for k in PP['historical']]
    for fs in registry():
        for fam in ['ar','full']:
            for alpha in PP['ridge_alpha']:out.append({'id':f'{fs}__{fam}_a{alpha:g}','family':fam,'fs':fs,'params':{'alpha':alpha}})
        for depth in PP['xgb_depth']:
            for trees in PP['xgb_estimators']:out.append({'id':f'{fs}__xgb_d{depth}_n{trees}','family':'xgb','fs':fs,'params':{'max_depth':depth,'n_estimators':trees}})
    return out
def weights(df):
    if not len(df):return np.empty(0,dtype=float)
    sizes=df.groupby('run_id').run_id.transform('size').to_numpy(float)
    w=len(df)/(df.run_id.nunique()*sizes)
    assert np.isclose(w.mean(),1)
    return w
def available(df,fs):return np.isfinite(df[columns(fs)].to_numpy(float)).all(axis=1)
def historical(df,name,target):
    if name=='last':return df.p_lag0.to_numpy(float)
    if name in ['mean10','mean30']:return df['p_'+name].to_numpy(float)
    w=int(name[5:]);at_t=df[f'p_mean{w}']+df[f'p_slope{w}']*((w-1)/2)
    return (at_t+df[f'p_slope{w}']*(30 if target=='point30' else 15.5)).to_numpy(float)
def fit(desc,df,target,support_fs=None):
    support_fs=support_fs or desc['fs']
    keep=df.current_active & df[target+'_scoreable'] & available(df,desc['fs']) & available(df,support_fs)
    tr=df.loc[keep]
    if not len(tr):raise ValueError('No eligible training data')
    cols=[] if desc['family']=='historical' else columns(desc['fs'],desc['family']=='ar')
    model=None
    if desc['family'] in ['ar','full']:
        model=Pipeline([('scale',StandardScaler()),('model',Ridge(alpha=desc['params']['alpha']))])
        model.fit(tr[cols].to_numpy(float),tr[target].to_numpy(float),model__sample_weight=weights(tr))
    elif desc['family']=='xgb':
        model=XGBRegressor(**desc['params'],learning_rate=PP['learning_rate'],min_child_weight=PP['min_child_weight'],reg_lambda=PP['reg_lambda'],
                           subsample=1,colsample_bytree=1,objective='reg:squarederror',tree_method='hist',random_state=PP['random_seed'],n_jobs=PP['threads'])
        model.fit(tr[cols].to_numpy(float),tr[target].to_numpy(float),sample_weight=weights(tr))
    return {'descriptor':desc,'columns':cols,'model':model,'training_n':len(tr),'training_runs':tr.run_id.nunique(),
            'training_target_max':str(tr.target_end.max()),'sample_weight_mean':float(weights(tr).mean()),'target':target,'support_feature_set':support_fs}
def predict(item,df,target,fallback=None):
    desc=item['descriptor'];ok=available(df,desc['fs'])
    # pandas 3 copy-on-write can expose a read-only numpy view. Predictions must
    # never mutate that view (or the original pressure feature) in place.
    out=historical(df,'last',target).copy() if fallback is None else np.asarray(fallback,float).copy()
    if desc['family']=='historical':return historical(df,desc['id'],target)
    out[ok]=item['model'].predict(df.loc[ok,item['columns']].to_numpy(float)).astype(float)
    assert np.isfinite(out).all()
    return out
def score(df,target,pred,fs='P'):
    pred=np.asarray(pred,float)
    assert len(pred)==len(df) and np.isfinite(pred).all()
    support=df[target+'_scoreable'].to_numpy(bool)&available(df,fs)
    mask=support & df.current_active.to_numpy(bool)
    d=df.loc[mask];y=d[target].to_numpy(float);err=y-pred[mask]
    primary=d.complete_run.to_numpy(bool)
    allgroup=pd.DataFrame({'run':d.run_id.to_numpy(),'abs':np.abs(err),'sq':err**2}).groupby('run').mean()
    prgroup=pd.DataFrame({'run':d.run_id.to_numpy()[primary],'abs':np.abs(err)[primary],'sq':(err**2)[primary]}).groupby('run').mean()
    baseerr=df.loc[support,target].to_numpy(float)-pred[support]
    return {'segment_mae':float(prgroup['abs'].mean()) if len(prgroup) else None,
            'segment_rmse':float(np.sqrt(prgroup['sq'].mean())) if len(prgroup) else None,
            'all_active_segment_mae':float(allgroup['abs'].mean()) if len(allgroup) else None,
            'active_point_mae':float(np.abs(err).mean()) if len(err) else None,
            'all_base_point_mae':float(np.abs(baseerr).mean()) if len(baseerr) else None,
            'active_scoreable_n':len(d),'primary_n':int(primary.sum()),'complete_runs':len(prgroup),'all_active_runs':len(allgroup)}
def allowed(fs,kind):
    lower={'P':['P'],'PQ':['P','PQ'],'PQT':['P','PQ','PQT']}[fs]
    return [d['id'] for d in descriptors() if (d['family']=='xgb' and d['fs']==fs if kind=='xgb' else d['family']!='xgb' and d['fs'] in lower)]
def choose(scores,target,fs,kind):
    part=scores.loc[(scores.target==target)&scores.feature_set.eq(fs)&scores.model.isin(allowed(fs,kind))].copy() if len(scores) else pd.DataFrame()
    if not len(part) or part.segment_mae.notna().sum()==0:
        return f'{fs}__xgb_d2_n150' if kind=='xgb' else 'last'
    part=part.loc[part.segment_mae.notna() & part.complete_runs.gt(0)].copy()
    part['run_error_sum']=part.segment_mae*part.complete_runs
    agg=part.groupby('model').agg(run_error_sum=('run_error_sum','sum'),runs=('complete_runs','sum'))
    ranked=(agg.run_error_sum/agg.runs).dropna().sort_values(kind='stable')
    best=ranked.min();ties=sorted(ranked[ranked==best].index)
    return ties[0]
def verify_preparation():
    lock=json.loads((ROOT/'data/preparation_lock.json').read_text(encoding='utf-8'))
    assert lock['script_sha256']==sha(__file__)
    assert lock['protocol_sha256']==sha(ROOT/'protocol.json')
    assert lock['data_partition_lock_sha256']==sha(DATA/'data_partition_lock.json')
    assert lock['state_sha256']==sha(ROOT/'data/state_proxy_locked.json')
    assert lock['feature_registry_sha256']==sha(ROOT/'data/feature_registry.json')
    for file,key in [('train_features.csv.gz','train_sha256'),('calibration_features.csv.gz','calibration_sha256')]:assert sha(ROOT/'data'/file)==lock[key]
    return lock

def develop():
    lock=verify_preparation();train=load_features('train');fslist=list(registry())
    if (ROOT/'results/predictor_selection_locked.json').exists():raise RuntimeError('Development already completed; do not silently reselect')
    descs=descriptors();desc_index={d['id']:d for d in descs}
    scores=[];wide={t:[] for t in PP['targets']};oof_rows={}
    for fold,(lo,hi) in enumerate(PP['validation_batch_ranges'],1):
        tr,va,purge=forward_split(train,lo,hi)
        for target in PP['targets']:
            tt=tr[tr[target+'_scoreable']];vv=va[va[target+'_scoreable']]
            assert tt.target_end.max()<vv.history_start.min()
            assert tt.target_raw_timestamp.max()<vv.history_oldest_raw_timestamp.min()
        previous=pd.DataFrame(scores)
        picks={(target,fs):{'ml':choose(previous,target,fs,'xgb'),'base':choose(previous,target,fs,'simple')} for target in PP['targets'] for fs in fslist}
        for target in PP['targets']:
            preds={};fit_cache={};prediction_cache={}
            for arm in fslist:
                arm_candidates=set(allowed(arm,'simple')+allowed(arm,'xgb'))
                support_digest=hashlib.sha256(np.packbits(available(tr,arm)).tobytes()).hexdigest()
                for d in descs:
                    if d['id'] not in arm_candidates:continue
                    key=(d['id'],support_digest)
                    if key not in fit_cache:
                        fit_cache[key]=fit(d,tr,target,support_fs=arm)
                        prediction_cache[key]=predict(fit_cache[key],va,target)
                        if len(fit_cache)%10==0:log('forward_fitting',fold=fold,target=target,unique_candidates_fit=len(fit_cache))
                    item=fit_cache[key];pred=prediction_cache[key];preds[(arm,d['id'])]=pred
                    metric=score(va,target,pred,arm)
                    scores.append({'fold':fold,'target':target,'model':d['id'],'family':d['family'],'feature_set':arm,'model_feature_set':d['fs'],**metric,
                                   'fit_n':item['training_n'],'fit_runs':item['training_runs'],'fit_target_max':item['training_target_max']})
            log('forward_target_complete',fold=fold,target=target,unique_candidates_fit=len(fit_cache),evaluation_rows=len(preds))
            frame=va[['sample_id','batch_id','timestamp','run_id','current_active','complete_run',target,target+'_scoreable']].copy()
            frame['fold']=fold
            for (arm,name),pred in preds.items():frame[f'{arm}::{name}']=pred
            wide[target].append(frame)
            for fs in fslist:
                choice=picks[(target,fs)];base=preds[(fs,choice['base'])];ml=preds[(fs,choice['ml'])]
                ok=va.current_active & va[target+'_scoreable'] & available(va,fs)
                oof=va.loc[ok,['sample_id','batch_id','timestamp','run_id','complete_run','history_start','target_end',target]+columns(fs)].copy()
                oof['fold']=fold;oof['base_model']=choice['base'];oof['ml_model']=choice['ml']
                oof['base_prediction']=base[ok];oof['ml_prediction']=ml[ok]
                oof['gate_label']=(np.abs(ml[ok]-oof[target].to_numpy())<np.abs(base[ok]-oof[target].to_numpy())).astype(int)
                oof_rows.setdefault((target,fs),[]).append(oof)
        csv(pd.DataFrame(scores),ROOT/'results/development_scores.csv')
    scores_df=pd.DataFrame(scores)
    csv(scores_df,ROOT/'results/development_scores.csv')
    for target,frames in wide.items():csv(pd.concat(frames,ignore_index=True),ROOT/f'results/development_predictions_{target}.csv.gz')
    selections={};models_manifest=[]
    models_dir=ROOT/'models';models_dir.mkdir(exist_ok=True)
    for target in PP['targets']:
        selections[target]={}
        for fs in fslist:
            base_id=choose(scores_df,target,fs,'simple');ml_id=choose(scores_df,target,fs,'xgb')
            base=fit(desc_index[base_id],train,target,support_fs=fs);ml=fit(desc_index[ml_id],train,target,support_fs=fs)
            oof=pd.concat(oof_rows[(target,fs)],ignore_index=True)
            csv(oof,ROOT/f'results/gate_oof_{target}_{fs}.csv.gz')
            labels=oof.gate_label.to_numpy(int);w=weights(oof);gate=None
            if len(labels)>0 and len(np.unique(labels))>1:
                gate=Pipeline([('scale',StandardScaler()),('model',LogisticRegression(C=1.,solver='newton-cholesky',tol=1e-4,max_iter=2000,random_state=PP['random_seed']))])
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always',ConvergenceWarning)
                    gate.fit(oof[columns(fs)].to_numpy(float),labels,model__sample_weight=w)
                convergence=[str(x.message) for x in caught if issubclass(x.category,ConvergenceWarning)]
                if convergence:raise RuntimeError('Gate did not converge; report before any further calibration: '+str(convergence))
            choice={'base':base_id,'ml':ml_id,'gate_training_n':len(oof),'gate_training_runs':oof.run_id.nunique(),
                    'gate_class_counts':{str(k):int(v) for k,v in oof.gate_label.value_counts().items()},'one_class_gate':gate is None,
                    'gate_weight_mean':float(w.mean()) if len(w) else None,'training_n':ml['training_n'],'training_runs':ml['training_runs'],
                    'train_target_max':ml['training_target_max'],'columns':columns(fs)}
            item={'target':target,'feature_set':fs,'base':base,'ml':ml,'gate':gate,'gate_columns':columns(fs),'selection':choice}
            path=models_dir/f'{target}_{fs}.joblib';joblib.dump(item,path)
            models_manifest.append({'file':path.name,'sha256':sha(path)})
            selections[target][fs]=choice
            log('final_train_fit',target=target,fs=fs,selection=choice)
        for fs,control in [('PQ','P'),('PQT','PQ')]:
            if fs not in fslist:continue
            mlid=selections[target][fs]['ml'];spec=desc_index[mlid]
            controlled={**spec,'id':mlid.replace(fs+'__',control+'__',1),'fs':control}
            # Same training support as higher-information arm, including optional T.
            common=train.loc[available(train,fs)]
            matched=fit(controlled,common,target)
            path=models_dir/f'{target}_matched_{control}_for_{fs}.joblib';joblib.dump(matched,path)
            models_manifest.append({'file':path.name,'sha256':sha(path)})
    js(ROOT/'results/predictor_selection_locked.json',{'created_utc':now(),'protocol_sha256':sha(ROOT/'protocol.json'),
        'code_sha256':sha(__file__),'preparation_lock_sha256':sha(ROOT/'data/preparation_lock.json'),
        'selections':selections,'models':models_manifest,'calibration_errors_used_for_selection':False,
        'test_predictions_generated':False,'test_performance_calculated':False,'modeling_complete_before_threshold_calibration':True})
    avg=scores_df.groupby(['target','feature_set','model','family'],as_index=False).agg(
        fold_equal_segment_mae=('segment_mae','mean'),folds_with_primary=('segment_mae','count'),
        total_primary_points=('primary_n','sum'),total_complete_runs=('complete_runs','sum'))
    weighted=scores_df.assign(run_error_sum=scores_df.segment_mae*scores_df.complete_runs).groupby(['target','feature_set','model','family'],as_index=False).agg(run_error_sum=('run_error_sum','sum'))
    avg=avg.merge(weighted,on=['target','feature_set','model','family'],validate='one_to_one')
    avg['pooled_complete_segment_mae']=avg.run_error_sum/avg.total_complete_runs.replace(0,np.nan)
    csv(avg,ROOT/'results/development_fold_average.csv')
    log('development_complete',models_saved=len(models_manifest),fit_candidates_per_fold=len(descs))

def hybrid(base,ml,gate_score,threshold,scope):
    use=np.zeros(len(base),bool) if threshold==ALWAYS else np.isfinite(gate_score)&(gate_score>=float(threshold))
    use &= np.asarray(scope,bool)
    return np.where(use,ml,base),use
def calibrate():
    verify_preparation();cal=load_features('calibration');locked=json.loads((ROOT/'results/predictor_selection_locked.json').read_text(encoding='utf-8'))
    assert locked['code_sha256']==sha(__file__)
    assert locked['protocol_sha256']==sha(ROOT/'protocol.json')
    assert locked['preparation_lock_sha256']==sha(ROOT/'data/preparation_lock.json')
    for m in locked['models']:assert sha(ROOT/'models'/m['file'])==m['sha256']
    thresholds=[];summaries=[];choices={}
    for target in PP['targets']:
        choices[target]={}
        for fs in registry():
            item=joblib.load(ROOT/'models'/f'{target}_{fs}.joblib')
            assert pd.Timestamp(item['ml']['training_target_max'])<cal.history_start.min()
            ok=available(cal,fs)
            fallback=None
            if fs=='PQT':
                lower=joblib.load(ROOT/'models'/f'{target}_PQ.joblib')
                fallback=predict(lower['base'],cal,target)
            bp=predict(item['base'],cal,target,fallback=fallback);mp=predict(item['ml'],cal,target,fallback=bp)
            scope=cal.current_active.to_numpy(bool)&ok
            gate_scores=np.full(len(cal),np.nan)
            if item['gate'] is not None:gate_scores[ok]=item['gate'].predict_proba(cal.loc[ok,item['gate_columns']].to_numpy(float))[:,1]
            rows=[]
            for t in PP['thresholds']:
                hp,take=hybrid(bp,mp,gate_scores,t,scope)
                rows.append({'target':target,'feature_set':fs,'threshold':t,'ml_fraction_base':float(take.mean()),
                             'ml_fraction_active':float(take[scope].mean()) if scope.any() else 0.,**score(cal,target,hp,fs)})
            valid=[r for r in rows if r['segment_mae'] is not None]
            if valid:
                best=min(r['segment_mae'] for r in valid)
                tied=[r for r in valid if r['segment_mae']<=best+1e-12]
                tied.sort(key=lambda r:(r['threshold']!=ALWAYS,-float(r['threshold']) if r['threshold']!=ALWAYS else 0))
                threshold=tied[0]['threshold']
            else:threshold=ALWAYS
            hp,take=hybrid(bp,mp,gate_scores,threshold,scope)
            summaries.extend([{'target':target,'feature_set':fs,'method':name,**score(cal,target,p,fs)} for name,p in [('simple',bp),('xgb',mp),('hybrid',hp)]])
            meta=['sample_id','batch_id','timestamp','run_id','run_start','run_end','current_active','complete_run',
                  'run_left_censored','run_right_censored','history_start','target_end',target,target+'_scoreable',
                  'future_inactive_DIAGNOSTIC','future_unknown_DIAGNOSTIC']
            out=cal[meta].copy();out['simple_prediction']=bp;out['xgb_prediction']=mp
            out['gate_score']=gate_scores;out['hybrid_prediction']=hp;out['use_ml']=take
            out['features_available']=ok
            if fs in ['PQ','PQT']:
                control='P' if fs=='PQ' else 'PQ'
                matched=joblib.load(ROOT/'models'/f'{target}_matched_{control}_for_{fs}.joblib')
                cp=predict(matched,cal,target,fallback=bp)
                out['matched_lower_information_prediction']=cp
                summaries.append({'target':target,'feature_set':fs,'method':'matched_'+control,**score(cal,target,cp,fs)})
            csv(out,ROOT/f'results/calibration_predictions_{target}_{fs}.csv.gz')
            thresholds.extend(rows)
            primary_mask=scope & cal.complete_run.to_numpy(bool) & cal[target+'_scoreable'].to_numpy(bool)
            choices[target][fs]={'threshold':threshold,'ml_fraction_base_origins':float(take.mean()),
                                'ml_fraction_active_origins':float(take[scope].mean()) if scope.any() else 0.,
                                'prediction_rows':len(out),'feature_unavailable':int((~ok).sum()),
                                'primary_support_ml_fraction':float(take[primary_mask].mean()) if primary_mask.any() else None}
    csv(pd.DataFrame(thresholds),ROOT/'results/calibration_threshold_grid.csv')
    csv(pd.DataFrame(summaries),ROOT/'results/calibration_scores.csv')
    # Historical condition cutoffs use final-training inputs only, not calibration.
    tr=load_features('train');tr=tr.loc[tr.current_active]
    group_values={'flow_current':tr.q_lag0,'pressure_range':tr.p_max30-tr.p_min30,'flow_variability':tr.q_std30,'pressure_slope':tr.p_slope30}
    quant={k:{'q25':float(v.quantile(.25)),'q75':float(v.quantile(.75)),'minimum':float(v.min()),'maximum':float(v.max())} for k,v in group_values.items()}
    js(ROOT/'results/training_condition_thresholds.json',{'source':'Only final-training85 active origins, never calibration/test','thresholds':quant})
    js(ROOT/'results/models_ready.json',{'created_utc':now(),'stage':'M01-M04 completed; M05 remains pending',
       'protocol_sha256':sha(ROOT/'protocol.json'),'code_sha256':sha(__file__),
       'predictor_lock_sha256':sha(ROOT/'results/predictor_selection_locked.json'),
       'threshold_choices':choices,'calibration_was_used_for_threshold_selection':True,
       'calibration_scores_are_not_independent_test_results':True,'public_test_predictions':0,'public_test_model_scores':0,
       'point_and_gate_refit_on_calibration':False})
    log('calibration_complete',thresholds=choices,public_test_predictions=0)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','develop','calibrate']);args=ap.parse_args()
    for name in ['data','models','results']: (ROOT/name).mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=PP['threads']):
        {'prepare':prepare,'develop':develop,'calibrate':calibrate}[args.stage]()

# Archival safety: executing this reference copy must not fit or overwrite outputs.
if __name__ == '__main__':
    raise SystemExit('Reference source only. Use run.py e06-audit or e06-reconstruct-splits.')
