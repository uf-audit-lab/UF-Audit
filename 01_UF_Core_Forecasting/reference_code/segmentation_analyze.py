# REFERENCE ONLY: requires restricted original project inputs under PRIVATE_RESEARCH_ROOT.
# Not called by run.py. Restore this script beside its original plan/receipts in a separate writable analysis folder.
# Runtime analysis can access local pointwise data; those data are NOT distributed here.
"""Retrospective bounded segmentation diagnostics; no fit or model selection."""
from pathlib import Path
import argparse, hashlib, json
from datetime import datetime, timezone
import numpy as np
import pandas as pd

ROOT=Path(__import__("os").environ["PRIVATE_RESEARCH_ROOT"])
OUT=Path(__file__).resolve().parent
MODELS=['last','mean10','mean30']
VARIANTS=[('baseline',1.,1.,0),('P090',.9,1.,0),('P110',1.1,1.,0),('Q090',1.,.9,0),('Q110',1.,1.1,0),('PQ090',.9,.9,0),('PQ110',1.1,1.1,0),('bridge1',1.,1.,1),('bridge2',1.,1.,2)]
INPUTS=['work/research/config.json','work/research/data/minute.csv.gz','work/research/data/origin_manifest.csv.gz','data_processing/data/public_minute.csv.gz','modeling/data/train_features.csv.gz','modeling/data/state_proxy_locked.json','modeling/data/forward_folds.csv','modeling/results/development_predictions_point30.csv.gz','modeling/results/development_predictions_mean30.csv.gz','cache/e05_e07/main_support_manifest.csv.gz','cache/e05_e07/e05_weighting_rankings.csv']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def writej(name,x):(OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf-8')
def read(p,cols=None):return pd.read_csv(ROOT/p,usecols=cols,float_precision='round_trip',low_memory=False)
def csv(d,name):d.to_csv(OUT/name,index=False,encoding='utf-8-sig',float_format='%.17g',compression={'method':'gzip','mtime':0} if str(name).endswith('.gz') else None)
def dt(d):
    for c in ['timestamp','history_start','target_end','run_start','run_end']:
        if c in d:d[c]=pd.to_datetime(d[c])
    return d

def load():
    cfg=json.loads((ROOT/INPUTS[0]).read_text(encoding='utf-8'))
    lm=dt(read(INPUTS[1]));lm=lm.loc[lm.campaign.isin(cfg['development_campaigns'])].copy()
    lm['block']=lm.block_id;lm['source_group']=lm.campaign;lm['source_key']=lm.pressure_source+'|'+lm.flow_source
    lm['known']=np.isfinite(lm.pressure)&np.isfinite(lm.flow)
    lm['sample_id']=lm.campaign+'_'+lm.timestamp.dt.strftime('%Y%m%dT%H%M')
    parts=[]
    for block,g in lm.groupby('block',sort=False):
        g=g.sort_values('timestamp').copy();n=len(g)
        assert g.timestamp.diff().dropna().eq(pd.Timedelta(minutes=1)).all()
        g['pred_last']=g.pressure
        for w in [10,30]:g[f'pred_mean{w}']=g.pressure.rolling(w,min_periods=w).mean()
        g['history_available']=pd.Series(g.known.to_numpy()).rolling(31,min_periods=31).sum().eq(31).to_numpy()
        g['history_start']=g.timestamp-pd.Timedelta(minutes=30);g['target_end']=g.timestamp+pd.Timedelta(minutes=30)
        g['point30']=g.pressure.shift(-30);g['mean30']=g.pressure.rolling(30,min_periods=30).mean().shift(-30)
        for t in ['point30','mean30']:g[t+'_scoreable']=(np.arange(n)+30<n)&np.isfinite(g[t])
        parts.append(g)
    lc=pd.concat(parts,ignore_index=True);lc=lc.loc[lc.history_available].copy()
    cached=dt(read(INPUTS[2]));cached=cached.loc[cached.campaign.isin(cfg['development_campaigns'])].set_index('sample_id')
    z=lc.set_index('sample_id').loc[cached.index]
    checks=[]
    for c,k in [('pred_last','p_lag0'),('pred_mean10','p_mean10'),('pred_mean30','p_mean30'),('point30','point30'),('mean30','mean30')]:
        diff=np.nanmax(np.abs(z[c].to_numpy()-cached[k].to_numpy()));assert diff<1e-12,(c,diff)
        checks.append({'check':'local_reconstruction_'+c,'n':len(z),'maximum_absolute_difference':float(diff)})
    # Preserve every previously stored value exactly. Only uncached inactive candidates use reconstructed rules.
    lc=lc.set_index('sample_id')
    for c,k in [('pred_last','p_lag0'),('pred_mean10','p_mean10'),('pred_mean30','p_mean30'),('point30','point30'),('mean30','mean30')]:lc.loc[cached.index,c]=cached[k]
    lc['original_prediction_available']=lc.index.isin(cached.index);lc=lc.reset_index();lc['fold']=0
    for f,(lo,hi) in enumerate(cfg['folds'][:5],1):lc.loc[lc.history_start.ge(pd.Timestamp(lo))&lc.target_end.lt(pd.Timestamp(hi)),'fold']=f
    lc=lc.loc[lc.fold.gt(0)].copy()
    pc=dt(read(INPUTS[4],['sample_id','batch_id','source_file','time_block_id','timestamp','history_start','target_end','point30','mean30','point30_scoreable','mean30_scoreable','p_lag0','p_mean10','p_mean30']))
    cache=read(INPUTS[7],['sample_id','fold','PQ::last','PQ::mean10','PQ::mean30'])
    pc=pc.merge(cache,on='sample_id',validate='one_to_one')
    for m,k in [('last','p_lag0'),('mean10','p_mean10'),('mean30','p_mean30')]:
        assert np.array_equal(pc[k],pc['PQ::'+m]);pc['pred_'+m]=pc['PQ::'+m]
    cache2=read(INPUTS[8],['sample_id','fold','PQ::last','PQ::mean10','PQ::mean30']).set_index('sample_id').loc[pc.sample_id]
    for m in MODELS:assert np.array_equal(pc['pred_'+m],cache2['PQ::'+m])
    pc['source_group']=pc.batch_id;pc['block']=pc.time_block_id;pc['original_prediction_available']=True
    pm=dt(read(INPUTS[3],['batch_id','source_file','time_block_id','timestamp','raw_timestamp','pressure','flow','temperature','clock_valid','pq_finite','partition']))
    pm=pm.loc[pm.batch_id.isin(pc.batch_id)].copy();pm['block']=pm.time_block_id;pm['source_key']=pm.source_file;pm['source_group']=pm.batch_id
    pm['known']=pm.clock_valid&np.isfinite(pm.pressure)&np.isfinite(pm.flow)
    pm['sample_id']=pm.block+'_'+pm.timestamp.dt.strftime('%Y%m%dT%H%M')
    cuts=json.loads((ROOT/INPUTS[5]).read_text(encoding='utf-8'))
    return cfg,{'local':(lm,lc,(cfg['origin_rule']['pressure_gt'],cfg['origin_rule']['flow_gt'])),'public':(pm,pc,(cuts['pressure']['threshold'],cuts['flow']['threshold']))},checks

def segment(minute,p,q,bridge):
    frames=[]
    for block,g in minute.groupby('block',sort=False):
        g=g.sort_values('timestamp').copy().reset_index(drop=True);n=len(g)
        assert g.timestamp.diff().dropna().eq(pd.Timedelta(minutes=1)).all()
        state=np.where(g.known,np.where(g.pressure.gt(p)&g.flow.gt(q),1,0),-1)
        bridge_n=0
        if bridge:
            starts=np.r_[0,np.flatnonzero(state[1:]!=state[:-1])+1];ends=np.r_[starts[1:]-1,n-1]
            for a,b in zip(starts,ends):
                if state[a]==0 and b-a+1<=bridge and a>0 and b<n-1 and state[a-1]==1 and state[b+1]==1 and g.source_key.iloc[a-1:b+2].nunique()==1:
                    state[a:b+1]=1;bridge_n+=b-a+1
        starts=np.r_[0,np.flatnonzero(state[1:]!=state[:-1])+1];ends=np.r_[starts[1:]-1,n-1]
        rn=np.cumsum(np.r_[True,state[1:]!=state[:-1]])
        g['v_run']=[f'{block}_S{i:04}' for i in rn];g['v_state']=state
        g['v_start']=pd.NaT;g['v_end']=pd.NaT;g['v_complete']=False
        for a,b in zip(starts,ends):
            g.loc[a:b,'v_start']=g.timestamp.iloc[a];g.loc[a:b,'v_end']=g.timestamp.iloc[b]
            g.loc[a:b,'v_complete']=a>0 and b<n-1 and state[a-1]>=0 and state[b+1]>=0
        g['bridged_in_block']=bridge_n
        frames.append(g)
    return pd.concat(frames,ignore_index=True)

def support(system,cand,seg,cfg,target):
    extra=['sample_id','v_run','v_state','v_start','v_end','v_complete']
    x=cand.merge(seg[extra],on='sample_id',how='left',validate='one_to_one');assert x.v_state.notna().all()
    x=x.loc[x.v_state.eq(1)&x.v_complete&x[target+'_scoreable']&np.isfinite(x[target])].copy()
    if system=='local':
        keep=np.zeros(len(x),bool)
        for f,(lo,hi) in enumerate(cfg['folds'][:5],1):keep|=x.fold.eq(f)&x.v_start.ge(pd.Timestamp(lo))&x.v_end.lt(pd.Timestamp(hi))
        x=x.loc[keep].copy()
    return x.sort_values(['fold','timestamp','sample_id']).reset_index(drop=True)

def baseline_check(cfg,data,checks):
    old=read(INPUTS[9]);scores=read(INPUTS[10]);detail=[]
    for system,(minute,cand,(p,q)) in data.items():
        seg=segment(minute,p,q,0)
        for target in ['point30','mean30']:
            x=support(system,cand,seg,cfg,target)
            ref=old.loc[old.system.eq(system)&old.target.eq(target)].sort_values(['fold','timestamp','sample_id'])
            assert list(x.sample_id)==list(ref.sample_id),(system,target,'support')
            for m in MODELS:
                ae=np.abs(x[target]-x['pred_'+m]);values={'point_same_complete_support':ae.mean(),'pooled_segment':ae.groupby(x.v_run).mean().mean()}
                for weight,value in values.items():
                    original=float(scores.loc[scores.system.eq(system)&scores.target.eq(target)&scores.model.eq(m)&scores.weighting.eq(weight),'mae'].iloc[0])
                    assert np.isclose(value,original,rtol=1e-12,atol=1e-14),(system,target,m,weight,value,original)
                    detail.append({'system':system,'target':target,'model':m,'weight':weight,'new':value,'original':original,'absolute_difference':abs(value-original),'n':len(x),'segments':x.v_run.nunique()})
    csv(pd.DataFrame(detail),'baseline_reproduction.csv')
    writej('baseline_reproduction.json',{'passed':True,'created_utc':datetime.now(timezone.utc).isoformat(),'reconstruction_checks':checks,'score_checks':len(detail),'input_hashes':{p:sha(ROOT/p) for p in INPUTS}})

def lock():
    prior=json.loads((OUT/'baseline_reproduction.json').read_text(encoding='utf-8'));assert prior['passed']
    plan={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'Retrospective diagnostic specified after original results were known; not prospective preregistration. Locked before the nine-variant analysis.',
        'systems':['local','public'],'targets':['point30','mean30'],'primary_target':'point30','models':MODELS,'variants':[dict(name=n,pressure_multiplier=p,flow_multiplier=q,bridge_max_gridpoints=b) for n,p,q,b in VARIANTS],
        'segmentation':'Preserve original merged continuous-block definition and original eligibility; recompute all boundaries and completeness for every variant. Unknowns remain unknown. Local pre-existing segments can span source files; no new bridge can cross a source-key boundary. Public time blocks are source/epoch specific.',
        'bridge':'Single pass over baseline low-state runs; length <=1 or <=2 valid gridpoints, bounded on both sides by active in same continuous block, all run and bounding points have same source key. Retrospective regrouping only, never a causal state detector.',
        'prediction_pool':'Public uses unchanged cached predictions for all development candidates. Local raw-history last/mean10/mean30 reconstructed only for previously inactive candidates; verify cached rules within 1e-12 and overwrite every previously available value from original cache exactly. No fitting or new choices.',
        'comparison_pools':['variant_full_available','pairwise_with_baseline','all9_common'],
        'estimands':'Point-weighted MAE and equal-variant-segment MAE on each pool; additionally baseline-segment grouping for pairwise_common. Recompute rank among 3 historical rules only. Report support IDs, segment counts, eligible origins, cached coverage, new and lost support.',
        'trajectory_rule':'For each system, earliest chronological baseline-eligible point30 origin with complete [t-30,t+30] known P/Q in one source key and at least one baseline state change in that window. Break ties by sample_id. Show exactly that 61-gridpoint window, all nine state tracks, actual P/Q, point30 target and all three fixed predictions. Selection does not inspect errors or threshold-variant effects.',
        'constraints':['No new model fit','No threshold choice based on results','No factor grid beyond nine variants','No unit changes','Existing minimum30 and deletion conclusions retained separately'],
        'baseline_reproduction_sha256':sha(OUT/'baseline_reproduction.json'),'inputs':prior['input_hashes']}
    writej('plan_locked.json',plan);(OUT/'plan_locked.sha256').write_text(sha(OUT/'plan_locked.json')+'  plan_locked.json\n',encoding='utf-8')

def run():
    plan=json.loads((OUT/'plan_locked.json').read_text(encoding='utf-8'))
    for p,h in plan['inputs'].items():assert sha(ROOT/p)==h,p
    assert sha(OUT/'baseline_reproduction.json')==plan['baseline_reproduction_sha256']
    cfg,data,checks=load()
    results=[];coverage=[];origins=[];registries=[];windows=[]
    for system,(minute,cand,(p,q)) in data.items():
        segs={n:segment(minute,p*pm,q*qm,b) for n,pm,qm,b in VARIANTS}
        for name,seg in segs.items():
            reg=seg.groupby('v_run',as_index=False).agg(source_group=('source_group','first'),block=('block','first'),state=('v_state','first'),start=('v_start','first'),end=('v_end','first'),complete=('v_complete','first'),minutes=('timestamp','size'),source_files=('source_key','nunique'))
            reg['system']=system;reg['variant']=name;registries.append(reg)
        for target in ['point30','mean30']:
            supports={n:support(system,cand,s,cfg,target) for n,s in segs.items()}
            sets={n:set(x.sample_id) for n,x in supports.items()};baseids=sets['baseline'];common=set.intersection(*sets.values());baseruns=supports['baseline'].set_index('sample_id').v_run.to_dict()
            for name,x in supports.items():
                overlap=sets[name]&baseids
                active=cand.merge(segs[name][['sample_id','v_state','v_complete']],on='sample_id',validate='one_to_one')
                coverage.append(dict(system=system,target=target,variant=name,candidate_pool=len(cand),active_candidates=int(active.v_state.eq(1).sum()),complete_active_candidates=int((active.v_state.eq(1)&active.v_complete).sum()),eligible_origins=len(x),eligible_segments=x.v_run.nunique(),original_cached_origins=int(x.original_prediction_available.sum()),reconstructed_origins=int((~x.original_prediction_available).sum()),prediction_coverage=1.,common_with_baseline=len(overlap),baseline_origins=len(baseids),new_vs_baseline=len(sets[name]-baseids),lost_vs_baseline=len(baseids-sets[name]),all9_common=len(common),bridged_gridpoints=int(segs[name].groupby('block').bridged_in_block.first().sum())))
                for pool,ids in [('variant_full_available',sets[name]),('pairwise_with_baseline',overlap),('all9_common',common)]:
                    z=x.loc[x.sample_id.isin(ids)].copy();z['baseline_run']=z.sample_id.map(baseruns)
                    for m in MODELS:
                        ae=np.abs(z[target]-z['pred_'+m]);groupings={'point':float(ae.mean()),'segment_variant':float(ae.groupby(z.v_run).mean().mean())}
                        if pool!='variant_full_available':groupings['segment_baseline']=float(ae.groupby(z.baseline_run).mean().mean())
                        for weight,value in groupings.items():results.append(dict(system=system,target=target,variant=name,pool=pool,weighting=weight,model=m,mae=value,n_origins=len(z),n_segments=z.v_run.nunique(),n_baseline_segments=z.baseline_run.nunique()))
                ids=x[['sample_id','fold','source_group','timestamp','v_run','v_start','v_end','v_complete','original_prediction_available']].copy();ids['system']=system;ids['target']=target;ids['variant']=name;ids['in_baseline']=ids.sample_id.isin(baseids);ids['in_all9_common']=ids.sample_id.isin(common);origins.append(ids)
        base=supports['baseline'] # same origins across both targets in observed data, trajectory below explicitly point30.
        base=support(system,cand,segs['baseline'],cfg,'point30')
        selected=None
        for row in base.sort_values(['timestamp','sample_id']).itertuples():
            w=segs['baseline'].loc[segs['baseline'].block.eq(row.block)&segs['baseline'].timestamp.between(row.timestamp-pd.Timedelta(minutes=30),row.timestamp+pd.Timedelta(minutes=30))].copy()
            if len(w)==61 and w.known.all() and w.source_key.nunique()==1 and w.v_state.nunique()>1:selected=(row,w);break
        assert selected is not None
        row,w=selected;w['relative_minute']=(w.timestamp-row.timestamp).dt.total_seconds()/60
        for name,seg in segs.items():w['state_'+name]=seg.set_index('sample_id').loc[w.sample_id,'v_state'].to_numpy()
        csv(w,'trajectory_'+system+'.csv');windows.append(dict(system=system,sample_id=row.sample_id,timestamp=str(row.timestamp),source_key=w.source_key.iloc[0],point30=row.point30,predictions={m:getattr(row,'pred_'+m) for m in MODELS}))
    res=pd.DataFrame(results);res['rank']=res.groupby(['system','target','variant','pool','weighting']).mae.rank(method='min')
    csv(res,'segmentation_scores.csv');csv(pd.DataFrame(coverage),'segmentation_coverage.csv');csv(pd.concat(origins),'segmentation_support.csv.gz');csv(pd.concat(registries),'segment_registry.csv.gz');writej('trajectory_selection.json',windows)
    for p,h in plan['inputs'].items():assert sha(ROOT/p)==h,p
    writej('analysis_audit.json',{'completed_utc':datetime.now(timezone.utc).isoformat(),'plan_sha256':sha(OUT/'plan_locked.json'),'input_files_unchanged':True,'no_models_fit':True,'only_three_fixed_historical_rules':True,'scored_variants':len(VARIANTS),'scores_rows':len(res),'baseline_reproduced':True,'support_rows':sum(map(len,origins))})
    print(pd.DataFrame(coverage).query("target=='point30'")[['system','variant','eligible_origins','eligible_segments','new_vs_baseline','lost_vs_baseline','reconstructed_origins']].to_string(index=False))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['baseline','lock','run']);stage=a.parse_args().stage
    if stage=='baseline':
        cfg,data,checks=load();baseline_check(cfg,data,checks)
    elif stage=='lock':lock()
    else:run()
