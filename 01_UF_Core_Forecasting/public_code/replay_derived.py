"""Recompute post-review diagnostics from per-episode sufficient statistics.

This is a derived-statistic replay, not raw-to-model independent replication.
No estimator or test-period prediction is used. Empty support remains NA.
"""
from pathlib import Path
import argparse, itertools, json
import numpy as np
import pandas as pd
_FP = {} if int(pd.__version__.split('.')[0]) >= 3 else {'float_precision': 'round_trip'}

HISTORY=['last','mean10','mean30']
def metrics(d,suffix='original'):
    n=d['n_'+suffix].to_numpy(float)
    valid=n>0; n=n[valid]
    ae=d.loc[valid,'sum_abs_'+suffix].to_numpy(float)
    se=d.loc[valid,'sum_sq_'+suffix].to_numpy(float)
    if not len(n):return {'n_origins':0,'n_episodes':0,'n_available_folds':0,'episode_mae':np.nan,'point_mae':np.nan,'fold_equal_mae':np.nan,'episode_rmse':np.nan}
    t=d.loc[valid,['fold']].copy();t['mae']=ae/n
    return {'n_origins':int(n.sum()),'n_episodes':len(n),'n_available_folds':int(t.fold.nunique()),'episode_mae':float((ae/n).mean()),'point_mae':float(ae.sum()/n.sum()),'fold_equal_mae':float(t.groupby('fold').mae.mean().mean()),'episode_rmse':float(np.sqrt((se/n).mean()))}

def add_ranks(d,keys,score='mae'):
    d['rank_available']=d.groupby(keys,dropna=False)[score].rank(method='min')
    d['rank_historical']=np.nan
    m=d.model.isin(HISTORY)
    d.loc[m,'rank_historical']=d.loc[m].groupby(keys,dropna=False)[score].rank(method='min')
    return d

def compute(episode_file,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(episode_file,**_FP)
    assert not d.duplicated(['system','target','model','run_id']).any()
    for _,g in d.groupby(['system','target','run_id']):
        assert g.n_original.nunique()==g.n_retained.nunique()==g.fold.nunique()==1
    sensitivity=[];fold_support=[];bridges=[];influence=[];pairs=[];groups=[]
    for (system,target),s in d.groupby(['system','target'],sort=True):
        models=list(s.model.unique())
        for model,g in s.groupby('model',sort=True):
            for minimum in [1,2,30]:
                x=g.loc[g.n_original.ge(minimum)]
                met=metrics(x)
                for weight,field in [('episode_equal','episode_mae'),('point_equal','point_mae'),('fold_equal','fold_equal_mae')]:
                    sensitivity.append({'system':system,'target':target,'model':model,'minimum_origins':minimum,'weighting':weight,'mae':met[field],**{k:v for k,v in met.items() if k.startswith('n_')}})
                for fold in [1,2,3,4,5]:
                    fm=metrics(x.loc[x.fold.eq(fold)])
                    fold_support.append({'system':system,'target':target,'model':model,'minimum_origins':minimum,'fold':fold,
                        **fm,'NA_reason':'no_retained_complete_episode' if fm['n_episodes']==0 else ''})
            for fold in ['pooled',1,2,3,4,5]:
                x=g if fold=='pooled' else g.loc[g.fold.eq(fold)]
                surviving=x.loc[x.n_retained.gt(0)]
                a,b,c=metrics(x),metrics(surviving),metrics(surviving,'retained')
                for weight,field in [('episode_equal','episode_mae'),('point_equal','point_mae')]:
                    A,B,C=a[field],b[field],c[field]
                    bridges.append({'system':system,'target':target,'model':model,'fold':fold,'weighting':weight,
                        'A':A,'B':B,'C':C,'A_minus_B_whole_episode_loss':A-B,'B_minus_C_within_survivors':B-C,'A_minus_C_total':A-C,
                        'closure_residual':(A-C)-((A-B)+(B-C)),
                        **{prefix+'_'+key:val for prefix,m in [('A',a),('B',b),('C',c)] for key,val in m.items() if key.startswith('n_')},
                        'NA_reason':'' if a['n_episodes'] and c['n_episodes'] else 'empty_original_or_surviving_support'})
            for kind,ids in [('episode',list(g.run_id)),('fold',[1,2,3,4,5])]:
                for dropped in ids:
                    col='run_id' if kind=='episode' else 'fold'
                    x=g.loc[g[col].ne(dropped)];met=metrics(x)
                    for weight,field in [('episode_equal','episode_mae'),('point_equal','point_mae')]:
                        influence.append({'system':system,'target':target,'model':model,'drop_kind':kind,'drop_id':str(dropped),'weighting':weight,'mae':met[field],
                            'removed_episodes':len(g)-len(x),'removed_origins':int(g.n_original.sum()-x.n_original.sum()),**{k:v for k,v in met.items() if k.startswith('n_')}})
        ref=s.loc[s.model.eq('last')].set_index('run_id')
        R=len(ref);N=ref.n_original.sum()
        for a,b in itertools.combinations(HISTORY,2):
            ga=s.loc[s.model.eq(a)].set_index('run_id').loc[ref.index]
            gb=s.loc[s.model.eq(b)].set_index('run_id').loc[ref.index]
            diff=ga.sum_abs_original/ga.n_original-gb.sum_abs_original/gb.n_original
            for rid,value in diff.items():
                r=ref.loc[rid];n=int(r.n_original)
                pairs.append({'system':system,'target':target,'comparison':a+' minus '+b,'run_id':rid,'fold':r.fold,'n_original':n,
                    'eligible_count_group':'one' if n==1 else '2_to_29' if n<30 else 'at_least_30',
                    'episode_mae_difference':value,'episode_equal_contribution':value/R,'point_equal_contribution':value*n/N,
                    'contribution_to_weighting_difference':value/R-value*n/N})
    sens=add_ranks(pd.DataFrame(sensitivity),['system','target','minimum_origins','weighting'])
    inf=add_ranks(pd.DataFrame(influence),['system','target','drop_kind','drop_id','weighting'])
    pair=pd.DataFrame(pairs)
    pg=pair.groupby(['system','target','comparison','eligible_count_group'],as_index=False).agg(n_episodes=('run_id','size'),n_origins=('n_original','sum'),episode_equal_contribution=('episode_equal_contribution','sum'),point_equal_contribution=('point_equal_contribution','sum'),contribution_to_weighting_difference=('contribution_to_weighting_difference','sum'))
    coverage=d.loc[d.model.eq('last')].copy()
    coverage['eligible_count_group']=np.select([coverage.n_original.eq(1),coverage.n_original.lt(30)],['one','2_to_29'],default='at_least_30')
    coverage['whole_episode_lost']=coverage.n_retained.eq(0)
    cov=coverage.groupby(['system','target','eligible_count_group'],as_index=False).agg(n_episodes=('run_id','size'),n_origins=('n_original','sum'),retained_origins=('n_retained','sum'),lost_episodes=('whole_episode_lost','sum'))
    br=pd.DataFrame(bridges)
    assert np.nanmax(np.abs(br.closure_residual))<1e-10
    # Signed episode contributions must reconstruct both weighting contrasts.
    pc=[]
    for (system,target,comparison),g in pair.groupby(['system','target','comparison']):
        a,b=comparison.split(' minus ')
        for weight,field in [('episode_equal','episode_equal_contribution'),('point_equal','point_equal_contribution')]:
            z=sens.loc[sens.system.eq(system)&sens.target.eq(target)&sens.minimum_origins.eq(1)&sens.weighting.eq(weight)].set_index('model')
            delta=float(z.loc[a,'mae']-z.loc[b,'mae'])
            assert np.isclose(g[field].sum(),delta,rtol=1e-11,atol=1e-12)
            pc.append({'system':system,'target':target,'comparison':comparison,'weighting':weight,'residual':float(g[field].sum()-delta)})
    frames={'minimum_origin_sensitivity.csv':sens,'deletion_bridge.csv':br,'leave_one_influence.csv':inf,
        'pair_episode_contributions.csv':pair,'pair_group_contributions.csv':pg,'episode_group_coverage.csv':cov,
        'minimum_origin_fold_support.csv':pd.DataFrame(fold_support),
        'contribution_identity_checks.csv':pd.DataFrame(pc)}
    for name,frame in frames.items():frame.to_csv(out/name,index=False,float_format='%.17g',encoding='utf-8-sig')
    summary={'rows':{k:len(v) for k,v in frames.items()},'max_bridge_closure_residual':float(np.nanmax(np.abs(br.closure_residual))),
        'new_model_fits':0,'new_holdout':False,'inference':'Descriptive conditional arithmetic; no p values or new confidence intervals.'}
    (out/'replay_checks.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--episodes',type=Path,default=Path(__file__).resolve().parent/'data/episode_statistics.csv');parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'replayed_results')
    args=parser.parse_args();print(json.dumps(compute(args.episodes,args.out)))
