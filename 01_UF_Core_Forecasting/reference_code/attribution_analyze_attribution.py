# REFERENCE ONLY: requires restricted original project inputs under PRIVATE_RESEARCH_ROOT.
# Not called by run.py. Restore this script beside its original plan/receipts in a separate writable analysis folder.
# Runtime analysis can access local pointwise data; those data are NOT distributed here.
from pathlib import Path
import hashlib,json,sys
import pandas as pd
import numpy as np

ROOT=Path(__import__("os").environ["PRIVATE_RESEARCH_ROOT"]); OUT=Path(__file__).resolve().parent
PLAN=OUT/'retrospective_analysis_locked.json'
assert hashlib.sha256(PLAN.read_bytes()).hexdigest()==(OUT/'retrospective_analysis_locked.sha256').read_text().split()[0]
plan=json.loads(PLAN.read_text(encoding='utf-8'))
for f in plan['inputs']: assert hashlib.sha256((ROOT/f['path']).read_bytes()).hexdigest()==f['sha256'],f['path']
def read(path):return pd.read_csv(ROOT/path,float_precision='round_trip')
def save(df,name):df.to_csv(OUT/name,index=False,float_format='%.17g',encoding='utf-8-sig',na_rep='NA')
checks=[]
def check(label,a,b):
    err=float(abs(a-b)); assert np.isclose(a,b,rtol=1e-10,atol=1e-10),(label,a,b)
    checks.append({'check':label,'new':float(a),'reference':float(b),'absolute_error':err,'passed':True})

original=read('archive/additional_data/pair_episode_contributions.csv')
original=original[original.target.eq('point30') & original.comparison.isin(['last minus mean10','last minus mean30'])].copy()
eps=read('outputs/core_diagnostics_v1/data/episode_statistics.csv')
eps=eps[eps.target.eq('point30') & eps.model.isin(['last','mean10','mean30'])].copy()
key=['system','target','run_id','fold']
assert not eps.duplicated(key+['model']).any()
eps['mae']=eps.sum_abs_original/eps.n_original
wide=eps.pivot(index=key,columns='model',values='mae').reset_index()
meta=eps[eps.model.eq('last')].drop(columns=['model','sum_abs_original','sum_sq_original','sum_abs_retained','sum_sq_retained','mae'])
enriched=original.merge(meta,on=key+['n_original'],validate='many_to_one').merge(wide,on=key,validate='many_to_one')
enriched['elapsed_endpoint_minutes']=(pd.to_datetime(enriched.run_end)-pd.to_datetime(enriched.run_start)).dt.total_seconds()/60
assert np.allclose(enriched.observed_proxy_minutes,enriched.elapsed_endpoint_minutes+1)
enriched['observed_duration_group']=pd.cut(enriched.observed_proxy_minutes,[-np.inf,30,120,np.inf],labels=['at_most_30','over_30_to_120','over_120']).astype(str)
for r in enriched.itertuples():
    other=r.mean10 if r.comparison=='last minus mean10' else r.mean30
    check('pair difference '+r.system+'/'+r.run_id+'/'+r.comparison,r.episode_mae_difference,r.last-other)
assert not enriched.duplicated(['system','comparison','run_id']).any()
save(enriched,'episode_contributions_enriched.csv')

rows=[];totals=[];coverage=[];period=[]
groupdefs={'eligible_count_group':['one','2_to_29','at_least_30'],'observed_duration_group':['at_most_30','over_30_to_120','over_120']}
oldgroups=read('archive/additional_data/pair_group_contributions.csv')
oldcoverage=read('archive/additional_data/episode_group_coverage.csv')
for (system,comparison),s in enriched.groupby(['system','comparison'],sort=False):
    R=len(s);N=int(s.n_original.sum());other='mean10' if comparison.endswith('mean10') else 'mean30'
    DE=float((s['last']-s[other]).mean());DP=float(np.average(s['last']-s[other],weights=s.n_original))
    check(system+'/'+comparison+'/EE total',s.episode_equal_contribution.sum(),DE)
    check(system+'/'+comparison+'/PE total',s.point_equal_contribution.sum(),DP)
    totals.append({'system':system,'target':'point30','comparison':comparison,'n_episodes':R,'n_origins':N,'episode_equal_difference':DE,'point_equal_difference':DP,'weighting_difference':DE-DP})
    for scope in ['pooled']+['F'+str(i) for i in range(1,6)]:
        z=s if scope=='pooled' else s[s.fold.eq(int(scope[1:]))]
        RF=len(z);NF=int(z.n_original.sum())
        for dimension,categories in groupdefs.items():
            for group in categories:
                g=z[z[dimension].eq(group)];Rg=len(g);Ng=int(g.n_original.sum())
                row={'system':system,'target':'point30','comparison':comparison,'scope':scope,'group_dimension':dimension,'group':group,
                    'n_episodes':Rg,'n_origins':Ng,'pooled_n_episodes':R,'pooled_n_origins':N,'scope_n_episodes':RF,'scope_n_origins':NF,
                    'episode_weight_of_system':Rg/R,'origin_weight_of_system':Ng/N,'episode_weight_within_scope':Rg/RF if RF else np.nan,'origin_weight_within_scope':Ng/NF if NF else np.nan,
                    'last_group_episode_mae':g['last'].mean(),'comparator_group_episode_mae':g[other].mean(),
                    'group_episode_mae_difference':g.episode_mae_difference.mean(),
                    'group_point_mae_difference':np.average(g.episode_mae_difference,weights=g.n_original) if Rg else np.nan,
                    'episode_equal_contribution_to_system':g.episode_equal_contribution.sum(),'point_equal_contribution_to_system':g.point_equal_contribution.sum(),
                    'contribution_to_weighting_difference':g.contribution_to_weighting_difference.sum(),
                    'episode_equal_contribution_within_scope':g.episode_mae_difference.sum()/RF if RF else np.nan,
                    'point_equal_contribution_within_scope':(g.n_original*g.episode_mae_difference).sum()/NF if NF else np.nan,
                    'first_scored_origin':g.first_origin.min() if Rg else None,'last_scored_origin':g.last_origin.max() if Rg else None}
                rows.append(row)
                if scope=='pooled' and dimension=='eligible_count_group':
                    old=oldgroups[(oldgroups.system==system)&(oldgroups.target=='point30')&(oldgroups.comparison==comparison)&(oldgroups.eligible_count_group==group)].iloc[0]
                    for col in ['n_episodes','n_origins']: check(system+'/'+comparison+'/'+group+'/'+col,row[col],old[col])
                    check(system+'/'+comparison+'/'+group+'/old EE',row['episode_equal_contribution_to_system'],old.episode_equal_contribution)
                    check(system+'/'+comparison+'/'+group+'/old PE',row['point_equal_contribution_to_system'],old.point_equal_contribution)
        if scope!='pooled':
            period.append({'system':system,'target':'point30','comparison':comparison,'fold':scope,'n_episodes':RF,'n_origins':NF,
                'episode_weight_of_system':RF/R,'origin_weight_of_system':NF/N,'episode_mae_difference_within_fold':z.episode_mae_difference.mean(),
                'point_mae_difference_within_fold':np.average(z.episode_mae_difference,weights=z.n_original) if RF else np.nan,
                'episode_equal_contribution_to_system':z.episode_equal_contribution.sum(),'point_equal_contribution_to_system':z.point_equal_contribution.sum(),
                'contribution_to_weighting_difference':z.contribution_to_weighting_difference.sum(),
                'first_scored_origin':z.first_origin.min() if RF else None,'last_scored_origin':z.last_origin.max() if RF else None,
                'score_status':'scoreable' if RF else 'NA_empty_primary'})

groups=pd.DataFrame(rows); folds=pd.DataFrame(period); totals=pd.DataFrame(totals)
for r in totals.itertuples():
    for dim in groupdefs:
        g=groups[(groups.system==r.system)&(groups.comparison==r.comparison)&(groups.scope=='pooled')&(groups.group_dimension==dim)]
        check(r.system+'/'+r.comparison+'/'+dim+'/sum EE',g.episode_equal_contribution_to_system.sum(),r.episode_equal_difference)
        check(r.system+'/'+r.comparison+'/'+dim+'/sum PE',g.point_equal_contribution_to_system.sum(),r.point_equal_difference)
    f=folds[(folds.system==r.system)&(folds.comparison==r.comparison)]
    check(r.system+'/'+r.comparison+'/fold sum EE',f.episode_equal_contribution_to_system.sum(),r.episode_equal_difference)
    check(r.system+'/'+r.comparison+'/fold sum PE',f.point_equal_contribution_to_system.sum(),r.point_equal_difference)
    for fold in f.itertuples():
        for dim in groupdefs:
            g=groups[(groups.system==r.system)&(groups.comparison==r.comparison)&(groups.scope==fold.fold)&(groups.group_dimension==dim)]
            check(r.system+'/'+r.comparison+'/'+fold.fold+'/'+dim+'/sum EE',g.episode_equal_contribution_to_system.sum(),fold.episode_equal_contribution_to_system)
            check(r.system+'/'+r.comparison+'/'+fold.fold+'/'+dim+'/sum PE',g.point_equal_contribution_to_system.sum(),fold.point_equal_contribution_to_system)
for (system,group),z in enriched[enriched.comparison=='last minus mean10'].groupby(['system','eligible_count_group']):
    ref=oldcoverage[(oldcoverage.system==system)&(oldcoverage.target=='point30')&(oldcoverage.eligible_count_group==group)].iloc[0]
    for name,value in [('n_episodes',len(z)),('n_origins',z.n_original.sum()),('retained_origins',z.n_retained.sum()),('lost_episodes',z.n_retained.eq(0).sum())]:
        check(system+'/'+group+'/coverage/'+name,value,ref[name])
save(groups,'group_and_fold_contributions.csv');save(folds,'fold_contributions.csv');save(totals,'paired_difference_totals.csv')
episode_unique=enriched[enriched.comparison.eq('last minus mean10')]
save(episode_unique.groupby(['system','eligible_count_group','observed_duration_group']).agg(n_episodes=('run_id','size'),n_origins=('n_original','sum'),duration_min=('observed_proxy_minutes','min'),duration_max=('observed_proxy_minutes','max')).reset_index(),'count_duration_crosswalk.csv')

# Fixed grid transparency, with the selected threshold read only from the existing lock.
local_cal=read('evaluation/results/calibration_predictions.csv.gz')
local_grid=read('evaluation/results/threshold_selection.csv')
local_choices=json.loads((ROOT/'evaluation/results/selection_locked.json').read_text(encoding='utf-8'))['selection']
public_grid=read('modeling/results/calibration_threshold_grid.csv')
public_choices=json.loads((ROOT/'modeling/results/models_ready.json').read_text(encoding='utf-8'))['threshold_choices']
gate_rows=[]
for system,grid in [('local',local_grid),('public',public_grid)]:
    if system=='public':grid=grid.rename(columns={'feature_set':'fs'})
    for (target,fs),g in grid.groupby(['target','fs'],sort=False):
        cal=local_cal[(local_cal.target==target)&(local_cal.fs==fs)].copy() if system=='local' else read(f'modeling/results/calibration_predictions_{target}_{fs}.csv.gz')
        y=cal.observed.to_numpy(float) if system=='local' else cal[target].to_numpy(float)
        base=cal['simple' if system=='local' else 'simple_prediction'].to_numpy(float)
        ml=cal['xgb' if system=='local' else 'xgb_prediction'].to_numpy(float)
        scores=cal.gate_score.to_numpy(float)
        scope=np.ones(len(cal),bool) if system=='local' else (cal.current_active & cal.features_available).to_numpy(bool)
        primary=(~cal.run_left_censored & ~cal.run_right_censored).to_numpy(bool) if system=='local' else (cal.current_active & cal.features_available & cal.complete_run & cal[target+'_scoreable']).to_numpy(bool)
        primary = primary & np.isfinite(y)
        nprimary=int(primary.sum());nruns=cal.loc[primary,'run_id'].nunique()
        for r in g.itertuples():
            th=str(r.threshold);take=np.zeros(len(cal),bool) if th=='always_baseline' else (np.isfinite(scores)&(scores>=float(th))&np.isfinite(ml)&scope)
            pred=np.where(take,ml,base)
            loss=pd.DataFrame({'run_id':cal.loc[primary,'run_id'],'loss':np.abs(y[primary]-pred[primary])}).groupby('run_id').loss.mean().mean()
            uptake=float(take.mean())
            reference_uptake=r.ml_fraction_all if system=='local' else r.ml_fraction_base
            check(system+'/'+target+'/'+fs+'/'+th+'/grid loss',loss,r.segment_mae)
            check(system+'/'+target+'/'+fs+'/'+th+'/grid uptake',uptake,reference_uptake)
            check(system+'/'+target+'/'+fs+'/'+th+'/primary episodes',nruns,r.segments if system=='local' else r.complete_runs)
            check(system+'/'+target+'/'+fs+'/'+th+'/primary origins',nprimary,r.n_primary if system=='local' else r.primary_n)
            selected=bool(r.selected) if system=='local' else th==str(public_choices[target][fs]['threshold'])
            if system=='local':
                assert selected == (th==str(local_choices[target][fs]['threshold'])),(target,fs,th,'local saved selected marker differs from lock')
            if selected:
                oldtake=cal['use_xgb' if system=='local' else 'use_ml'].to_numpy(bool)
                assert np.array_equal(take,oldtake),(system,target,fs,'selected take mismatch')
                check(system+'/'+target+'/'+fs+'/selected prediction maximum difference',np.max(np.abs(pred-cal['hybrid' if system=='local' else 'hybrid_prediction'].to_numpy(float))),0.)
            gate_rows.append({'system':system,'target':target,'feature_set':fs,'threshold':th,'selected_in_existing_lock':selected,
                'calibration_emitted_origins':len(cal),'calibration_primary_episodes':nruns,'calibration_primary_origins':nprimary,
                'calibration_segment_equal_mae':float(loss),'calibration_uptake_all_emitted':uptake,'calibration_ml_origins_all_emitted':int(take.sum()),
                'calibration_uptake_primary_support':float(take[primary].mean()),'calibration_ml_origins_primary_support':int(take[primary].sum()),
                'calibration_uptake_episode_equal_primary':pd.DataFrame({'run_id':cal.loc[primary,'run_id'],'take':take[primary].astype(float)}).groupby('run_id')['take'].mean().mean(),
                'calibration_first_origin':cal.timestamp.min(),'calibration_last_origin':cal.timestamp.max(),
                'unit':'kPa' if system=='local' else 'PSIG','reconstructed_from_saved_pointwise_gate_scores':True})
gate=pd.DataFrame(gate_rows);save(gate,'gate_threshold_transparency.csv')
later=read('evaluation/results/gate_usage.csv');save(later,'local_later_period_gate_usage_preserved.csv')
save(pd.DataFrame(checks),'numeric_identity_checks.csv')
audit={'plan_sha256':hashlib.sha256(PLAN.read_bytes()).hexdigest(),'checks':len(checks),'all_passed':all(x['passed'] for x in checks),'maximum_absolute_error':max(x['absolute_error'] for x in checks),'n_episodes':episode_unique.groupby('system').size().to_dict(),'n_origins':episode_unique.groupby('system').n_original.sum().to_dict(),'threshold_rows':len(gate),'refitted_models':0,'thresholds_reselected':0,'new_independent_samples':0,'interpretation':'Retrospective additive contribution accounting, no causal attribution or new uncertainty interval. Overlapping count/duration partitions, pooled/fold panels and comparisons must never be added to one another. Empty fold contribution is zero because it has no primary support; its conditional error remains NA.'}
(OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
print(json.dumps(audit,indent=2));print(totals.to_string(index=False));print(groups[groups.scope.eq('pooled')][['system','comparison','group_dimension','group','n_episodes','n_origins','episode_equal_contribution_to_system','point_equal_contribution_to_system']].to_string(index=False));print(folds.to_string(index=False))
