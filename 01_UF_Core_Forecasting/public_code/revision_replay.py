"""Derived revision replay: episode sums and ranks/summaries of saved scores only."""
from pathlib import Path
import argparse,io,json,platform
import numpy as np
import pandas as pd
_FP = {} if int(pd.__version__.split('.')[0]) >= 3 else {'float_precision': 'round_trip'}
from replay_summaries import compare_frames

def read(p):return pd.read_csv(p,**_FP)
def save(d,p):d.to_csv(p,index=False,float_format='%.17g',encoding='utf-8-sig',na_rep='NA')

def contributions(data,out):
    enriched=read(data/'episode_contributions_enriched.csv')
    assert not enriched.duplicated(['system','comparison','run_id']).any()
    rows=[];totals=[];period=[];identities=[]
    groupdefs={'eligible_count_group':['one','2_to_29','at_least_30'],'observed_duration_group':['at_most_30','over_30_to_120','over_120']}
    def identity(name,a,b):
        delta=abs(float(a)-float(b));assert delta<1e-10,(name,delta)
        identities.append({'identity':name,'absolute_difference':delta})
    for (system,comparison),s in enriched.groupby(['system','comparison'],sort=False):
        R=len(s);N=int(s.n_original.sum());other='mean10' if comparison.endswith('mean10') else 'mean30'
        DE=float((s['last']-s[other]).mean());DP=float(np.average(s['last']-s[other],weights=s.n_original))
        identity(system+'/'+comparison+'/episode pair errors',np.max(abs(s.episode_mae_difference-(s['last']-s[other]))),0.)
        identity(system+'/'+comparison+'/episode weights',np.max(abs(s.episode_equal_contribution-s.episode_mae_difference/R)),0.)
        identity(system+'/'+comparison+'/point weights',np.max(abs(s.point_equal_contribution-s.episode_mae_difference*s.n_original/N)),0.)
        totals.append({'system':system,'target':'point30','comparison':comparison,'n_episodes':R,'n_origins':N,'episode_equal_difference':DE,'point_equal_difference':DP,'weighting_difference':DE-DP})
        for scope in ['pooled']+['F'+str(i) for i in range(1,6)]:
            z=s if scope=='pooled' else s.loc[s.fold.eq(int(scope[1:]))];RF=len(z);NF=int(z.n_original.sum())
            for dimension,categories in groupdefs.items():
                for group in categories:
                    g=z.loc[z[dimension].eq(group)];Rg=len(g);Ng=int(g.n_original.sum())
                    rows.append({'system':system,'target':'point30','comparison':comparison,'scope':scope,'group_dimension':dimension,'group':group,
                     'n_episodes':Rg,'n_origins':Ng,'pooled_n_episodes':R,'pooled_n_origins':N,'scope_n_episodes':RF,'scope_n_origins':NF,
                     'episode_weight_of_system':Rg/R,'origin_weight_of_system':Ng/N,'episode_weight_within_scope':Rg/RF if RF else np.nan,'origin_weight_within_scope':Ng/NF if NF else np.nan,
                     'last_group_episode_mae':g['last'].mean(),'comparator_group_episode_mae':g[other].mean(),'group_episode_mae_difference':g.episode_mae_difference.mean(),
                     'group_point_mae_difference':np.average(g.episode_mae_difference,weights=g.n_original) if Rg else np.nan,
                     'episode_equal_contribution_to_system':g.episode_equal_contribution.sum(),'point_equal_contribution_to_system':g.point_equal_contribution.sum(),'contribution_to_weighting_difference':g.contribution_to_weighting_difference.sum(),
                     'episode_equal_contribution_within_scope':g.episode_mae_difference.sum()/RF if RF else np.nan,'point_equal_contribution_within_scope':(g.n_original*g.episode_mae_difference).sum()/NF if NF else np.nan,
                     'first_scored_origin':g.first_origin.min() if Rg else None,'last_scored_origin':g.last_origin.max() if Rg else None})
            if scope!='pooled':
                period.append({'system':system,'target':'point30','comparison':comparison,'fold':scope,'n_episodes':RF,'n_origins':NF,'episode_weight_of_system':RF/R,'origin_weight_of_system':NF/N,
                 'episode_mae_difference_within_fold':z.episode_mae_difference.mean(),'point_mae_difference_within_fold':np.average(z.episode_mae_difference,weights=z.n_original) if RF else np.nan,
                 'episode_equal_contribution_to_system':z.episode_equal_contribution.sum(),'point_equal_contribution_to_system':z.point_equal_contribution.sum(),'contribution_to_weighting_difference':z.contribution_to_weighting_difference.sum(),
                 'first_scored_origin':z.first_origin.min() if RF else None,'last_scored_origin':z.last_origin.max() if RF else None,'score_status':'scoreable' if RF else 'NA_empty_primary'})
    groups=pd.DataFrame(rows);folds=pd.DataFrame(period);totals=pd.DataFrame(totals)
    for t in totals.itertuples():
        f=folds.loc[folds.system.eq(t.system)&folds.comparison.eq(t.comparison)]
        for column,expected in [('episode_equal_contribution_to_system',t.episode_equal_difference),('point_equal_contribution_to_system',t.point_equal_difference),('contribution_to_weighting_difference',t.weighting_difference)]:
            identity(f'{t.system}/{t.comparison}/fold sum/{column}',f[column].sum(),expected)
            for dimension in groupdefs:
                pooled=groups.loc[groups.system.eq(t.system)&groups.comparison.eq(t.comparison)&groups.scope.eq('pooled')&groups.group_dimension.eq(dimension)]
                identity(f'{t.system}/{t.comparison}/{dimension}/pooled/{column}',pooled[column].sum(),expected)
                for row in f.itertuples():
                    g=groups.loc[groups.system.eq(t.system)&groups.comparison.eq(t.comparison)&groups.scope.eq(row.fold)&groups.group_dimension.eq(dimension)]
                    identity(f'{t.system}/{t.comparison}/{dimension}/{row.fold}/{column}',g[column].sum(),getattr(row,column))
    checks=[]
    unique=enriched.loc[enriched.comparison.eq('last minus mean10')]
    cross=unique.groupby(['system','eligible_count_group','observed_duration_group']).agg(n_episodes=('run_id','size'),n_origins=('n_original','sum'),duration_min=('observed_proxy_minutes','min'),duration_max=('observed_proxy_minutes','max')).reset_index()
    for name,frame in [('group_and_fold_contributions.csv',groups),('fold_contributions.csv',folds),('paired_difference_totals.csv',totals),('count_duration_crosswalk.csv',cross)]:
        save(frame,out/name);checks.append(compare_frames(frame,read(data/name),name))
    save(pd.DataFrame(identities),out/'attribution_sum_checks.csv')
    return checks,{'sum_identities_checked':len(identities),'maximum_sum_residual':max(x['absolute_difference'] for x in identities)}

def segmentation(data,out):
    scores=read(data/'segmentation_scores.csv');coverage=read(data/'segmentation_coverage.csv')
    plan=json.loads((data/'plan_locked.json').read_text(encoding='utf-8'));variants={v['name'] for v in plan['variants']}
    assert len(variants)==9 and set(scores.variant)==variants
    keys=['system','target','variant','pool','weighting']
    assert scores.groupby(keys).size().eq(3).all()
    assert set(scores.model)=={'last','mean10','mean30'}
    ranks=scores.drop(columns='rank').copy();ranks['rank']=ranks.groupby(keys).mae.rank(method='min')
    checks=[compare_frames(ranks,scores,'nine_variant_rankings',keys=keys+['model'])]
    save(ranks,out/'nine_variant_rankings_replayed.csv')
    for pool,name in [('variant_full_available','primary_summary_full.csv'),('all9_common','primary_summary_all9_common.csv')]:
        expected=read(data/name);rows=[]
        for (system,variant),s in scores.loc[scores.target.eq('point30')&scores.pool.eq(pool)].groupby(['system','variant'],sort=True):
            cov=coverage.loc[coverage.system.eq(system)&coverage.target.eq('point30')&coverage.variant.eq(variant)].iloc[0]
            assert s.n_origins.nunique()==1 and s.n_segments.nunique()==1
            assert int(s.n_origins.iloc[0])==int(cov.eligible_origins if pool=='variant_full_available' else cov.all9_common)
            row={'system':system,'variant':variant,'n_origins':int(s.n_origins.iloc[0]),'n_segments':int(s.n_segments.iloc[0])}
            for col in expected:
                if col.startswith('MAE_'):
                    stem=col[4:];model=stem.rsplit('_',1)[1];weight=stem[:-(len(model)+1)]
                    row[col]=float(s.loc[s.weighting.eq(weight)&s.model.eq(model),'mae'].iloc[0])
                elif col not in row:row[col]=cov[col]
            rows.append(row)
        rebuilt=pd.DataFrame(rows)[expected.columns]
        # Existing display summaries were saved to 10 significant digits.
        display=pd.read_csv(io.StringIO(rebuilt.to_csv(index=False,float_format='%.10g')),**_FP)
        checks.append(compare_frames(display,expected,name,keys=['system','variant']))
        save(display,out/name)
    common=scores.loc[scores.pool.eq('all9_common')]
    assert common.groupby(['system','target']).n_origins.nunique().eq(1).all()
    point=common.loc[common.weighting.eq('point')]
    assert point.groupby(['system','target','model']).mae.nunique().eq(1).all()
    return checks

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--package-dir',type=Path,required=True);ap.add_argument('--out-dir',type=Path,required=True);args=ap.parse_args()
    out=args.out_dir.resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new/empty output directory')
    out.mkdir(parents=True,exist_ok=True);root=args.package_dir/'supplementary_data/s11_s12_attribution_segmentation'
    checks,identity=contributions(root/'attribution',out);checks+=segmentation(root/'segmentation',out)
    report={'status':'PASS','python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'checks':checks,**identity,'maximum_reference_absolute_difference':max(c['max_numeric_absolute_difference'] for c in checks),'scope':'Contributions recomputed from episode-level sufficient statistics; nine-variant ranks and formatted common/full-pool summaries recomputed from saved aggregate scores and coverage. No resegmentation, origin membership reconstruction, prediction generation, gate-grid reconstruction, model fitting, or full end-to-end replication.','new_model_fits':0,'local_pointwise_data_read':False,'new_segmentation_computed':False,'deidentified_aggregate_package':True}
    (out/'revision_replay_check.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
