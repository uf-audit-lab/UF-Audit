"""Replay from aggregate sufficient statistics; never read pointwise local data."""
from pathlib import Path
import argparse,json,math,platform,time
import numpy as np
import pandas as pd
_FP = {} if int(pd.__version__.split('.')[0]) >= 3 else {'float_precision': 'round_trip'}
from replay_derived import compute

ATOL=1e-10
def compare_frames(a,b,name,keys=None):
    assert set(a.columns)==set(b.columns),name
    if keys:
        a=a.sort_values(keys).reset_index(drop=True);b=b.sort_values(keys).reset_index(drop=True)
    b=b[a.columns];assert len(a)==len(b),name
    maximum=0.0;numeric_cells=0
    for col in a:
        x,y=a[col],b[col]
        assert np.array_equal(x.isna().to_numpy(),y.isna().to_numpy()),(name,col,'NA mask')
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xx=x.to_numpy(float);yy=y.to_numpy(float);valid=np.isfinite(xx)&np.isfinite(yy)
            delta=np.max(np.abs(xx[valid]-yy[valid]),initial=0.0)
            assert delta<=ATOL,(name,col,float(delta))
            # Discrete support/rank fields must be exactly reproduced.
            if 'rank' in col or col.startswith(('n_','A_n_','B_n_','C_n_')):assert np.array_equal(xx[valid],yy[valid]),(name,col,'discrete')
            maximum=max(maximum,float(delta));numeric_cells+=int(valid.sum())
        else:
            assert x.fillna('<NA>').astype(str).tolist()==y.fillna('<NA>').astype(str).tolist(),(name,col,'category')
    return {'table':name,'status':'PASS','rows':len(a),'columns':len(a.columns),'numeric_cells_compared':numeric_cells,'max_numeric_absolute_difference':maximum,'absolute_tolerance':ATOL,'NA_and_categorical_values':'exact'}

def replay_fixed(data,out):
    runs=pd.read_csv(data/'per_run_errors.csv',**_FP)
    reference=pd.read_csv(data/'scores.csv',**_FP)
    assert not runs.duplicated(['source','target','method','run_id']).any()
    rows=[]
    for key,g in runs.groupby(['source','target','method'],sort=False):
        p=g.loc[g.complete]
        rows.append(dict(zip(['source','target','method'],key))|{
            'primary_mae':p.mae.mean(),'primary_rmse':np.sqrt(p.mse.mean()),
            'primary_point_mae':np.sum(p.mae*p.n)/p.n.sum(),
            'all_active_run_mae':g.mae.mean(),'active_point_mae':np.sum(g.mae*g.n)/g.n.sum(),
            'active_scoreable_origins':int(g.n.sum()),'primary_origins':int(p.n.sum()),
            'primary_runs':len(p),'all_active_runs':len(g),'primary_acquisition_clusters':p.acq.nunique(),
            'primary_first_forecast_dates':pd.to_datetime(p.date).dt.floor('D').nunique()})
    replay=pd.DataFrame(rows);replay.to_csv(out/'fixed_forecast_summary_replayed.csv',index=False,float_format='%.17g',encoding='utf-8-sig')
    report=compare_frames(replay,reference[replay.columns],'fixed_forecast_summary',keys=['source','target','method'])
    report['not_recomputed_from_run_statistics']=['all_base_point_mae','emitted_base_origins','scoreable_base_origins','bootstrap intervals','pointwise policy identity']
    report['input_scope']='per-run errors of already-fixed forecasts; forecasts themselves are not regenerated'
    return report

def replay_selection(data,out):
    folds=pd.read_csv(data/'candidate_fold_scores.csv',**_FP)
    expected=pd.read_csv(data/'candidate_summary.csv',**_FP)
    rows=[]
    grouping=['system','target','scoring_arm','selection_class','model']
    for key,g in folds.groupby(grouping,sort=False):
        assert sorted(g.fold)==[1,2,3,4,5]
        assert g.segment_mae.isna().equals(g.complete_episodes.eq(0))
        for scenario in ['original','available_fold_equal','exclude_fold1_original_weighting']:
            valid=g.loc[g.segment_mae.notna()]
            if scenario=='exclude_fold1_original_weighting':valid=valid.loc[valid.fold.ne(1)]
            pooled=key[0]=='public' and scenario!='available_fold_equal'
            weights=valid.complete_episodes if pooled else np.ones(len(valid))
            score=math.fsum(float(a)*float(b) for a,b in zip(valid.segment_mae,weights))/sum(weights)
            rows.append(dict(zip(grouping,key))|{'scenario':scenario,'score_mae':score,'is_original_locked_candidate':bool(g.is_original_locked_candidate.iloc[0])})
    replay=pd.DataFrame(rows);rankkeys=['system','target','scoring_arm','selection_class','scenario']
    replay=replay.sort_values(rankkeys+['score_mae','model']).reset_index(drop=True)
    replay['rank_with_original_exact_tie_order']=replay.groupby(rankkeys).cumcount()+1
    replay['is_diagnostic_best']=replay.rank_with_original_exact_tie_order.eq(1)
    original=replay.loc[replay.scenario.eq('original')&replay.is_diagnostic_best]
    assert len(original)==20 and original.is_original_locked_candidate.all()
    replay.to_csv(out/'candidate_ranking_replayed.csv',index=False,float_format='%.17g',encoding='utf-8-sig')
    check=compare_frames(replay,expected[replay.columns],'candidate_scores_and_ranks',keys=rankkeys+['model'])
    check['original_locked_choices_reproduced']=20
    check['public_fold2_missing_retained']=bool(folds.loc[folds.system.eq('public')&folds.fold.eq(2),'segment_mae'].isna().all())
    return check

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--package-dir',type=Path,required=True);ap.add_argument('--out-dir',type=Path,required=True);args=ap.parse_args()
    out=args.out_dir.resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new/empty output directory')
    out.mkdir(parents=True,exist_ok=True);start=time.monotonic();root=args.package_dir/'supplementary_data';data=root/'additional_data'
    checks=[replay_fixed(root/'fixed_forecast_summaries',out),replay_selection(data,out)]
    derived=compute(data/'episode_statistics.csv',out/'derived')
    for new in sorted((out/'derived').glob('*.csv')):
        checks.append(compare_frames(pd.read_csv(new,**_FP),pd.read_csv(data/new.name,**_FP),new.name))
    report={'status':'PASS','python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'checks':checks,'max_numeric_absolute_difference':max(c['max_numeric_absolute_difference'] for c in checks),'absolute_tolerance':ATOL,'bridge_closure_residual':derived['max_bridge_closure_residual'],'new_model_fits':0,'local_pointwise_data_read':False,'pointwise_predictions_recreated':False,'independent_end_to_end_model_replication':False,'deidentified_aggregate_package':True,'seconds':time.monotonic()-start}
    (out/'replay_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(report,indent=2))

if __name__=='__main__':main()
