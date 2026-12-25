"""Read-only E06 arithmetic/split audit. All fitting entry points are disabled."""
from pathlib import Path
from collections import defaultdict
import hashlib,importlib.util,json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;E=ROOT/'e06'
spec=importlib.util.spec_from_file_location('review_e06_target',ROOT/'src/controlled_validation.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def no_fit(*a,**k):raise AssertionError('Independent review must not fit')
m.train_predict=no_fit;m.model.fit=no_fit
checks=[]


def ck(name,ok,evidence=None):
    checks.append({'check':name,'passed':bool(ok),'evidence':evidence})
    if not ok:raise AssertionError(name)


def equal(a,b,tol=1e-10):
    return (pd.isna(a) and pd.isna(b)) or (not pd.isna(a) and not pd.isna(b) and np.isclose(a,b,rtol=1e-12,atol=tol))


def ids(d):return hashlib.sha256('\n'.join(sorted(d.sample_id)).encode()).hexdigest()


def stamp(s):return pd.to_datetime(s).to_numpy(dtype='datetime64[ns]').astype('int64')


def intersects(train,val,ta='history_start',tb='target_end',va='history_start',vb='target_end',by_block=True):
    answer=np.zeros(len(val),bool)
    groups=val.groupby('time_block_id',sort=False).indices if by_block else {'all':np.arange(len(val))}
    for block,pos in groups.items():
        t=train[train.time_block_id==block] if by_block else train
        if not len(t):continue
        a,b=stamp(t[ta]),stamp(t[tb]);order=np.argsort(a);a=a[order];b=np.maximum.accumulate(b[order])
        v=val.iloc[pos];index=np.searchsorted(a,stamp(v[vb]),side='right')-1;good=index>=0
        answer[np.asarray(pos)[good]]=b[index[good]]>=stamp(v[va])[good]
    return answer


def main():
    plan=json.loads((E/'experiment_plan.json').read_text(encoding='utf-8'))
    completed=json.loads((E/'completed.json').read_text(encoding='utf-8'))
    candidates=plan['candidates'];key=['source','window','target','design','scale']
    table=pd.read_csv(E/'validation_design_results.csv',float_precision='round_trip')
    inner=pd.read_csv(E/'inner_candidate_scores.csv',float_precision='round_trip')
    outer=pd.read_csv(E/'common_subsequent_candidate_scores.csv',float_precision='round_trip')
    receipts=json.loads((E/'split_receipts.json').read_text(encoding='utf-8'))
    receipt={tuple(r[k] for k in key):r for r in receipts}
    ck('96 result rows/receipts and 48 fixed outer candidates',len(table)==len(receipts)==96 and len(outer)==48 and not table.duplicated(key).any())
    ck('plan binds executed source and frozen model helper',hashlib.sha256((ROOT/'src/controlled_validation.py').read_bytes()).hexdigest()==plan['code_sha256'] and hashlib.sha256((m.BASE/'modeling/src/model_public.py').read_bytes()).hexdigest()==plan['model_code_sha256'])
    ck('completed binds plan',hashlib.sha256((E/'experiment_plan.json').read_bytes()).hexdigest()==completed['plan_sha256'])
    data={'local':m.local_data()[0],'public':m.public_data()}
    ck('no local October/public cal/test inputs',set(data['local'].campaign)=={'A_coagulant','B_carbon'} and data['public'].partition.eq('train').all() and data['public'].batch_id.str[2:].astype(int).max()==85)
    futures={};split_details=[];arithmetic_count=0;max_arithmetic_difference=0.
    for source,d in data.items():
        for window,tr0,va0,meta in m.outer_windows(source,d):
            futures[(source,window)]=va0.reset_index(drop=True)
            for target in ['point30','mean30']:
                pool=tr0[tr0.current_active&tr0[target+'_scoreable']&m.model.available(tr0,'PQ')].copy().reset_index(drop=True)
                ck(f'{source}/{window}/{target} complete old pool strictly precedes outer history',pool.target_end.max()<va0.history_start.min() and pool.target_raw_timestamp.max()<va0.history_oldest_raw_timestamp.min())
                designs=m.inner_designs(pool,plan['seed']+window+(100 if source=='public' else 0))
                valid={name:len(v['train'])>=50 and v['val'].complete_run.any() for name,v in designs.items()}
                minimum=min((int((~v['train'].fixed_prefix).sum()) for name,v in designs.items() if valid[name]),default=0)
                prefix=set(pool.loc[pool.fixed_prefix,'sample_id'])
                out=outer[(outer.source==source)&(outer.window==window)&(outer.target==target)]
                ck(f'{source}/{window}/{target} all four outer models present',set(out.model)==set(candidates) and len(out)==4)
                out_score=out.set_index('model').segment_mae.to_dict();oracle=min(v for v in out_score.values() if not pd.isna(v))
                for method,v in designs.items():
                    val=v['val'];natural_val_hash=ids(val)
                    for scale in ['natural','matched_n']:
                        train=v['train'].copy()
                        if scale=='matched_n' and valid[method]:
                            fixed=train[train.fixed_prefix];other=train[~train.fixed_prefix]
                            rng=np.random.default_rng(plan['seed']+window+41+(100 if source=='public' else 0))
                            take=rng.choice(len(other),size=minimum,replace=False)
                            train=pd.concat([fixed,other.iloc[take]],ignore_index=True)
                        label=(source,window,target,method,scale)
                        row=table[(table.source==source)&(table.window==window)&(table.target==target)&(table.design==method)&(table.scale==scale)].iloc[0]
                        saved=receipt[label]
                        ok=bool(valid[method] and len(train)>=50)
                        ck(str(label)+' receipt/member sizes',ids(train)==saved['training_ids_sha256'] and ids(val)==saved['validation_ids_sha256']==natural_val_hash and len(train)==row.fit_n and len(val)==row.validation_n and train.run_id.nunique()==row.fit_runs and int(val.complete_run.sum())==row.validation_primary_n and val.loc[val.complete_run,'run_id'].nunique()==row.validation_primary_runs and ok==row.estimable)
                        if source=='public':ck(str(label)+' frozen prefix never validates',set(train.loc[train.fixed_prefix,'sample_id'])==prefix and not val.fixed_prefix.any() and (not len(val) or val.batch_id.str[2:].astype(int).min()>20))
                        if method=='whole_runs':ck(str(label)+' whole runs disjoint',not(set(train.run_id)&set(val.run_id)))
                        exposure=intersects(train,val) if len(val) else np.empty(0,bool)
                        label_exposure=intersects(train,val,'history_start','timestamp','target_end','target_end') if len(val) else np.empty(0,bool)
                        ck(str(label)+' conservative grid exposure independently recomputed',equal(exposure.mean() if len(exposure) else np.nan,row.validation_raw_support_exposure_fraction) and equal(label_exposure.mean() if len(label_exposure) else np.nan,row.target_point_in_training_history_fraction))
                        if method in ['acquisition_batches_purged','forward_purged'] and len(val):
                            ck(str(label)+' purged global grid and actual-time support',not intersects(train,val,by_block=False).any() and not intersects(train,val,'history_oldest_raw_timestamp','target_raw_timestamp','history_oldest_raw_timestamp','target_raw_timestamp',False).any() and not(set(train.run_id)&set(val.run_id)))
                        if method=='acquisition_batches_purged':ck(str(label)+' full support inside own acquisition',m.own_acquisition_support(train).all() and m.own_acquisition_support(val).all())
                        i=inner[(inner.source==source)&(inner.window==window)&(inner.target==target)&(inner.design==method)&(inner.scale==scale)]
                        if ok:
                            ck(str(label)+' all four inner candidates and same primary scope',set(i.candidate)==set(candidates) and len(i)==4 and i.primary_n.eq(row.validation_primary_n).all() and i.complete_runs.eq(row.validation_primary_runs).all())
                            values=i.set_index('candidate').segment_mae.to_dict();chosen=min(candidates,key=lambda c:(values[c],candidates.index(c)))
                            chosen_row=i.set_index('candidate').loc[chosen]
                            estimated=values[chosen];same=chosen_row.same_inner_fitted_model_subsequent_mae
                            expected={'inner_estimated_mae':estimated,'same_fit_subsequent_mae':same,'same_fit_estimation_discrepancy':estimated-same,'refit_future_error_change':out_score[chosen]-same,'estimation_discrepancy':estimated-out_score[chosen]}
                        else:
                            ck(str(label)+' explicit unavailable fallback',len(i)==0 and row.selection_status=='unestimable_conservative_last')
                            chosen='last';expected={name:np.nan for name in ['inner_estimated_mae','same_fit_subsequent_mae','same_fit_estimation_discrepancy','refit_future_error_change','estimation_discrepancy']}
                        expected.update({'subsequent_mae':out_score[chosen],'oracle_four_candidate_mae_DIAGNOSTIC':oracle,'selection_regret_DIAGNOSTIC':out_score[chosen]-oracle})
                        ck(str(label)+' fixed tie rule and selected candidate',row.selected==chosen)
                        for name,value in expected.items():
                            ck(str(label)+' '+name,equal(value,row[name]))
                            if not pd.isna(value):max_arithmetic_difference=max(max_arithmetic_difference,abs(float(value)-float(row[name])))
                        arithmetic_count+=1
                        split_details.append({'source':source,'window':window,'target':target,'design':method,'scale':scale,'estimable':ok,'fit_n':len(train),'val_n':len(val),'fixed_prefix_n':len(prefix) if source=='public' else 0})
    # Stream selected future caches; no re-fitting, no test, no giant duplicate table.
    accumulated={};candidate_hashes=defaultdict(set);covered_candidates=set();max_mae_diff=0.
    for c in pd.read_csv(E/'selected_subsequent_predictions.csv.gz',chunksize=100000,float_precision='round_trip'):
        ck('selected cache chunk predictions finite',np.isfinite(c.prediction).all())
        for label,g in c.groupby(['source','window','target_name','design','scale'],sort=False):
            source,window,target,method,scale=label
            state=accumulated.setdefault(label,{'n':0,'hash':hashlib.sha256(),'groups':{},'base_abs':0.,'base_n':0,'active_abs':0.,'active_n':0})
            future=futures[(source,window)].iloc[state['n']:state['n']+len(g)]
            ck(str(label)+' cached ordered IDs and observations',g.sample_id.tolist()==future.sample_id.tolist() and np.array_equal(g[target].to_numpy(),future[target].to_numpy(),equal_nan=True) and g.run_id.tolist()==future.run_id.tolist())
            p=g.prediction.to_numpy();state['hash'].update(p.tobytes());state['n']+=len(g)
            support=future[target+'_scoreable'].to_numpy(bool)&m.model.available(future,'PQ')
            active=support&future.current_active.to_numpy(bool);error=future[target].to_numpy()-p
            state['base_abs']+=float(np.abs(error[support]).sum());state['base_n']+=int(support.sum())
            state['active_abs']+=float(np.abs(error[active]).sum());state['active_n']+=int(active.sum())
            group=pd.DataFrame({'run':future.loc[active,'run_id'].to_numpy(),'error':np.abs(error[active]),'squared':error[active]**2,'complete':future.loc[active,'complete_run'].to_numpy()})
            for run,a in group.groupby('run',sort=False):
                old=state['groups'].setdefault(run,{'abs':0.,'sq':0.,'n':0,'complete':bool(a.complete.iloc[0])})
                old['abs']+=float(a.error.sum());old['sq']+=float(a.squared.sum());old['n']+=len(a)
            model_name=g.model.iloc[0];state['model']=model_name
            if model_name in ['last','mean10']:
                direct=future.p_lag0.to_numpy() if model_name=='last' else future.p_mean10.to_numpy()
                ck(str(label)+' direct historical cache value',np.array_equal(direct,p))
    for label,s in accumulated.items():
        source,window,target,method,scale=label;row=table[(table.source==source)&(table.window==window)&(table.target==target)&(table.design==method)&(table.scale==scale)].iloc[0]
        ck(str(label)+' all outer origins retained',s['n']==len(futures[(source,window)]))
        primary=[v for v in s['groups'].values() if v['complete']]
        mae=float(np.mean([v['abs']/v['n'] for v in primary]))
        ck(str(label)+' subsequent MAE from raw selected predictions',equal(mae,row.subsequent_mae))
        max_mae_diff=max(max_mae_diff,abs(mae-row.subsequent_mae))
        candidate_key=(source,window,target,s['model']);candidate_hashes[candidate_key].add(s['hash'].hexdigest());covered_candidates.add(candidate_key)
    ck('all 96 selected future cache groups checked',len(accumulated)==96)
    ck('same candidate uses same full-past outer forecast for all methods/scales',all(len(v)==1 for v in candidate_hashes.values()))
    ck('all method-size arithmetic rows verified',arithmetic_count==96)
    ck('88 estimable and eight explicit public forward fallback rows',int(table.estimable.sum())==88 and len(table[~table.estimable])==8 and table.loc[~table.estimable,'source'].eq('public').all() and table.loc[~table.estimable,'design'].eq('forward_purged').all())
    # No E06 model output may overwrite main M01-M04 point/gate packages.
    model_root=m.BASE/'modeling';model_lock=json.loads((model_root/'results/predictor_selection_locked.json').read_text(encoding='utf-8'))
    for package in model_lock['models']:ck('main model unchanged '+package['file'],m.sha(model_root/'models'/package['file'])==package['sha256'])
    ck('no test access in experiment inputs or declared completion',completed['public_test_predictions']==0 and not completed['calibration_used'] and not completed['deployed_models_or_thresholds_changed'])
    result={'date':'2026-11-06','all_checks_passed':True,'checks_passed':len(checks),'checks':checks,
        'result_rows_verified':96,'inner_candidate_rows':len(inner),'outer_candidate_score_rows':len(outer),'estimable_rows':88,'unestimable_fallback_rows':8,
        'selected_future_groups_recomputed':len(accumulated),'unique_outer_candidate_forecasts_represented_in_selected_cache':len(covered_candidates),
        'arithmetic_max_abs_difference':max_arithmetic_difference,'selected_prediction_mae_max_abs_difference':max_mae_diff,
        'support_diagnostic_definition':'Conservative nominal-grid interval exposure within the same observed block, not exact raw-record-ID intersection',
        'decomposition':'estimation_discrepancy = same_fit_estimation_discrepancy - refit_future_error_change',
        'limitations':['Inner and unselected outer candidate per-point predictions are not persisted; their metric tables were checked for ranking/arithmetic/support, not reconstructed by re-fitting','Six retrospective windows are not six independent devices; matched N does not equal matched distribution'],
        'model_fits_by_reviewer':0,'public_test_model_predictions_or_scores_read_or_generated':0,'main_thread_files_modified':False}
    encode=lambda x:x.item() if isinstance(x,np.generic) else str(x)
    (HERE/'e06_implementation_review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,default=encode),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='checks'},ensure_ascii=False,indent=2,default=encode))



# Archival safety: executing this reference copy must not fit or overwrite outputs.
if __name__ == '__main__':
    raise SystemExit('Reference source only. Use run.py e06-audit or e06-reconstruct-splits.')
