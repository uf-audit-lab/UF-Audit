"""Independent public minute-to-segmentation check; no private input or model fit.

This implementation intentionally does not import the original analysis, audit,
feature-generation, or prediction routines. Saved aggregate scores are opened
only after all candidate, state, support and score outputs have been computed.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse, hashlib, json, time
import numpy as np
import pandas as pd
_FP = {} if int(pd.__version__.split('.')[0]) >= 3 else {'float_precision': 'round_trip'}

META = Path(__file__).resolve().parent / 'public_metadata'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def write_csv(path, frame):
    frame.to_csv(path, index=False, float_format='%.17g',
                 compression={'method':'gzip','mtime':0} if path.name.endswith('.gz') else None)


def read_table(path):
    return pd.read_csv(path, **_FP, low_memory=False)


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def compare(actual, expected, keys, tolerance, label):
    require(set(actual.columns) == set(expected.columns), label+': column mismatch')
    a=actual.sort_values(keys).reset_index(drop=True)[expected.columns]
    b=expected.sort_values(keys).reset_index(drop=True)
    require(len(a)==len(b), label+': row count mismatch')
    require(not a.duplicated(keys).any() and not b.duplicated(keys).any(), label+': duplicate key')
    maxdiff=0.
    for col in b:
        require(a[col].isna().equals(b[col].isna()), label+': NA mask '+col)
        if col in tolerance:
            aa=a[col].to_numpy(float);bb=b[col].to_numpy(float)
            require(np.allclose(aa,bb,rtol=1e-12,atol=tolerance[col],equal_nan=True),label+': values '+col)
            finite=np.isfinite(aa)&np.isfinite(bb)
            if finite.any():maxdiff=max(maxdiff,float(np.max(np.abs(aa[finite]-bb[finite]))))
        else:
            require(a[col].eq(b[col]).fillna(False).all() or a[col].equals(b[col]), label+': exact values '+col)
    return {'table':label,'rows':len(a),'columns':len(a.columns),'status':'PASS','maximum_absolute_difference':maxdiff,
            'exact_fields':'all except explicitly tolerated floating arithmetic; exact NA masks and ranks'}


def verify_provenance(processed):
    snapshot=json.loads((processed/'source_snapshot.json').read_text(encoding='utf-8'))
    audit=json.loads((META/'file_audit.json').read_text(encoding='utf-8'))
    found={r['source_file']:r['sha256'] for r in snapshot}
    expected={r['relative_path']:r['sha256'] for r in audit}
    require(len(snapshot)==len(found)==180 and found==expected,'Source snapshot differs from locked research admission manifest')
    prior=json.loads((processed/'public_processing_check.json').read_text(encoding='utf-8'))
    require(prior['status']=='PASS' and prior['public_sources_hash_verified']==180 and prior['admitted_batches']==142,
            'Input must be a completed public-process output')
    return {'snapshot_hashes_matching_study_manifest':len(found),'upstream_processing_status':prior['status'],
            'official_archive_authenticated':False,
            'meaning':'Checks the upstream receipt and snapshot against the study manifest. This command does not reread the 180 raw files or authenticate the official archive.'}


def reconstruct(minute, origins, controls):
    """Independent window arrays, including rejected-future origins; never read predictions."""
    minute=minute.copy()
    minute['timestamp']=pd.to_datetime(minute.timestamp)
    require(not minute.duplicated(['time_block_id','timestamp']).any(),'Duplicate minute key')
    starts=minute.groupby('partition').timestamp.min().to_dict()
    ends={'train':starts['calibration'],'calibration':starts['test'],'test':minute.timestamp.max()+pd.Timedelta(minutes=1)}
    pieces=[]
    for block,g in minute.groupby('time_block_id',sort=False):
        g=g.sort_values('timestamp').reset_index(drop=True)
        require(g.timestamp.diff().dropna().eq(pd.Timedelta(minutes=1)).all(),f'Non-continuous block: {block}')
        for col in ['source_file','batch_id','epoch_id','partition','clock_valid']:
            require(g[col].nunique(dropna=False)==1,f'Block crosses {col}: {block}')
        p=g.pressure.to_numpy(float);q=g.flow.to_numpy(float);n=len(g)
        if n<31 or not bool(g.clock_valid.iloc[0]):continue
        known=np.isfinite(p)&np.isfinite(q)
        history=np.lib.stride_tricks.sliding_window_view(known,31).all(axis=1)
        positions=np.flatnonzero(history)+30
        if not len(positions):continue
        d=g.iloc[positions][['batch_id','source_file','time_block_id','partition','timestamp']].copy().reset_index(drop=True)
        d['sample_id']=block+'_'+d.timestamp.dt.strftime('%Y%m%dT%H%M')
        d['history_start']=d.timestamp-pd.Timedelta(minutes=30)
        d['target_end']=d.timestamp+pd.Timedelta(minutes=30)
        d['history_pq_complete']=True
        available=positions+30<n
        point=np.full(len(d),np.nan);future_mean=np.full(len(d),np.nan)
        point[available]=p[positions[available]+30]
        # This uses explicit windows, not the historical pandas rolling code.
        future_windows=np.lib.stride_tricks.sliding_window_view(p,30)[positions[available]+1]
        future_valid=np.isfinite(future_windows).all(axis=1)
        vals=np.full(len(future_windows),np.nan)
        vals[future_valid]=np.mean(future_windows[future_valid],axis=1)
        future_mean[available]=vals
        part=g.partition.iloc[0]
        within=(d.history_start>=starts[part])&(d.target_end<ends[part])
        d['future_grid_available']=available;d['support_inside_partition']=within
        for target,values in [('point30',point),('mean30',future_mean)]:
            eligible=available&np.isfinite(values)&within.to_numpy()
            d[target+'_scoreable']=eligible
            d[target]=np.where(eligible,values,np.nan)
        d['pred_last']=p[positions]
        for width in [10,30]:
            windows=np.lib.stride_tricks.sliding_window_view(p,width)
            d[f'pred_mean{width}']=np.mean(windows[positions-width+1],axis=1)
        pieces.append(d)
    candidates=pd.concat(pieces,ignore_index=True)
    require(not candidates.sample_id.duplicated().any(),'Duplicate candidate sample_id')
    compare_cols=['sample_id','batch_id','source_file','time_block_id','partition','timestamp','history_start','target_end',
                  'history_pq_complete','future_grid_available','support_inside_partition','point30_scoreable','mean30_scoreable','point30','mean30']
    reference=origins[compare_cols].copy()
    for col in ['timestamp','history_start','target_end']:reference[col]=pd.to_datetime(reference[col])
    candidate_check=compare(candidates[compare_cols],reference,['sample_id'],{'point30':1e-10,'mean30':1e-10},'all_public_origin_windows_and_targets')
    candidates['fold']=0
    batch_number=candidates.batch_id.str.removeprefix('UF').astype(int)
    for fold in controls['folds']:
        include=batch_number.between(fold['validation_batch_min'],fold['validation_batch_max'])
        require(candidates.loc[include,'partition'].eq('train').all(),'Validation candidate outside training partition')
        require(int(include.sum())==fold['validation_base_rows'],'Original fold candidate count differs')
        candidates.loc[include,'fold']=fold['fold']
    dev=candidates.loc[candidates.fold.gt(0)].sort_values(['fold','timestamp','sample_id']).reset_index(drop=True)
    require(np.isfinite(dev[['pred_last','pred_mean10','pred_mean30']]).all().all(),'Missing historical prediction')
    public_minute=minute.loc[minute.batch_id.isin(dev.batch_id)].sort_values(['time_block_id','timestamp']).reset_index(drop=True)
    public_minute['sample_id']=public_minute.time_block_id+'_'+public_minute.timestamp.dt.strftime('%Y%m%dT%H%M')
    position=pd.Series(np.arange(len(public_minute)),index=public_minute.sample_id)
    dev['minute_position']=position.loc[dev.sample_id].to_numpy()
    return dev,public_minute,candidate_check


def scan_runs(states):
    """A left-to-right scan, independent of original change-point/groupby routines."""
    runs=[];begin=0
    while begin<len(states):
        end=begin+1
        while end<len(states) and states[end]==states[begin]:end+=1
        runs.append((begin,end,int(states[begin])))
        begin=end
    return runs


def segment_minutes(minute,variant,controls):
    assignments=np.empty(len(minute),dtype=np.int64)
    states=np.empty(len(minute),dtype=np.int8)
    records=[];bridged=0
    for block,g in minute.groupby('time_block_id',sort=False):
        positions=g.index.to_numpy()
        p=g.pressure.to_numpy(float);q=g.flow.to_numpy(float)
        known=g.clock_valid.to_numpy(bool)&np.isfinite(p)&np.isfinite(q)
        active=(p>controls['pressure_threshold']*variant['pressure_multiplier'])&(q>controls['flow_threshold']*variant['flow_multiplier'])
        s=np.where(known,active.astype(np.int8),-1)
        original=s.copy();limit=variant['bridge_max_gridpoints'];sources=g.source_file.to_numpy()
        if limit:
            # Decisions use the original low runs, with unchanged bounding states.
            for begin,end,state in scan_runs(original):
                if state==0 and end-begin<=limit and begin>0 and end<len(s):
                    if original[begin-1]==original[end]==1 and np.all(sources[begin-1:end+1]==sources[begin-1]):
                        s[begin:end]=1;bridged+=end-begin
        require(np.array_equal(s[~known],original[~known]),'Bridge changed an unknown gridpoint')
        require(np.all((s==original)|((original==0)&(s==1))),'Bridge changed a non-low state')
        for ordinal,(begin,end,state) in enumerate(scan_runs(s),1):
            run_index=len(records)
            complete=begin>0 and end<len(s) and s[begin-1]>=0 and s[end]>=0
            records.append({'run_index':run_index,'v_run':f'{block}_S{ordinal:04d}','source_group':g.batch_id.iloc[0],
                            'block':block,'state':state,'start':g.timestamp.iloc[begin],'end':g.timestamp.iloc[end-1],
                            'complete':bool(complete),'minutes':end-begin,'source_files':len(set(sources[begin:end])),
                            'system':'public','variant':variant['name']})
            assignments[positions[begin:end]]=run_index
        states[positions]=s
    return states,assignments,pd.DataFrame(records),bridged


def grouped_mae(errors,groups):
    if not len(errors):return np.nan
    require(np.all(groups>=0),'Unassigned grouping on a common pool')
    counts=np.bincount(groups)
    sums=np.bincount(groups,weights=errors)
    return float(np.mean(sums[counts>0]/counts[counts>0]))


def compute(dev,minute,controls,out):
    per_variant={};registries=[];membership=[];coverage=[];score=[];fold_rows=[]
    for variant in controls['variants']:
        name=variant['name']
        state,assignment,registry,bridged=segment_minutes(minute,variant,controls)
        at=dev.minute_position.to_numpy(int);run=assignment[at]
        active=state[at]==1
        complete=registry.complete.to_numpy(bool)[run]
        per_variant[name]={'run':run,'active':active,'complete':complete,'registry':registry,'bridged':bridged}
        registries.append(registry)
    for target in controls['targets']:
        target_ok=dev[target+'_scoreable'].to_numpy(bool)&np.isfinite(dev[target].to_numpy(float))
        eligible={name:v['active']&v['complete']&target_ok for name,v in per_variant.items()}
        baseline=eligible['baseline'];common=np.logical_and.reduce(list(eligible.values()))
        base_run=np.where(baseline,per_variant['baseline']['run'],-1)
        for name,v in per_variant.items():
            mask=eligible[name];overlap=mask&baseline
            registry=v['registry'];run=v['run']
            n=int(mask.sum());base_n=int(baseline.sum())
            coverage.append(dict(system='public',target=target,variant=name,candidate_pool=len(dev),active_candidates=int(v['active'].sum()),
                complete_active_candidates=int((v['active']&v['complete']).sum()),eligible_origins=n,eligible_segments=len(np.unique(run[mask])),
                original_cached_origins=n,reconstructed_origins=0,prediction_coverage=1.,common_with_baseline=int(overlap.sum()),baseline_origins=base_n,
                new_vs_baseline=int((mask&~baseline).sum()),lost_vs_baseline=int((baseline&~mask).sum()),all9_common=int(common.sum()),bridged_gridpoints=v['bridged']))
            support=dev.loc[mask,['sample_id','fold','batch_id','timestamp']].copy()
            support['v_run']=registry.v_run.to_numpy()[run[mask]]
            support['v_start']=registry.start.to_numpy()[run[mask]];support['v_end']=registry.end.to_numpy()[run[mask]]
            support['v_complete']=True;support['in_baseline']=baseline[mask];support['in_all9_common']=common[mask]
            support['system']='public';support['target']=target;support['variant']=name
            write_csv(out/f'public_support_{target}_{name}.csv.gz',support)
            identity='\n'.join(support.sample_id+'|'+support.v_run)+'\n'
            membership.append({'target':target,'variant':name,'origins':n,'segments':support.v_run.nunique(),
                               'sorted_fold_timestamp_support_and_run_sha256':hashlib.sha256(identity.encode()).hexdigest()})
            for fold in controls['folds']:
                fm=mask&dev.fold.eq(fold['fold']).to_numpy()
                fold_rows.append({'target':target,'variant':name,'fold':fold['fold'],'candidate_origins':int(dev.fold.eq(fold['fold']).sum()),
                                  'eligible_origins':int(fm.sum()),'eligible_segments':len(np.unique(run[fm]))})
            for pool,poolmask in [('variant_full_available',mask),('pairwise_with_baseline',overlap),('all9_common',common)]:
                for model in controls['models']:
                    ae=np.abs(dev.loc[poolmask,target].to_numpy()-dev.loc[poolmask,'pred_'+model].to_numpy())
                    vals={'point':float(np.mean(ae)) if len(ae) else np.nan,'segment_variant':grouped_mae(ae,run[poolmask])}
                    if pool!='variant_full_available':vals['segment_baseline']=grouped_mae(ae,base_run[poolmask])
                    for weighting,mae in vals.items():
                        score.append(dict(system='public',target=target,variant=name,pool=pool,weighting=weighting,model=model,mae=mae,
                             n_origins=int(poolmask.sum()),n_segments=len(np.unique(run[poolmask])),
                             n_baseline_segments=len(np.unique(base_run[poolmask][base_run[poolmask]>=0]))))
    scores=pd.DataFrame(score)
    scores['rank']=scores.groupby(['system','target','variant','pool','weighting']).mae.rank(method='min')
    coverage=pd.DataFrame(coverage);folds=pd.DataFrame(fold_rows)
    # Original public fold 2 had no complete baseline segment; preserve it.
    for fold in controls['folds']:
        x=folds.loc[folds.variant.eq('baseline')&folds.fold.eq(fold['fold'])]
        require(x.eligible_segments.eq(fold['primary_complete_runs']).all(),'Baseline complete segments changed within original fold')
    write_csv(out/'public_segmentation_scores.csv',scores)
    write_csv(out/'public_segmentation_coverage.csv',coverage)
    write_csv(out/'public_segment_registry.csv.gz',pd.concat(registries,ignore_index=True))
    write_csv(out/'public_support_membership_checks.csv',pd.DataFrame(membership))
    write_csv(out/'public_fold_support.csv',folds)
    write_csv(out/'public_rule_predictions.csv.gz',dev.drop(columns='minute_position'))
    return scores,coverage,folds


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--processed-dir',type=Path,required=True,help='Complete output directory from public-process')
    ap.add_argument('--out-dir',type=Path,required=True)
    args=ap.parse_args();start=time.monotonic();out=args.out_dir.resolve();processed=args.processed_dir.resolve()
    require(out!=processed,'Output cannot be the input directory')
    require(not out.exists() or not any(out.iterdir()),'Use a new or empty output directory')
    out.mkdir(parents=True,exist_ok=True)
    lockpath=META/'segmentation_controls.json'
    require(lockpath.is_file(),'Missing segmentation_controls.json')
    controls=json.loads(lockpath.read_text(encoding='utf-8'))
    names=['public_minute.csv.gz','public_origins.csv.gz','source_snapshot.json','public_processing_check.json']
    before={name:sha(processed/name) for name in names}
    provenance=verify_provenance(processed)
    minute=read_table(processed/'public_minute.csv.gz');origins=read_table(processed/'public_origins.csv.gz')
    dev,minute_dev,origin_check=reconstruct(minute,origins,controls)
    print(json.dumps({'stage':'independent_origin_reconstruction','origins':len(origins),'development_candidates':len(dev),'status':'PASS'}),flush=True)
    scores,coverage,folds=compute(dev,minute_dev,controls,out)
    # Only now read saved scoring results; never use them to generate predictions,
    # thresholds, states, memberships, target eligibility, MAE or ranks.
    comparisons=[origin_check]
    comparisons.append(compare(scores,read_table(META/'reference_public_segmentation_scores.csv'),
        ['system','target','variant','pool','weighting','model'],{'mae':1e-10},'nine_variants_two_targets_all_pools_scores'))
    comparisons.append(compare(coverage,read_table(META/'reference_public_segmentation_coverage.csv'),
        ['system','target','variant'],{},'nine_variants_two_targets_coverage'))
    for name in names:require(sha(processed/name)==before[name],'Input changed during execution: '+name)
    receipt={'status':'PASS','created_utc':datetime.now(timezone.utc).isoformat(),'controls_sha256':sha(lockpath),
        'implementation_sha256':sha(Path(__file__)),'processed_input_sha256':before,'provenance':provenance,
        'candidate_reconstruction_rows':len(origins),'development_candidates':len(dev),'development_minute_rows':len(minute_dev),
        'variants':len(controls['variants']),'targets':controls['targets'],'historical_rules':controls['models'],
        'score_rows_recomputed':len(scores),'coverage_rows_recomputed':len(coverage),'fold_support_rows':len(folds),
        'comparisons':comparisons,'input_files_unchanged':True,'local_pointwise_inputs_read':False,'saved_pointwise_predictions_read':False,
        'original_analysis_functions_called':False,'model_fits':0,'thresholds_refitted':False,'unknown_gridpoints_bridged':0,
        'coverage_field_semantics':'original_cached_origins/reconstructed_origins retain the historical provenance categories for compatibility. All three rule predictions in this check are independently recomputed from public minutes; no cached predictions are read.',
        'scope':'Independent public minute-to-origin windows, fixed historical predictions, nine segmentation variants, support/completeness, original folds, both targets, point/segment MAE and ranks on full/pairwise/all-nine pools. Not model retraining or full raw-to-model replication.',
        'output_sha256':{p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()},'seconds':time.monotonic()-start}
    write_json(out/'public_segmentation_comparison_receipt.json',receipt)
    print(json.dumps(receipt,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
