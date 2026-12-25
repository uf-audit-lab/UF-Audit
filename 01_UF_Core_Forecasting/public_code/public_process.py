"""Public Dryad processing only; no local inputs, active-state fitting or models."""
from pathlib import Path
import argparse,json,time
import numpy as np
import pandas as pd
_FP = {} if int(pd.__version__.split('.')[0]) >= 3 else {'float_precision': 'round_trip'}
import public_processing_core as p

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw-dir',type=Path,required=True,help='Extracted data in UF-RO system folder containing training/ and test/')
    ap.add_argument('--out-dir',type=Path,required=True)
    ap.add_argument('--reference-dir',type=Path,help='Optional previously frozen processing data directory; compare full minute and origin tables')
    args=ap.parse_args();start=time.monotonic();out=args.out_dir.resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new/empty output directory; frozen data are never overwritten')
    out.mkdir(parents=True,exist_ok=True)
    meta=Path(__file__).resolve().parent/'public_metadata'
    audit=json.loads((meta/'file_audit.json').read_text(encoding='utf-8'))
    snapshot=p.check_sources(args.raw_dir,audit)
    admitted=sorted([f for f in audit if f.get('status')=='time_profiled_UF_candidate' and 0<f['modal_elapsed_step_seconds']<=60],key=lambda f:(pd.Timestamp(f['raw_first_time']),f['relative_path']))
    assert len(admitted)==142
    previous_end=None
    for f in admitted:
        assert previous_end is None or pd.Timestamp(f['raw_first_time'])>previous_end
        previous_end=pd.Timestamp(f['raw_last_time'])
        units=dict(zip(f['header'],f['units']))
        assert units['PT-101']=='PSIG' and units['FE/FT-100']=='GPM' and units['TE/TT-100']=='deg_C'
    minutes=[];files=[];events=[];n=len(admitted);ntrain=int(np.floor(.6*n));ncal=int(np.floor(.2*n))
    for i,f in enumerate(admitted):
        m,info,e=p.process_file(args.raw_dir,f,f'UF{i+1:03d}')
        partition='train' if i<ntrain else 'calibration' if i<ntrain+ncal else 'test'
        m['partition']=partition
        info.update({'partition':partition,'raw_first_time':f['raw_first_time'],'raw_last_time':f['raw_last_time'],'nominal_step_seconds':f['modal_elapsed_step_seconds'],'source_sha256':f['sha256'],'filename_date_conflict':not f['filename_date_matches_first_time']})
        minutes.append(m);files.append(info);events.extend(e)
        if (i+1)%25==0:p.log('public_batches_processed',completed=i+1,total=n)
    minute=pd.concat(minutes,ignore_index=True);batches=pd.DataFrame(files)
    starts={part:minute.loc[minute.partition.eq(part),'timestamp'].min() for part in ['train','calibration','test']}
    bounds={'train':(starts['train'],starts['calibration']),'calibration':(starts['calibration'],starts['test']),'test':(starts['test'],minute.timestamp.max()+pd.Timedelta(minutes=1))}
    origins,blocks=p.build_origins(minute,bounds)
    for name,values in [('past_pq_origins',origins.groupby('batch_id').size()),('point30_scoreable',origins.loc[origins.point30_scoreable].groupby('batch_id').size()),('mean30_scoreable',origins.loc[origins.mean30_scoreable].groupby('batch_id').size()),('time_blocks',blocks.groupby('batch_id').size()),('blocks_ge61',blocks.loc[blocks.clock_valid & blocks.minutes.ge(61)].groupby('batch_id').size())]:
        batches[name]=batches.batch_id.map(values).fillna(0).astype(int)
    checks=p.validate_tables(minute,origins,batches,bounds)
    for name,frame in [('public_minute.csv.gz',minute),('public_origins.csv.gz',origins),('public_batches.csv',batches),('public_blocks.csv',blocks),('public_clock_events.csv',pd.DataFrame(events))]:p.csv_out(frame,out/name)
    p.write_json(out/'source_snapshot.json',snapshot)
    p.write_json(out/'processing_policy.json',p.POLICY)
    p.write_json(out/'validation_checks.json',checks)
    reference_checks=[]
    # Always verify the portable public batch/block reference tables.
    pairs=[(meta/('reference_'+name),out/name) for name in ['public_batches.csv','public_blocks.csv']]
    if args.reference_dir:
        pairs += [(args.reference_dir/name,out/name) for name in ['public_minute.csv.gz','public_origins.csv.gz']]
    for saved,new in pairs:
        a=pd.read_csv(saved,**_FP,low_memory=False)
        b=pd.read_csv(new,**_FP,low_memory=False)
        pd.testing.assert_frame_equal(a,b,check_exact=True)
        reference_checks.append({'file':new.name,'rows':len(b),'columns':len(b.columns),'status':'PASS','comparison':'all columns, exact decoded CSV values','max_numeric_absolute_difference':0.0})
    p.check_sources(args.raw_dir,audit)
    report={'status':'PASS','public_sources_hash_verified':len(snapshot),'admitted_batches':len(batches),'raw_rows_processed':int(batches.raw_rows.sum()),'minute_rows':len(minute),'origins':len(origins),'point30_scoreable':int(origins.point30_scoreable.sum()),'mean30_scoreable':int(origins.mean30_scoreable.sum()),'batch_partition_counts':batches.partition.value_counts().to_dict(),'original_invariant_checks_passed':len(checks),'reference_comparisons':reference_checks,'seconds':time.monotonic()-start,'new_model_fits':0,'local_data_read':False,'scope':'public raw files to minute-grid candidates and chronological partitions only; no active-state feature generation, model fitting, gating or full end-to-end model replication','archive_checksum_verified':False,'verification_identity':'180 extracted-file hashes matched the original admission audit; archive hash and fresh remote download identity were not independently checked'}
    p.write_json(out/'public_processing_check.json',report);print(json.dumps(report,indent=2))

if __name__=='__main__':main()
