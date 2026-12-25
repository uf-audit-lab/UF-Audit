"""Synthetic boundary checks for the independent public segmentation implementation."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from public_segmentation_check import segment_minutes, reconstruct, sha, write_json


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out-file',type=Path,required=True)
    args=ap.parse_args()
    if args.out_file.exists():raise ValueError('Refusing to overwrite output')
    controls={'pressure_threshold':1.,'flow_threshold':1.}
    def minute(states,sources=None):
        states=np.array(states)
        return pd.DataFrame({'time_block_id':'UF021_E01_B01','batch_id':'UF021','source_file':sources or ['a']*len(states),
          'timestamp':pd.date_range('2020-01-01',periods=len(states),freq='min'),'clock_valid':True,
          'pressure':np.where(states<0,np.nan,np.where(states==1,2.,0.)),'flow':2.})
    def run(states,limit,sources=None):
        variant={'name':'test','pressure_multiplier':1.,'flow_multiplier':1.,'bridge_max_gridpoints':limit}
        return segment_minutes(minute(states,sources),variant,controls)
    checks=[]
    def check(name,ok):
        if not ok:raise AssertionError(name)
        checks.append({'check':name,'status':'PASS'})
    s,r,reg,n=run([0,1,0,1,0],1)
    check('one valid low point bridges only when bounded by active',s.tolist()==[0,1,1,1,0] and n==1)
    check('bounded merged active run is complete',reg.loc[reg.state.eq(1),'complete'].all())
    s,_,_,n=run([0,1,0,0,1,0],1)
    check('bridge1 retains a two-point low gap',s.tolist()==[0,1,0,0,1,0] and n==0)
    s,_,_,n=run([0,1,0,0,1,0],2)
    check('bridge2 fills a two-point valid low gap',s.tolist()==[0,1,1,1,1,0] and n==2)
    s,_,reg,n=run([0,1,-1,1,0],2)
    check('unknown gap remains unknown',s.tolist()==[0,1,-1,1,0] and n==0)
    check('active runs adjacent to unknown are censored',not reg.loc[reg.state.eq(1),'complete'].any())
    s,_,reg,n=run([1,0,1],2)
    check('block endpoint active run remains censored after bridge',s.tolist()==[1,1,1] and not reg.complete.any())
    s,_,_,n=run([0,1,0,1,0],2,['a','a','a','b','b'])
    check('new bridge cannot cross source-key boundary',n==0 and s.tolist()==[0,1,0,1,0])
    s,_,_,n=run([0,0,1,0,0],2)
    check('unbounded leading and trailing lows do not bridge',n==0 and s.tolist()==[0,0,1,0,0])
    # Actual window reconstruction is checked against an independently assembled
    # linear-series oracle, including the final unscoreable origins.
    blocks=[];expected=[]
    for batch,part,date in [('UF021','train','2020-01-01'),('UF086','calibration','2020-02-01'),('UF114','test','2020-03-01')]:
        block=batch+'_E01_B01';times=pd.date_range(date,periods=65,freq='min')
        m=pd.DataFrame({'time_block_id':block,'batch_id':batch,'epoch_id':batch+'_E01','source_file':batch+'.csv',
             'partition':part,'timestamp':times,'clock_valid':True,'pressure':np.arange(65,dtype=float),'flow':2.})
        blocks.append(m)
        for i in range(30,65):
            expected.append({'sample_id':block+'_'+times[i].strftime('%Y%m%dT%H%M'),'batch_id':batch,'source_file':batch+'.csv',
                'time_block_id':block,'partition':part,'timestamp':times[i],'history_start':times[i]-pd.Timedelta(minutes=30),
                'target_end':times[i]+pd.Timedelta(minutes=30),'history_pq_complete':True,'future_grid_available':i<35,
                'support_inside_partition':part!='test' or i<35,'point30_scoreable':i<35,'mean30_scoreable':i<35,
                'point30':float(i+30) if i<35 else np.nan,'mean30':i+15.5 if i<35 else np.nan})
    dev,_,_ = reconstruct(pd.concat(blocks,ignore_index=True),pd.DataFrame(expected),
            {'folds':[{'fold':1,'validation_batch_min':21,'validation_batch_max':21,'validation_base_rows':35}]})
    check('last pressure uses t',np.array_equal(dev.pred_last,np.arange(30,65)))
    check('mean10 uses t-9 through t',np.array_equal(dev.pred_mean10,np.arange(30,65)-4.5))
    check('mean30 history uses t-29 through t',np.array_equal(dev.pred_mean30,np.arange(30,65)-14.5))
    check('future mean uses t+1 through t+30',np.array_equal(dev.loc[dev.mean30_scoreable,'mean30'],np.arange(30,35)+15.5))
    check('future unavailable origins still emitted',len(dev)==35 and int(dev.point30_scoreable.sum())==5)
    # Split a block by a missing minute: this malformed input must fail, never join.
    broken=pd.concat(blocks,ignore_index=True).drop(index=10)
    try:reconstruct(broken,pd.DataFrame(expected),{'folds':[]})
    except ValueError as exc:check('missing minute is rejected instead of bridged','Non-continuous block' in str(exc))
    else:raise AssertionError('missing minute accepted')
    receipt={'status':'PASS','checks':checks,'n_checks':len(checks),'synthetic_only':True,
             'implementation_sha256':sha(Path(__file__).with_name('public_segmentation_check.py')),
             'test_script_sha256':sha(Path(__file__))}
    args.out_file.parent.mkdir(parents=True,exist_ok=True)
    write_json(args.out_file,receipt)
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
