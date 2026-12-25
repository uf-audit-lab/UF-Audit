"""Descriptive raw-value runs and gap inventory, before forecast-rule freezing."""
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd

PACKAGE=Path(__file__).resolve().parent.parent
BASE=PACKAGE/"data/dynamic_membrane"
out=Path(os.environ.get('EXTENSION_OUTPUT_DIR',str(PACKAGE/'generated/dynamic_membrane')))/'raw_audit'
frames=[]
for path in sorted((BASE/'raw').glob('*.tsv')):
    f=pd.read_csv(path,sep='\t',header=None)
    f['timestamp']=pd.to_datetime(f[0]+' '+f[1],format='%Y/%m/%d %H:%M:%S')
    f['source_file']=path.name
    frames.append(f)
all_rows=pd.concat(frames,ignore_index=True).sort_values('timestamp',kind='stable').reset_index(drop=True)
d=all_rows.timestamp.diff().dt.total_seconds()
gaps=[]
for i in np.flatnonzero(d.ne(60)&d.notna()):
    gaps.append({'before':str(all_rows.timestamp.iloc[i-1]),'after':str(all_rows.timestamp.iloc[i]),'delta_seconds':float(d.iloc[i]),'missing_minute_positions':int(d.iloc[i]/60-1),'before_file':all_rows.source_file.iloc[i-1],'after_file':all_rows.source_file.iloc[i]})
pd.DataFrame(gaps).to_csv(out/'all_clock_gaps.csv',index=False,encoding='utf-8-sig')
run_rows=[]; negative_intervals=[]; summary={}
for raw_col in [2,4]:
    key=f'column_{raw_col+1:02d}'
    value=all_rows[raw_col]
    run=(value.ne(value.shift())|d.ne(60)).cumsum()
    for r,g in all_rows.groupby(run,sort=False):
        run_rows.append({'column':key,'raw_value':float(g[raw_col].iloc[0]),'start':str(g.timestamp.iloc[0]),'end':str(g.timestamp.iloc[-1]),'consecutive_minute_rows':len(g),'negative':bool(g[raw_col].iloc[0]<0)})
    negative=value.lt(0)
    nr=(negative.ne(negative.shift())|d.ne(60)).cumsum()
    for r,g in all_rows.loc[negative].groupby(nr.loc[negative],sort=False):
        negative_intervals.append({'column':key,'start':str(g.timestamp.iloc[0]),'end':str(g.timestamp.iloc[-1]),'consecutive_minute_rows':len(g),'min_raw':float(g[raw_col].min()),'max_raw':float(g[raw_col].max())})
    frequencies=value.value_counts().head(10)
    summary[key]={'negative_rows':int(negative.sum()),'negative_fraction':float(negative.mean()),'most_frequent_values':[{'raw_value':float(v),'rows':int(n)} for v,n in frequencies.items()],'runs_at_least_30_minute_rows':sum(x['column']==key and x['consecutive_minute_rows']>=30 for x in run_rows),'largest_exact_value_run_rows':max(x['consecutive_minute_rows'] for x in run_rows if x['column']==key)}
run_frame=pd.DataFrame(run_rows).sort_values(['column','consecutive_minute_rows'],ascending=[True,False])
run_frame.to_csv(out/'all_exact_value_runs.csv',index=False,encoding='utf-8-sig')
run_frame.loc[run_frame.consecutive_minute_rows>=30].to_csv(out/'exact_value_runs_at_least_30_rows.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(negative_intervals).to_csv(out/'negative_value_intervals.csv',index=False,encoding='utf-8-sig')
boundary=pd.read_csv(out/'daily_boundaries.csv')
summary['clock']={'gap_count':len(gaps),'missing_minute_positions':sum(g['missing_minute_positions'] for g in gaps),'noncontinuous_daily_boundaries':boundary.loc[~boundary.exact_minute_boundary].to_dict('records')}
summary['interpretation']='Exact-value runs are numerical audit findings, not labelled downtime, failure, cleaning or active filtration; 30-row listing threshold is descriptive and does not remove data.'
(out/'plateau_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=True,indent=2))
print(run_frame.head(8).to_string(index=False))
print(run_frame.loc[run_frame.column.eq('column_05')].head(8).to_string(index=False))
