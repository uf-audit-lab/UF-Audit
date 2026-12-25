#!/usr/bin/env python3
"""Offline, relocatable entry point for the two CC BY extension datasets."""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import hashlib
import importlib.util
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PROTOCOL_HASH = '61a33bf206c27a5fb73a676c81db37df373fc89d77abe70466d935439bcafe35'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify():
    protocol = ROOT / 'protocol/locked_supplemental_protocol.md'
    if sha(protocol) != PROTOCOL_HASH:
        raise RuntimeError('Locked protocol SHA-256 mismatch')
    manifest = json.loads((ROOT / 'artifact_manifest.json').read_text(encoding='utf-8'))
    for item in manifest:
        path = ROOT / item['path']
        if not path.is_file() or path.stat().st_size != item['bytes'] or sha(path) != item['sha256']:
            raise RuntimeError('Package integrity mismatch: ' + item['path'])
    with (ROOT/'source_file_manifest.csv').open(encoding='utf-8-sig', newline='') as handle:
        raw = list(csv.DictReader(handle))
    if len(raw) != 97:
        raise RuntimeError('Expected 97 licensed source files')
    for item in raw:
        path = ROOT/item['package_path']
        if path.stat().st_size != int(item['repository_bytes']) or sha(path) != item['repository_sha256']:
            raise RuntimeError('Official source checksum mismatch: ' + item['package_path'])
    return {'status':'PASS', 'static_files_verified':len(manifest), 'official_raw_files_verified':len(raw), 'raw_bytes':sum(int(r['repository_bytes']) for r in raw), 'protocol_sha256':PROTOCOL_HASH}

def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as handle:
        return list(csv.DictReader(handle))

def equivalent(a,b):
    if a == b:
        return True, 0.0
    try:
        x,y=float(a),float(b)
        if math.isnan(x) and math.isnan(y): return True,0.0
        delta=abs(x-y)
        return math.isclose(x,y,rel_tol=1e-12,abs_tol=1e-12), delta
    except (ValueError,TypeError):
        pass
    # JSON-encoded dictionaries are semantically compared without relying on key order.
    try:
        return json.loads(a)==json.loads(b),0.0
    except (ValueError,TypeError):
        return False,None

def compare_csv(expected,actual,keys,required_rows=None,fields=None):
    a,b=read_csv(expected),read_csv(actual)
    if required_rows is not None and (len(a)!=required_rows or len(b)!=required_rows):
        raise RuntimeError(f'Unexpected row count in {actual.name}: {len(a)} expected-reference / {len(b)} generated')
    am={tuple(row[k] for k in keys):row for row in a}
    bm={tuple(row[k] for k in keys):row for row in b}
    if len(am)!=len(a) or len(bm)!=len(b) or am.keys()!=bm.keys():
        raise RuntimeError('Comparison keys differ: '+actual.name)
    maximum=0.0; checked=0
    for key,arow in am.items():
        brow=bm[key]
        selected=fields or list(arow)
        for field in selected:
            if field not in brow: raise RuntimeError('Missing field: '+field)
            ok,delta=equivalent(arow[field],brow[field]); checked+=1
            if not ok: raise RuntimeError(f'Difference in {actual.name}: {key}, {field}: {arow[field]} != {brow[field]}')
            if delta is not None and math.isfinite(delta):maximum=max(maximum,delta)
    return {'file':actual.name,'status':'PASS','rows':len(b),'fields_compared':checked,'maximum_absolute_numeric_difference':maximum}

def dynamic(output):
    output.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy()
    env.pop('PYTHONPATH',None)
    env['PYTHONNOUSERSITE']='1'
    env['EXTENSION_OUTPUT_DIR']=str(output)
    # These scripts resolve all inputs from their own package directory.
    for script in ['dynamic_audit_raw.py','dynamic_audit_plateaus.py','dynamic_fixed_rules.py']:
        completed=subprocess.run([sys.executable,str(ROOT/'code'/script)],cwd=ROOT,env=env,text=True,encoding='utf-8',errors='replace',stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (output/(script+'.log')).write_text(completed.stdout,encoding='utf-8')
        if completed.returncode:raise RuntimeError(f'{script} failed; see generated log')
    expected=ROOT/'expected/dynamic_membrane'
    checks=[]
    for file,keys,n in [
        ('fixed_rule_metrics.csv',['channel','subset','period','target','rule'],54),
        ('daily_error_sufficient_statistics.csv',['channel','subset','period','origin_date','target','rule'],1116),
        ('coverage_summary.csv',['channel','subset','period'],9),
        ('coverage_by_date.csv',['channel','subset','origin_date'],201),
        ('scoring_support_fingerprints.csv',['channel','subset','period'],9),
        ('mae_rankings.csv',['channel','subset','period','target'],18),
        ('rmse_rankings.csv',['channel','subset','period','target'],18),
    ]:
        checks.append(compare_csv(expected/file,output/file,keys,n))
    return checks

def secondary(output):
    output.mkdir(parents=True,exist_ok=True)
    spec=importlib.util.spec_from_file_location('extension_secondary',ROOT/'code/secondary_span.py')
    module=importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    module.run(ROOT,output)
    expected=ROOT/'expected/secondary_effluent'
    checks=[]
    for file,keys,n in [
        ('secondary_fouling_duration.csv',['filename'],12),
        ('secondary_other_phases.csv',['filename'],18),
        ('secondary_pressure_duration_summary.csv',['pressure_label_kpa'],6),
        ('secondary_clock_overlap.csv',['pressure_label_kpa'],6),
    ]:
        checks.append(compare_csv(expected/file,output/file,keys,n))
    return checks

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['verify','dynamic','secondary','all'],nargs='?',default='all')
    parser.add_argument('--output',help='Generated output directory; default: package/generated. Expected/reference data are never overwritten.')
    args=parser.parse_args()
    output=Path(args.output).resolve() if args.output else ROOT/'generated'
    for protected in [ROOT/'expected',ROOT/'data',ROOT/'protocol',ROOT/'code',ROOT/'figures']:
        if output==protected or output.is_relative_to(protected):raise ValueError('Output must not overwrite immutable package inputs')
    if output==ROOT:raise ValueError('Choose a separate generated output directory')
    integrity=verify()
    print('Integrity PASS: 97 source files and locked protocol verified.',flush=True)
    if args.action=='verify':
        return
    output.mkdir(parents=True,exist_ok=True)
    results={'status':'PASS','action':args.action,'verified_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'python_version':sys.version.split()[0],'dependencies':{},'integrity':integrity,'comparisons':[],'network_used':False,'model_training':False,'expected_files_modified':False}
    for package in ['numpy','pandas','openpyxl']:
        try:results['dependencies'][package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:results['dependencies'][package]=None
    if args.action in ['dynamic','all']:
        print('Recomputing dynamic-membrane windows and audits...',flush=True)
        results['comparisons'].extend(dynamic(output/'dynamic_membrane'))
        print('Dynamic PASS: 54 score rows, 1116 daily rows, 9 coverage rows, supports and ranks.',flush=True)
    if args.action in ['secondary','all']:
        print('Recomputing the secondary-effluent workbook audit...',flush=True)
        results['comparisons'].extend(secondary(output/'secondary_effluent'))
        print('Secondary PASS: 12 fouling durations, 18 other records and six-level summaries.',flush=True)
    (output/'verification_report.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    print('All requested comparisons PASS. See generated verification_report.json.',flush=True)

if __name__=='__main__':main()
