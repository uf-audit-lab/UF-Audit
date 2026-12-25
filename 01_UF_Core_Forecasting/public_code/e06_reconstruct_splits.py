"""Reconstruct E06 split memberships without fitting, from authorized frozen inputs.

Reconstructs deterministic inner-split memberships from frozen fold definitions.
All 192 original train/validation set hashes must match before PASS is written.
No raw measurements, timestamps, original IDs, or token key are exported.
"""
from pathlib import Path
import argparse, ast, hashlib, hmac, json, os, types
import numpy as np
import pandas as pd

PACKAGE=Path(__file__).resolve().parents[1]
DATA=PACKAGE/'supplementary_data/s16_s18_validation_e06'
KEY=['source','window','target','design','scale']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_json(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def idhash(d):return hashlib.sha256('\n'.join(sorted(d.sample_id)).encode()).hexdigest()
def no_fit(*a,**k):raise RuntimeError('E06 split reconstruction forbids model fitting or prediction.')

def load_original(workspace,plan):
    path=workspace/'cache/src/controlled_validation.py'
    assert sha(path)==plan['code_sha256'],'original controller source differs from frozen plan'
    assert sha(workspace/'modeling/src/model_public.py')==plan['model_code_sha256']
    assert sha(workspace/'modeling/protocol.json')==plan['model_protocol_sha256']
    # Runtime path binding only; original file bytes remain unchanged and hashed.
    tree=ast.parse(path.read_text(encoding='utf-8'))
    for i,node in enumerate(tree.body):
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='BASE' for t in node.targets):
            tree.body[i]=ast.parse('BASE = Path(_E06_WORKSPACE_ROOT)').body[0]
    module=types.ModuleType('e06_split_reconstruction_original')
    module.__file__=str(path);module._E06_WORKSPACE_ROOT=str(workspace)
    exec(compile(ast.fix_missing_locations(tree),str(path),'exec'),module.__dict__)
    module.BASE=workspace;module.model.BASE=workspace
    module.model.ROOT=workspace/'modeling';module.model.DATA=workspace/'data_processing/data'
    module.train_predict=no_fit
    for name in ['fit','predict','prepare','develop','calibrate']:setattr(module.model,name,no_fit)
    return module

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace-dir',type=Path,required=True)
    parser.add_argument('--out-dir',type=Path,required=True)
    parser.add_argument('--token-key-file',type=Path,help='Optional private local key; NEVER copied into output.')
    args=parser.parse_args();workspace=args.workspace_dir.resolve();out=args.out_dir.resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Use a new empty output directory')
    out.mkdir(parents=True,exist_ok=True)
    plan=json.loads((DATA/'experiment_plan.json').read_text(encoding='utf-8'))
    records=json.loads((DATA/'split_receipts_saved_redacted.json').read_text(encoding='utf-8'))
    expected={tuple(r[k] for k in KEY):r for r in records}
    assert len(expected)==96
    token_key=args.token_key_file.read_bytes() if args.token_key_file else os.urandom(32)
    assert len(token_key)>=32
    cache={}
    def token(source,kind,value):
        k=(source,kind,str(value))
        if k not in cache:cache[k]=hmac.new(token_key,'\0'.join(k).encode(),hashlib.sha256).hexdigest()[:32]
        return cache[k]
    m=load_original(workspace,plan)
    sources=['cache/src/controlled_validation.py','modeling/src/model_public.py','modeling/protocol.json','work/research/data/origin_manifest.csv.gz','work/research/data/run_file_audit.csv','work/research/config.json','modeling/data/train_features.csv.gz','data_processing/data/public_batches.csv']
    source_identity=[{'relative_path':p,'sha256':sha(workspace/p),'bytes':(workspace/p).stat().st_size} for p in sources]
    checks=[];matrices=[]
    for source in ['local','public']:
        d=m.local_data()[0] if source=='local' else m.public_data()
        assert (set(d.campaign)=={'A_coagulant','B_carbon'}) if source=='local' else (d.partition.eq('train').all() and d.batch_id.str[2:].astype(int).max()==85)
        for window,tr0,va0,meta in m.outer_windows(source,d):
            for target in plan['targets']:
                pool=tr0.loc[tr0.current_active & tr0[target+'_scoreable'] & m.model.available(tr0,'PQ')].copy().reset_index(drop=True)
                assert pool.target_end.max()<va0.history_start.min()
                assert pool.target_raw_timestamp.max()<va0.history_oldest_raw_timestamp.min()
                designs=m.inner_designs(pool,plan['seed']+window+(100 if source=='public' else 0))
                valid={k:len(v['train'])>=50 and bool(v['val'].complete_run.any()) for k,v in designs.items()}
                min_n=min((int((~v['train'].fixed_prefix).sum()) for k,v in designs.items() if valid[k]),default=0)
                full=pd.concat([pool,va0],ignore_index=True)
                assert not full.sample_id.duplicated().any()
                primary=full.current_active & full[target+'_scoreable'] & full.complete_run & m.model.available(full,'PQ')
                matrix=pd.DataFrame({'sample_token':[token(source,'sample',x) for x in full.sample_id],
                    'run_token':[token(source,'run',x) for x in full.run_id],
                    'outer_role':['past_pool']*len(pool)+['subsequent']*len(va0),
                    'primary_score_eligible':primary.to_numpy(bool),
                    'fixed_prefix':full.fixed_prefix.to_numpy(bool)})
                assert matrix.sample_token.is_unique
                for method,item in designs.items():
                    val=item['val']
                    for scale in ['natural','matched_n']:
                        train=item['train'].copy()
                        if scale=='matched_n' and valid[method]:
                            fixed=train.loc[train.fixed_prefix];other=train.loc[~train.fixed_prefix]
                            rng=np.random.default_rng(plan['seed']+window+41+(100 if source=='public' else 0))
                            take=rng.choice(len(other),size=min_n,replace=False)
                            train=pd.concat([fixed,other.iloc[take]],ignore_index=True)
                        label=(source,window,target,method,scale);saved=expected[label]
                        th,vh=idhash(train),idhash(val)
                        actual={'fit_n':len(train),'fit_runs':int(train.run_id.nunique()),'fixed_prefix_n':int(train.fixed_prefix.sum()),
                            'validation_n':len(val),'validation_primary_n':int(val.complete_run.sum()),
                            'validation_primary_runs':int(val.loc[val.complete_run,'run_id'].nunique()),
                            'estimable':bool(valid[method] and len(train)>=50)}
                        assert th==saved['training_ids_sha256'] and vh==saved['validation_ids_sha256'],label
                        assert all(actual[k]==saved[k] for k in actual),(label,actual)
                        assert not set(train.sample_id)&set(val.sample_id)
                        if method in ['whole_runs','acquisition_batches_purged','forward_purged']:
                            assert not set(train.run_id)&set(val.run_id)
                        col=method+'__'+scale
                        assignment=np.full(len(full),'U',dtype='<U1')
                        assignment[full.sample_id.isin(train.sample_id).to_numpy()]='T'
                        assignment[full.sample_id.isin(val.sample_id).to_numpy()]='V'
                        assignment[len(pool):]='O'
                        matrix[col]=assignment
                        checks.append({**dict(zip(KEY,label)),**actual,'training_ids_sha256_reconstructed':th,
                            'training_ids_sha256_saved':saved['training_ids_sha256'],
                            'validation_ids_sha256_reconstructed':vh,'validation_ids_sha256_saved':saved['validation_ids_sha256'],
                            'both_original_hashes_match':True,'counts_match':True,'status':'reconstructed_verified_against_original_hashes'})
                path=out/f'{source}_window{window}_{target}_reconstructed_membership.csv.gz'
                matrix.to_csv(path,index=False,compression={'method':'gzip','mtime':0},encoding='utf-8')
                matrices.append({'file':path.name,'sha256':sha(path),'source':source,'window':window,'target':target,
                    'rows':len(matrix),'past_pool_rows':len(pool),'subsequent_rows':len(va0),
                    'primary_subsequent_rows':int(primary.iloc[len(pool):].sum()),
                    'original_outer_pool_ids_sha256':idhash(pool),'original_outer_subsequent_ids_sha256':idhash(va0)})
                print(json.dumps({'source':source,'window':window,'target':target,'split_configs_verified':8,'matrix_rows':len(matrix)}),flush=True)
    assert len(checks)==96
    pd.DataFrame(checks).to_csv(out/'partition_hash_and_count_verification.csv',index=False,encoding='utf-8-sig')
    write_json(out/'reconstruction_receipt.json',{'status':'PASS','artifact_status':'reconstructed deterministic split memberships matching saved SHA-256 receipts',
        'configurations_verified':96,'original_set_hashes_verified':192,'matrix_files':matrices,'source_identity':source_identity,
        'model_fits':0,'model_predictions_generated':0,'measurement_or_timestamp_columns_exported':0,
        'token_method':'HMAC-SHA256 truncated to 128 bits, private random key not distributed; pseudonymous sample/run tokens consistent only within this reconstruction',
        'source_path_binding':'Original controller BASE rebound in memory; imported model BASE/ROOT/DATA rebound. Source bytes checked against original frozen plan; files unchanged.',
        'limits':['Original runtime row-ID files were not persisted; reconstruction matches original sorted-set hashes, not an independently archived row ordering.',
                  'Token membership matrices support assignment/count/group-overlap checks; they cannot reveal original timestamps or independently repeat timing purges without authorized original inputs.',
                  'Inner pointwise predictions and all-candidate outer pointwise predictions are not supplied. This run does not recreate model losses.']})
    print(json.dumps({'status':'PASS','configurations':96,'original_set_hashes':192,'model_fits':0}),flush=True)

if __name__=='__main__':main()
