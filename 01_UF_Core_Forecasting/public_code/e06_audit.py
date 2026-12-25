"""Audit saved E06 losses, selection arithmetic and reconstructed token splits.

This is not model training or loss recomputation from original measurements.
"""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd
_FP = {} if int(pd.__version__.split('.')[0]) >= 3 else {'float_precision': 'round_trip'}

ROOT=Path(__file__).resolve().parents[1]
E=ROOT/'supplementary_data/s16_s18_validation_e06'
KEY=['source','window','target','design','scale']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out-dir',type=Path,required=True)
 p.add_argument('--split-dir',type=Path,default=E/'reconstructed_partitions');a=p.parse_args()
 out=a.out_dir.resolve()
 if out.exists() and any(out.iterdir()):raise ValueError('Use a new empty output directory')
 out.mkdir(parents=True,exist_ok=True)
 plan=json.loads((E/'experiment_plan.json').read_text(encoding='utf-8'));cs=plan['candidates']
 inner=pd.read_csv(E/'inner_candidate_scores_saved_aggregate.csv',**_FP)
 selected=pd.read_csv(E/'validation_design_results_saved_aggregate.csv',**_FP)
 outer=pd.read_csv(E/'common_subsequent_candidate_scores_saved_aggregate.csv',**_FP)
 grid=pd.read_csv(E/'inner_losses_complete_384_grid.csv',**_FP)
 receipts=json.loads((E/'split_receipts_saved_redacted.json').read_text(encoding='utf-8'))
 reconstruction=json.loads((a.split_dir/'reconstruction_receipt.json').read_text(encoding='utf-8'))
 verification=pd.read_csv(a.split_dir/'partition_hash_and_count_verification.csv')
 assert len(inner)==352 and len(selected)==96 and len(outer)==48 and len(grid)==384 and len(receipts)==96
 assert not selected.duplicated(KEY).any() and not inner.duplicated(KEY+['candidate']).any()
 assert reconstruction['status']=='PASS' and reconstruction['model_fits']==0
 assert len(verification)==96 and verification.both_original_hashes_match.all() and verification.counts_match.all()
 assert verification.training_ids_sha256_reconstructed.eq(verification.training_ids_sha256_saved).all()
 assert verification.validation_ids_sha256_reconstructed.eq(verification.validation_ids_sha256_saved).all()
 lookup={tuple(r[k] for k in KEY):r for r in receipts}
 matrices={}
 for item in reconstruction['matrix_files']:
  path=a.split_dir/item['file'];assert sha(path)==item['sha256'],item['file']
  d=pd.read_csv(path)
  assert len(d)==item['rows'] and d.sample_token.is_unique
  assert d.sample_token.str.fullmatch('[0-9a-f]{32}').all() and d.run_token.str.fullmatch('[0-9a-f]{32}').all()
  assert set(d.columns)=={'sample_token','run_token','outer_role','primary_score_eligible','fixed_prefix'}|{method+'__'+scale for method in plan['designs'] for scale in ['natural','matched_n']}
  matrices[(item['source'],item['window'],item['target'])]=d
 assert len(matrices)==12
 comparisons=[];max_diff=0.
 def equal(x,y):
  nonlocal max_diff
  if pd.isna(x) and pd.isna(y):return True
  if pd.isna(x) or pd.isna(y):return False
  delta=abs(float(x)-float(y));max_diff=max(max_diff,delta)
  return np.isclose(x,y,atol=1e-12,rtol=1e-12)
 for r in selected.to_dict('records'):
  label=tuple(r[k] for k in KEY);saved=lookup[label]
  i=inner
  for k in KEY:i=i.loc[i[k].eq(r[k])]
  o=outer.loc[outer.source.eq(r['source'])&outer.window.eq(r['window'])&outer.target.eq(r['target'])].set_index('model')
  assert len(o)==4 and set(o.index)==set(cs)
  if r['estimable']:
   assert len(i)==4 and set(i.candidate)==set(cs) and np.isfinite(i.segment_mae).all()
   by=i.set_index('candidate');chosen=min(cs,key=lambda c:(by.loc[c,'segment_mae'],cs.index(c)))
   assert i.primary_n.eq(r['validation_primary_n']).all() and i.complete_runs.eq(r['validation_primary_runs']).all()
   estimate=by.loc[chosen,'segment_mae'];same=by.loc[chosen,'same_inner_fitted_model_subsequent_mae']
   assert equal(estimate,r['inner_estimated_mae']) and equal(same,r['same_fit_subsequent_mae'])
   assert equal(estimate-same,r['same_fit_estimation_discrepancy'])
   assert equal(o.loc[chosen,'segment_mae']-same,r['refit_future_error_change'])
   assert equal(estimate-o.loc[chosen,'segment_mae'],r['estimation_discrepancy'])
  else:
   assert len(i)==0 and r['source']=='public' and r['window'] in [1,2] and r['design']=='forward_purged'
   assert r['selection_status']=='unestimable_conservative_last' and pd.isna(r['inner_estimated_mae'])
   chosen='last'
  assert chosen==r['selected'] and chosen==saved['selected']
  assert equal(o.loc[chosen,'segment_mae'],r['subsequent_mae'])
  assert equal(o.segment_mae.min(),r['oracle_four_candidate_mae_DIAGNOSTIC'])
  assert equal(r['subsequent_mae']-o.segment_mae.min(),r['selection_regret_DIAGNOSTIC'])
  d=matrices[(r['source'],r['window'],r['target'])];col=r['design']+'__'+r['scale']
  assert set(d[col])<={'T','V','U','O'}
  tr=d.loc[d[col].eq('T')];va=d.loc[d[col].eq('V')];future=d.loc[d.outer_role.eq('subsequent')]
  assert future[col].eq('O').all() and d.loc[d.outer_role.eq('past_pool'),col].ne('O').all()
  primary=va.loc[va.primary_score_eligible]
  count={'fit_n':len(tr),'fit_runs':tr.run_token.nunique(),'validation_n':len(va),'validation_primary_n':len(primary),'validation_primary_runs':primary.run_token.nunique(),'fixed_prefix_n':int(tr.fixed_prefix.sum())}
  assert all(count[k]==r[k]==saved[k] for k in count),(label,count)
  assert len(future.loc[future.primary_score_eligible])==o.primary_n.iloc[0]
  assert future.loc[future.primary_score_eligible,'run_token'].nunique()==o.complete_runs.iloc[0]
  if r['design']!='random_minutes':assert not set(tr.run_token)&set(va.run_token)
  assert not set(tr.sample_token)&set(va.sample_token)
  assert not va.fixed_prefix.any()
  assert d[r['design']+'__natural'].eq('V').equals(d[r['design']+'__matched_n'].eq('V'))
  g=grid
  for k in KEY:g=g.loc[g[k].eq(r[k])]
  assert len(g)==4 and set(g.candidate)==set(cs)
  assert int(g.inner_segment_mae.isna().sum())==(0 if r['estimable'] else 4)
  for gr in g.to_dict('records'):
   assert gr['selected']==(gr['candidate']==chosen)
   if r['estimable']:assert equal(gr['inner_segment_mae'],i.set_index('candidate').loc[gr['candidate'],'segment_mae'])
  comparisons.append({**dict(zip(KEY,label)),'estimable':bool(r['estimable']),'selected_from_saved_losses_or_predeclared_fallback':chosen,'loss_candidate_coverage_verified':True,'selection_and_regret_arithmetic_verified':True,'token_membership_counts_and_groups_verified':True})
 pd.DataFrame(comparisons).to_csv(out/'e06_configuration_checks.csv',index=False,encoding='utf-8-sig')
 receipt={'status':'PASS','configuration_rows':96,'estimable_configurations':88,'unestimable_predeclared_fallback_configurations':8,
  'original_saved_inner_loss_rows':352,'explicit_loss_grid_rows':384,'not_estimated_candidate_cells':32,'original_saved_outer_candidate_rows':48,
  'reconstructed_partition_matrices':12,'original_hash_comparison_receipts_checked':192,'max_saved_aggregate_arithmetic_difference':max_diff,
  'model_fits':0,'predictions_generated':0,'scope':'Replays saved full-candidate loss tables and selection arithmetic; checks reconstructed pseudonymous membership/counts/group disjointness and recorded equality to original ID-set hashes. Does not recompute model losses or reconstruct time support from anonymous tokens.',
  'input_files':[{'path':str(x.relative_to(ROOT)).replace('\\','/'),'sha256':sha(x)} for x in [E/'inner_candidate_scores_saved_aggregate.csv',E/'validation_design_results_saved_aggregate.csv',E/'common_subsequent_candidate_scores_saved_aggregate.csv',E/'inner_losses_complete_384_grid.csv',E/'split_receipts_saved_redacted.json']]}
 (out/'e06_audit_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
 print(json.dumps(receipt,ensure_ascii=False))

if __name__=='__main__':main()
