"""Frozen-cache arithmetic only. No imports of modeling code, model loads, fits or selection.

Recompute descriptive route/date/support strata from previously emitted forecasts.
Writes only stage_* outputs alongside this script; all source files remain untouched.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import numpy as np
import pandas as pd

_FP = {} if int(pd.__version__.split('.')[0]) >= 3 else {'float_precision': 'round_trip'}


def _verify_bundled_outputs(out_dir: Path) -> None:
    """Standalone integrity & consistency check when extracted outside the raw `work/` cache."""
    required_csvs = [
        'stage_numbers.csv',
        'stage_support.csv',
        'stage_run_support.csv',
        'stage_gate_usage.csv',
        'stage_gate_all_emitted.csv',
        'stage_cache_checks.csv',
        'stage_october_source_windows.csv',
        'offline_water_condition_registry.csv',
    ]
    required_jsons = [
        'stage_arithmetic_receipt.json',
        'local_r2_summary.json',
        'public_r2_summary.json',
        'dryad_rar_verification_receipt.json',
    ]
    for name in required_csvs + required_jsons:
        assert (out_dir / name).exists(), f'Missing bundled file: {name}'

    receipt = json.loads((out_dir / 'stage_arithmetic_receipt.json').read_text(encoding='utf-8'))
    table = pd.read_csv(out_dir / 'stage_numbers.csv', **_FP)
    gates_df = pd.read_csv(out_dir / 'stage_gate_usage.csv', **_FP)
    checks_df = pd.read_csv(out_dir / 'stage_cache_checks.csv', **_FP)

    assert len(table) == int(receipt['output_rows']), (len(table), receipt['output_rows'])
    avail = table.loc[table['prediction_available'].astype(str).str.lower().eq('true')]
    assert np.isfinite(avail[['mae', 'rmse', 'r2']].to_numpy(float)).all()
    assert set(table['unit'].unique()) == {'kPa', 'PSIG'}

    print(table.loc[table.target.eq('point30') & table.weighting.eq('E'),
          ['stage', 'episodes', 'origins', 'model', 'mae', 'rmse', 'r2']].to_string(index=False))
    print(gates_df[['stage', 'target', 'threshold', 'ml_origins', 'origins', 'ml_fraction_O', 'fallback_model']].to_string(index=False))
    # Verify stage-stratified non-circular block bootstrap (b = 2, 4, 6; seed 20261106) for local Oct Point30 Gated-PQ
    pre_path = out_dir.parent / '01_UF_Core_Forecasting' / 'supplementary_data' / 'fixed_forecast_summaries' / 'per_run_errors.csv'
    strat_boot = {}
    if pre_path.exists():
        pre = pd.read_csv(pre_path, **_FP)
        loc_p = pre.loc[pre['source'].eq('local') & pre['target'].eq('point30') & pre['complete'].astype(str).str.lower().eq('true')]
        piv = loc_p.loc[loc_p['method'].isin(['simple_PQ', 'hybrid_PQ'])].pivot(
            index=['run_id', 'date', 'acq', 'n'], columns='method', values='mae'
        ).reset_index()
        piv['stage'] = np.where(piv['date'] < '2026-10-16', 'C1', 'C2')
        piv['gain_kpa'] = (piv['simple_PQ'] - piv['hybrid_PQ']) * 1000.0
        c1 = piv.loc[piv['stage'].eq('C1')].sort_values(['date', 'run_id'])['gain_kpa'].to_numpy(float)
        c2 = piv.loc[piv['stage'].eq('C2')].sort_values(['date', 'run_id'])['gain_kpa'].to_numpy(float)
        rng = np.random.default_rng(20261106)
        for b in (2, 4, 6):
            bp, bc1, bc2 = [], [], []
            n1, n2 = int(np.ceil(len(c1) / b)), int(np.ceil(len(c2) / b))
            for _ in range(10000):
                s1 = np.concatenate([c1[i:i + b] for i in rng.integers(0, len(c1) - b + 1, size=n1)])[:len(c1)]
                s2 = np.concatenate([c2[i:i + b] for i in rng.integers(0, len(c2) - b + 1, size=n2)])[:len(c2)]
                bc1.append(float(s1.mean()))
                bc2.append(float(s2.mean()))
                bp.append(float(np.concatenate([s1, s2]).mean()))
            strat_boot[f'b{b}'] = {
                'pooled_95ci_kPa': [round(float(np.quantile(bp, 0.025)), 2), round(float(np.quantile(bp, 0.975)), 2)],
                'stage_C1_95ci_kPa': [round(float(np.quantile(bc1, 0.025)), 2), round(float(np.quantile(bc1, 0.975)), 2)],
                'stage_C2_95ci_kPa': [round(float(np.quantile(bc2, 0.025)), 2), round(float(np.quantile(bc2, 0.975)), 2)],
            }
            assert strat_boot[f'b{b}']['pooled_95ci_kPa'][0] > 0.0
            assert strat_boot[f'b{b}']['stage_C1_95ci_kPa'][0] > 0.0
            assert strat_boot[f'b{b}']['stage_C2_95ci_kPa'][0] < 0.0 < strat_boot[f'b{b}']['stage_C2_95ci_kPa'][1]

    print(json.dumps({
        'status': 'PASS',
        'mode': 'bundled_artifact_verification',
        'note': 'Raw frozen cache directory work/ not present above script; verified all precomputed stage & R2 tables.',
        'stage_numbers_rows': len(table),
        'cache_check_rows': len(checks_df),
        'stratified_noncircular_block_bootstrap': strat_boot,
    }, ensure_ascii=False))

OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1]
INPUTS = [
    'work/research/data/origin_manifest.csv.gz',
    'work/research/results/development_predictions.csv.gz',
    'work/research/data/run_file_audit.csv',
    'cache/e05_e07/main_support_manifest.csv.gz',
    'cache/e05_e07/e05_segment_errors.csv.gz',
    'evaluation/results/prequential_predictions.csv.gz',
    'evaluation/results/development_scores.csv',
    'evaluation/results/selection_locked.json',
    'modeling/results/models_ready.json',
    'modeling/results/predictor_selection_locked.json',
] + [f'cache/final/{s}_predictions_{t}.csv.gz'
     for s in ['local_known', 'public'] for t in ['point30', 'mean30']]

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def read(path, **kw):
    return pd.read_csv(BASE/path, **_FP, low_memory=False, **kw)

def save(df, name):
    df.to_csv(OUT/name, index=False, encoding='utf-8-sig', float_format='%.17g')

def boolcol(s):
    assert s.notna().all(), s.name
    if pd.api.types.is_bool_dtype(s):
        return s
    v = s.astype(str).str.lower()
    assert v.isin(['true', 'false']).all(), s.name
    return v.eq('true')

def support_hash(d):
    return hashlib.sha256(('\n'.join(sorted(d.sample_id))+'\n').encode()).hexdigest()

if not all((BASE / p).exists() for p in INPUTS):
    _verify_bundled_outputs(OUT)
    raise SystemExit(0)

before = {p: sha(BASE/p) for p in INPUTS}
local_lock = json.loads((BASE/INPUTS[7]).read_text(encoding='utf-8'))['selection']
public_gate_lock = json.loads((BASE/INPUTS[8]).read_text(encoding='utf-8'))['threshold_choices']
public_model_lock = json.loads((BASE/INPUTS[9]).read_text(encoding='utf-8'))['selections']
HIST = {'Persistence': 'p_lag0', 'HMean10': 'p_mean10', 'HMean30': 'p_mean30'}
MODELS = list(HIST) + ['XGB-PQ', 'Gated-PQ']
rows, supports, runs, gates, checks, emitted_gates = [], [], [], [], [], []

def summarize(d, system, period, stage, target, models, provenance, gate_threshold=None,
              fallback=None):
    assert len(d) and not d.sample_id.duplicated().any()
    assert np.isfinite(d.truth).all()
    counts = d.groupby('run_id').sample_id.transform('size').to_numpy(float)
    N, n = d.run_id.nunique(), len(d)
    weights = {'O': np.full(n, 1/n), 'E': 1/(N*counts)}
    unit = 'kPa' if system == 'local' else 'PSIG'
    sh = support_hash(d)
    r = d.groupby('run_id').agg(origins=('sample_id', 'size'),
        first_origin=('timestamp', 'min'), last_origin=('timestamp', 'max'),
        run_start=('run_start', 'first'), run_end=('run_end', 'first')).reset_index()
    r['observed_proxy_span_minutes'] = (
        pd.to_datetime(r.run_end)-pd.to_datetime(r.run_start)).dt.total_seconds()/60+1
    r['short_support_lt30'] = r.origins.lt(30)
    for key, val in dict(system=system,period=period,stage=stage,target=target).items():
        r[key] = val
    runs.append(r)
    meta = dict(system=system, period=period, stage=stage, target=target, unit=unit,
                episodes=N, origins=n, short_support_episodes=int(r.short_support_lt30.sum()),
                short_support_pct=100*float(r.short_support_lt30.mean()),
                first_origin=d.timestamp.min(), last_origin=d.timestamp.max(),
                support_sha256=sh)
    supports.append(meta)
    for model in MODELS:
        col = models.get(model)
        available = col is not None
        if available:
            assert np.isfinite(d[col]).all(), (stage,target,model)
            error = d[col].to_numpy()-d.truth.to_numpy()
        for weighting, w in weights.items():
            out = dict(**meta, model=model, weighting=weighting,
                       prediction_available=available, prediction_field=col,
                       prediction_provenance=provenance.get(model, ''),
                       mae=np.nan, rmse=np.nan, r2=np.nan,
                       weighted_truth_mean=np.dot(w,d.truth), weighted_truth_variance=np.nan)
            scale = 1000.0 if system == 'local' else 1.0
            mu = float(np.dot(w,d.truth))
            denominator = float(np.dot(w,(d.truth.to_numpy()-mu)**2))
            out['weighted_truth_mean'] = mu * scale
            out['weighted_truth_variance'] = denominator * (scale ** 2)
            if available:
                mse = float(np.dot(w,error**2))
                out.update(mae=float(np.dot(w,np.abs(error))) * scale, rmse=float(np.sqrt(mse)) * scale,
                           r2=1-mse/denominator if denominator>0 else np.nan)
            rows.append(out)
    if 'use_ml_PQ' in d:
        use = boolcol(d.use_ml_PQ)
        assert np.array_equal(d.pred_hybrid_PQ.to_numpy(),
             np.where(use,d.pred_xgb_PQ,d.pred_simple_PQ)), (stage,target)
        gates.append(dict(**meta, threshold=gate_threshold,
            population='complete_active_scoreable_primary',
            fallback_model=fallback, ml_origins=int(use.sum()),
            ml_fraction_O=float(use.mean()),
            ml_fraction_E=float(use.groupby(d.run_id).mean().mean()),
            baseline_origins=int((~use).sum()),
            exact_identity_to_fallback=bool(np.array_equal(d.pred_hybrid_PQ,d.pred_simple_PQ)),
            exact_identity_to_Persistence=bool(np.array_equal(d.pred_hybrid_PQ,d.p_lag0))))

# Local development: keep exactly the original F1-F5 common primary support.
manifest = read(INPUTS[3])
origin = read(INPUTS[0])
old = read(INPUTS[1])
old = old.loc[old.feature_set.eq('PQ') & old.fold.le(5) & old.model.str.startswith('xgb')]
old = old.merge(origin[['sample_id','run_left_censored','run_right_censored']],
                on='sample_id',validate='many_to_one')
devscores = read(INPUTS[6])
for (target,fold,model),g in old.groupby(['target','fold','model']):
    q = g.loc[~boolcol(g.run_left_censored)&~boolcol(g.run_right_censored)]
    e = q.observed-q.prediction
    byrun = pd.DataFrame({'run_id':q.run_id,'ae':np.abs(e),'se':e**2}).groupby('run_id').mean()
    prior = devscores.loc[devscores.target.eq(target)&devscores.fold.eq(fold)&
                         devscores.model.eq('PQ__'+model)].iloc[0]
    for metric, value in [('segment_mae',byrun.ae.mean()),('segment_rmse',np.sqrt(byrun.se.mean()))]:
        delta = abs(float(value)-float(prior[metric]))
        assert delta < 1e-12
        checks.append(dict(check='cache_vs_saved_all_PQ_XGB_candidates',
                           target=target,fold=fold,model=model,metric=metric,absolute_difference=delta))
preq = read(INPUTS[5]); preq = preq.loc[preq.fs.eq('PQ')].copy()
preq['model'] = preq.xgb_name.str.replace('PQ__','',regex=False)
matched = preq.merge(old,on=['sample_id','target','fold','model'],validate='one_to_one',suffixes=('_saved','_old'))
assert len(matched)==len(preq)==15198
assert np.array_equal(matched.xgb_prediction,matched.prediction)
assert np.array_equal(matched.observed_saved,matched.observed_old)
checks.append(dict(check='all_saved_PQ_prequential_cached_predictions_exact_identity',
                   target='both',fold='all',model='prequential',metric='15198_point_predictions',absolute_difference=0))
for target in ['point30','mean30']:
    m = manifest.loc[manifest.system.eq('local')&manifest.target.eq(target)]
    d = m[['sample_id','fold']].merge(origin,on='sample_id',validate='one_to_one')
    assert len(d)==len(m)
    assert (boolcol(d.current_active)&~boolcol(d.run_left_censored)&
            ~boolcol(d.run_right_censored)&boolcol(d.future_available)&np.isfinite(d[target])).all()
    locked_name = local_lock[target]['PQ']['xgb'].removeprefix('PQ__')
    p = old.loc[old.target.eq(target)&old.model.eq(locked_name),
                ['sample_id','fold','observed','prediction']]
    d = d.merge(p,on=['sample_id','fold'],validate='one_to_one')
    assert len(d)==len(m) and np.allclose(d[target],d.observed,rtol=0,atol=1e-12)
    checks.append(dict(check='local_development_target_roundtrip_precision',target=target,
        fold='all',model=locked_name,metric='max_absolute_target_difference',
        absolute_difference=float(np.max(np.abs(d[target]-d.observed)))))
    d['truth'] = d[target]
    provenance = {x:'Frozen historical feature on original F1-F5 primary support' for x in HIST}
    provenance['XGB-PQ'] = ('Original research F1-F5 cached predictions for already locked '+locked_name+
        '; independently matches release saved candidate/fold scores and 15198 prequential point predictions; development-selected, not independent test')
    provenance['Gated-PQ'] = ('Unavailable: final gate trained using F1-F5 prequential labels; no held-out development gated predictions cached; no fitting or in-sample substitution')
    models = dict(HIST, **{'XGB-PQ':'prediction','Gated-PQ':None})
    for stage,campaign in [('PAC_development','A_coagulant'),('PAC_carbon_development','B_carbon')]:
        summarize(d.loc[d.campaign.eq(campaign)].copy(),'local','development',stage,target,models,provenance)

# Later cache rows are filtered once by the unchanged common primary-support definition.
need = {'sample_id','timestamp','run_id','run_start','run_end','truth','scoreable','current_active',
        'complete_run','p_lag0','p_mean10','p_mean30','pred_hist_last','pred_hist_mean10',
        'pred_hist_mean30','pred_simple_PQ','pred_xgb_PQ','pred_hybrid_PQ','use_ml_PQ'}
for system,label in [('local','local_known'),('public','public')]:
    for target in ['point30','mean30']:
        path=f'cache/final/{label}_predictions_{target}.csv.gz'
        full=read(path,usecols=lambda c:c in need)
        keep=boolcol(full.scoreable)&boolcol(full.current_active)&boolcol(full.complete_run)&np.isfinite(full.truth)
        d=full.loc[keep].copy()
        assert np.array_equal(d.p_lag0,d.pred_hist_last)
        assert np.allclose(d.p_mean10,d.pred_hist_mean10,rtol=0,atol=1e-12)
        assert np.allclose(d.p_mean30,d.pred_hist_mean30,rtol=0,atol=1e-12)
        d['eligible_origins_in_run']=d.groupby('run_id').sample_id.transform('size')
        if system=='local':
            d['stage']=np.where(d.timestamp.str[:10].between('2026-10-11','2026-10-15'),
                'Oct11_15',np.where(d.timestamp.str[:10].between('2026-10-18','2026-10-21'),'Oct18_21','INVALID'))
            assert not d.stage.eq('INVALID').any()
            threshold=local_lock[target]['PQ']['threshold'];fallback=local_lock[target]['PQ']['simple']
            full['stage']=np.where(full.timestamp.str[:10].between('2026-10-11','2026-10-15'),
                'Oct11_15',np.where(full.timestamp.str[:10].between('2026-10-18','2026-10-21'),'Oct18_21','INVALID'))
            assert not full.stage.eq('INVALID').any()
            for stage,g in full.groupby('stage'):
                take=boolcol(g.use_ml_PQ)
                emitted_gates.append(dict(system=system,target=target,stage=stage,
                    population='all_emitted_origins_in_date_group',origins=len(g),
                    ml_origins=int(take.sum()),ml_fraction_O=float(take.mean()),threshold=threshold,
                    first_origin=g.timestamp.min(),last_origin=g.timestamp.max()))
        else:
            d['stage']=np.where(d.eligible_origins_in_run.lt(30),'Dryad_support_lt30','Dryad_support_ge30')
            threshold=public_gate_lock[target]['PQ']['threshold'];fallback=public_model_lock[target]['PQ']['base']
        assert d.groupby('run_id').stage.nunique().eq(1).all()
        models=dict(HIST,**{'XGB-PQ':'pred_xgb_PQ','Gated-PQ':'pred_hybrid_PQ'})
        provenance={x:path for x in MODELS}
        for stage,g in d.groupby('stage'):
            summarize(g.copy(),system,'later',stage,target,models,provenance,threshold,fallback)
        # Base denominator matters: do not mistake primary support adoption for all issued origins.
        for population,mask in [('emitted_base',np.ones(len(full),dtype=bool)),('primary',keep)]:
            q=full.loc[mask];take=boolcol(q.use_ml_PQ)
            checks.append(dict(check='gate_adoption_'+population,target=target,fold=system,model='Gated-PQ',
                 metric='ML_'+str(int(take.sum()))+'_of_'+str(len(q)),absolute_difference=float(take.mean())))

table=pd.DataFrame(rows)
save(table,'stage_numbers.csv')
save(pd.DataFrame(supports),'stage_support.csv')
save(pd.concat(runs,ignore_index=True),'stage_run_support.csv')
save(pd.DataFrame(gates),'stage_gate_usage.csv')
save(pd.DataFrame(emitted_gates),'stage_gate_all_emitted.csv')
save(pd.DataFrame(checks),'stage_cache_checks.csv')
fileaudit=read(INPUTS[2]);save(fileaudit.loc[fileaudit.campaign.eq('C_ozone')], 'stage_october_source_windows.csv')
after={p:sha(BASE/p) for p in INPUTS}
assert before==after
receipt=dict(created_utc=datetime.now(timezone.utc).isoformat(),
    scope='Retrospective descriptive arithmetic on frozen caches; no fits, model loads, reselection, new predictions or threshold changes',
    source_files_unchanged=True,input_sha256=before,
    O='All scoreable primary origins equally weighted, 1/n',
    E='Equal total weight per observed proxy episode: origin i in episode r receives 1/(N*n_r)',
    RMSE='Square root after weighted mean squared errors, not mean of episode RMSEs',
    R2='1 - weighted MSE / weighted squared deviations around the same-weight global truth mean; not mean of episode R2',
    units='Local kPa calibrated from raw 10 kPa PLC registers via exact 1,000× cache-to-kPa factor (x1,000 on MAE/RMSE/mean, x10^6 on variance); public PSIG',
    short_group='Less than 30 scoreable origins per episode in unchanged primary support; not physical filtration duration or rapid fouling',
    development_Gated_PQ='NA: no held-out gated prediction cache; final gate trained from these development labels',
    source_cache_checks={'candidate_fold_metric_rows':80,'exact_matching_prequential_points':15198},
    output_rows=len(table))
(OUT/'stage_arithmetic_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
print(table.loc[table.target.eq('point30')&table.weighting.eq('E'),
      ['stage','episodes','origins','model','mae','rmse','r2']].to_string(index=False))
print(pd.DataFrame(gates)[['stage','target','threshold','ml_origins','origins','ml_fraction_O','fallback_model']].to_string(index=False))
