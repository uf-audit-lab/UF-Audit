"""Source-preserving UF ETL. No predictor fitting, model selection, or scoring.

Minute values are whole as-of rows on an explicit minute grid, not interpolated
measurements. The public origin table is a past-PQ-complete *candidate* table;
training-only operating-state rules belong to the next modelling stage.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
_FP = {} if int(pd.__version__.split('.')[0]) >= 3 else {'float_precision': 'round_trip'}

POLICY = {
    'version': 'UF_data_1.0', 'date': '2026-11-06',
    'purpose': 'D02-D05 data preparation only; no predictive performance calculated',
    'raw_archive_checksum_verified': False,
    'clock': 'Internal Excel date serial, origin 1899-12-30; millisecond precision; timezone undocumented',
    'admission': 'Known absolute Time/elapsed/UF tags; nominal elapsed mode >0 and <=60s; exact original schema; no guesses',
    'minute': 'For each source and monotone clock epoch, ceil raw time to minute and retain the single latest whole physical row in (t-60s,t]',
    'epoch_break': 'Absolute clock delta <=0 or elapsed delta <0; no rewriting of either clock',
    'ambiguous_clock': 'All minute bins touched by the intersection of any two within-source epoch time spans are flagged and cannot support a window',
    'clock_mismatch': 'Record absolute delta minus elapsed delta exceeding 1s; diagnostic flag only, no imputation or silent clock correction',
    'primary_channels': {'pressure': 'PT-101 (UF inlet filtration pressure, PSIG)',
                         'flow': 'FE/FT-100 (UF inlet flow, GPM)'},
    'temperature': 'TE/TT-100 deg_C; retain raw value, auxiliary-valid only if finite and 0<T<50; no row removal for primary PQ',
    'other_auxiliary': 'pH, ORP, turbidity, RPM and clockless dose not admitted as model inputs at this data stage',
    'pressure_flow_qc': 'Finite values required in the 31 minute history; negative/zero values retained and flagged, never made absolute',
    'window': 'History grid t-30..t (31 observations); point target grid t+30; mean target grid t+1..t+30',
    'origin': 'Only past continuous valid-clock and finite PQ history controls emission; no future state/target/duration filter',
    'future': 'Require same source/epoch/time block for all 30 future grid positions; point additionally requires endpoint P; mean requires all 30 P; future Q does not control pressure scoreability',
    'grid_semantics': 'History and horizon are nominal grid minutes; physical observations can be <60s old; actual observation lead and age retained',
    'batch': 'All admitted source files, including short files, remain indivisible acquisition batches; observed source intervals are verified disjoint',
    'split': 'Chronological complete batches: floor(.6*N) train, floor(.2*N) calibration, remainder test, not minutes or outcome counts',
    'support_purge': 'Scoring support must have history_start >= partition grid start and target_end < partition grid end; origins retained if future not scoreable',
    'state_filter': 'Not fitted or applied here; past-PQ candidate table is a superset for subsequent training-only state specification',
    'forbidden_inputs': 'Strict allow-list only. Exclude all target_*, future_*, actual_*horizon/lead, *_scoreable, *_score_reason, support_inside_partition, point30, mean30, full batch/block end/duration, IDs and partition labels',
    'input_allowlist': 'Base observation candidates pressure/flow; temperature conditional. The next stage must explicitly register causal lag/summary features from these base columns; no metadata or diagnosis column enters by default.',
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str, allow_nan=False), encoding='utf-8')


def csv_out(frame, path):
    frame.to_csv(path, index=False, encoding='utf-8-sig', compression='infer')


def log(event, **fields):
    print(json.dumps({'event': event, **fields}, ensure_ascii=False, default=str), flush=True)


def check_sources(source, audit):
    rows = []
    for f in audit:
        path = source / f['relative_path']
        got = sha(path)
        if got != f['sha256']:
            raise ValueError(f'Source differs from admission audit: {f["relative_path"]}')
        rows.append({'source_file': f['relative_path'], 'bytes': path.stat().st_size, 'sha256': got})
    return rows


def process_file(source, entry, batch_id):
    pieces, events, epochs = [], [], {}
    prev_ns, prev_elapsed, previous_epoch = None, None, 0
    total = 0
    max_dt, max_mismatch = 0., 0.
    raw_first_ns, raw_last_ns = None, None
    elapsed_first, elapsed_last = None, None
    for chunk in pd.read_csv(source / entry['relative_path'], encoding=entry['encoding'],
                             sep=entry['delimiter'], skiprows=[1], dtype=float,
                             chunksize=100000, **_FP, skip_blank_lines=False):
        if chunk.columns.tolist() != entry['header']:
            raise ValueError('Unexpected schema')
        total += len(chunk)
        numeric_time = chunk['Time'].to_numpy()
        elapsed = chunk['Time Elapsed'].to_numpy()
        if not (np.isfinite(numeric_time).all() and ((numeric_time >= 30000) & (numeric_time <= 70000)).all() and np.isfinite(elapsed).all()):
            raise ValueError('Unexpected invalid clock; do not silently drop records')
        raw = pd.to_datetime(chunk['Time'], unit='D', origin='1899-12-30').dt.round('ms')
        ns = raw.to_numpy(dtype='datetime64[ns]').astype(np.int64)
        dt = np.r_[np.nan if prev_ns is None else (ns[0] - prev_ns) / 1e9, np.diff(ns) / 1e9]
        de = np.r_[np.nan if prev_elapsed is None else elapsed[0] - prev_elapsed, np.diff(elapsed)]
        breaks = (dt <= 0) | (de < 0)
        epoch_no = previous_epoch + np.cumsum(breaks).astype(int)
        mismatch = dt - de
        event_mask = breaks | (np.isfinite(mismatch) & (np.abs(mismatch) > 1))
        for pos in np.flatnonzero(event_mask):
            events.append({
                'source_file': entry['relative_path'], 'batch_id': batch_id,
                'source_row_number': int(chunk.index[pos]) + 3,
                'raw_timestamp': raw.iloc[pos], 'absolute_step_seconds': float(dt[pos]),
                'elapsed_step_seconds': float(de[pos]), 'clock_minus_elapsed_step_seconds': float(mismatch[pos]),
                'event': 'epoch_break' if breaks[pos] else 'clock_step_disagreement_gt1s',
                'new_epoch_number': int(epoch_no[pos]),
            })
        finite_dt = dt[np.isfinite(dt)]
        finite_mismatch = mismatch[np.isfinite(mismatch)]
        if len(finite_dt):
            max_dt = max(max_dt, float(finite_dt.max()))
        if len(finite_mismatch):
            max_mismatch = max(max_mismatch, float(np.abs(finite_mismatch).max()))
        if raw_first_ns is None:
            raw_first_ns, elapsed_first = ns[0], float(elapsed[0])
        raw_last_ns, elapsed_last = ns[-1], float(elapsed[-1])
        prev_ns, prev_elapsed, previous_epoch = int(ns[-1]), float(elapsed[-1]), int(epoch_no[-1])
        chunk['source_row_number'] = chunk.index.to_numpy() + 3
        chunk['epoch_number'] = epoch_no
        chunk['raw_timestamp'] = raw.to_numpy()
        chunk['timestamp'] = raw.dt.ceil('min').to_numpy()
        for number, group in chunk.groupby('epoch_number', sort=False):
            info = epochs.setdefault(int(number), {'start': group.raw_timestamp.min(), 'end': group.raw_timestamp.max(), 'raw_rows': 0})
            info['start'] = min(info['start'], group.raw_timestamp.min())
            info['end'] = max(info['end'], group.raw_timestamp.max())
            info['raw_rows'] += len(group)
        # Within an epoch the physical clock is strictly increasing. tail(1)
        # preserves one entire raw row, including its missing values.
        pieces.append(chunk.groupby(['epoch_number', 'timestamp'], sort=False).tail(1).copy())
    if total != entry['rows']:
        raise ValueError(f'Raw row count changed: {entry["relative_path"]}')
    minute = pd.concat(pieces, ignore_index=True).sort_values(['epoch_number', 'raw_timestamp', 'source_row_number'])
    minute = minute.drop_duplicates(['epoch_number', 'timestamp'], keep='last').reset_index(drop=True)
    minute['batch_id'] = batch_id
    minute['source_file'] = entry['relative_path']
    minute['original_folder'] = entry['original_folder']
    minute['epoch_id'] = [f'{batch_id}_E{n:02d}' for n in minute.epoch_number]
    minute['clock_ambiguous'] = False
    epoch_keys = sorted(epochs)
    for i, left in enumerate(epoch_keys):
        for right in epoch_keys[i + 1:]:
            start = max(epochs[left]['start'], epochs[right]['start'])
            end = min(epochs[left]['end'], epochs[right]['end'])
            if start <= end:
                mask = minute.epoch_number.isin([left, right]) & minute.timestamp.between(start.ceil('min'), end.ceil('min'))
                minute.loc[mask, 'clock_ambiguous'] = True
                events.append({'source_file': entry['relative_path'], 'batch_id': batch_id,
                               'event': 'overlapping_clock_epochs', 'overlap_start': start,
                               'overlap_end': end, 'affected_minute_rows': int(mask.sum())})
    minute['clock_valid'] = ~minute.clock_ambiguous
    minute['pressure'] = minute['PT-101']
    minute['flow'] = minute['FE/FT-100']
    minute['temperature'] = minute['TE/TT-100']
    minute['pq_finite'] = np.isfinite(minute.pressure) & np.isfinite(minute.flow)
    minute['temperature_valid'] = np.isfinite(minute.temperature) & minute.temperature.gt(0) & minute.temperature.lt(50)
    minute['pressure_negative'] = minute.pressure.lt(0)
    minute['flow_negative'] = minute.flow.lt(0)
    minute['pressure_zero'] = minute.pressure.eq(0)
    minute['flow_zero'] = minute.flow.eq(0)
    minute['record_age_seconds'] = (minute.timestamp - minute.raw_timestamp).dt.total_seconds()
    boundary = (minute.epoch_number.ne(minute.epoch_number.shift()) |
                minute.timestamp.diff().ne(pd.Timedelta(minutes=1)) |
                ~minute.clock_valid | ~minute.clock_valid.shift(fill_value=True))
    blocks = boundary.cumsum()
    minute['time_block_id'] = [f'{batch_id}_B{n:03d}' for n in blocks]
    info = {'source_file': entry['relative_path'], 'batch_id': batch_id, 'raw_rows': total,
            'minute_rows': len(minute), 'epochs': len(epochs), 'clock_ambiguous_minutes': int(minute.clock_ambiguous.sum()),
            'minute_pq_nonfinite': int((~minute.pq_finite).sum()), 'temperature_invalid': int((~minute.temperature_valid).sum()),
            'clock_step_disagreement_events': sum(e['event'] == 'clock_step_disagreement_gt1s' for e in events),
            'max_raw_absolute_step_seconds': max_dt, 'max_absolute_step_disagreement_seconds': max_mismatch,
            'clock_span_minus_elapsed_span_seconds': (raw_last_ns - raw_first_ns) / 1e9 - (elapsed_last - elapsed_first)}
    return minute, info, events


def build_origins(minute, partition_bounds):
    output, blocks = [], []
    for block_id, group in minute.groupby('time_block_id', sort=False):
        g = group.reset_index(drop=True)
        n = len(g)
        clock_good = bool(g.clock_valid.all())
        pq = g.pq_finite.astype(int)
        history = pq.rolling(31, min_periods=31).sum().eq(31) & clock_good
        origin_positions = np.flatnonzero(history.to_numpy())
        partition = g.partition.iloc[0]
        blocks.append({'time_block_id': block_id, 'batch_id': g.batch_id.iloc[0], 'epoch_id': g.epoch_id.iloc[0],
                       'partition': partition, 'source_file': g.source_file.iloc[0],
                       'start': g.timestamp.iloc[0], 'end': g.timestamp.iloc[-1], 'minutes': n,
                       'clock_valid': clock_good, 'past_pq_eligible_origins': len(origin_positions),
                       'possible_full_grid_origins': max(n - 60, 0) if clock_good else 0})
        if not len(origin_positions):
            continue
        keep_columns = ['batch_id','source_file','source_row_number','epoch_id','time_block_id','partition',
                        'timestamp','raw_timestamp','record_age_seconds','pressure','flow','temperature',
                        'temperature_valid','pressure_negative','flow_negative','pressure_zero','flow_zero']
        d = g.loc[origin_positions, keep_columns].copy().reset_index(drop=True)
        d['sample_id'] = [f'{block_id}_{x:%Y%m%dT%H%M}' for x in d.timestamp]
        d['history_start'] = d.timestamp - pd.Timedelta(minutes=30)
        d['history_oldest_raw_timestamp'] = g.raw_timestamp.iloc[origin_positions - 30].to_numpy()
        d['history_oldest_age_seconds'] = (d.history_start - d.history_oldest_raw_timestamp).dt.total_seconds()
        d['target_end'] = d.timestamp + pd.Timedelta(minutes=30)
        d['history_pq_complete'] = True
        d['history_temperature_complete'] = g.temperature_valid.astype(int).rolling(31, min_periods=31).sum().eq(31).iloc[origin_positions].to_numpy()
        available = origin_positions + 30 < n
        d['future_grid_available'] = available
        # Forward sums cover t+1 ... t+30, not t ... t+29.
        future_p_complete = g.pressure.notna().astype(int).rolling(30, min_periods=30).sum().shift(-30).eq(30)
        future_p_complete &= np.isfinite(g.pressure).astype(int).rolling(30, min_periods=30).sum().shift(-30).eq(30)
        future_q_complete = np.isfinite(g.flow).astype(int).rolling(30, min_periods=30).sum().shift(-30).eq(30)
        endpoint = g.pressure.shift(-30)
        target_raw = g.raw_timestamp.shift(-30)
        mean = g.pressure.where(np.isfinite(g.pressure)).rolling(30, min_periods=30).mean().shift(-30)
        d['target_point_pressure_observed_in_block'] = np.isfinite(endpoint.iloc[origin_positions].to_numpy())
        d['future_pressure_complete'] = future_p_complete.iloc[origin_positions].to_numpy()
        d['future_flow_complete'] = future_q_complete.iloc[origin_positions].to_numpy()
        d['target_raw_timestamp'] = target_raw.iloc[origin_positions].to_numpy()
        d['target_record_age_seconds'] = (d.target_end - d.target_raw_timestamp).dt.total_seconds()
        d['actual_point_lead_from_grid_minutes'] = (d.target_raw_timestamp - d.timestamp).dt.total_seconds() / 60
        d['actual_raw_to_raw_horizon_minutes'] = (d.target_raw_timestamp - d.raw_timestamp).dt.total_seconds() / 60
        d['point30'] = endpoint.iloc[origin_positions].to_numpy()
        d['mean30'] = mean.iloc[origin_positions].to_numpy()
        d['future_negative_pressure_diagnostic'] = g.pressure.lt(0).astype(int).rolling(30, min_periods=30).sum().shift(-30).gt(0).iloc[origin_positions].to_numpy()
        d['future_zero_flow_diagnostic'] = g.flow.eq(0).astype(int).rolling(30, min_periods=30).sum().shift(-30).gt(0).iloc[origin_positions].to_numpy()
        lo, hi = partition_bounds[partition]
        within = d.history_start.ge(lo) & d.target_end.lt(hi)
        d['support_inside_partition'] = within
        d['point30_scoreable'] = d.future_grid_available & d.target_point_pressure_observed_in_block & within
        d['mean30_scoreable'] = d.future_grid_available & d.future_pressure_complete & within
        # Invalid future labels remain missing; no fallback is invented here.
        d.loc[~d.point30_scoreable, 'point30'] = np.nan
        d.loc[~d.mean30_scoreable, 'mean30'] = np.nan
        for target in ['point30','mean30']:
            pressure_good = d.target_point_pressure_observed_in_block if target == 'point30' else d.future_pressure_complete
            d[target + '_score_reason'] = np.select(
                [~d.future_grid_available, ~pressure_good, ~within],
                ['future_not_continuous_in_same_batch_epoch_block', 'future_pressure_missing', 'cross_partition_support'], default='scoreable')
        output.append(d)
    return pd.concat(output, ignore_index=True), pd.DataFrame(blocks)


def validate_tables(minute, origins, batches, bounds):
    checks = []
    def check(name, condition):
        ok = bool(condition)
        checks.append({'check': name, 'passed': ok})
        if not ok:
            raise AssertionError(name)
    check('all batch IDs assigned once', batches.batch_id.is_unique)
    check('all minute rows mapped to exactly one partition', minute.partition.notna().all())
    check('minute unique within epoch', not minute.duplicated(['batch_id','epoch_id','timestamp']).any())
    check('as-of physical observation age in [0,60)', minute.record_age_seconds.ge(0).all() and minute.record_age_seconds.lt(60).all())
    check('canonical pressure equals raw PT-101', np.array_equal(minute.pressure.to_numpy(), minute['PT-101'].to_numpy(), equal_nan=True))
    check('canonical flow equals raw FE/FT-100', np.array_equal(minute.flow.to_numpy(), minute['FE/FT-100'].to_numpy(), equal_nan=True))
    check('sample IDs unique', origins.sample_id.is_unique)
    check('history exactly thirty grid minutes', (origins.timestamp - origins.history_start).eq(pd.Timedelta(minutes=30)).all())
    check('target exactly thirty grid minutes', (origins.target_end - origins.timestamp).eq(pd.Timedelta(minutes=30)).all())
    check('oldest observation is no later than history grid start', origins.history_oldest_age_seconds.ge(0).all() and origins.history_oldest_age_seconds.lt(60).all())
    check('every emitted origin has finite current pressure and flow', np.isfinite(origins[['pressure','flow']].to_numpy()).all())
    check('mean scoreability requires all future P', (~origins.mean30_scoreable | origins.future_pressure_complete).all())
    check('no scoreable label without future grid', (~(origins.point30_scoreable | origins.mean30_scoreable) | origins.future_grid_available).all())
    for target in ['point30','mean30']:
        check(target + ' label finite iff scoreable', np.array_equal(np.isfinite(origins[target]), origins[target+'_scoreable']))
    for partition in ['train','calibration','test']:
        z = origins.loc[(origins.partition == partition) & origins.point30_scoreable]
        lo, hi = bounds[partition]
        check(partition + ' supported inside partition', z.history_start.ge(lo).all() and z.target_end.lt(hi).all())
    for left, right in [('train','calibration'),('calibration','test')]:
        a = origins.loc[(origins.partition == left) & origins.point30_scoreable]
        b = origins.loc[(origins.partition == right) & origins.point30_scoreable]
        check(left + '/' + right + ' no shared batch', not set(a.batch_id) & set(b.batch_id))
        check(left + '/' + right + ' strict nominal support separation', a.target_end.max() < b.history_start.min())
        check(left + '/' + right + ' strict physical support separation', a.target_raw_timestamp.max() < b.history_oldest_raw_timestamp.min())
    check('no origin in ambiguous clock epoch minute', not set(zip(origins.epoch_id, origins.timestamp)) & set(zip(minute.loc[minute.clock_ambiguous,'epoch_id'],minute.loc[minute.clock_ambiguous,'timestamp'])))
    return checks

