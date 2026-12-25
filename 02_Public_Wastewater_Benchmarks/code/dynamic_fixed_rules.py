"""Frozen, pressure-only, three-rule descriptive analysis. No fitted model."""
from __future__ import annotations
import collections
import csv
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

PACKAGE = Path(__file__).resolve().parent.parent
BASE = PACKAGE / "data/dynamic_membrane"
PROTOCOL = PACKAGE / "protocol/locked_supplemental_protocol.md"
# No heuristic or score-dependent protocol edit.
EXPECTED = "61a33bf206c27a5fb73a676c81db37df373fc89d77abe70466d935439bcafe35"
assert hashlib.sha256(PROTOCOL.read_bytes()).hexdigest() == EXPECTED
OUT = Path(os.environ.get("EXTENSION_OUTPUT_DIR", str(PACKAGE / "generated/dynamic_membrane")))
OUT.mkdir(parents=True, exist_ok=True)
RULES = ("Persistence", "HMean10", "HMean30")
TARGETS = ("Point30", "FMean30")
PERIODS = ("earlier", "later", "all")
SCOPES = (("sludge_assisted", "full", 2), ("control", "full", 4), ("control", "nonnegative_history", 4))

def csv_write(name, rows):
    assert rows
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as h:
        writer = csv.DictWriter(h, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

inventory = json.loads((BASE / "metadata/pressure_files.json").read_bytes())
frames = []
for item in sorted(inventory, key=lambda d: d["filename"]):
    path = BASE / "raw" / item["filename"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == item["content_details"]["sha256_hash"]
    f = pd.read_csv(path, sep="\t", header=None)
    assert f.shape[1] == 10
    f["timestamp"] = pd.to_datetime(f[0] + " " + f[1], format="%Y/%m/%d %H:%M:%S")
    f["source_file"] = path.name
    frames.append(f)
frame = pd.concat(frames, ignore_index=True).sort_values("timestamp", kind="stable").reset_index(drop=True)
assert not frame.timestamp.duplicated().any()
assert frame.timestamp.dt.second.eq(0).all()
frame["origin_date"] = frame.timestamp.dt.strftime("%Y-%m-%d")
dates = sorted(frame.origin_date.unique())
assert len(dates) == 67
cut = math.floor(0.8 * len(dates))
earlier_dates = set(dates[:cut])
frame["period"] = np.where(frame.origin_date.isin(earlier_dates), "earlier", "later")
frame["block"] = (frame.timestamp.diff().dt.total_seconds().ne(60) | frame.period.ne(frame.period.shift())).cumsum()

coverage_daily = []
sufficient_daily = []
metrics = []
coverage_summary = []
support_summary = []
for channel, subset, raw_col in SCOPES:
    daily = {date: {"channel": channel, "subset": subset, "origin_date": date, "period": "earlier" if date in earlier_dates else "later", "raw_rows": 0, "history_eligible_before_subset": 0, "excluded_insufficient_or_nonfinite_history": 0, "excluded_negative_history": 0, "issued": 0, "scored": 0, "excluded_future_support": 0, "scored_origins_with_any_negative_future": 0, "scored_negative_point30": 0} for date in dates}
    buckets = collections.defaultdict(list)
    support = collections.defaultdict(list)
    for _, block in frame.groupby("block", sort=False):
        x = block[raw_col].to_numpy(dtype=float)
        stamps = block.timestamp.to_numpy()
        ds = block.origin_date.to_numpy()
        n = len(block)
        for i in range(n):
            row = daily[ds[i]]
            row["raw_rows"] += 1
            if i < 30 or not np.isfinite(x[i-30:i+1]).all():
                row["excluded_insufficient_or_nonfinite_history"] += 1
                continue
            row["history_eligible_before_subset"] += 1
            if subset == "nonnegative_history" and not (x[i-30:i+1] >= 0).all():
                row["excluded_negative_history"] += 1
                continue
            row["issued"] += 1
            if i + 30 >= n or not np.isfinite(x[i+1:i+31]).all():
                row["excluded_future_support"] += 1
                continue
            row["scored"] += 1
            future = x[i+1:i+31]
            row["scored_origins_with_any_negative_future"] += int((future < 0).any())
            row["scored_negative_point30"] += int(future[-1] < 0)
            support[row["period"]].append(pd.Timestamp(stamps[i]).isoformat())
            predictions = (float(x[i]), math.fsum(map(float, x[i-9:i+1])) / 10, math.fsum(map(float, x[i-29:i+1])) / 30)
            targets = (float(future[-1]), math.fsum(map(float, future)) / 30)
            for target, truth in zip(TARGETS, targets):
                for rule, pred in zip(RULES, predictions):
                    error = truth - pred
                    buckets[(ds[i], target, rule)].append((abs(error), error * error))

    coverage_daily.extend(daily.values())
    for (date, target, rule), errors in sorted(buckets.items()):
        count = len(errors)
        absolute = math.fsum(e[0] for e in errors)
        squared = math.fsum(e[1] for e in errors)
        sufficient_daily.append({"channel": channel, "subset": subset, "period": daily[date]["period"], "origin_date": date, "target": target, "rule": rule, "n": count, "absolute_error_sum": absolute, "squared_error_sum": squared, "day_mae": absolute / count, "day_mse": squared / count})
    for period in PERIODS:
        included_days = [row for row in daily.values() if period == "all" or row["period"] == period]
        scored_days = [row for row in included_days if row["scored"] > 0]
        scope_dates = sorted(row["origin_date"] for row in included_days)
        count_fields = ["raw_rows", "history_eligible_before_subset", "excluded_insufficient_or_nonfinite_history", "excluded_negative_history", "issued", "scored", "excluded_future_support", "scored_origins_with_any_negative_future", "scored_negative_point30"]
        coverage_summary.append({"channel": channel, "subset": subset, "period": period, "first_date": scope_dates[0], "last_date": scope_dates[-1], "calendar_dates_observed": len(included_days), "calendar_dates_with_issued": sum(r["issued"] > 0 for r in included_days), "calendar_dates_scored": len(scored_days), **{key: sum(r[key] for r in included_days) for key in count_fields}, "min_scored_per_observed_date": min(r["scored"] for r in included_days), "max_scored_per_observed_date": max(r["scored"] for r in included_days), "min_scored_per_nonempty_date": min((r["scored"] for r in scored_days), default=0), "max_scored_per_nonempty_date": max((r["scored"] for r in scored_days), default=0)})
        selected_support = support["earlier"] + support["later"] if period == "all" else support[period]
        support_hash = hashlib.sha256("\n".join(selected_support).encode()).hexdigest()
        support_summary.append({"channel": channel, "subset": subset, "period": period, "scored_origins": len(selected_support), "first_origin": min(selected_support) if selected_support else None, "last_origin": max(selected_support) if selected_support else None, "ordered_timestamp_sha256": support_hash, "same_support_all_three_rules_and_both_targets": True})
        for target in TARGETS:
            comparison = []
            for rule in RULES:
                selected = [r for r in sufficient_daily if r["channel"] == channel and r["subset"] == subset and r["target"] == target and r["rule"] == rule and (period == "all" or r["period"] == period)]
                n = sum(r["n"] for r in selected)
                nd = len(selected)
                comparison.append({"channel": channel, "subset": subset, "period": period, "target": target, "rule": rule, "n_origins": n, "n_calendar_days": nd, "mae_origin_equal": math.fsum(r["absolute_error_sum"] for r in selected) / n if n else None, "mae_day_equal": math.fsum(r["day_mae"] for r in selected) / nd if nd else None, "rmse_origin_equal": math.sqrt(math.fsum(r["squared_error_sum"] for r in selected) / n) if n else None, "rmse_day_equal": math.sqrt(math.fsum(r["day_mse"] for r in selected) / nd) if nd else None, "unit": "cmH2O_raw_readout", "support_sha256": support_hash})
            for result in comparison:
                baseline = comparison[0]
                for suffix in ("origin_equal", "day_equal"):
                    score = result["mae_"+suffix]
                    ref = baseline["mae_"+suffix]
                    result["mae_rank_"+suffix] = 1 + sum(other["mae_"+suffix] < score for other in comparison) if score is not None else None
                    result["mae_gain_vs_persistence_"+suffix] = ref - score if score is not None else None
                    result["mae_relative_gain_percent_"+suffix] = 100 * (ref-score) / ref if score is not None and ref != 0 else None
                    rmse = result["rmse_"+suffix]
                    result["rmse_rank_"+suffix] = 1 + sum(other["rmse_"+suffix] < rmse for other in comparison) if rmse is not None else None
                metrics.append(result)

csv_write("coverage_by_date.csv", coverage_daily)
csv_write("coverage_summary.csv", coverage_summary)
csv_write("daily_error_sufficient_statistics.csv", sufficient_daily)
csv_write("fixed_rule_metrics.csv", metrics)
csv_write("scoring_support_fingerprints.csv", support_summary)
ranking_rows = []
for channel, subset, _ in SCOPES:
    for period in PERIODS:
        for target in TARGETS:
            group = [r for r in metrics if r["channel"] == channel and r["subset"] == subset and r["period"] == period and r["target"] == target]
            orders = []
            for suffix in ("origin_equal", "day_equal"):
                scores = sorted(set(r["mae_"+suffix] for r in group))
                orders.append(" < ".join(" = ".join(r["rule"] for r in group if r["mae_"+suffix] == score) for score in scores))
            ranking_rows.append({"channel": channel, "subset": subset, "period": period, "target": target, "order_origin_equal": orders[0], "order_day_equal": orders[1], "same_order": orders[0] == orders[1]})
csv_write("mae_rankings.csv", ranking_rows)
rmse_ranking_rows = []
for channel, subset, _ in SCOPES:
    for period in PERIODS:
        for target in TARGETS:
            group = [r for r in metrics if r["channel"] == channel and r["subset"] == subset and r["period"] == period and r["target"] == target]
            orders = []
            for suffix in ("origin_equal", "day_equal"):
                scores = sorted(set(r["rmse_"+suffix] for r in group))
                orders.append(" < ".join(" = ".join(r["rule"] for r in group if r["rmse_"+suffix] == score) for score in scores))
            rmse_ranking_rows.append({"channel": channel, "subset": subset, "period": period, "target": target, "order_origin_equal": orders[0], "order_day_equal": orders[1], "same_order": orders[0] == orders[1]})
csv_write("rmse_rankings.csv", rmse_ranking_rows)
run = {"protocol_path": "protocol/locked_supplemental_protocol.md", "protocol_sha256": EXPECTED, "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "source_doi": "10.17632/v6b6kf6pch.1", "license": "CC BY 4.0", "earlier_dates": dates[:cut], "later_dates": dates[cut:], "n_period_clipped_continuous_blocks": int(frame.block.nunique()), "metrics_rows": len(metrics), "daily_statistics_rows": len(sufficient_daily), "coverage_rows": len(coverage_summary), "model_fit_calls": 0, "inferential_intervals": 0, "units_converted": False, "negative_finite_values_trimmed": False, "raw_files_changed": False, "ranking_rule": "exact floating-score ties retained; competition rank=1+number of strictly lower scores", "aggregation": "All period aggregates the already period-bounded windows. Day-equal RMSE roots the mean of daily MSE, not mean daily RMSE.", "mean_implementation": "math.fsum over direct fixed windows divided by 10 or 30; no rolling subtraction cancellation", "subset": "Control diagnostic requires all 31 historical values nonnegative; future negative values remain and are counted"}
(OUT / "analysis_run.json").write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(run, ensure_ascii=True, indent=2))
print(pd.DataFrame(metrics)[["channel","subset","period","target","rule","n_origins","n_calendar_days","mae_origin_equal","mae_day_equal"]].to_string(index=False))
