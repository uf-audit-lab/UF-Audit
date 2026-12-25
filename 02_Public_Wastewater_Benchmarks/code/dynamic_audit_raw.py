"""Performance-blind quality audit; no pressure conversion or model fitting."""
from __future__ import annotations
import collections
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import os

import numpy as np
import pandas as pd

PACKAGE = Path(__file__).resolve().parent.parent
BASE = PACKAGE / "data/dynamic_membrane"
RAW = BASE / "raw"
OUT = Path(os.environ.get("EXTENSION_OUTPUT_DIR", str(PACKAGE / "generated/dynamic_membrane"))) / "raw_audit"
OUT.mkdir(parents=True, exist_ok=True)
inventory = json.loads((BASE / "metadata/pressure_files.json").read_bytes())
columns = ["date_raw", "time_raw"] + [f"column_{i:02d}" for i in range(3, 11)]

def write_csv(rows, name, fieldnames=None):
    rows = list(rows)
    if fieldnames is None:
        fieldnames = list(rows[0]) if rows else ["no_records"]
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

def stats(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    result = {"rows": len(values), "finite": int(np.isfinite(values).sum()), "nan": int(np.isnan(values).sum()), "positive_infinity": int(np.isposinf(values).sum()), "negative_infinity": int(np.isneginf(values).sum()), "negative_finite": int((finite < 0).sum()), "zero_finite": int((finite == 0).sum()), "positive_finite": int((finite > 0).sum()), "unique_finite_values": int(len(np.unique(finite)))}
    for key, val in zip(["min", "p01", "p05", "median", "p95", "p99", "max"], np.quantile(finite, [0, .01, .05, .5, .95, .99, 1]) if len(finite) else [None]*7):
        result[key] = None if val is None else float(val)
    result["mean"] = float(np.mean(finite)) if len(finite) else None
    return result

frames = []
file_audit = []
row_width_issues = []
interval_issues = []
numeric_issues = []
per_file_column_stats = []
for item in sorted(inventory, key=lambda row: row["filename"]):
    name = item["filename"]
    source = RAW / name
    content = source.read_bytes()
    if hashlib.sha256(content).hexdigest() != item["content_details"]["sha256_hash"]:
        raise ValueError("Hash mismatch: " + name)
    text = content.decode("utf-8-sig")
    raw_rows = list(csv.reader(text.splitlines(), delimiter="\t"))
    widths = collections.Counter(map(len, raw_rows))
    for line, row in enumerate(raw_rows, 1):
        if len(row) != 10:
            row_width_issues.append({"file": name, "line": line, "columns": len(row)})
    if set(widths) != {10}:
        raise ValueError(f"Unexpected row width in {name}; inspect recorded issue")
    frame = pd.DataFrame(raw_rows, columns=columns)
    frame["source_file"] = name
    frame["source_line"] = np.arange(1, len(frame)+1)
    frame["timestamp"] = pd.to_datetime(frame.date_raw + " " + frame.time_raw, format="%Y/%m/%d %H:%M:%S", errors="coerce")
    expected_day = pd.Timestamp(re.search(r"(\d{8})", name).group(1))
    delta = frame.timestamp.diff().dt.total_seconds()
    nonstandard = delta.notna() & delta.ne(60)
    for idx in np.flatnonzero(nonstandard):
        interval_issues.append({"source_file": name, "previous_line": int(idx), "line": int(idx+1), "previous_timestamp": str(frame.timestamp.iloc[idx-1]), "timestamp": str(frame.timestamp.iloc[idx]), "delta_seconds": float(delta.iloc[idx])})
    file_audit.append({"source_file": name, "bytes": len(content), "rows": len(frame), "all_rows_10_columns": True, "parse_failed": int(frame.timestamp.isna().sum()), "first_timestamp": str(frame.timestamp.iloc[0]), "last_timestamp": str(frame.timestamp.iloc[-1]), "filename_date_mismatch": int(frame.timestamp.dt.normalize().ne(expected_day).sum()), "minute_aligned_rows": int((frame.timestamp.dt.second.eq(0) & frame.timestamp.dt.microsecond.eq(0)).sum()), "interval_60s": int(delta.eq(60).sum()), "interval_zero": int(delta.eq(0).sum()), "interval_negative": int(delta.lt(0).sum()), "interval_gt60s": int(delta.gt(60).sum()), "other_positive_intervals": int((delta.gt(0) & delta.ne(60) & delta.le(60)).sum())})
    for col in columns[2:]:
        numeric = pd.to_numeric(frame[col], errors="coerce")
        blank = frame[col].str.strip().eq("")
        invalid = numeric.isna() & ~frame[col].str.strip().str.lower().isin(["nan", "+nan", "-nan", "na", "n/a", "null", "none", ""])
        for idx in np.flatnonzero(blank | invalid | ~np.isfinite(numeric)):
            numeric_issues.append({"source_file": name, "line": int(idx+1), "timestamp": str(frame.timestamp.iloc[idx]), "column": col, "raw_token": frame[col].iloc[idx], "blank": bool(blank.iloc[idx]), "unparseable_numeric": bool(invalid.iloc[idx]), "finite": bool(np.isfinite(numeric.iloc[idx]))})
        frame[col + "_num"] = numeric
        per_file_column_stats.append({"source_file": name, "column": col, "interpretation": {"column_03": "sludge raw water-column pressure, cmH2O", "column_05": "control raw water-column pressure, cmH2O"}.get(col, "undocumented; no physical interpretation assigned"), "blank_tokens": int(blank.sum()), "unparseable_numeric_tokens": int(invalid.sum()), **stats(numeric)})
    frames.append(frame)

all_rows = pd.concat(frames, ignore_index=True)
duplicate_rows = all_rows.loc[all_rows.timestamp.duplicated(keep=False)].copy()
duplicate_groups = []
for timestamp, group in duplicate_rows.groupby("timestamp", dropna=False):
    documented_distinct = group[["column_03_num", "column_05_num"]].drop_duplicates()
    numeric_distinct = group[[col + "_num" for col in columns[2:]]].drop_duplicates()
    duplicate_groups.append({"timestamp": str(timestamp), "rows": len(group), "source_files": " | ".join(group.source_file.unique()), "full_numeric_distinct_rows": len(numeric_distinct), "documented_pressure_distinct_pairs": len(documented_distinct), "full_numeric_conflict": len(numeric_distinct)>1, "documented_pressure_conflict": len(documented_distinct)>1})

boundaries = []
for left, right in zip(frames, frames[1:]):
    gap = (right.timestamp.iloc[0] - left.timestamp.iloc[-1]).total_seconds()
    boundaries.append({"left_file": left.source_file.iloc[0], "right_file": right.source_file.iloc[0], "left_last": str(left.timestamp.iloc[-1]), "right_first": str(right.timestamp.iloc[0]), "delta_seconds": gap, "exact_minute_boundary": gap == 60, "column03_left": float(left.column_03_num.iloc[-1]), "column03_right": float(right.column_03_num.iloc[0]), "column03_raw_change": float(right.column_03_num.iloc[0]-left.column_03_num.iloc[-1]), "column05_left": float(left.column_05_num.iloc[-1]), "column05_right": float(right.column_05_num.iloc[0]), "column05_raw_change": float(right.column_05_num.iloc[0]-left.column_05_num.iloc[-1])})

clock = pd.DataFrame({"timestamp": sorted(all_rows.timestamp.dropna().unique())})
clock["clock_block"] = clock.timestamp.diff().dt.total_seconds().ne(60).cumsum()
clock_blocks = [{"clock_block": int(key), "start": str(group.timestamp.iloc[0]), "end": str(group.timestamp.iloc[-1]), "unique_clock_rows": len(group), "elapsed_minutes": (group.timestamp.iloc[-1]-group.timestamp.iloc[0]).total_seconds()/60, "at_least_61_clock_rows": len(group)>=61} for key, group in clock.groupby("clock_block", sort=True)]
global_stats = [{"column": col, "interpretation": {"column_03": "sludge raw water-column pressure, cmH2O", "column_05": "control raw water-column pressure, cmH2O"}.get(col, "undocumented; no physical interpretation assigned"), **stats(all_rows[col + "_num"])} for col in columns[2:]]
pressure_nonpositive = []
for col in ("column_03", "column_05"):
    selected = all_rows.loc[all_rows[col + "_num"].le(0), ["source_file", "source_line", "timestamp", col, col + "_num"]]
    for row in selected.to_dict("records"):
        pressure_nonpositive.append({"source_file": row["source_file"], "source_line": row["source_line"], "timestamp": str(row["timestamp"]), "column": col, "raw_token": row[col], "raw_value": row[col+"_num"]})

write_csv(file_audit, "per_file_quality.csv")
write_csv(per_file_column_stats, "per_file_column_distribution.csv")
write_csv(global_stats, "all_column_distribution.csv")
write_csv(interval_issues, "nonstandard_within_file_intervals.csv", ["source_file","previous_line","line","previous_timestamp","timestamp","delta_seconds"])
write_csv(boundaries, "daily_boundaries.csv")
write_csv(duplicate_groups, "duplicate_timestamp_groups.csv", ["timestamp","rows","source_files","full_numeric_distinct_rows","documented_pressure_distinct_pairs","full_numeric_conflict","documented_pressure_conflict"])
write_csv(numeric_issues, "nonfinite_or_unparseable_cells.csv", ["source_file","line","timestamp","column","raw_token","blank","unparseable_numeric","finite"])
write_csv(pressure_nonpositive, "documented_pressure_nonpositive.csv", ["source_file","source_line","timestamp","column","raw_token","raw_value"])
write_csv(clock_blocks, "unique_timestamp_clock_blocks.csv")

summary = {
    "audit_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    "performance_blind": True,
    "raw_pressure_units": "cmH2O readout, not yet converted or certified as TMP",
    "files": len(frames), "raw_rows": len(all_rows), "raw_bytes": sum(x["bytes"] for x in file_audit),
    "time_start": str(all_rows.timestamp.min()), "time_end": str(all_rows.timestamp.max()),
    "time_parse_failures": int(all_rows.timestamp.isna().sum()),
    "filename_date_mismatch_rows": sum(x["filename_date_mismatch"] for x in file_audit),
    "unique_timestamps": int(all_rows.timestamp.nunique()),
    "duplicate_timestamp_groups": len(duplicate_groups), "rows_in_duplicate_groups": len(duplicate_rows),
    "duplicate_excess_rows": int(len(all_rows)-all_rows.timestamp.nunique()),
    "groups_with_documented_pressure_conflict": sum(x["documented_pressure_conflict"] for x in duplicate_groups),
    "groups_with_any_numeric_conflict": sum(x["full_numeric_conflict"] for x in duplicate_groups),
    "within_file_nonstandard_intervals": len(interval_issues),
    "within_file_time_delta_counts": dict(collections.Counter(float(value) for frame in frames for value in frame.timestamp.diff().dt.total_seconds().dropna())),
    "daily_boundaries": len(boundaries), "daily_exact_60s_boundaries": sum(x["exact_minute_boundary"] for x in boundaries),
    "nonfinite_or_unparseable_cells": len(numeric_issues),
    "clock_blocks_from_unique_timestamps_only": len(clock_blocks),
    "clock_blocks_at_least_61_rows": sum(x["at_least_61_clock_rows"] for x in clock_blocks),
    "longest_unique_timestamp_clock_block_rows": max(x["unique_clock_rows"] for x in clock_blocks),
    "documented_pressure_columns": [row for row in global_stats if row["column"] in ["column_03","column_05"]],
    "interpretation_limits": ["Daily file boundaries are not inferred experimental runs", "Clock blocks are structural, not verified filtration or clean-water cycles", "No data values removed or filled", "No unknown columns assigned flow/flux/temperature units", "No TMP conversion or model fitting", "Calendar span is not equivalent to active filtration duration"]
}
(OUT / "raw_audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=True, indent=2))
