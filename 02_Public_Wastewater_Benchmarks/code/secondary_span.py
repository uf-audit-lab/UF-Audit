"""Offline reproduction of the locked secondary-effluent time-span audit.

Public entry point: run(package_root, output_dir) -> dict.
Dependency: openpyxl, plus the Python standard library.
Only the 30 unchanged filtration XLSX files and packaged official metadata are
read. No pressure model, interpolation, unit conversion or network access occurs.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from statistics import median
import xml.etree.ElementTree as ET

import openpyxl
from openpyxl.utils import column_index_from_string, get_column_letter


EXPECTED_PROTOCOL_SHA256 = (
    "61a33bf206c27a5fb73a676c81db37df373fc89d77abe70466d935439bcafe35"
)
SOURCE_DOI = "10.17632/3w8khhcv56.1"
SOURCE_VERSION = 1
FILE_AUDIT_FIELDS = [
    "filename", "pressure_label_kpa", "filename_number_not_confirmed_replicate",
    "stage_filename", "sheet", "rows", "columns", "timestamp_rows", "time_column",
    "balance_column", "first_time", "last_time", "duration_seconds",
    "duration_minutes", "median_step_seconds", "max_step_seconds",
    "nonpositive_steps", "duplicate_timestamps", "balance_missing_count",
    "balance_decreases", "formula_cell_count", "has_60min_span",
    "span_only_native_origins_30min_history_30min_future",
    "span_only_minute_offset_origins_30min_history_30min_future",
    "no_gap_over_10s_and_monotonic", "sha256",
]
OTHER_PHASE_FIELDS = [
    "filename", "pressure_label_kpa", "filename_number_not_confirmed_replicate",
    "stage_filename", "timestamp_rows", "first_time", "last_time",
    "duration_seconds", "duration_minutes", "duplicate_timestamps",
    "balance_decreases", "sha256",
]
QUALITY_FIELDS = [
    "filename", "row", "previous_row", "flag", "timestamp", "previous_value",
    "value", "action",
]


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _write_json(output_dir, filename, value):
    (output_dir / filename).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def _write_csv(output_dir, filename, rows, fields=None):
    if fields is None:
        if not rows:
            raise ValueError("Explicit CSV fields are required for an empty table.")
        fields = list(rows[0])
    with (output_dir / filename).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def parse_time(value):
    """Preserve the original workbook audit's timestamp parsing."""
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            try:
                return datetime.strptime(value, "%Y-%m-%d %H:%M:%S")
            except ValueError:
                return None
    return None


def _build_manifest(source_dir):
    """Rebuild stable source provenance from official records, not old results."""
    metadata_dir = source_dir / "official_metadata"
    snapshot = _read_json(metadata_dir / "snapshot_v1.json")
    if snapshot.get("doi") != SOURCE_DOI or int(snapshot.get("version", 0)) != SOURCE_VERSION:
        raise ValueError("Packaged official metadata identifies a different source/version.")
    licence = snapshot.get("licence") or snapshot.get("data_licence") or {}
    if licence.get("short_name") != "CC BY 4.0":
        raise ValueError("Expected CC BY 4.0 source licence was not found.")
    folders = _read_json(metadata_dir / "folders_v1.json")
    roots = [f for f in folders if f["name"] == "Filtration tests"]
    if len(roots) != 1:
        raise ValueError("Expected one official Filtration tests folder.")
    children = sorted(
        (f for f in folders if f.get("parent_id") == roots[0]["id"]),
        key=lambda f: f["name"],
    )
    if sorted(int(re.fullmatch(r"(\d+)kpa", f["name"])[1]) for f in children) != [
        20, 40, 60, 80, 100, 150
    ]:
        raise ValueError("Unexpected nominal-pressure folder labels.")
    if _read_json(metadata_dir / ("files_" + roots[0]["id"] + ".json")):
        raise ValueError("Unexpected direct files in the Filtration tests parent folder.")
    entries = []
    for folder in children:
        records = _read_json(metadata_dir / ("files_" + folder["id"] + ".json"))
        for record in records:
            details = record["content_details"]
            filename = record["filename"]
            if Path(filename).name != filename or not filename.endswith(".xlsx"):
                raise ValueError("Unexpected filtration filename: " + filename)
            relative = Path("raw_filtration") / folder["name"] / filename
            path = source_dir / relative
            content = path.read_bytes()
            actual_sha = hashlib.sha256(content).hexdigest()
            expected_sha = details["sha256_hash"].lower()
            expected_bytes = int(details["size"])
            if actual_sha != expected_sha or len(content) != expected_bytes:
                raise ValueError("Official checksum/size mismatch: " + relative.as_posix())
            entries.append({
                "dataset_doi": SOURCE_DOI,
                "version": SOURCE_VERSION,
                "folder": folder["name"],
                "folder_id": folder["id"],
                "filename": filename,
                "file_id": record["id"],
                "source_url": details["download_url"],
                "relative_path": relative.as_posix(),
                "expected_bytes": expected_bytes,
                "actual_bytes": len(content),
                "expected_sha256": expected_sha,
                "actual_sha256": actual_sha,
                "integrity_ok": True,
            })
    if len(entries) != 30:
        raise ValueError("Expected exactly 30 filtration workbooks.")
    actual_paths = {
        p.relative_to(source_dir).as_posix()
        for p in (source_dir / "raw_filtration").rglob("*") if p.is_file()
    }
    if actual_paths != {e["relative_path"] for e in entries}:
        raise ValueError("Raw filtration inventory differs from the 30 official files.")
    return {
        "doi": SOURCE_DOI,
        "total_bytes": sum(e["actual_bytes"] for e in entries),
        "files": entries,
        "snapshot": snapshot,
        "licence": licence,
    }


def _audit_workbooks(source_dir, manifest):
    results, other_sheets, columns, texts = [], [], [], []
    hash_groups = defaultdict(list)
    for item in sorted(
        manifest["files"],
        key=lambda x: (int(re.search(r"\d+", x["folder"]).group()), x["filename"]),
    ):
        path = source_dir / item["relative_path"]
        digest = item["actual_sha256"]
        hash_groups[digest].append(item["relative_path"])
        label = re.match(r"(\d+)kpa-(\d+)-(.+?)\.(?:xls\.)?xlsx$", item["filename"])
        if label is None:
            raise ValueError("Unrecognized filtration filename: " + item["filename"])
        pressure, number, stage = int(label[1]), int(label[2]), label[3]
        workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
        formulas_workbook = openpyxl.load_workbook(path, read_only=True, data_only=False)
        try:
            workbook_text = []
            with zipfile.ZipFile(path) as archive:
                for name in archive.namelist():
                    if name.endswith(".xml") and any(
                        part in name for part in ("sharedStrings", "comments", "charts/")
                    ):
                        try:
                            root = ET.fromstring(archive.read(name))
                            found = [
                                t.text for t in root.iter()
                                if t.tag.rsplit("}", 1)[-1] == "t" and t.text
                            ]
                            workbook_text.extend(
                                {"part": name, "text": t}
                                for t in found if parse_time(t) is None
                            )
                        except ET.ParseError:
                            pass
            texts.append({
                "file": item["relative_path"],
                "non_timestamp_xml_text": workbook_text,
            })
            for sheet in workbook:
                rows = list(sheet.values)
                formula_rows = list(formulas_workbook[sheet.title].values)
                candidate_counts = {
                    j: sum(j < len(row) and parse_time(row[j]) is not None for row in rows)
                    for j in range(min(sheet.max_column, 2))
                }
                time_col = max(candidate_counts, key=candidate_counts.get)
                balance_col = time_col + 1
                records = [
                    (i + 1, row, parse_time(row[time_col]))
                    for i, row in enumerate(rows)
                    if len(row) > time_col and parse_time(row[time_col]) is not None
                ]
                times = [record[2] for record in records]
                if not times:
                    other_sheets.append({
                        "filename": item["filename"], "sheet": sheet.title,
                        "note": "no parseable column B time",
                        "rows": sheet.max_row, "columns": sheet.max_column,
                        "nonempty_rows": [
                            row for row in rows if any(v is not None for v in row)
                        ][:15],
                    })
                    continue
                deltas = [(b - a).total_seconds() for a, b in zip(times, times[1:])]
                duration = (times[-1] - times[0]).total_seconds()
                native_candidates = sum(
                    times[0] + timedelta(seconds=1800)
                    <= t <= times[-1] - timedelta(seconds=1800)
                    for t in times
                )
                # Span-only diagnostic, not an interpolated or constructed series.
                minute_candidates = max(0, math.floor(duration / 60) - 59)
                balance_values = [
                    r[1][balance_col] if len(r[1]) > balance_col else None
                    for r in records
                ]
                numbers = [v for v in balance_values if isinstance(v, (int, float))]
                balance_decreases = sum(
                    b < a for a, b in zip(balance_values, balance_values[1:])
                    if isinstance(a, (int, float)) and isinstance(b, (int, float))
                )
                formula_count = sum(
                    isinstance(v, str) and v.startswith("=")
                    for row in formula_rows for v in row
                )
                formulas = [
                    {"cell": f"{get_column_letter(j + 1)}{i + 1}", "formula": v}
                    for i, row in enumerate(formula_rows) for j, v in enumerate(row)
                    if isinstance(v, str) and v.startswith("=")
                ]
                # String keys reproduce the original audit's JSON round-trip.
                steps = {
                    str(k): v for k, v in sorted(Counter(deltas).items())
                }
                results.append({
                    "filename": item["filename"], "relative_path": item["relative_path"],
                    "pressure_label_kpa": pressure,
                    "filename_number_not_confirmed_replicate": number,
                    "stage_filename": stage, "sheet": sheet.title,
                    "sheet_count": len(workbook.sheetnames),
                    "rows": sheet.max_row, "columns": sheet.max_column,
                    "timestamp_rows": len(times),
                    "time_column": get_column_letter(time_col + 1),
                    "balance_column": get_column_letter(balance_col + 1),
                    "first_time": times[0].isoformat(sep=" "),
                    "last_time": times[-1].isoformat(sep=" "),
                    "duration_seconds": duration, "duration_minutes": duration / 60,
                    "step_seconds_counts": steps,
                    "median_step_seconds": median(deltas) if deltas else None,
                    "max_step_seconds": max(deltas) if deltas else None,
                    "nonpositive_steps": sum(d <= 0 for d in deltas),
                    "duplicate_timestamps": len(times) - len(set(times)),
                    "balance_numeric_count": len(numbers),
                    "balance_missing_count": sum(v is None for v in balance_values),
                    "balance_first": balance_values[0], "balance_last": balance_values[-1],
                    "balance_decreases": balance_decreases,
                    "formula_cell_count": formula_count, "formula_examples": formulas[:12],
                    "span_only_native_origins_30min_history_30min_future": native_candidates,
                    "span_only_minute_offset_origins_30min_history_30min_future": minute_candidates,
                    "has_60min_span": duration >= 3600,
                    "no_gap_over_10s_and_monotonic": all(0 < d <= 10 for d in deltas),
                    "pressure_measurement_column_verified": False,
                    "flow_measurement_column_verified": False,
                    "mass_or_volume_unit_verified": False,
                    "membrane_area_verified": False, "sha256": digest,
                })
                for j in range(sheet.max_column):
                    values = [row[j] if j < len(row) else None for row in rows]
                    formula_values = [
                        row[j] if j < len(row) else None for row in formula_rows
                    ]
                    occupied = [(i + 1, v) for i, v in enumerate(values) if v is not None]
                    strings = list(dict.fromkeys(
                        str(v) for v in values if isinstance(v, str) and parse_time(v) is None
                    ))
                    columns.append({
                        "file": item["relative_path"], "sheet": sheet.title,
                        "column": get_column_letter(j + 1), "nonempty_count": len(occupied),
                        "numeric_count": sum(isinstance(v, (int, float)) for v in values),
                        "formula_count": sum(
                            isinstance(v, str) and v.startswith("=") for v in formula_values
                        ),
                        "first_values": occupied[:5], "last_values": occupied[-3:],
                        "non_timestamp_strings": strings,
                        "formula_examples": list(dict.fromkeys(
                            v for v in formula_values if isinstance(v, str) and v.startswith("=")
                        ))[:5],
                    })
        finally:
            workbook.close()
            formulas_workbook.close()
    summary = {
        "scope": "All files under official Filtration tests folder and descendants; no other data folders downloaded",
        "dataset_doi": manifest["doi"], "file_count": len(manifest["files"]),
        "total_bytes": manifest["total_bytes"], "integrity_all_match": True,
        "all_workbook_sheets_audited": True,
        "other_sheets_without_timestamp": other_sheets,
        "pressure_labels_kpa": sorted({r["pressure_label_kpa"] for r in results}),
        "filename_stage_counts": dict(Counter(r["stage_filename"] for r in results)),
        "filename_number_counts": dict(Counter(
            r["filename_number_not_confirmed_replicate"] for r in results
        )),
        "total_timestamp_rows": sum(r["timestamp_rows"] for r in results),
        "files_with_60min_span": [r["filename"] for r in results if r["has_60min_span"]],
        "identical_sha256_groups": [v for v in hash_groups.values() if len(v) > 1],
        "explicitly_not_independent_repeat_count": "File labels 1/2 and adjacent time samples are not verified independent experimental replicates",
        "coverage_definition": "Span-only: at least 1800 seconds between file start and origin, and between origin and file end; file boundaries never joined. No pressure target, variable validity, or prediction score is implied.",
        "no_model_fitting_or_scoring": True,
    }
    return results, columns, texts, summary


def _quality_flags(source_dir, audits):
    flags = []
    for audit in audits:
        workbook = openpyxl.load_workbook(
            source_dir / audit["relative_path"], read_only=True, data_only=True
        )
        try:
            sheet = workbook[audit["sheet"]]
            time_index = column_index_from_string(audit["time_column"]) - 1
            balance_index = column_index_from_string(audit["balance_column"]) - 1
            previous = None
            for i, row in enumerate(sheet.values, 1):
                value = row[time_index] if len(row) > time_index else None
                if isinstance(value, datetime):
                    stamp = value
                elif isinstance(value, str):
                    try:
                        stamp = datetime.strptime(value, "%Y-%m-%d %H:%M:%S")
                    except ValueError:
                        continue
                else:
                    continue
                value = row[balance_index] if len(row) > balance_index else None
                if previous is not None:
                    previous_row, previous_time, previous_value = previous
                    if stamp <= previous_time:
                        flags.append({
                            "filename": audit["filename"], "row": i,
                            "previous_row": previous_row, "flag": "non-increasing timestamp",
                            "timestamp": str(stamp), "previous_value": str(previous_time),
                            "value": str(stamp), "action": "retained; no deduplication performed",
                        })
                    if (
                        isinstance(value, (int, float))
                        and isinstance(previous_value, (int, float))
                        and value < previous_value
                    ):
                        flags.append({
                            "filename": audit["filename"], "row": i,
                            "previous_row": previous_row, "flag": "balance value decreases",
                            "timestamp": str(stamp), "previous_value": previous_value,
                            "value": value, "action": "retained; unit and cause unverified",
                        })
                previous = (i, stamp, value)
        finally:
            workbook.close()
    return flags


def run(package_root, output_dir) -> dict:
    """Recompute all stable audit tables; never read or overwrite expected results."""
    root = Path(package_root).expanduser().resolve()
    out = Path(output_dir).expanduser().resolve()
    if out == root:
        raise ValueError("Select a dedicated output directory, not the package root.")
    for name in ("data", "expected", "expected_results", "protocol", "code"):
        protected = (root / name).resolve()
        if out == protected or protected in out.parents:
            raise ValueError("Output cannot overwrite packaged inputs or expected results.")
    protocol = root / "protocol" / "locked_supplemental_protocol.md"
    protocol_hash = hashlib.sha256(protocol.read_bytes()).hexdigest()
    if protocol_hash != EXPECTED_PROTOCOL_SHA256:
        raise ValueError("Locked protocol hash mismatch: " + protocol_hash)
    source_dir = root / "data" / "secondary_effluent"
    manifest = _build_manifest(source_dir)
    audits, columns, texts, audit_summary = _audit_workbooks(source_dir, manifest)
    pollution = [a for a in audits if a["stage_filename"] == "污染"]
    other = [a for a in audits if a["stage_filename"] != "污染"]
    if (len(audits), len(pollution), len(other)) != (30, 12, 18):
        raise ValueError("Unexpected audited file/phase counts.")
    duration = [{
        "source_doi": manifest["doi"], "filename": a["filename"],
        "pressure_label_kpa": a["pressure_label_kpa"],
        "file_number_not_independent_replicate": a["filename_number_not_confirmed_replicate"],
        "first_timestamp": a["first_time"], "last_timestamp": a["last_time"],
        "timestamp_rows": a["timestamp_rows"], "duration_seconds": a["duration_seconds"],
        "duration_min": a["duration_minutes"],
        "passes_60min_necessary_span": a["duration_seconds"] >= 3600,
        "time_step_counts_seconds": json.dumps(a["step_seconds_counts"], sort_keys=True),
        "duplicate_timestamps": a["duplicate_timestamps"],
        "balance_decreases": a["balance_decreases"],
        "pressure_task_eligibility": "not established: no verified measured pressure series",
        "source_sha256": a["sha256"],
    } for a in pollution]
    by_pressure, overlaps = [], []
    for pressure in sorted({a["pressure_label_kpa"] for a in pollution}):
        pair = sorted(
            (a for a in pollution if a["pressure_label_kpa"] == pressure),
            key=lambda a: a["filename_number_not_confirmed_replicate"],
        )
        if len(pair) != 2:
            raise ValueError("Expected two numbered fouling files per nominal pressure.")
        a, b = pair
        start = max(datetime.fromisoformat(a["first_time"]), datetime.fromisoformat(b["first_time"]))
        end = min(datetime.fromisoformat(a["last_time"]), datetime.fromisoformat(b["last_time"]))
        overlap = max(0, (end - start).total_seconds())
        by_pressure.append({
            "pressure_label_kpa": pressure, "file_count": 2,
            "number1_duration_min": a["duration_minutes"],
            "number2_duration_min": b["duration_minutes"],
            "files_passing_60min_necessary_span": sum(x["duration_seconds"] >= 3600 for x in pair),
            "overlapping_file_clocks": overlap > 0, "independent_replicates_verified": False,
        })
        overlaps.append({
            "pressure_label_kpa": pressure, "file_1": a["filename"], "file_2": b["filename"],
            "overlap_start": str(start), "overlap_end": str(end), "overlap_seconds": overlap,
            "independent_replicates_verified": False,
        })
    flags = _quality_flags(source_dir, audits)
    results = {
        "protocol_sha256": protocol_hash, "source_doi": manifest["doi"], "source_version": 1,
        "licence": "CC BY 4.0", "raw_file_count": 30, "raw_bytes": manifest["total_bytes"],
        "raw_checksums_all_match": True, "fouling_file_records": 12, "other_stage_records": 18,
        "fouling_timestamp_rows": sum(a["timestamp_rows"] for a in pollution),
        "nominal_pressure_levels": 6,
        "files_passing_60min_necessary_span": sum(a["duration_seconds"] >= 3600 for a in pollution),
        "levels_with_both_files_passing": sum(a["files_passing_60min_necessary_span"] == 2 for a in by_pressure),
        "passing_pressure_labels_kpa": [a["pressure_label_kpa"] for a in by_pressure if a["files_passing_60min_necessary_span"] > 0],
        "failed_pressure_labels_kpa": [a["pressure_label_kpa"] for a in by_pressure if a["files_passing_60min_necessary_span"] == 0],
        "fouling_duration_min_range": [min(a["duration_minutes"] for a in pollution), max(a["duration_minutes"] for a in pollution)],
        "other_stage_duration_min_range": [min(a["duration_minutes"] for a in other), max(a["duration_minutes"] for a in other)],
        "all_six_pressure_pairs_have_overlapping_clocks": all(a["overlap_seconds"] > 0 for a in overlaps),
        "fouling_duplicate_timestamp_count": sum(a["duplicate_timestamps"] for a in pollution),
        "fouling_balance_decrease_count": sum(a["balance_decreases"] for a in pollution),
        "all_stage_step_seconds_counts": dict(sum(
            (Counter(a["step_seconds_counts"]) for a in audits), Counter()
        )),
        "no_fitted_or_scored_models": True,
        "no_concatenation_interpolation_unit_conversion_or_raw_value_edit": True,
        "interpretation": "Elapsed duration >= 60 minutes is a necessary temporal-span screen only. It does not establish pressure-forecasting eligibility, independent trial replication, or sufficient exact-history/target measurements.",
    }
    snapshot = manifest["snapshot"]
    attribution = {
        "source_doi": SOURCE_DOI, "source_version": SOURCE_VERSION,
        "source_url": "https://data.mendeley.com/datasets/3w8khhcv56/1",
        "title": snapshot["name"],
        "creators": [
            " ".join(filter(None, (a.get("first_name"), a.get("last_name"))))
            for a in snapshot.get("contributors", [])
        ],
        "licence": manifest["licence"]["short_name"],
        "licence_url": manifest["licence"]["url"],
        "changes": "Raw source workbooks are unchanged. This offline reanalysis derives file-integrity, workbook-structure, time-span, overlap and quality-flag audit tables under the packaged locked protocol.",
        "endorsement": "No endorsement by the source creators is implied.",
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, obj in [
        ("file_audit.json", audits), ("column_audit.json", columns),
        ("workbook_text_audit.json", texts), ("audit_summary.json", audit_summary),
        ("secondary_span_results.json", results), ("source_attribution.json", attribution),
    ]:
        _write_json(out, name, obj)
    for name, rows, fields in [
        ("file_audit.csv", audits, FILE_AUDIT_FIELDS),
        ("secondary_fouling_duration.csv", duration, None),
        ("secondary_other_phases.csv", other, OTHER_PHASE_FIELDS),
        ("secondary_pressure_duration_summary.csv", by_pressure, None),
        ("secondary_clock_overlap.csv", overlaps, None),
        ("quality_flags.csv", flags, QUALITY_FIELDS),
        ("source_file_manifest.csv", manifest["files"], None),
    ]:
        _write_csv(out, name, rows, fields)
    return results
