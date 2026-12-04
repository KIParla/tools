#!/usr/bin/env python3
"""
apply_patch.py — Semantically apply lemmatization CSV edits and annotations directly to a vert.tsv.

Instead of emitting a fragile unified diff tied to all 22 TSV columns, this tool pairs
rows by ``token_id``, updates only the transcription- and lemmatization-owned fields on
any TSV schema (v1, v2, or later with syntactic layers), refreshes positional features on
changed units, and transfers ``lemma``, ``upos``, syntactic rows, and ``NormForm=``.

Usage:
    python apply_patch.py <wip_csv> <target_tsv> [options]
    python apply_patch.py --batch <wip_subdir> [<target_root>] [options]

Modes:
    both           Apply transcription edits, refresh positions, and add lemma/upos (default)
    transcription  Apply transcription edits and refresh positions only
    pos            Add lemma/upos/NormForm only (like wip2tsv.py)
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import config as config_mod
import make_patch as mp
import refresh_positions as rp
import unit_check
import wip2tsv

_ANON_FORM_RE = re.compile(r"^\[[A-Z][A-Z0-9_]*\]$")


@dataclass
class CheckItem:
    severity: str       # "ERROR" | "WARN" | "CHECK"
    category: str       # "error" | "pos_warning" | "time_conflict" | "del_feature" | "form_mismatch" | "add_note" | "pos_problem"
    file_name: str
    tsv_path: Path
    module: str
    tu_id: str
    token_id: str
    tsv_line: int | None
    summary: str
    csv_path: Path | None = None
    csv_line: int | None = None
    edit_in: str = "wip_csv"  # "wip_csv" | "tsv_after_apply"
    before_unit: str = ""
    after_unit: str = ""


@dataclass
class AutoEdit:
    kind: str           # "add" | "drop" | "span_form" | "feature" | "pos_refresh"
    file_name: str
    tsv_path: Path
    csv_path: Path | None
    tu_id: str
    token_id: str
    csv_line: int | None
    tsv_line: int | None
    summary: str
    pattern: str = ""
    before_unit: str = ""
    after_unit: str = ""


@dataclass
class ApplyResult:
    tsv_path: Path
    csv_path: Path | None = None
    module_name: str = ""
    changed: bool = False
    wrote: bool = False
    mode: str = "both"
    changes: int = 0
    drops: int = 0
    adds: int = 0
    pos_refreshed: int = 0
    pos_warnings: list[tuple[str, str]] = field(default_factory=list)
    pos_stats: dict = field(default_factory=dict)
    duplicate_ids: list[str] = field(default_factory=list)
    check_items: list[CheckItem] = field(default_factory=list)
    auto_edits: list[AutoEdit] = field(default_factory=list)
    ignored_anon_count: int = 0
    error: str | None = None


def _infer_module_name(tsv_path: Path, explicit: str | None) -> str:
    if explicit:
        return explicit
    resolved = tsv_path.resolve()
    if len(resolved.parts) >= 3:
        return resolved.parent.parent.name.replace("-", "")
    return ""


def _infer_module(tsv_path: Path, explicit: str | None) -> dict:
    candidates = [explicit] if explicit else []
    inferred = _infer_module_name(tsv_path, None)
    if inferred:
        candidates.append(inferred)
    for name in candidates:
        if not name:
            continue
        try:
            return config_mod.load_config(name)
        except FileNotFoundError:
            pass
    return config_mod.load_config(None)


def _is_anonymization_mapping(old_row: dict, new_row: dict) -> bool:
    span = new_row.get("span", "")
    old_form = old_row.get("form", "")
    new_form = new_row.get("form", "")
    return bool(
        _ANON_FORM_RE.match(new_form)
        and ("@nome" in span or old_form.startswith("@nome"))
    )


def _parse_final_rows(working_text: str) -> tuple[dict[str, int], dict[str, int], dict[str, list[str]]]:
    """Return ``(tid_to_line, tu_to_first_line, tu_to_spans)`` from TSV text."""
    lines = working_text.splitlines()
    if not lines:
        return {}, {}, {}
    header = lines[0].split("\t")
    col_idx = {name: i for i, name in enumerate(header)}
    ti = col_idx.get("token_id")
    ui = col_idx.get("tu_id")
    si = col_idx.get("span")
    tyi = col_idx.get("type")

    tid_to_line: dict[str, int] = {}
    tu_to_line: dict[str, int] = {}
    tu_to_spans: dict[str, list[str]] = {}
    for line_no, raw in enumerate(lines[1:], start=2):
        if not raw:
            continue
        cols = raw.split("\t")
        tid = cols[ti] if ti is not None and ti < len(cols) else ""
        tu = cols[ui] if ui is not None and ui < len(cols) else ""
        span = cols[si] if si is not None and si < len(cols) else ""
        rtype = cols[tyi] if tyi is not None and tyi < len(cols) else ""
        if tid:
            tid_to_line.setdefault(tid, line_no)
        if tu and tu != "_":
            tu_to_line.setdefault(tu, line_no)
            if rtype != "syntactic":
                tu_to_spans.setdefault(tu, []).append(span)
    return tid_to_line, tu_to_line, tu_to_spans


def _index_unit_spans(rows: list[dict]) -> dict[str, list[str]]:
    units: dict[str, list[str]] = {}
    for r in rows:
        if r.get("type") == "syntactic":
            continue
        tu = r.get("tu_id", "")
        if tu and tu != "_":
            units.setdefault(tu, []).append(r.get("span", "_"))
    return units


def _format_unit(spans: list[str], max_tokens: int = 16) -> str:
    if not spans:
        return ""
    if len(spans) <= max_tokens:
        return " ".join(spans)
    head = " ".join(spans[: max_tokens - 4])
    tail = " ".join(spans[-3:])
    return f"{head} … ({len(spans)} tok) … {tail}"


def _warned_pos_cols(pos_warnings: list[tuple[str, str]]) -> dict[str, set[str]]:
    """Map ``tu_id`` -> positional columns that failed/warned during ``refresh_positions``."""
    out: dict[str, set[str]] = {}
    for tu, msg in pos_warnings:
        cols = out.setdefault(tu, set())
        low = msg.lower()
        for col in ("overlaps", "pace", "guesses", "prolongations"):
            if col in low or (col == "overlaps" and "overlap" in low):
                cols.add(col)
        if not cols:
            cols.add("*")
    return out


def _csv_token_lines(csv_p: Path) -> tuple[dict[str, int], dict[str, int]]:
    """Return ``(tid_to_line, tu_to_first_line)`` using 1-based physical line numbers."""
    tid_line: dict[str, int] = {}
    tu_line: dict[str, int] = {}
    with csv_p.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ln = reader.line_num
            tid = (row.get("token_id") or "").strip()
            tu = (row.get("tu_id") or "").strip()
            if tid:
                tid_line.setdefault(tid, ln)
            if tu and tu != "_":
                tu_line.setdefault(tu, ln)
    return tid_line, tu_line


def _collect_check_items(
    *,
    csv_p: Path,
    tsv_p: Path,
    module_name: str,
    old_text: str,
    old_rows: list[dict],
    working_text: str,
    change_items: list[dict],
    drop_items: list[dict],
    add_items: list[dict],
    pos_warnings: list[tuple[str, str]],
    pos_problems: list[str],
    pos_was_refreshed: bool,
    result: ApplyResult,
) -> None:
    """Populate ``result.check_items`` and ``result.ignored_anon_count``."""
    before_units = _index_unit_spans(old_rows)
    tid_line, tu_line, _ = _parse_final_rows(old_text)
    _, _, after_units = _parse_final_rows(working_text)
    csv_tid_line, csv_tu_line = _csv_token_lines(csv_p)
    file_name = tsv_p.name
    warned_cols = _warned_pos_cols(pos_warnings)

    def unit_ctx(tu: str) -> tuple[str, str]:
        return _format_unit(before_units.get(tu, [])), _format_unit(after_units.get(tu, []))

    # 1. Positional / Jefferson warnings from refresh_positions
    for tu, msg in pos_warnings:
        b_u, a_u = unit_ctx(tu)
        is_overlap_num_note = "overlap number(s)" in msg.lower() and "unbalanced" not in msg.lower()
        result.check_items.append(CheckItem(
            severity="WARN",
            category="pos_warning",
            file_name=file_name,
            tsv_path=tsv_p,
            module=module_name,
            tu_id=tu,
            token_id="-",
            tsv_line=tu_line.get(tu),
            csv_path=csv_p,
            csv_line=csv_tu_line.get(tu),
            edit_in="wip_csv" if not is_overlap_num_note else "wip_csv / tsv_after_apply",
            summary=msg,
            before_unit=b_u if b_u != a_u else "",
            after_unit=a_u,
        ))

    # 2. Dropped token notes: group contiguous feature warnings (same unit & warning) + timestamp conflicts
    pending_feat: dict | None = None

    def flush_feat() -> None:
        nonlocal pending_feat
        if pending_feat is None:
            return
        tu = pending_feat["tu_id"]
        tids = pending_feat["tids"]
        spans = pending_feat["spans"]
        feats = pending_feat["feats"]
        anchor = pending_feat["anchor"]
        tid_label = tids[0] if len(tids) == 1 else f"{tids[0]}..{tids[-1]} ({len(tids)} tok)"
        span_preview = " ".join(spans[:6]) + (" …" if len(spans) > 6 else "")
        line_no = tid_line.get(anchor) if anchor else tu_line.get(tu)
        csv_ln = (csv_tid_line.get(anchor) if anchor else None) or csv_tu_line.get(tu)
        b_u, a_u = unit_ctx(tu)
        result.check_items.append(CheckItem(
            severity="CHECK",
            category="del_feature",
            file_name=file_name,
            tsv_path=tsv_p,
            module=module_name,
            tu_id=tu,
            token_id=tid_label,
            tsv_line=line_no,
            csv_path=csv_p,
            csv_line=csv_ln,
            edit_in="tsv_after_apply",
            summary=f"deleted `{span_preview}` lost {feats}",
            before_unit=b_u,
            after_unit=a_u,
        ))
        pending_feat = None

    for item in drop_items:
        tu = item.get("tu_id", "?")
        tid = item.get("token_id", "?")
        notes = item.get("notes", [])
        feat_parts = []
        for n in notes:
            if not n.startswith("⚠️"):
                continue
            body = n.removeprefix("⚠️ ").strip()
            col_name = body.split("=", 1)[0].strip()
            tu_warns = warned_cols.get(tu, set())
            # Skip feature-loss warning when refresh_positions cleanly recomputed that column on this unit.
            if pos_was_refreshed and col_name in ("overlaps", "pace", "guesses", "prolongations"):
                if "*" not in tu_warns and col_name not in tu_warns:
                    continue
            feat_parts.append(body)
        conflicts = [n.removeprefix("❌ ").strip() for n in notes if n.startswith("❌")]

        if feat_parts:
            feat_str = ", ".join(feat_parts)
            if (
                pending_feat is not None
                and pending_feat["tu_id"] == tu
                and pending_feat["feats"] == feat_str
                and pending_feat["anchor"] == item.get("anchor")
            ):
                pending_feat["tids"].append(tid)
                pending_feat["spans"].append(item.get("span", "_"))
            else:
                flush_feat()
                pending_feat = {
                    "tu_id": tu,
                    "tids": [tid],
                    "spans": [item.get("span", "_")],
                    "feats": feat_str,
                    "anchor": item.get("anchor"),
                }
        else:
            flush_feat()

        for msg in conflicts:
            b_u, a_u = unit_ctx(tu)
            anchor = item.get("anchor") or ""
            result.check_items.append(CheckItem(
                severity="WARN",
                category="time_conflict",
                file_name=file_name,
                tsv_path=tsv_p,
                module=module_name,
                tu_id=tu,
                token_id=tid,
                tsv_line=tid_line.get(anchor) or tu_line.get(tu),
                csv_path=csv_p,
                csv_line=csv_tid_line.get(anchor) or csv_tu_line.get(tu),
                edit_in="tsv_after_apply",
                summary=msg,
                before_unit=b_u,
                after_unit=a_u,
            ))
    flush_feat()

    # 3. Changed tokens: non-derivable form checks (suppress known @nome -> [...] anonymizations)
    for item in change_items:
        notes = item.get("notes", [])
        if not any("forma non derivabile" in n for n in notes):
            continue
        old_r = item["old_row"]
        new_r = item["new_row"]
        if _is_anonymization_mapping(old_r, new_r):
            result.ignored_anon_count += 1
            continue
        tu = item.get("tu_id", "?")
        tid = item.get("token_id", "?")
        _, a_u = unit_ctx(tu)
        result.check_items.append(CheckItem(
            severity="CHECK",
            category="form_mismatch",
            file_name=file_name,
            tsv_path=tsv_p,
            module=module_name,
            tu_id=tu,
            token_id=tid,
            tsv_line=tid_line.get(tid) or tu_line.get(tu),
            csv_path=csv_p,
            csv_line=csv_tid_line.get(tid) or csv_tu_line.get(tu),
            edit_in="wip_csv",
            summary=f'span `{new_r.get("span", "_")}` -> form `{old_r.get("form", "_")}` -> `{new_r.get("form", "_")}`',
            after_unit=a_u,
        ))

    # 4. Added token warnings / conflicts
    for item in add_items:
        tu = item.get("tu_id", "?")
        tid = item.get("token_id", "?")
        for note in item.get("notes", []):
            if note.startswith("❌"):
                b_u, a_u = unit_ctx(tu)
                result.check_items.append(CheckItem(
                    severity="WARN",
                    category="time_conflict",
                    file_name=file_name,
                    tsv_path=tsv_p,
                    module=module_name,
                    tu_id=tu,
                    token_id=tid,
                    tsv_line=tid_line.get(tid) or tu_line.get(tu),
                    csv_path=csv_p,
                    csv_line=csv_tid_line.get(tid) or csv_tu_line.get(tu),
                    edit_in="tsv_after_apply",
                    summary=note.removeprefix("❌ ").strip(),
                    before_unit=b_u,
                    after_unit=a_u,
                ))
            elif note.startswith("⚠️"):
                _, a_u = unit_ctx(tu)
                result.check_items.append(CheckItem(
                    severity="CHECK",
                    category="add_note",
                    file_name=file_name,
                    tsv_path=tsv_p,
                    module=module_name,
                    tu_id=tu,
                    token_id=tid,
                    tsv_line=tid_line.get(tid) or tu_line.get(tu),
                    csv_path=csv_p,
                    csv_line=csv_tid_line.get(tid) or csv_tu_line.get(tu),
                    edit_in="wip_csv",
                    summary=note.removeprefix("⚠️ ").strip(),
                    after_unit=a_u,
                ))

    # 5. Force-PoS mismatches (when --force-pos allowed continuing)
    for msg in pos_problems:
        result.check_items.append(CheckItem(
            severity="WARN",
            category="pos_problem",
            file_name=file_name,
            tsv_path=tsv_p,
            module=module_name,
            tu_id="-",
            token_id="-",
            tsv_line=None,
            csv_path=csv_p,
            csv_line=None,
            edit_in="wip_csv",
            summary=str(msg),
        ))


def _collect_auto_edits(
    *,
    csv_p: Path,
    tsv_p: Path,
    old_text: str,
    old_rows: list[dict],
    working_text: str,
    tsv_header: list[str],
    change_items: list[dict],
    drop_items: list[dict],
    add_items: list[dict],
    pos_changes: list[tuple[str, str, str, str, str]],
    pos_warnings: list[tuple[str, str]],
    pos_was_refreshed: bool,
    result: ApplyResult,
) -> None:
    """Populate ``result.auto_edits`` with every cleanly auto-applied edit."""
    before_units = _index_unit_spans(old_rows)
    tid_line, tu_line, _ = _parse_final_rows(old_text)
    _, _, after_units = _parse_final_rows(working_text)
    csv_tid_line, csv_tu_line = _csv_token_lines(csv_p)
    file_name = tsv_p.name
    warned_cols = _warned_pos_cols(pos_warnings)
    skip_feat_cols = {"token_id", "tu_id", "id", "span", "form", "unit"}

    def unit_ctx(tu: str) -> tuple[str, str]:
        return _format_unit(before_units.get(tu, [])), _format_unit(after_units.get(tu, []))

    # 1. Added tokens without warnings/conflicts
    for item in add_items:
        notes = item.get("notes", [])
        if any(n.startswith(("❌", "⚠️")) for n in notes):
            continue
        tu = item.get("tu_id", "?")
        tid = item.get("token_id", "?")
        b_u, a_u = unit_ctx(tu)
        ok_notes = [n.removeprefix("✅ ").strip() for n in notes if n.startswith("✅")]
        extra = f" ({'; '.join(ok_notes)})" if ok_notes else ""
        result.auto_edits.append(AutoEdit(
            kind="add",
            file_name=file_name,
            tsv_path=tsv_p,
            csv_path=csv_p,
            tu_id=tu,
            token_id=tid,
            csv_line=csv_tid_line.get(tid) or csv_tu_line.get(tu),
            tsv_line=tid_line.get(tid) or tu_line.get(tu),
            summary=f'add `{item.get("span", "_")}` (form `{item.get("form", "_")}`, `{item.get("type", "_")}`){extra}',
            pattern=f'add ({item.get("type", "_")})',
            before_unit=b_u if b_u != a_u else "",
            after_unit=a_u,
        ))

    # 2. Deleted / merged tokens cleanly resolved
    for item in drop_items:
        tu = item.get("tu_id", "?")
        tid = item.get("token_id", "?")
        notes = item.get("notes", [])
        if any(n.startswith("❌") for n in notes):
            continue
        unresolved_warn = False
        for n in notes:
            if not n.startswith("⚠️"):
                continue
            col_name = n.removeprefix("⚠️ ").strip().split("=", 1)[0].strip()
            tu_warns = warned_cols.get(tu, set())
            if not (pos_was_refreshed and col_name in ("overlaps", "pace", "guesses", "prolongations") and "*" not in tu_warns and col_name not in tu_warns):
                unresolved_warn = True
                break
        if unresolved_warn:
            continue
        anchor = item.get("anchor") or ""
        b_u, a_u = unit_ctx(tu)
        ok_notes = [n.removeprefix("✅ ").strip() for n in notes if n.startswith("✅")]
        extra = f" ({'; '.join(ok_notes)})" if ok_notes else ""
        result.auto_edits.append(AutoEdit(
            kind="drop",
            file_name=file_name,
            tsv_path=tsv_p,
            csv_path=csv_p,
            tu_id=tu,
            token_id=tid,
            csv_line=csv_tid_line.get(anchor) or csv_tu_line.get(tu),
            tsv_line=tid_line.get(anchor) or tu_line.get(tu),
            summary=f'del `{item.get("span", "_")}` (form `{item.get("form", "_")}`){extra}',
            pattern="merge/delete token",
            before_unit=b_u if b_u != a_u else "",
            after_unit=a_u,
        ))

    # 3. Kept-token modifications (split into span/form edits vs feature/variation-only edits)
    for item in change_items:
        notes = item.get("notes", [])
        old_r = item["old_row"]
        new_r = item["new_row"]
        if any("forma non derivabile" in n for n in notes) and not _is_anonymization_mapping(old_r, new_r):
            continue
        tu = item.get("tu_id", "?")
        tid = item.get("token_id", "?")
        span_changed = old_r.get("span", "_") != new_r.get("span", "_")
        form_changed = old_r.get("form", "_") != new_r.get("form", "_")

        other_diffs = [
            f'{col}: `{old_r.get(col, "_")}` -> `{new_r.get(col, "_")}`'
            for col in tsv_header
            if col not in skip_feat_cols and old_r.get(col, "_") != new_r.get(col, "_")
        ]

        if span_changed or form_changed:
            parts = []
            if span_changed:
                parts.append(f'span `{old_r.get("span", "_")}` -> `{new_r.get("span", "_")}`')
            if form_changed:
                parts.append(f'form `{old_r.get("form", "_")}` -> `{new_r.get("form", "_")}`')
            if other_diffs:
                parts.append("; ".join(other_diffs))
            pat = f'`{old_r.get("span", "_")}` -> `{new_r.get("span", "_")}`' if span_changed else f'form `{old_r.get("form", "_")}` -> `{new_r.get("form", "_")}`'
            b_u, a_u = unit_ctx(tu)
            result.auto_edits.append(AutoEdit(
                kind="span_form",
                file_name=file_name,
                tsv_path=tsv_p,
                csv_path=csv_p,
                tu_id=tu,
                token_id=tid,
                csv_line=csv_tid_line.get(tid) or csv_tu_line.get(tu),
                tsv_line=tid_line.get(tid) or tu_line.get(tu),
                summary=" · ".join(parts),
                pattern=pat,
                before_unit=b_u if b_u != a_u else "",
                after_unit=a_u,
            ))
        elif other_diffs:
            summary = " · ".join(other_diffs)
            result.auto_edits.append(AutoEdit(
                kind="feature",
                file_name=file_name,
                tsv_path=tsv_p,
                csv_path=csv_p,
                tu_id=tu,
                token_id=tid,
                csv_line=csv_tid_line.get(tid) or csv_tu_line.get(tu),
                tsv_line=tid_line.get(tid) or tu_line.get(tu),
                summary=f'`{new_r.get("span", "_")}`: {summary}',
                pattern=summary,
            ))

    # 4. Positional columns recomputed by refresh_positions
    for tu, tid, col, old_val, new_val in pos_changes:
        result.auto_edits.append(AutoEdit(
            kind="pos_refresh",
            file_name=file_name,
            tsv_path=tsv_p,
            csv_path=csv_p,
            tu_id=str(tu),
            token_id=str(tid),
            csv_line=csv_tid_line.get(str(tid)) or csv_tu_line.get(str(tu)),
            tsv_line=tid_line.get(str(tid)) or tu_line.get(str(tu)),
            summary=f'{col}: `{old_val}` -> `{new_val}`',
            pattern=col,
        ))


def apply_csv(
    csv_path: str | Path,
    tsv_path: str | Path,
    *,
    mode: str = "both",
    module: str | None = None,
    refresh_pos: bool = True,
    allow_unit_mismatch: bool = False,
    force_pos: bool = False,
    dry_run: bool = False,
    recap_path: str | Path | None = None,
    review_path: str | Path | None = None,
    pull_review: bool = False,
) -> ApplyResult:
    """Apply ``csv_path`` directly onto ``tsv_path`` and return an ``ApplyResult``."""
    if mode not in ("both", "transcription", "pos"):
        raise ValueError(f"Unsupported mode: {mode!r}")

    csv_p = Path(csv_path)
    tsv_p = Path(tsv_path)
    mod_name = _infer_module_name(tsv_p, module)
    result = ApplyResult(tsv_path=tsv_p, csv_path=csv_p, module_name=mod_name, mode=mode)

    if pull_review and review_path is not None:
        if not mp.pull_review_edits(csv_p, Path(review_path)):
            raise ValueError(f"Could not pull review edits from {review_path}")

    csv_rows = mp.read_csv(csv_p)
    tsv_header, tsv_rows, tsv_lines, eol = mp.read_tsv(tsv_p)
    mp.validate_required_token_fields(csv_rows, str(csv_p))
    mp.validate_required_token_fields(tsv_rows, str(tsv_p))

    result.duplicate_ids = mp.duplicate_token_ids(csv_p)
    if result.duplicate_ids:
        raise ValueError(
            f"{csv_p.name}: duplicate token_id(s) in CSV: {', '.join(result.duplicate_ids[:10])}"
        )

    unit_problems = unit_check.check_units(csv_rows.values(), tsv_rows)
    if unit_problems and not allow_unit_mismatch:
        raise ValueError(
            f"{len(unit_problems)} unit(s) of {csv_p.name} do not correspond to {tsv_p.name}: "
            f"{unit_problems[0]}"
        )

    old_text = "".join(tsv_lines)
    working_text = old_text
    output_header = [c for c in tsv_header if c != "unit"]

    change_items: list[dict] = []
    drop_items: list[dict] = []
    add_items: list[dict] = []
    pos_changes: list[tuple[str, str, str, str, str]] = []
    new_rows = tsv_rows

    if mode in ("both", "transcription"):
        new_rows, change_items, drop_items, add_items = mp.build_new_rows(
            csv_rows, tsv_header, tsv_rows, eol
        )
        result.changes = len(change_items)
        result.drops = len(drop_items)
        result.adds = len(add_items)

        header_line = "\t".join(output_header) + eol
        working_lines = [header_line] + [mp.row_to_line(r, output_header, eol) for r in new_rows]
        working_text = "".join(working_lines)

        if refresh_pos and working_text != old_text:
            cfg = _infer_module(tsv_p, module)
            refreshed_text, pos_changes, pos_problems = rp.refresh(old_text, working_text, cfg)
            result.pos_refreshed = len(pos_changes)
            result.pos_warnings = pos_problems
            if pos_changes:
                working_text = refreshed_text

    pos_lines_before = working_text.splitlines(keepends=True)
    pos_lines_after: list[str] | None = None
    pos_problems: list[str] = []

    if mode in ("both", "pos"):
        if "lemma" not in output_header or "upos" not in output_header:
            raise ValueError(f"{tsv_p.name}: missing `lemma` or `upos` column for mode={mode}")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.tsv"
            dst = Path(tmp) / "out.tsv"
            src.write_bytes(working_text.encode("utf-8"))
            stats = wip2tsv.annotate(csv_p, src, dst, force=force_pos)
            result.pos_stats = stats
            pos_problems = stats["problems"]
            if pos_problems and not force_pos:
                raise ValueError(
                    f"{csv_p.name}: CSV and TSV disagree on {len(pos_problems)} token(s): "
                    f"{pos_problems[0]}"
                )
            pos_text = dst.read_bytes().decode("utf-8")
            if eol != "\n":
                pos_text = pos_text.replace("\n", eol)
            working_text = pos_text
            pos_lines_after = working_text.splitlines(keepends=True)

    result.changed = working_text != old_text
    if result.changed and not dry_run:
        tsv_p.write_bytes(working_text.encode("utf-8"))
        result.wrote = True

    if review_path is not None and not dry_run:
        status = mp.merge_status_by_token(change_items, drop_items, add_items, list(csv_rows))
        mp.write_review_csv(csv_p, Path(review_path), status)

    if recap_path is not None and not dry_run:
        recap_p = Path(recap_path)
        n_recap = len(change_items) + len(drop_items) + len(add_items)
        tsv_ids = [row.get("token_id", "") for row in tsv_rows]
        has_recap = mp.write_recap(
            recap_p, tsv_p.name, csv_p.name,
            change_items, drop_items, add_items,
            tsv_header, tsv_ids, list(csv_rows), new_rows,
        )
        if pos_lines_after is not None:
            pos_section = mp.pos_recap_section(
                "single" if mode == "pos" else "two",
                tsv_p.name,
                pos_lines_before,
                pos_lines_after,
                pos_problems,
            )
            if pos_section:
                if has_recap and n_recap:
                    prefix = recap_p.read_text(encoding="utf-8").rstrip("\n") + "\n\n"
                else:
                    prefix = (
                        f"# Patch recap — {tsv_p.name}\n"
                        f"CSV `{csv_p.name}` · nessuna modifica strutturale\n\n"
                    )
                recap_p.parent.mkdir(parents=True, exist_ok=True)
                recap_p.write_text(prefix + "\n".join(pos_section), encoding="utf-8")

    _collect_check_items(
        csv_p=csv_p,
        tsv_p=tsv_p,
        module_name=mod_name,
        old_text=old_text,
        old_rows=tsv_rows,
        working_text=working_text,
        change_items=change_items,
        drop_items=drop_items,
        add_items=add_items,
        pos_warnings=result.pos_warnings,
        pos_problems=pos_problems,
        pos_was_refreshed=bool(refresh_pos and mode in ("both", "transcription")),
        result=result,
    )
    _collect_auto_edits(
        csv_p=csv_p,
        tsv_p=tsv_p,
        old_text=old_text,
        old_rows=tsv_rows,
        working_text=working_text,
        tsv_header=tsv_header,
        change_items=change_items,
        drop_items=drop_items,
        add_items=add_items,
        pos_changes=pos_changes,
        pos_warnings=result.pos_warnings,
        pos_was_refreshed=bool(refresh_pos and mode in ("both", "transcription")),
        result=result,
    )

    return result


_AUTO_SECTIONS: tuple[tuple[str, str], ...] = (
    ("add", "Added tokens"),
    ("drop", "Deleted / merged tokens"),
    ("span_form", "Transcription span/form edits"),
    ("feature", "Variation / NormForm / feature edits"),
    ("pos_refresh", "Refreshed positional columns"),
)


def _stratified_sample(items: list[AutoEdit], limit: int) -> list[AutoEdit]:
    """Pick up to ``limit`` items spread evenly across distinct files."""
    if limit <= 0 or len(items) <= limit:
        return items[: max(0, limit)]
    by_file: dict[str, list[AutoEdit]] = {}
    for it in items:
        by_file.setdefault(it.file_name, []).append(it)
    queues = list(by_file.values())
    picked: list[AutoEdit] = []
    round_idx = 0
    while len(picked) < limit:
        added_any = False
        for q in queues:
            if round_idx < len(q):
                picked.append(q[round_idx])
                added_any = True
                if len(picked) >= limit:
                    break
        if not added_any:
            break
        round_idx += 1
    return picked


def _format_auto_edit_line(item: AutoEdit, base_dir: Path) -> list[str]:
    conv = item.tsv_path.stem.removesuffix(".vert")
    links = []
    if item.csv_path is not None:
        links.append(f"WIP: {_path_link(item.csv_path, item.csv_line, base_dir=base_dir)}")
    links.append(f"TSV: {_path_link(item.tsv_path, item.tsv_line, base_dir=base_dir, prefer_github=True)}")
    out = [f"- **{conv}** · unit `{item.tu_id}` · `{item.token_id}` — {item.summary} · {' · '.join(links)}"]
    if item.before_unit and item.before_unit != item.after_unit:
        out.append(f"  - before: `{item.before_unit}`")
    if item.after_unit:
        label = "after" if (item.before_unit and item.before_unit != item.after_unit) else "unit"
        out.append(f"  - {label}: `{item.after_unit}`")
    return out


_REPORT_SECTIONS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("error", "pos_problem"), "Errors / blocking checks"),
    (("pos_warning",), "Positional & Jefferson syntax warnings"),
    (("time_conflict",), "Timestamp conflicts"),
    (("del_feature",), "Deleted token features to review"),
    (("form_mismatch",), "Form not derivable from span (excluding anonymizations)"),
    (("add_note",), "Added token notes"),
)


def _github_base_from_remote(url: str) -> str | None:
    url = url.strip()
    m = re.match(r"^git@github\.com:([^/]+/[^/]+?)(?:\.git)?$", url)
    if m:
        return f"https://github.com/{m.group(1)}"
    m = re.match(r"^https?://github\.com/([^/]+/[^/]+?)(?:\.git)?/?$", url)
    if m:
        return f"https://github.com/{m.group(1)}"
    return None


@lru_cache(maxsize=64)
def _git_repo_info(dir_path: Path) -> tuple[Path, str | None, str] | None:
    """Return ``(repo_root, github_https_base, head_sha)`` for ``dir_path``, or None."""
    try:
        top = subprocess.check_output(
            ["git", "-C", str(dir_path), "rev-parse", "--show-toplevel", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).splitlines()
        if len(top) < 2:
            return None
        repo_root = Path(top[0]).resolve()
        head_sha = top[1].strip()
    except (subprocess.CalledProcessError, OSError):
        return None
    try:
        remote = subprocess.check_output(
            ["git", "-C", str(repo_root), "config", "--get", "remote.origin.url"],
            text=True, stderr=subprocess.DEVNULL,
        )
        gh_base = _github_base_from_remote(remote)
    except (subprocess.CalledProcessError, OSError):
        gh_base = None
    return repo_root, gh_base, head_sha


def _rel_href(path: Path, base_dir: Path) -> str:
    try:
        return os.path.relpath(path.resolve(), start=base_dir.resolve()).replace("\\", "/")
    except ValueError:
        return path.resolve().as_posix()


def _target_href(
    path: Path,
    base_dir: Path | None,
    *,
    prefer_github: bool = False,
) -> str:
    if prefer_github:
        resolved = path.resolve()
        repo_info = _git_repo_info(resolved.parent)
        base_info = _git_repo_info(base_dir.resolve()) if base_dir is not None and base_dir.exists() else None
        if repo_info is not None:
            repo_root, gh_base, head_sha = repo_info
            if gh_base and (base_info is None or base_info[0] != repo_root):
                rel = resolved.relative_to(repo_root).as_posix()
                return f"{gh_base}/blob/{head_sha}/{rel}"
    return _rel_href(path, base_dir) if base_dir is not None else f"file://{path.resolve()}"


def _path_link(
    path: Path,
    line_no: int | None = None,
    label: str | None = None,
    *,
    base_dir: Path | None = None,
    prefer_github: bool = False,
) -> str:
    text = label or (f"{path.name}#L{line_no}" if line_no else path.name)
    target = _target_href(path, base_dir, prefer_github=prefer_github)
    suffix = f"#L{line_no}" if line_no else ""
    return f"[{text}]({target}{suffix})"


def _append_check_sections(
    lines: list[str],
    items: list[CheckItem],
    base_dir: Path,
    *,
    heading_level: str = "##",
) -> None:
    sec_num = 1
    for categories, sec_title in _REPORT_SECTIONS:
        sec_items = [i for i in items if i.category in categories]
        if not sec_items:
            continue
        lines.extend([f"{heading_level} {sec_num}. {sec_title} ({len(sec_items)})", ""])
        sec_num += 1
        for item in sec_items:
            conv = item.tsv_path.stem.removesuffix(".vert")
            loc_parts = []
            if item.tu_id != "-":
                loc_parts.append(f"unit `{item.tu_id}`")
            if item.token_id != "-":
                loc_parts.append(f"`{item.token_id}`")
            loc = " · ".join(loc_parts)
            loc_str = f" · {loc}" if loc else ""
            links = []
            if item.csv_path is not None:
                wip_lbl = _rel_href(item.csv_path, base_dir) + (f"#L{item.csv_line}" if item.csv_line else "")
                links.append(f"WIP: {_path_link(item.csv_path, item.csv_line, label=wip_lbl, base_dir=base_dir)}")
            links.append(f"TSV: {_path_link(item.tsv_path, item.tsv_line, base_dir=base_dir, prefer_github=True)}")
            where = f"[{item.edit_in}]"
            lines.append(f"- [ ] **{conv}**{loc_str} {where} — {item.summary} · {' · '.join(links)}")
            if item.before_unit and item.before_unit != item.after_unit:
                lines.append(f"  - before: `{item.before_unit}`")
            if item.after_unit:
                label = "after" if (item.before_unit and item.before_unit != item.after_unit) else "unit"
                lines.append(f"  - {label}: `{item.after_unit}`")
        lines.append("")


def _append_auto_sections(
    lines: list[str],
    auto_edits: list[AutoEdit],
    base_dir: Path,
    *,
    heading_level: str = "###",
    collapse_features_over: int = 25,
) -> None:
    for kind, kind_title in _AUTO_SECTIONS:
        kind_items = [a for a in auto_edits if a.kind == kind]
        if not kind_items:
            continue
        lines.extend([f"{heading_level} {kind_title} ({len(kind_items)})", ""])
        if kind == "feature" and len(kind_items) > collapse_features_over:
            for pat, cnt in Counter(a.pattern for a in kind_items).most_common():
                first = next(a for a in kind_items if a.pattern == pat)
                links = (
                    _path_link(first.csv_path, first.csv_line, base_dir=base_dir)
                    if first.csv_path
                    else _path_link(first.tsv_path, first.tsv_line, base_dir=base_dir, prefer_github=True)
                )
                lines.append(f"- **{cnt}×** {pat} (e.g. unit `{first.tu_id}` · {links})")
        else:
            for it in kind_items:
                lines.extend(_format_auto_edit_line(it, base_dir))
        lines.append("")


def write_report_md(
    results: list[ApplyResult],
    out_path: str | Path,
    *,
    title: str | None = None,
    sample_n: int = 5,
    applied_report_path: str | Path | None = None,
    per_file_paths: dict[Path, Path] | None = None,
) -> Path:
    """Write a single action-first triage Markdown report across ``results``."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    base_dir = out_p.parent
    all_items = [item for r in results for item in r.check_items]
    all_auto = [item for r in results for item in r.auto_edits]
    clean = [r for r in results if not r.check_items and not r.error]
    dirty = [r for r in results if r.check_items or r.error]
    dirty.sort(key=lambda r: (-sum(1 for i in r.check_items if i.severity == "ERROR"), -len(r.check_items), r.tsv_path.name))

    total_anon = sum(r.ignored_anon_count for r in results)
    changed_n = sum(1 for r in results if r.changed)
    heading = title or "Patch Check Recap"

    lines: list[str] = [
        f"# {heading}",
        "",
        (
            f"**{len(results)}** files · **{changed_n}** changed · "
            f"**{len(dirty)}** needing review · **{len(clean)}** clean · "
            f"**{len(all_items)}** check items · **{len(all_auto)}** auto edits"
            + (f" · **{total_anon}** `@nome -> [...]` anonymizations ignored" if total_anon else "")
        ),
        "",
    ]

    if clean:
        clean_parts = []
        for r in clean:
            stem = r.tsv_path.stem.removesuffix(".vert")
            if per_file_paths and r.tsv_path in per_file_paths:
                clean_parts.append(_path_link(per_file_paths[r.tsv_path], label=stem, base_dir=base_dir))
            elif r.csv_path is not None:
                clean_parts.append(_path_link(r.csv_path, label=stem, base_dir=base_dir))
            else:
                clean_parts.append(f"`{stem}`")
        lines.extend([f"**Clean ({len(clean)}):** {', '.join(clean_parts)}", ""])

    if dirty:
        lines.extend([
            f"## Summary — files needing review ({len(dirty)})",
            "",
            "| File | Pos WARN | Deleted feat | Time conflict | Form != span | Errors | Auto-applied | WIP CSV |",
            "|---|---:|---:|---:|---:|---:|---:|---|",
        ])
        for r in dirty:
            cats: dict[str, int] = {}
            for item in r.check_items:
                cats[item.category] = cats.get(item.category, 0) + 1
            auto = len(r.auto_edits)
            stem = r.tsv_path.stem.removesuffix(".vert")
            anon_note = f" (+{r.ignored_anon_count} anon)" if r.ignored_anon_count else ""
            form_cell = f"{cats.get('form_mismatch', 0)}{anon_note}" if (cats.get("form_mismatch", 0) or r.ignored_anon_count) else "0"
            errs = cats.get("error", 0) + cats.get("pos_problem", 0)
            file_cell = (
                _path_link(per_file_paths[r.tsv_path], label=stem, base_dir=base_dir)
                if per_file_paths and r.tsv_path in per_file_paths
                else f"`{stem}`"
            )
            wip_cell = (
                _path_link(r.csv_path, label=_rel_href(r.csv_path, base_dir), base_dir=base_dir)
                if r.csv_path is not None
                else _path_link(r.tsv_path, label=r.tsv_path.name, base_dir=base_dir)
            )
            lines.append(
                f"| {file_cell} | {cats.get('pos_warning', 0)} | {cats.get('del_feature', 0)} | "
                f"{cats.get('time_conflict', 0)} | {form_cell} | {errs} | {auto} | {wip_cell} |"
            )
        lines.append("")

    if not all_items:
        lines.extend(["No manual checks needed.", ""])
    else:
        _append_check_sections(lines, all_items, base_dir)

    if all_auto and sample_n > 0:
        lines.extend(["## Spot-check sample of auto-applied edits", ""])
        if applied_report_path is not None:
            app_p = Path(applied_report_path)
            lines.extend([
                f"Full auto-applied log: {_path_link(app_p, label=app_p.name, base_dir=base_dir)}",
                "",
            ])
        for kind, kind_title in _AUTO_SECTIONS:
            kind_items = [a for a in all_auto if a.kind == kind]
            if not kind_items:
                continue
            top_pats = Counter(a.pattern for a in kind_items if a.pattern).most_common(4)
            pat_summary = ", ".join(f"{cnt}× {pat}" for pat, cnt in top_pats)
            lines.append(f"### {kind_title} ({len(kind_items)})")
            if pat_summary:
                lines.append(f"Top patterns: {pat_summary}")
            lines.append("")
            for sample_it in _stratified_sample(kind_items, sample_n):
                lines.extend(_format_auto_edit_line(sample_it, base_dir))
            lines.append("")

    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(lines), encoding="utf-8")
    return out_p


def write_per_file_reports(results: list[ApplyResult], out_dir: str | Path) -> dict[Path, Path]:
    """Write one self-contained Markdown recap ``<CODE>.md`` per conversation in ``out_dir``."""
    dir_p = Path(out_dir)
    dir_p.mkdir(parents=True, exist_ok=True)
    written: dict[Path, Path] = {}

    for r in results:
        stem = r.tsv_path.stem.removesuffix(".vert")
        out_p = dir_p / f"{stem}.md"
        ann = r.pos_stats.get("annotated", 0)
        syn = r.pos_stats.get("syntactic_rows", 0)
        wip_link = (
            _path_link(r.csv_path, label=_rel_href(r.csv_path, dir_p), base_dir=dir_p)
            if r.csv_path is not None
            else "-"
        )
        tsv_link = _path_link(r.tsv_path, label=r.tsv_path.name, base_dir=dir_p, prefer_github=True)
        lines: list[str] = [
            f"# Patch Recap — {stem}",
            "",
            (
                f"**{len(r.check_items)}** check items · **{len(r.auto_edits)}** auto edits · "
                f"**{ann}** PoS annotations · **{syn}** syntactic rows"
                + (f" · **{r.ignored_anon_count}** `@nome -> [...]` anonymizations ignored" if r.ignored_anon_count else "")
            ),
            f"WIP: {wip_link} · TSV: {tsv_link}",
            "",
        ]
        if r.check_items:
            lines.extend(["## Checks needed", ""])
            _append_check_sections(lines, r.check_items, dir_p, heading_level="###")
        else:
            lines.extend(["No manual checks needed — ready to apply.", ""])

        if r.auto_edits:
            lines.extend(["## Auto-applied edits", ""])
            _append_auto_sections(lines, r.auto_edits, dir_p, heading_level="###")

        out_p.write_text("\n".join(lines), encoding="utf-8")
        written[r.tsv_path] = out_p

    return written


def write_applied_report_md(
    results: list[ApplyResult],
    out_path: str | Path,
    *,
    title: str | None = None,
) -> Path:
    """Write a complete per-file recap of auto-applied edits for spot-checking."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    base_dir = out_p.parent
    all_auto = [item for r in results for item in r.auto_edits]
    total_ann = sum(r.pos_stats.get("annotated", 0) for r in results)
    total_syn = sum(r.pos_stats.get("syntactic_rows", 0) for r in results)
    heading = title or "Auto-Applied Edits Recap"

    lines: list[str] = [
        f"# {heading}",
        "",
        (
            f"**{len(results)}** files · **{len(all_auto)}** transcription/positional edits · "
            f"**{total_ann}** PoS annotations · **{total_syn}** syntactic rows"
        ),
        "",
        "| File | Added | Deleted/merged | Span/form | Feature/var | PosRefresh | PoS ann | Syntactic |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        counts = Counter(a.kind for a in r.auto_edits)
        stem = r.tsv_path.stem.removesuffix(".vert")
        file_cell = (
            _path_link(r.csv_path, label=stem, base_dir=base_dir)
            if r.csv_path is not None
            else f"`{stem}`"
        )
        ann = r.pos_stats.get("annotated", 0)
        syn = r.pos_stats.get("syntactic_rows", 0)
        lines.append(
            f"| {file_cell} | {counts['add']} | {counts['drop']} | {counts['span_form']} | "
            f"{counts['feature']} | {counts['pos_refresh']} | {ann} | {syn} |"
        )
    lines.append("")

    for r in results:
        if not r.auto_edits:
            continue
        counts = Counter(a.kind for a in r.auto_edits)
        stem = r.tsv_path.stem.removesuffix(".vert")
        summary_bits = ", ".join(f"{k}={counts[k]}" for k, _ in _AUTO_SECTIONS if counts[k])
        lines.extend([
            "<details>",
            f"<summary><strong>{stem}</strong> — {len(r.auto_edits)} auto edits ({summary_bits})</summary>",
            "",
        ])
        _append_auto_sections(lines, r.auto_edits, base_dir, heading_level="####")
        lines.extend(["</details>", ""])

    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(lines), encoding="utf-8")
    return out_p


def write_report_tsv(results: list[ApplyResult], out_path: str | Path) -> Path:
    """Write a tabular TSV checklist of every ``CheckItem`` across ``results``."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    base_dir = out_p.parent
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "status", "severity", "category", "edit_in", "module", "conv",
        "tu_id", "token_id", "csv_line", "tsv_line", "summary",
        "before_unit", "after_unit", "csv_path", "tsv_path",
    ]

    def clean_cell(val: object) -> str:
        return str(val or "").replace("\t", " ").replace("\n", " ").replace("\r", " ")

    with out_p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(cols)
        for r in results:
            for item in r.check_items:
                writer.writerow([
                    "TODO",
                    item.severity,
                    item.category,
                    item.edit_in,
                    item.module,
                    item.tsv_path.stem.removesuffix(".vert"),
                    item.tu_id,
                    item.token_id,
                    item.csv_line or "",
                    item.tsv_line or "",
                    clean_cell(item.summary),
                    clean_cell(item.before_unit),
                    clean_cell(item.after_unit),
                    _rel_href(item.csv_path, base_dir) if item.csv_path else "",
                    _target_href(item.tsv_path, base_dir, prefer_github=True),
                ])
    return out_p


def _run_batch_item(args_tuple: tuple) -> tuple[ApplyResult, bool]:
    """Worker for ``apply_batch`` (top-level so ``ProcessPoolExecutor`` can pickle it)."""
    csv_p, target_root, wip_name, kwargs = args_tuple
    tsv_p: Path | None = None
    try:
        tsv_p = mp.infer_tsv_path(csv_p, source_root=target_root)
        if not tsv_p.exists():
            raise FileNotFoundError(f"Missing TSV: {tsv_p}")
        return apply_csv(csv_p, tsv_p, **kwargs), False
    except Exception as exc:
        err_tsv = tsv_p or Path(f"{csv_p.stem}.vert.tsv")
        mod_name = _infer_module_name(err_tsv, kwargs.get("module")) or wip_name
        return ApplyResult(
            tsv_path=err_tsv,
            csv_path=csv_p,
            module_name=mod_name,
            mode=kwargs.get("mode", "both"),
            error=str(exc),
            check_items=[CheckItem(
                severity="ERROR",
                category="error",
                file_name=err_tsv.name,
                tsv_path=err_tsv,
                module=mod_name,
                tu_id="-",
                token_id="-",
                tsv_line=None,
                csv_path=csv_p,
                csv_line=None,
                edit_in="wip_csv",
                summary=str(exc),
            )],
        ), True


def apply_batch(
    wip_dir: str | Path,
    target_root: str | Path | None = None,
    *,
    report_path: str | Path | None = None,
    report_tsv_path: str | Path | None = None,
    applied_report_path: str | Path | None = None,
    per_file_dir: str | Path | None = None,
    sample_n: int = 5,
    workers: int = 0,
    **kwargs,
) -> tuple[list[ApplyResult], int]:
    """Run ``apply_csv`` on every ``*.csv`` in ``wip_dir``. Return ``(results, failures)``."""
    wip_p = Path(wip_dir)
    csv_paths = sorted(wip_p.glob("*.csv"))
    if not csv_paths:
        raise ValueError(f"No CSV files found in `{wip_p}`")

    work = [(csv_p, target_root, wip_p.name, kwargs) for csv_p in csv_paths]
    if workers <= 0:
        n_workers = min(os.cpu_count() or 1, 8, len(csv_paths)) if len(csv_paths) >= 4 else 1
    else:
        n_workers = min(workers, len(csv_paths))

    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            outcomes = list(pool.map(_run_batch_item, work))
    else:
        outcomes = [_run_batch_item(item) for item in work]

    results: list[ApplyResult] = []
    failures = 0
    for csv_p, (res, failed) in zip(csv_paths, outcomes):
        results.append(res)
        if failed:
            failures += 1
            print(f"ERROR {csv_p.name}: {res.error}", file=sys.stderr)
            continue
        status = "dry-run change" if (res.changed and kwargs.get("dry_run")) else (
            "updated" if res.wrote else "unchanged"
        )
        ann = res.pos_stats.get("annotated", 0)
        print(
            f"{res.tsv_path.name}: {status} "
            f"(mod={res.changes}, del={res.drops}, agg={res.adds}, "
            f"pos_refresh={res.pos_refreshed}, pos_ann={ann})"
        )
        for tu, msg in res.pos_warnings:
            print(f"  WARN {res.tsv_path.name} unit {tu}: {msg}", file=sys.stderr)

    per_file_paths: dict[Path, Path] | None = None
    if per_file_dir is not None:
        per_file_paths = write_per_file_reports(results, per_file_dir)
        print(f"Per-file recaps written ({len(per_file_paths)} files): {per_file_dir}")
    if applied_report_path is not None:
        write_applied_report_md(results, applied_report_path, title=f"Auto-Applied Edits Recap — {wip_p.name}")
        print(f"Applied recap written: {applied_report_path}")
    if report_path is not None:
        write_report_md(
            results,
            report_path,
            title=f"Patch Check Recap — {wip_p.name}",
            sample_n=sample_n,
            applied_report_path=applied_report_path,
            per_file_paths=per_file_paths,
        )
        print(f"Report written: {report_path}")
    if report_tsv_path is not None:
        write_report_tsv(results, report_tsv_path)
        print(f"TSV report written: {report_tsv_path}")

    print(
        f"Batch completed: {len(csv_paths) - failures}/{len(csv_paths)} succeeded, "
        f"{sum(1 for r in results if r.changed)} changed, {failures} failures"
    )
    return results, failures


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("src", help="WIP CSV file, or WIP subdir when using --batch")
    ap.add_argument("dst", nargs="?", help="Target .vert.tsv, or modules root for --batch")
    ap.add_argument("--batch", action="store_true", help="Process every *.csv inside <src>")
    ap.add_argument("--mode", choices=("both", "transcription", "pos"), default="both")
    ap.add_argument("--module", help="Override module config name for position refresh")
    ap.add_argument("--no-refresh-positions", action="store_true",
                    help="Skip refresh_positions on changed units")
    ap.add_argument("--allow-unit-mismatch", action="store_true")
    ap.add_argument("--force-pos", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Compute without writing target TSV")
    ap.add_argument("--recap", help="Optional per-file recap Markdown path (single-file mode)")
    ap.add_argument("--review", help="Optional review CSV path (single-file mode)")
    ap.add_argument("--pull-review", action="store_true",
                    help="Pull edits from --review before applying")
    ap.add_argument("--report", help="Write consolidated triage Markdown report (works with --batch and --dry-run)")
    ap.add_argument("--report-tsv", help="Write consolidated triage TSV table (works with --batch and --dry-run)")
    ap.add_argument("--applied-report", help="Write full per-file auto-applied edits Markdown recap for spot-checking")
    ap.add_argument("--per-file", action="store_true",
                    help="Also write one <CODE>.md recap per file alongside --report")
    ap.add_argument("--per-file-dir", help="Explicit directory for <CODE>.md per-file recaps")
    ap.add_argument("--sample", type=int, default=5,
                    help="Examples per auto-edit category in --report spot-check section (default: 5)")
    ap.add_argument("--workers", type=int, default=0,
                    help="Parallel worker processes for --batch (default: 0 = auto, 1 = sequential)")
    args = ap.parse_args()

    common = dict(
        mode=args.mode,
        module=args.module,
        refresh_pos=not args.no_refresh_positions,
        allow_unit_mismatch=args.allow_unit_mismatch,
        force_pos=args.force_pos,
        dry_run=args.dry_run,
    )

    if args.batch:
        pf_dir = args.per_file_dir
        if args.per_file and pf_dir is None:
            if not args.report:
                ap.error("--per-file requires --report or --per-file-dir")
            pf_dir = Path(args.report).parent
        _, failures = apply_batch(
            args.src,
            args.dst,
            report_path=args.report,
            report_tsv_path=args.report_tsv,
            applied_report_path=args.applied_report,
            per_file_dir=pf_dir,
            sample_n=args.sample,
            workers=args.workers,
            **common,
        )
        return 1 if failures else 0

    if not args.dst:
        ap.error("Provide <target_tsv> (or pass --batch)")

    try:
        res = apply_csv(
            args.src,
            args.dst,
            recap_path=args.recap,
            review_path=args.review,
            pull_review=args.pull_review,
            **common,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.applied_report:
        write_applied_report_md(
            [res], args.applied_report,
            title=f"Auto-Applied Edits Recap — {res.tsv_path.stem.removesuffix('.vert')}",
        )
        print(f"Applied recap written: {args.applied_report}")
    if args.report:
        write_report_md(
            [res],
            args.report,
            title=f"Patch Check Recap — {res.tsv_path.stem.removesuffix('.vert')}",
            sample_n=args.sample,
            applied_report_path=args.applied_report,
        )
        print(f"Report written: {args.report}")
    if args.report_tsv:
        write_report_tsv([res], args.report_tsv)
        print(f"TSV report written: {args.report_tsv}")

    action = "would update" if (args.dry_run and res.changed) else (
        "updated" if res.wrote else "unchanged"
    )
    print(
        f"{res.tsv_path}: {action} "
        f"(mod={res.changes}, del={res.drops}, agg={res.adds}, "
        f"pos_refresh={res.pos_refreshed}, pos_ann={res.pos_stats.get('annotated', 0)})"
    )
    for tu, msg in res.pos_warnings:
        print(f"  WARN unit {tu}: {msg}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
