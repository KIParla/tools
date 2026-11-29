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
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import config as config_mod
import make_patch as mp
import refresh_positions as rp
import unit_check
import wip2tsv


@dataclass
class ApplyResult:
    tsv_path: Path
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


def _infer_module(tsv_path: Path, explicit: str | None) -> dict:
    candidates = [explicit] if explicit else []
    resolved = tsv_path.resolve()
    if len(resolved.parts) >= 3:
        candidates.append(resolved.parent.parent.name.replace("-", ""))
    for name in candidates:
        if not name:
            continue
        try:
            return config_mod.load_config(name)
        except FileNotFoundError:
            pass
    return config_mod.load_config(None)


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
    result = ApplyResult(tsv_path=tsv_p, mode=mode)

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

    return result


def apply_batch(
    wip_dir: str | Path,
    target_root: str | Path | None = None,
    **kwargs,
) -> tuple[list[ApplyResult], int]:
    """Run ``apply_csv`` on every ``*.csv`` in ``wip_dir``. Return ``(results, failures)``."""
    wip_p = Path(wip_dir)
    csv_paths = sorted(wip_p.glob("*.csv"))
    if not csv_paths:
        raise ValueError(f"No CSV files found in `{wip_p}`")

    results: list[ApplyResult] = []
    failures = 0
    for csv_p in csv_paths:
        try:
            tsv_p = mp.infer_tsv_path(csv_p, source_root=target_root)
            if not tsv_p.exists():
                raise FileNotFoundError(f"Missing TSV: {tsv_p}")
            res = apply_csv(csv_p, tsv_p, **kwargs)
            results.append(res)
            status = "dry-run change" if (res.changed and kwargs.get("dry_run")) else (
                "updated" if res.wrote else "unchanged"
            )
            ann = res.pos_stats.get("annotated", 0)
            print(
                f"{tsv_p.name}: {status} "
                f"(mod={res.changes}, del={res.drops}, agg={res.adds}, "
                f"pos_refresh={res.pos_refreshed}, pos_ann={ann})"
            )
            for tu, msg in res.pos_warnings:
                print(f"  WARN {tsv_p.name} unit {tu}: {msg}", file=sys.stderr)
        except Exception as exc:
            failures += 1
            print(f"ERROR {csv_p.name}: {exc}", file=sys.stderr)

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
    ap.add_argument("--recap", help="Optional recap Markdown output path (single-file mode)")
    ap.add_argument("--review", help="Optional review CSV path (single-file mode)")
    ap.add_argument("--pull-review", action="store_true",
                    help="Pull edits from --review before applying")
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
        _, failures = apply_batch(args.src, args.dst, **common)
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
