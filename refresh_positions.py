#!/usr/bin/env python3
"""
refresh_positions.py - Recompute the position-based columns of the units whose
transcription was changed by a patch.

`prolongations`, `pace`, `guesses` and `overlaps` give character positions inside a word:
they follow from the `span` column, but make_patch.py does not recompute them when a span
changes. For every unit whose tokens differ (token_id, span or form) from a reference
version of the same file, this script computes the four columns from the spans of the
rows (the unit is not tokenised again). Positions refer to `form`: where a form was
corrected by hand and no longer matches the letters of the span, they are moved onto it
by aligning the two strings. Overlap numbers are kept from the reference; a bracket with
no counterpart there gets `?`. A column whose brackets are unbalanced in the unit is
reported and not written.

Usage: python refresh_positions.py --module KIP REFERENCE.vert.tsv FILE.vert.tsv [--write]
"""
from __future__ import annotations

import argparse
import collections
import csv
import difflib
import io
import re
import sys
import types

import config
import data
import dataflags as df
import serialize
from jefferson_feats import has_space_after_no
from normalize import extract_pace_spans
from textutil import ENCODING_READ

COLUMNS = ("prolongations", "pace", "guesses", "overlaps")
_OVERLAP = re.compile(r"(\d+)-(\d+)\((\d+|\?)\)|X\((\d+|\?)\)")


def read_units(text):
    units = collections.OrderedDict()
    for r in csv.DictReader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE):
        if r["type"] != "syntactic":
            units.setdefault(r["tu_id"], []).append(r)
    return units


def overlap_numbers(rows):
    """The overlap numbers of a unit, in order of appearance."""
    found = []
    for r in rows:
        for m in _OVERLAP.finditer(r["overlaps"] or ""):
            number = m[3] or m[4]
            if number not in found:
                found.append(number)
    return found


# anonymisation placeholders: their square brackets are not overlap brackets
_PLACEHOLDER = re.compile(r"\[([A-Z]+(?:_[A-Z]+)+)\]")
_MARKER = re.compile(r"^#_? ")
_NOT_LETTERS = ":.,?[]()<>°"


def build_unit(rows, cfg):
    """A TranscriptionUnit whose tokens are the rows themselves.

    Nothing is re-normalised or re-tokenised: each token covers exactly its row's span.
    """
    spans = [_PLACEHOLDER.sub(r"{\1}", r["span"]) for r in rows]
    text, tokens = "", []
    for i, r in enumerate(rows):
        span = spans[i].strip("=")
        marker = _MARKER.match(span)
        if marker:
            span = span[marker.end():]
        tok = types.SimpleNamespace(
            span=(len(text), len(text) + len(span)), orig_text=span, marker_prefix="", form=r["form"],
            token_type=_token_type(r), guesses={}, overlaps={}, slow_pace={}, fast_pace={},
            low_volume={}, volume=None, reduced=False, set_position=lambda position: None)
        tokens.append(tok)
        text += span
        if i < len(rows) - 1:
            text += "" if has_space_after_no(r) else " "
    unit = data.TranscriptionUnit(tu_id=0, speaker=rows[0]["speaker"], start=1.0, end=2.0,
                                  duration=1.0, annotation="x", parent_tu_id=None, cfg=cfg)
    unit.annotation, unit.tokens = text, tokens
    found = lambda pattern, s: [(m.start(), m.end()) for m in re.finditer(pattern, s)]
    unit.slow_pace_spans, unit.fast_pace_spans = extract_pace_spans(text)
    unit.low_volume_spans = found(r"°[^°]+°", text)
    unit.high_volume_spans = []
    unit.overlapping_spans = found(r"\[[^\[\]]+\]", text)
    unit.guessing_spans, unit.reduction_spans = [], []
    for start, end in found(r"\([^()]+\)", data._mask_non_guess_parens(text)):
        reduction = data._is_reduction_candidate_span(text, start, end)
        (unit.reduction_spans if reduction else unit.guessing_spans).append((start, end))
    return unit


def _token_type(row):
    if row["form"] == "(.)":
        return df.tokentype.shortpause
    if row["form"].startswith("(("):
        return df.tokentype.nonverbalbehavior
    return df.tokentype.linguistic


def span_letters(orig_text):
    """The characters of a span that positions are counted on (see add_token_features)."""
    return "".join(c for c in orig_text if c not in _NOT_LETTERS)


def prolongations(orig_text):
    """{position: number of colons}; apostrophes, dashes and tildes are not counted."""
    found, position, last = {}, 0, None
    for m in re.finditer(r":+|.", orig_text):
        if m[0][0] == ":":
            if last is not None:
                found[last] = found.get(last, 0) + len(m[0])
        elif m[0] not in _NOT_LETTERS and m[0] not in "'-~#$*{}":
            last, position = position, position + 1
    return found


def _aligner(source, target):
    """Map a (start, end) range over `source` to the same stretch of `target`."""
    source, target = source.lower(), target.lower()
    blocks = difflib.SequenceMatcher(None, source, target, autojunk=False).get_opcodes()

    def boundary(p, is_end):
        if p <= 0:
            return 0
        if p >= len(source):
            return len(target)
        for tag, i1, i2, j1, j2 in blocks:
            if (i1 < p <= i2) if is_end else (i1 <= p < i2):
                if tag == "equal":
                    return j1 + p - i1
                return j2 if is_end else j1
        return min(p, len(target))

    def move(start, end):
        if source == target:
            return start, end
        a, b = boundary(start, False), boundary(end, True)
        if b <= a:                    # the stretch has no counterpart: keep one character
            a = min(a, max(len(target) - 1, 0))
            b = a + 1
        return a, b
    return move


def _character_mover(source, target):
    """Map one character of `source` (a prolonged sound) to the same character of `target`."""
    source, target = source.lower(), target.lower()
    blocks = difflib.SequenceMatcher(None, source, target, autojunk=False).get_opcodes()

    def move(p):
        for tag, i1, i2, j1, j2 in blocks:
            if i1 <= p < i2:
                q = j1 + p - i1 if tag == "equal" else min(j1 + p - i1, max(j2 - 1, j1))
                return max(0, min(q, len(target) - 1))
        return max(0, min(p, len(target) - 1))
    return move


def _form_aligners(row, tok):
    """(for pace/guesses/overlaps, for prolongations): from span positions to form positions."""
    form = row["form"]
    if form == "_" or form.startswith(("[", "((")) or form == "(.)":
        return (lambda a, b: (a, b)), (lambda p: p)
    letters = span_letters(tok.orig_text)
    plain = lambda s: "".join(c for c in s if c not in "'-~#$*{}")
    # Joined interrupted head (e.g. span "aromati~", form "aromatizzata", or
    # manually corrected self-repair span "strad~", form "strategia") or
    # cross-speaker co-completion (e.g. span "[~stesa].", form "estesa"): positions
    # were computed on the token's own span rather than the full reconstructed word,
    # so keep them anchored to the span.
    if (letters.endswith("~") and not form.endswith("~")) or (letters.startswith("~") and not form.startswith("~")):
        return (lambda a, b: (a, b)), (lambda p: p)
    return _aligner(letters, form), _character_mover(plain(letters), plain(form))


def match_overlaps(rows, reference_rows, unit, cfg):
    """Give each overlap bracket of the unit the number it has in the reference.

    Brackets are paired through an alignment of the two versions of the unit text.
    A bracket with no counterpart gets `?`.
    """
    old = build_unit(reference_rows, cfg)
    numbers = overlap_numbers(reference_rows)
    spans = unit.overlapping_spans
    if len(spans) == len(numbers):
        return dict(zip(spans, numbers)), []
    problems = [f"{len(spans)} overlap bracket(s), {len(numbers)} overlap number(s) in the reference"]
    old_spans = old.overlapping_spans
    if len(old_spans) != len(numbers):
        return {span: "?" for span in spans}, problems
    move = _aligner(old.annotation, unit.annotation)
    candidates = []
    for k, (a, b) in enumerate(old_spans):
        a2, b2 = move(a, b)
        for n, (c, d) in enumerate(spans):
            shared = min(b2, d) - max(a2, c)
            if shared > 0:
                candidates.append((shared / (max(b2, d) - min(a2, c)), k, n))
    matched, used = {}, set()
    for _, k, n in sorted(candidates, reverse=True):
        if n not in matched and k not in used:
            matched[n] = numbers[k]
            used.add(k)
    return {span: matched.get(n, "?") for n, span in enumerate(spans)}, problems


def recompute(rows, reference_rows, cfg):
    """({token index: {column: value}}, [problems]) for one unit."""
    unit = build_unit(rows, cfg)
    problems, columns = [], list(COLUMNS)
    # a column whose brackets are not closed would be emptied: leave it as it is
    plain = re.sub(r"\(\([^()]*\)\)|\(\.\)", "", unit.annotation)
    for column, opening, closing in (("overlaps", "[", "]"), ("guesses", "(", ")"), ("pace", "<", ">")):
        if plain.count(opening) != plain.count(closing):
            columns.remove(column)
            problems.append(f"unbalanced {opening}{closing}: {column} not recomputed")
    unit.overlapping_matches = {}
    if "overlaps" in columns:
        matches, found = match_overlaps(rows, reference_rows, unit, cfg)
        unit.overlapping_matches = {span: int(n) if n.isdigit() else n for span, n in matches.items()}
        problems.extend(found)
    unit.add_token_features()
    values = {}
    for i, (row, tok) in enumerate(zip(rows, unit.tokens)):
        move, move_prolongation = _form_aligners(row, tok)
        for feature in ("slow_pace", "fast_pace", "guesses", "overlaps"):
            spans = getattr(tok, feature)
            for key, value in spans.items():
                if value != "X":
                    spans[key] = move(*value)
        found = {}
        if _token_type(row) == df.tokentype.linguistic:
            for position, length in prolongations(tok.orig_text).items():
                position = move_prolongation(position)
                found[position] = found.get(position, 0) + length
        tok.prolongations = found
        new = {"prolongations": serialize._prolongations(tok), "pace": serialize._pace(tok),
               "guesses": serialize._span_field(tok.guesses),
               "overlaps": serialize._span_field(tok.overlaps)}
        values[i] = {c: new[c] for c in columns}
    return values, problems


def refresh(reference: str, text: str, cfg: dict):
    """(new text, [(tu_id, token_id, column, old, new)], [(tu_id, problem)])."""
    before, after = read_units(reference), read_units(text)
    updates, changes, problems = {}, [], []
    key = lambda rows: [(r["token_id"], r["span"], r["form"]) for r in rows]
    for tu, rows in after.items():
        if tu not in before or key(rows) == key(before[tu]):
            continue
        values, found = recompute(rows, before[tu], cfg)
        problems.extend((tu, p) for p in found)
        for i, new in values.items():
            for column, value in new.items():
                if rows[i][column] != value:
                    changes.append((tu, rows[i]["token_id"], column, rows[i][column], value))
                    updates.setdefault(rows[i]["token_id"], {})[column] = value
    lines = text.split("\n")
    header = lines[0].rstrip("\r").split("\t")
    for n, line in enumerate(lines[1:], 1):
        end = "\r" if line.endswith("\r") else ""
        cells = line.rstrip("\r").split("\t")
        if cells[0] in updates:
            for column, value in updates[cells[0]].items():
                cells[header.index(column)] = value
            lines[n] = "\t".join(cells) + end
    return "\n".join(lines), changes, problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reference"); ap.add_argument("tsv")
    ap.add_argument("--module", required=True); ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    read = lambda p: open(p, encoding=ENCODING_READ, newline="").read()
    text, changes, problems = refresh(read(a.reference), read(a.tsv), config.load_config(a.module))
    for tu, token, column, old, new in changes:
        print(f"{token}\t{column}\t{old} -> {new}")
    for tu, problem in problems:
        print(f"unit {tu}: {problem}", file=sys.stderr)
    if a.write and changes:
        open(a.tsv, "w", encoding="utf-8", newline="").write(text)


if __name__ == "__main__":
    main()
