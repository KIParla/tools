#!/usr/bin/env python3
"""
unit_check.py - Check that the units of a lemmatization CSV are the units of the vert.tsv.

make_patch.py and wip2tsv.py pair rows by `token_id`, so a CSV whose units are numbered
differently (e.g. two simultaneous units in the opposite order) would write the text of
one speaker's unit over another's. Before anything is written, every unit present in both
files must have

  * one speaker, the same in both files (unknown speakers are ignored);
  * its own text: a unit that no longer resembles the tsv unit with the same id, but
    matches a nearby one, is reported as a probable swap;
  * the token_ids of the tsv: a unit with an identical word under another id is numbered
    differently, and per-token annotations would stay on the wrong words
    (realign_token_ids.py fixes the CSV).
"""

import difflib
import re

from realign_token_ids import realign

WINDOW = 20        # how far (in tu_id) to look for the unit a text really belongs to
OWN_MAX = 0.5      # below this the text does not resemble the unit with the same id
OTHER_MIN = 0.9    # above this it is taken to belong to the other unit
MIN_LENGTH = 8     # shorter texts ("sì", "mh") are too ambiguous to compare
SUBTOKEN = re.compile(r"\d+-\d+[a-z]+")
TOKEN_ID = re.compile(r"(\d+)-\d+[a-z]*")


def _units(rows) -> dict[int, list[dict]]:
    """tu_id -> orthographic rows. Syntactic words are skipped; a row without a numeric
    tu_id takes it from its token_id."""
    rows = list(rows)
    ids = {r.get("token_id") for r in rows}
    units: dict[int, list[dict]] = {}
    for row in rows:
        token_id = row.get("token_id") or ""
        if row.get("type") == "syntactic" or (
                SUBTOKEN.fullmatch(token_id) and token_id.rstrip(
                    "abcdefghijklmnopqrstuvwxyz") in ids):
            continue
        tu_id = (row.get("tu_id") or "").strip()
        if not tu_id.isdigit():
            match = TOKEN_ID.fullmatch(token_id)
            if not match:
                continue
            tu_id = match.group(1)
        units.setdefault(int(tu_id), []).append(row)
    return units


def _speakers(rows) -> set[str]:
    found = {(r.get("speaker") or "").strip() for r in rows}
    return {s for s in found if s.strip("?_")}


def _text(rows) -> str:
    return re.sub(r"[\W_]", "", "".join((r.get("form") or "") for r in rows).lower())


def _similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def check_units(csv_rows, tsv_rows) -> list[str]:
    """Return one message per unit that does not correspond (empty list: all good)."""
    csv_rows, tsv_rows = list(csv_rows), list(tsv_rows)
    csv_units, tsv_units = _units(csv_rows), _units(tsv_rows)
    tsv_text = {u: _text(rows) for u, rows in tsv_units.items()}
    problems = []
    for tu_id in sorted(csv_units.keys() & tsv_units.keys()):
        ours, theirs = _speakers(csv_units[tu_id]), _speakers(tsv_units[tu_id])
        if len(ours) > 1 or len(theirs) > 1:
            problems.append(f"unit {tu_id}: more than one speaker "
                            f"(csv {sorted(ours)}, tsv {sorted(theirs)})")
        elif ours and theirs and ours != theirs:
            problems.append(f"unit {tu_id}: speaker {min(ours)} in the csv, "
                            f"{min(theirs)} in the tsv")
        text = _text(csv_units[tu_id])
        if len(text) < MIN_LENGTH or text == tsv_text[tu_id] or _similarity(text, tsv_text[tu_id]) >= OWN_MAX:
            continue
        for other in range(tu_id - WINDOW, tu_id + WINDOW + 1):
            if other != tu_id and other in tsv_text and _similarity(text, tsv_text[other]) >= OTHER_MIN:
                problems.append(f"unit {tu_id}: its text matches tsv unit {other} (swapped units?)")
                break
    return problems + _renumbered(csv_rows, tsv_rows)


def _renumbered(csv_rows, tsv_rows) -> list[str]:
    """Units whose words carry other token_ids in the CSV than in the tsv."""
    rows = [r for r in csv_rows if r.get("token_id")]
    tokens = [r for r in tsv_rows if r.get("tu_id") and r.get("span") is not None]
    if not tokens or any(r.get("span") is None or r.get("form") is None for r in rows + tokens):
        return []
    new_ids, _ = realign(rows, tokens, build_report=False)
    units = sorted({new.split("-")[0] for row, new in zip(rows, new_ids)
                    if row["token_id"].strip() != new}, key=lambda u: (len(u), u))
    return [f"unit {u}: token_ids do not match the tsv (identical words under other ids; "
            "run realign_token_ids.py)" for u in units]
