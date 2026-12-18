#!/usr/bin/env python3
"""
realign_token_ids.py - Give the rows of a lemmatization CSV the token_id of the module TSV.

make_patch.py and wip2tsv.py pair CSV and TSV rows by token_id only. A CSV whose ids come
from an earlier numbering of the TSV would therefore write words (and leave per-token
annotations) on the wrong tokens. This script pairs the rows of each unit by their
content, in order:

  * a CSV row paired with a TSV token takes that token's token_id;
  * a CSV row with no TSV counterpart (a word added during lemmatization) gets a new id,
    numbered after the last one of the unit in the TSV;
  * syntactic-word rows (5-7a) follow their parent row.

Usage: python realign_token_ids.py CSV TSV [--write] [--report FILE]
"""
import argparse, csv, difflib, io, re, sys

SUB = re.compile(r"^(\d+-\d+)([A-Za-z])$")
_REF_FEAT_RE = re.compile(r"((?:Continues|CoCompletes)=)(\d+-\d+)")


def norm(s):
    return re.sub(r"[^\w']", "", (s or "").lower())


def similarity(c, t):
    """0..1: how likely CSV row `c` is TSV token `t`."""
    cs, ts = (c.get("span") or "").strip(), t["span"]
    if cs == ts:
        return 1.0
    cf, tf = norm(c.get("form")), norm(t["form"])
    if cf and cf == tf:
        return 0.9
    best = max(difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
               for a, b in ((cs.lower(), ts.lower()), (cf, tf)) if a or b) if (cs or cf) else 0.0
    return 0.85 * best


def _similarity_pre(cs, cs_low, cf, ts, ts_low, tf):
    """Same as ``similarity(c, t)`` using pre-normalized strings."""
    if cs == ts:
        return 1.0
    if cf and cf == tf:
        return 0.9
    if not (cs or cf):
        return 0.0
    best = max(
        difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
        for a, b in ((cs_low, ts_low), (cf, tf)) if a or b
    )
    return 0.85 * best


def align(rows, tokens):
    """Order-preserving alignment maximising total similarity: [(i_row|None, i_token|None)].
    A pair may have low similarity (a word rewritten, e.g. xxx -> transcribed): it still
    beats leaving both unpaired, since the score of a pair is never negative. A tiny bonus
    for an identical token_id breaks ties between identical repeated words."""
    n, m = len(rows), len(tokens)
    row_pre = [
        (cs := (r.get("span") or "").strip(), cs.lower(), norm(r.get("form")), r["token_id"])
        for r in rows
    ]
    tok_pre = [
        (ts := t["span"], ts.lower(), norm(t["form"]), t["token_id"])
        for t in tokens
    ]
    S = [[0.0] * (m + 1) for _ in range(n + 1)]
    B = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        if i:
            cs, cs_low, cf, ctid = row_pre[i - 1]
        for j in range(m + 1):
            if i == 0 and j == 0:
                continue
            best_score = -1.0
            best_move = None
            if i and j:
                ts, ts_low, tf, ttid = tok_pre[j - 1]
                sim = _similarity_pre(cs, cs_low, cf, ts, ts_low, tf)
                bonus = 0.001 if ctid == ttid else 0.0
                best_score = S[i - 1][j - 1] + sim + 0.05 + bonus
                best_move = "pair"
            if i and S[i - 1][j] > best_score:
                best_score = S[i - 1][j]
                best_move = "row"
            if j and S[i][j - 1] > best_score:
                best_score = S[i][j - 1]
                best_move = "token"
            S[i][j], B[i][j] = best_score, best_move
    out, i, j = [], n, m
    while i or j:
        move = B[i][j]
        if move == "pair":
            i, j = i - 1, j - 1; out.append((i, j))
        elif move == "row":
            i -= 1; out.append((i, None))
        else:
            j -= 1; out.append((None, j))
    return out[::-1]


def unit_of(row):
    tu = (row.get("tu_id") or "").strip()
    return tu if tu.isdigit() else (row.get("token_id") or "").split("-")[0]


def realign(csv_rows, tsv_rows, *, build_report: bool = True):
    """Return (new token_id for every CSV row, list of report entries)."""
    tokens = {}
    for t in tsv_rows:
        if t.get("type") != "syntactic":
            tokens.setdefault(t["tu_id"], []).append(t)
    ids = {(r["token_id"] or "").strip() for r in csv_rows}
    surface = {}
    for k, r in enumerate(csv_rows):
        sub = SUB.match((r["token_id"] or "").strip())
        if not (sub and sub[1] in ids):
            surface.setdefault(unit_of(r), []).append(k)
    new_id, report = {}, []
    for tu, ks in surface.items():
        toks = tokens.get(tu, [])
        # Fast path 1: identical token_ids and spans in order — diagonal pairing is
        # the strict global maximum of align(), so shifted is guaranteed False.
        if len(ks) == len(toks):
            exact = True
            seen_tids = set()
            for k, t in zip(ks, toks):
                r_raw = csv_rows[k]
                rtid = (r_raw.get("token_id") or "").strip()
                rspan = (r_raw.get("span") or "").strip()
                ttid = t["token_id"]
                if rtid != ttid or rspan != t["span"] or ttid in seen_tids:
                    exact = False
                    break
                seen_tids.add(ttid)
            if exact:
                for k, t in zip(ks, toks):
                    ttid = t["token_id"]
                    new_id[k] = ttid
                    if build_report:
                        report.append(("pair", tu, ttid, ttid, t["span"], t["span"], 1.0))
                continue

        rows = [{key: (v or "").strip() for key, v in csv_rows[k].items()} for k in ks]

        # Fast path 2: shifted can only be True if some CSV row shares its span with
        # a TSV token carrying a *different* token_id. When no such cross-ID match
        # exists in this unit, align() cannot produce shifted=True and its output
        # would be discarded anyway.
        tsv_ids_by_span: dict[str, set[str]] = {}
        for t in toks:
            tsv_ids_by_span.setdefault(t["span"], set()).add(t["token_id"])
        can_shift = any(
            (tids := tsv_ids_by_span.get(r["span"])) is not None
            and (len(tids) > 1 or r["token_id"] not in tids)
            for r in rows
        )

        if can_shift:
            pairs = align(rows, toks)
            # A unit is renumbered only with evidence that its numbering is off: an identical
            # word carrying another id. Otherwise the CSV ids are kept, with the choices made
            # during lemmatization (e.g. a merged word keeps the id of its first part).
            shifted = any(i is not None and j is not None and rows[i]["span"] == toks[j]["span"]
                          and rows[i]["token_id"] != toks[j]["token_id"] for i, j in pairs)
        else:
            pairs = []
            shifted = False

        if not shifted:
            if not build_report:
                for k, r in zip(ks, rows):
                    new_id[k] = r["token_id"]
                continue
            known = {t["token_id"]: t for t in toks}
            kept = {r["token_id"] for r in rows}
            for k, r in zip(ks, rows):
                new_id[k] = r["token_id"]
                if r["token_id"] in known:
                    t = known[r["token_id"]]
                    sim = similarity(r, t)
                    report.append(("pair", tu, r["token_id"], t["token_id"], r["span"], t["span"], round(sim, 2)))
                else:
                    report.append(("added", tu, r["token_id"], r["token_id"], r["span"], "", 0))
            report.extend(("dropped", tu, "", t["token_id"], "", t["span"], 0) for t in toks if t["token_id"] not in kept)
            continue
        used = [int(m[1]) for t in toks if (m := re.match(r"^\d+-(\d+)", t["token_id"]))]
        nxt = max(used, default=-1) + 1
        if build_report:
            report.append(("renumbered unit", tu, "", "", "", "", 0))
        for i, j in pairs:
            if i is not None and j is not None:
                new_id[ks[i]] = toks[j]["token_id"]
                if build_report:
                    sim = similarity(rows[i], toks[j])
                    report.append(("pair", tu, rows[i]["token_id"], toks[j]["token_id"], rows[i]["span"], toks[j]["span"], round(sim, 2)))
            elif i is not None:
                new_id[ks[i]] = f"{tu}-{nxt}"; nxt += 1
                if build_report:
                    report.append(("added", tu, rows[i]["token_id"], new_id[ks[i]], rows[i]["span"], "", 0))
            else:
                if build_report:
                    report.append(("dropped", tu, "", toks[j]["token_id"], "", toks[j]["span"], 0))
    # syntactic rows follow their parent
    parent = {(csv_rows[k]["token_id"] or "").strip(): v for k, v in new_id.items()}
    for k, r in enumerate(csv_rows):
        if k not in new_id:
            sub = SUB.match(r["token_id"].strip())
            new_id[k] = parent[sub[1]] + sub[2]
    values = list(new_id.values())
    assert len(values) == len(csv_rows)
    return [new_id[k] for k in range(len(csv_rows))], report


def read_table(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def rewrite_ids(path, new_ids, id_map=None):
    """Rewrite only the token_id (first column) of each record, byte-preserving the rest.

    When ``id_map`` (``{old_tid: new_tid}``) is given, any ``Continues=<old_tid>`` or
    ``CoCompletes=<old_tid>`` reference whose target changed is updated to ``<new_tid>``.
    """
    raw = open(path, "rb").read()
    text = raw.decode("utf-8")
    bom = text.startswith("﻿")
    text = text.lstrip("﻿")
    records, buf, quotes = [], "", 0
    for line in text.splitlines(keepends=True):
        buf += line; quotes += line.count('"')
        if quotes % 2 == 0:
            records.append(buf); buf, quotes = "", 0
    if buf:
        records.append(buf)
    data = [i for i, r in enumerate(records) if i and r.strip()]
    assert records[0].split(",")[0].strip('"') == "token_id" and len(data) == len(new_ids), path
    changed_map = {k: v for k, v in (id_map or {}).items() if k != v}
    for i, tid in zip(data, new_ids):
        first, rest = records[i].split(",", 1)
        if changed_map and ("Continues=" in rest or "CoCompletes=" in rest):
            rest = _REF_FEAT_RE.sub(
                lambda m: m.group(1) + changed_map.get(m.group(2), m.group(2)), rest
            )
        records[i] = tid + "," + rest
    open(path, "wb").write((("﻿" if bom else "") + "".join(records)).encode("utf-8"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv"); ap.add_argument("tsv"); ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    rows = read_table(a.csv)
    with open(a.tsv, newline="", encoding="utf-8") as f:
        tsv = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    new_ids, _ = realign(rows, tsv)
    id_map = {(r["token_id"] or "").strip(): n for r, n in zip(rows, new_ids)}
    changed = sum(r["token_id"].strip() != n for r, n in zip(rows, new_ids))
    print(f"{a.csv}: {changed} token_id change(s)")
    if a.write and changed:
        rewrite_ids(a.csv, new_ids, id_map=id_map)
