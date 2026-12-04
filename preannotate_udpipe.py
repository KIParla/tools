#!/usr/bin/env python3
"""
preannotate_udpipe.py — Pre-annotate KIParla module .vert.tsv files with UDPipe 2
into the 11-column lemmatization-project CSV schema.

Usage:
    python preannotate_udpipe.py [--modules KIP KIPasti ...] [--only CODE ...]
                                 [--model italian-isdt-ud-2.17-251125]
                                 [--workers 4] [--overwrite]

By default, processes every conversation in ../moduli/<MODULE>/tsv/*.vert.tsv
that does NOT already have a file in ../lemmatization-project/wip/<MODULE>/<CODE>.csv,
writing ../lemmatization-project/source/<MODULE>/<CODE>.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import string
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

API_URL = "https://lindat.mff.cuni.cz/services/udpipe/api/process"
DEFAULT_MODEL = "italian-isdt-ud-2.17-251125"
DEFAULT_MODULES = [
    "KIP",
    "KIPasti",
    "ParlaBO",
    "ParlaTO",
    "ParlaBZ",
    "Stra-ParlaBO",
    "Stra-ParlaTO",
]
CSV_HEADER = [
    "token_id",
    "speaker",
    "tu_id",
    "span",
    "form",
    "lemma",
    "upos",
    "meta_label",
    "code_variation",
    "jefferson_feats",
    "space_after",
]
CSV_OWNED_CODE_VAR_KEYS = ("Language", "Dialect", "ItalianLemma")
SUB_LETTERS = string.ascii_lowercase


def _parse_feats(raw: str) -> dict[str, str]:
    out: dict[str, str] = {}
    if not raw or raw == "_":
        return out
    for part in raw.split("|"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _format_feats(d: dict[str, str]) -> str:
    return "|".join(f"{k}={v}" for k, v in d.items()) if d else "_"


def _split_transcription_feats(raw: str) -> tuple[str, str]:
    """Return (meta_label, jefferson_feats) from a v2 TSV transcription_feats cell."""
    feats = _parse_feats(raw)
    norm = feats.pop("NormForm", None)
    meta = f"NormForm={norm}" if norm else "_"
    return meta, _format_feats(feats)


def _owned_code_variation(raw: str) -> str:
    feats = _parse_feats(raw)
    kept = {k: feats[k] for k in CSV_OWNED_CODE_VAR_KEYS if k in feats}
    return _format_feats(kept)


def _is_udpipe_target(row: dict[str, str]) -> bool:
    if row.get("type") != "linguistic":
        return False
    form = (row.get("form") or "").strip()
    if not form or form == "_" or "~" in form:
        return False
    return True


def _fixed_annotation(row: dict[str, str]) -> tuple[str, str]:
    rtype = row.get("type", "")
    if rtype == "shortpause":
        return "PAUSE", "NVB"
    if rtype == "nonverbalbehavior":
        return "NVB", "NVB"
    return "x", "X"


def _call_udpipe(lines: list[str], model: str, retries: int = 5) -> str:
    payload = urllib.parse.urlencode({
        "model": model,
        "tokenizer": "presegmented",
        "tagger": "",
        "data": "\n".join(lines) + "\n",
    }).encode("utf-8")
    req = urllib.request.Request(API_URL, data=payload)
    delay = 1.5
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return body["result"]
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
            if attempt == retries - 1:
                raise RuntimeError(f"UDPipe API failed after {retries} attempts: {exc}") from exc
            time.sleep(delay)
            delay = min(delay * 2.0, 20.0)
    raise AssertionError("unreachable")


def _parse_conllu_sentences(conllu: str) -> list[list[dict]]:
    """Parse CoNLL-U into sentences of surface units.

    Each surface unit is a dict:
        {"form": str, "mwt": bool, "children": [{"form", "lemma", "upos"}, ...]}
    """
    sentences: list[list[dict]] = []
    cur_lines: list[list[str]] = []

    def flush():
        if not cur_lines:
            return
        units: list[dict] = []
        i = 0
        while i < len(cur_lines):
            cols = cur_lines[i]
            tid = cols[0]
            if "-" in tid:
                start_s, end_s = tid.split("-", 1)
                count = int(end_s) - int(start_s) + 1
                mwt_form = cols[1]
                children = []
                for k in range(1, count + 1):
                    if i + k < len(cur_lines):
                        c = cur_lines[i + k]
                        children.append({"form": c[1], "lemma": c[2], "upos": c[3]})
                units.append({"form": mwt_form, "mwt": True, "children": children})
                i += 1 + count
            elif "." in tid:
                i += 1
            else:
                units.append({
                    "form": cols[1],
                    "mwt": False,
                    "children": [{"form": cols[1], "lemma": cols[2], "upos": cols[3]}],
                })
                i += 1
        sentences.append(units)
        cur_lines.clear()

    for raw in conllu.splitlines():
        if not raw.strip():
            flush()
        elif raw.startswith("#"):
            continue
        else:
            cols = raw.split("\t")
            if len(cols) >= 4:
                cur_lines.append(cols)
    flush()
    return sentences


def _tag_sentences(sent_lines: list[str], model: str, chunk_size: int = 120) -> list[list[dict]]:
    """Tag pre-segmented sentences (1 sentence per line), preserving exact 1-to-1 mapping."""
    all_units: list[list[dict]] = []

    def process_batch(batch: list[str]) -> list[list[dict]]:
        conllu = _call_udpipe(batch, model)
        parsed = _parse_conllu_sentences(conllu)
        if len(parsed) == len(batch):
            return parsed
        if len(batch) == 1:
            merged: list[dict] = []
            for s in parsed:
                merged.extend(s)
            return [merged]
        mid = len(batch) // 2
        return process_batch(batch[:mid]) + process_batch(batch[mid:])

    for start in range(0, len(sent_lines), chunk_size):
        batch = sent_lines[start : start + chunk_size]
        all_units.extend(process_batch(batch))
    return all_units


def _align_tu_tokens(
    sent_forms: list[str], units: list[dict]
) -> list[tuple[str, str, list[dict]]]:
    """Align UDPipe surface units back onto the exact TSV token forms.

    Returns a list of ``(lemma, upos, subtokens)`` with the same length as ``sent_forms``.
    ``subtokens`` is non-empty only when the token corresponds to a multiword token.
    """
    results: list[tuple[str, str, list[dict]]] = []
    u_idx = 0
    n_u = len(units)

    for form in sent_forms:
        target = "".join(form.split())
        if u_idx >= n_u:
            results.append((form.lower(), "X", []))
            continue

        # Fast exact match on next surface unit
        if "".join(units[u_idx]["form"].split()) == target:
            u = units[u_idx]
            u_idx += 1
            if u["mwt"] and len(u["children"]) > 1:
                lemma = "+".join(c["lemma"] for c in u["children"])
                upos = "+".join(c["upos"] for c in u["children"])
                results.append((lemma, upos, u["children"]))
            else:
                c = u["children"][0]
                results.append((c["lemma"], c["upos"], []))
            continue

        # Accumulate multiple UDPipe surface units if UDPipe split a single TSV token
        # (e.g. "ex-broker" -> ["ex", "-", "broker"])
        acc = ""
        consumed: list[dict] = []
        j = u_idx
        while j < n_u and len(acc) < len(target):
            acc += "".join(units[j]["form"].split())
            consumed.append(units[j])
            j += 1

        if acc == target and consumed:
            u_idx = j
            all_children = [c for u in consumed for c in u["children"]]
            # Prefer non-punctuation lexical token for hyphenated/punct-split forms
            lexical = [c for c in all_children if c["upos"] != "PUNCT"]
            if len(consumed) == 1 and consumed[0]["mwt"] and len(all_children) > 1:
                lemma = "+".join(c["lemma"] for c in all_children)
                upos = "+".join(c["upos"] for c in all_children)
                results.append((lemma, upos, all_children))
            elif len(lexical) == 1:
                results.append((lexical[0]["lemma"], lexical[0]["upos"], []))
            elif lexical:
                # e.g. ex-broker -> keep surface form lowercase as lemma, last content UPOS
                results.append((form.lower(), lexical[-1]["upos"], []))
            else:
                results.append((form.lower(), all_children[0]["upos"], []))
            continue

        # Fallback: single unit mismatched (e.g., Unicode normalization difference)
        u = units[u_idx]
        u_idx += 1
        c = u["children"][0]
        results.append((c["lemma"], c["upos"], []))

    return results


def preannotate_file(tsv_path: Path, out_csv: Path, model: str) -> tuple[int, int]:
    """Pre-annotate one module .vert.tsv into a 11-column CSV. Returns (tokens, mwts)."""
    with tsv_path.open("r", encoding="utf-8-sig", newline="") as f:
        tsv_rows = [r for r in csv.DictReader(f, delimiter="\t") if r.get("type") != "syntactic"]

    # Group rows by TU preserving original order
    tu_order: list[str] = []
    tu_rows: dict[str, list[dict[str, str]]] = {}
    for r in tsv_rows:
        tu = r.get("tu_id", "")
        if tu not in tu_rows:
            tu_order.append(tu)
            tu_rows[tu] = []
        tu_rows[tu].append(r)

    # Collect sentences to send to UDPipe (only TUs with at least one target linguistic token)
    sent_tus: list[str] = []
    sent_forms_by_tu: dict[str, list[str]] = {}
    sent_lines: list[str] = []
    for tu in tu_order:
        forms = [
            (r["form"].strip().replace(" ", "_"))
            for r in tu_rows[tu]
            if _is_udpipe_target(r)
        ]
        if forms:
            sent_tus.append(tu)
            sent_forms_by_tu[tu] = forms
            sent_lines.append(" ".join(forms))

    tagged = _tag_sentences(sent_lines, model) if sent_lines else []
    aligned_by_tu: dict[str, list[tuple[str, str, list[dict]]]] = {}
    for tu, units in zip(sent_tus, tagged):
        aligned_by_tu[tu] = _align_tu_tokens(sent_forms_by_tu[tu], units)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    n_tok = 0
    n_mwt = 0
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(CSV_HEADER)
        for tu in tu_order:
            ann_iter = iter(aligned_by_tu.get(tu, []))
            for r in tu_rows[tu]:
                tid = (r.get("token_id") or "").strip()
                speaker = (r.get("speaker") or "_").strip()
                span = (r.get("span") or "_").strip()
                form = (r.get("form") or "_").strip()
                meta, jf = _split_transcription_feats(r.get("transcription_feats", "_"))
                code_var = _owned_code_variation(r.get("code_variation", "_"))
                space_after = (r.get("space_after") or "_").strip() or "_"

                if _is_udpipe_target(r):
                    lemma, upos, subs = next(ann_iter)
                else:
                    lemma, upos = _fixed_annotation(r)
                    subs = []

                writer.writerow([
                    tid, speaker, tu, span, form, lemma, upos,
                    meta, code_var, jf, space_after,
                ])
                n_tok += 1

                if subs and len(subs) <= len(SUB_LETTERS):
                    n_mwt += 1
                    for idx, sub in enumerate(subs):
                        writer.writerow([
                            f"{tid}{SUB_LETTERS[idx]}",
                            "_", "_", "_",
                            sub["form"], sub["lemma"], sub["upos"],
                            "_", "_", "_", "_",
                        ])

    return n_tok, n_mwt


def main() -> int:
    kiparla_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modules", nargs="+", default=DEFAULT_MODULES, help="Modules to process")
    ap.add_argument("--only", nargs="+", help="Process only these conversation codes")
    ap.add_argument("--moduli-dir", type=Path, default=kiparla_root / "moduli")
    ap.add_argument("--wip-dir", type=Path, default=kiparla_root / "lemmatization-project" / "wip")
    ap.add_argument("--out-dir", type=Path, default=kiparla_root / "lemmatization-project" / "source")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--workers", type=int, default=4, help="Concurrent HTTP workers (default: 4)")
    ap.add_argument("--overwrite", action="store_true", help="Re-generate even if output CSV exists")
    args = ap.parse_args()

    only_set = set(args.only) if args.only else None
    jobs: list[tuple[str, str, Path, Path]] = []
    for mod in args.modules:
        tsv_dir = args.moduli_dir / mod / "tsv"
        if not tsv_dir.is_dir():
            print(f"WARN: missing {tsv_dir}", file=sys.stderr)
            continue
        wip_mod = args.wip_dir / mod
        wip_codes = {p.stem for p in wip_mod.glob("*.csv")} if wip_mod.is_dir() else set()
        for tsv_p in sorted(tsv_dir.glob("*.vert.tsv")):
            code = tsv_p.name.removesuffix(".vert.tsv")
            if code in wip_codes:
                continue
            if only_set and code not in only_set:
                continue
            out_p = args.out_dir / mod / f"{code}.csv"
            if out_p.exists() and not args.overwrite:
                continue
            jobs.append((mod, code, tsv_p, out_p))

    if not jobs:
        print("Nothing to generate.")
        return 0

    print(f"Pre-annotating {len(jobs)} files with UDPipe 2 ({args.model}), workers={args.workers}...", flush=True)
    done = 0
    failures = []
    t0 = time.perf_counter()

    def _run(job):
        mod, code, tsv_p, out_p = job
        n_tok, n_mwt = preannotate_file(tsv_p, out_p, args.model)
        return mod, code, n_tok, n_mwt

    if args.workers <= 1 or len(jobs) == 1:
        for job in jobs:
            try:
                mod, code, n_tok, n_mwt = _run(job)
                done += 1
                print(f"[{done}/{len(jobs)}] {mod}/{code}.csv ({n_tok} tok, {n_mwt} mwt)", flush=True)
            except Exception as exc:
                failures.append((job[0], job[1], str(exc)))
                print(f"ERROR {job[0]}/{job[1]}: {exc}", file=sys.stderr, flush=True)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(_run, job): job for job in jobs}
            for fut in as_completed(futs):
                job = futs[fut]
                try:
                    mod, code, n_tok, n_mwt = fut.result()
                    done += 1
                    if done % 20 == 0 or done == len(jobs) or len(jobs) <= 10:
                        elapsed = time.perf_counter() - t0
                        print(f"[{done}/{len(jobs)}] {mod}/{code}.csv ({n_tok} tok, {n_mwt} mwt) [{elapsed:.1f}s]", flush=True)
                except Exception as exc:
                    failures.append((job[0], job[1], str(exc)))
                    print(f"ERROR {job[0]}/{job[1]}: {exc}", file=sys.stderr, flush=True)

    elapsed = time.perf_counter() - t0
    print(f"Completed: {done}/{len(jobs)} succeeded, {len(failures)} failures in {elapsed:.1f}s", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
