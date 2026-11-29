#!/usr/bin/env python3
"""
linear2html.py – Convert KIParla linearized transcripts to a styled HTML page.

Produces a single self-contained HTML file with both orthographic and enriched
transcriptions embedded. Conversation metadata and participant table are always
visible; toggle buttons switch between transcript views and show/hide timings.

Usage:
    python3 tools/linear2html.py \\
        --orthographic  ParlaTO/linear-orthographic/PTA005.txt \\
        --enriched     ParlaTO/linear-enriched/PTA005.txt \\
        --tsv           ParlaTO/tsv/PTA005.vert.tsv \\
        --conversations ParlaTO/metadata/conversations.tsv \\
        --participants  ParlaTO/metadata/participants.tsv \\
        --output        NoSketchEngine/html/PTA005.html

Or write directly to the KIParla artifacts layout:
    python3 tools/linear2html.py \\
        --orthographic  ParlaTO/linear-orthographic/PTA005.txt \\
        --enriched     ParlaTO/linear-enriched/PTA005.txt \\
        --tsv           ParlaTO/tsv/PTA005.vert.tsv \\
        --conversations ParlaTO/metadata/conversations.tsv \\
        --participants  ParlaTO/metadata/participants.tsv \\
        --artifacts-root KIParla-artifacts \\
        --module        ParlaTO

With a translation layer (e.g. Straparlando modules):
    python3 tools/linear2html.py \\
        --orthographic  Stra-ParlaTO/linear-orthographic/STCA001.txt \\
        --enriched     Stra-ParlaTO/linear-enriched/STCA001.txt \\
        --tsv           Stra-ParlaTO/tsv/STCA001.vert.tsv \\
        --conversations Stra-ParlaTO/metadata/conversations.tsv \\
        --participants  Stra-ParlaTO/metadata/participants.tsv \\
        --translations  Stra-ParlaTO/translations/STCA001.translations.json \\
        --artifacts-root KIParla-artifacts \\
        --module        Stra-ParlaTO

The conversation code is inferred from the input filename stem.
Either --orthographic or --enriched (or both) must be supplied.
--tsv is optional; when supplied, per-turn begin/end times are embedded
and can be toggled on/off in the page.
--translations is optional and requires --tsv (translations are matched
to turns via the real tu_id from the .vert.tsv, not the transcript's
positional order). Accepts a <name>.translations.json or .tsv file
(see tools/serialize.py TRANSLATIONS_FIELDNAMES); each row's
parent_tu_id links it to the turn it translates. Rendered as a
per-turn translation line, hidden by default and toggled on screen.
"""

import argparse
import csv
import html
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from jefferson_feats import has_prosodic_link, has_space_after_no
from variety import OrthographicMarkers, iter_vert_rows


# ── colour palette assigned round-robin to speakers ───────────────────────────
# Muted multi-hue set, chosen to sit next to the kiparla.it brand red
# (#dd3333) without competing with it — no reds/oranges here, those are
# reserved for interactive UI accents. Applied via the .spk-N CSS classes
# (see CSS below), never as inline style.
SPEAKER_COLOURS = [
    "#3a6b8a", "#4f7a3a", "#7a4f8a", "#2f8a78", "#8a7a2f",
    "#4f4f8a", "#2f6b4f", "#8a4f6b", "#4f7a8a", "#6b5a3a",
]


def is_unknown_speaker(spk):
    """True for placeholder speaker codes like '?', '??', '???'."""
    spk = (spk or "").strip()
    return bool(spk) and set(spk) == {"?"}


# Same license across every KIParla module (confirmed against each module's
# own LICENSE file) — one constant shared by the HTML footer and the PDF
# metadata table rather than hardcoded twice.
LICENSE_LABEL = "CC BY-NC-SA 4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by-nc-sa/4.0/"

# ── Italian labels for metadata fields ────────────────────────────────────────
TYPE_LABELS = {
    "office-hours":             "ricevimento",
    "free-conversation":        "conversazione libera",
    "exam":                     "esame",
    "lecture":                  "lezione",
    "semistructured-interview": "intervista semistrutturata",
}
# compact forms of the ISTAT category names; level 0 is a KIParla addition
OCCUPATION_LABELS = {
    "0-Students": "studenti",
    "0-Retired": "pensionati",
    "0-Unemployed": "disoccupati",
    "1-Managers": "imprenditori-dirigenti",
    "2-Professionals": "professioni-intellettuali",
    "3-Technicians": "professioni-tecniche",
    "4-Clerical-Workers": "professioni-esecutive",
    "5-Service-Workers": "commercio-servizi",
    "6-Craft-Workers": "artigianato-agricoltura",
    "7-Plant-Operators": "operai",
    "8-Elementary": "professioni-non-qualificate",
    "9-Armed-Forces": "forze-armate",
}
STUDY_LABELS = {
    "primary-school": "licenza-elementare",
    "middle-school": "licenza-media",
    "liceo-diploma": "diploma-liceale",
    "technical-vocational-diploma": "diploma-tecnico-professionale",
    "university-degree-ongoing": "laurea-in-corso",
    "university-degree": "laurea",
    "phd": "dottorato-di-ricerca",
    "foreign-diploma": "titolo-estero",
}


def tr(value, mapping):
    return mapping.get(value, value)


# ── participant table columns ─────────────────────────────────────────────────
# Column sets differ across modules (see csvw/participants-schema.json), so the
# table follows the header of each module's participants.tsv. A column with no
# label here is still shown, under its own name.
PARTICIPANT_LABELS = {
    "occupation":           "Occupazione",
    "gender":               "Genere",
    "birth-region":         "Regione di nascita",
    "school-region":        "Regione di scolarizzazione",
    "age-range":            "Età",
    "study-level":          "Titolo di studio",
    "L1":                   "L1",
    "mothertongue":         "Lingua madre",
    "age-of-arrival-italy": "Età di arrivo in Italia",
    "years-in-italy":       "Anni in Italia",
}
PARTICIPANT_VALUE_LABELS = {
    "occupation":  OCCUPATION_LABELS,
    "study-level": STUDY_LABELS,
}
# "code" is always the first column; "conversations" is bookkeeping, not a
# property of the speaker.
PARTICIPANT_HIDDEN_COLUMNS = {"code", "conversations"}


def participant_table(participants_map, speaker_order):
    """Return (headers, rows) for the speakers; each row starts with the code."""
    columns = [
        col for col in next(iter(participants_map.values()), {})
        if col and col not in PARTICIPANT_HIDDEN_COLUMNS
    ]
    headers = ["Codice"] + [PARTICIPANT_LABELS.get(col, col) for col in columns]
    rows = []
    for spk in speaker_order:
        p = participants_map.get(spk, {})
        rows.append([spk] + [
            tr(p.get(col) or "", PARTICIPANT_VALUE_LABELS.get(col, {}))
            for col in columns
        ])
    return headers, rows


# ── loaders ───────────────────────────────────────────────────────────────────

def load_tsv(path):
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {row["code"]: row for row in csv.DictReader(f, delimiter="\t")}


def infer_module_name(conversations_path):
    path = Path(conversations_path).resolve()
    if path.parent.name == "metadata":
        return path.parent.parent.name
    return path.parent.name


def load_turns(path):
    turns = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if "\t" in line:
                speaker, text = line.split("\t", 1)
            else:
                speaker, text = "???", line
            turns.append((speaker.strip(), text.strip()))
    return turns


def _append_unit_text(text_jefferson, text_orthographic, row, markers):
    rtype = row.get("type", "")
    span = row.get("span", "")
    form = row.get("form", "")

    # Variation markers live in the token spans (so the enriched text already
    # has them); for the orthographic text, put the unit-level "# "/"#_ " back
    # once and the per-word "#"/"#*"/"$" in front of the word — mirrors
    # tools/tsv2formats.py so alignment text matches.
    unit_prefix, word_prefix = markers.next(row)
    if unit_prefix:
        text_orthographic.append(unit_prefix)

    if rtype in ["nonverbalbehavior", "shortpause"]:
        text_jefferson.append(span)
    elif rtype in ["unknown"]:
        text_jefferson.append(span)
        text_orthographic.append("".join(c for c in span if c == "x"))
    elif rtype in ["linguistic"]:
        text_jefferson.append(span)
        # form '_' marks a token with no word form (mirrors tools/tsv2formats.py)
        text_orthographic.append(word_prefix + ("" if form == "_" else form))
    elif rtype in ["error"]:
        text_jefferson.append(span)
        text_orthographic.append("".join(c for c in form if c.isalpha()))

    if has_prosodic_link(row):
        text_jefferson.append("=")
        text_orthographic.append(" ")
    elif not has_space_after_no(row):
        text_jefferson.append(" ")
        text_orthographic.append(" ")


def _finalize_unit(tu_idx, tu_id, speaker, begin_ms, end_ms, text_jefferson, text_orthographic):
    jeff_text = re.sub(r" +", " ", "".join(text_jefferson).strip())
    orth_text = re.sub(r" +", " ", "".join(text_orthographic).strip())
    return {
        "tu_idx": tu_idx,
        "tu_id": tu_id,
        "speaker": speaker.strip(),
        "begin": begin_ms,
        "end": end_ms,
        "jeff_text": jeff_text,
        "orth_text": orth_text,
    }


def load_tsv_units(tsv_path):
    """Return canonical TU records with enriched text, orthographic text, and timings."""
    units = []
    current_tu = None
    current_speaker = None
    begin_ms = None
    end_ms = None
    text_jefferson = []
    text_orthographic = []

    markers = OrthographicMarkers()
    with open(tsv_path, encoding="utf-8-sig", newline="") as f:
        for row in iter_vert_rows(f, tsv_path):
            tid = row.get("tu_id", "")
            speaker = row.get("speaker", "").strip()
            if current_tu is None:
                current_tu = tid
                current_speaker = speaker

            if tid != current_tu:
                units.append(
                    _finalize_unit(
                        len(units), current_tu, current_speaker, begin_ms, end_ms,
                        text_jefferson, text_orthographic,
                    )
                )
                current_tu = tid
                current_speaker = speaker
                begin_ms = None
                end_ms = None
                text_jefferson = []
                text_orthographic = []
                markers = OrthographicMarkers()

            align = row.get("align", "")
            for part in align.split("|"):
                if part.startswith("Begin=") and begin_ms is None:
                    try:
                        begin_ms = round(float(part[6:]) * 1000)
                    except ValueError:
                        pass
                elif part.startswith("End="):
                    try:
                        end_ms = round(float(part[4:]) * 1000)
                    except ValueError:
                        pass

            _append_unit_text(text_jefferson, text_orthographic, row, markers)

    if current_tu is not None:
        units.append(
            _finalize_unit(
                len(units), current_tu, current_speaker, begin_ms, end_ms,
                text_jefferson, text_orthographic,
            )
        )

    return units


def align_turns_to_units(turns, units, text_key):
    """Align transcript turns to canonical TSV TUs, preserving shared TU indices."""
    candidate_indices = [i for i, u in enumerate(units) if u[text_key]]
    aligned = []
    pos = 0

    for speaker, text in turns:
        speaker = speaker.strip()
        text = text.strip()
        matched = None

        for offset in range(pos, len(candidate_indices)):
            idx = candidate_indices[offset]
            unit = units[idx]
            if unit["speaker"] == speaker and unit[text_key] == text:
                matched = offset
                break

        if matched is None:
            for offset in range(max(0, pos - 3), min(len(candidate_indices), pos + 4)):
                idx = candidate_indices[offset]
                unit = units[idx]
                if unit["speaker"] == speaker and unit[text_key] == text:
                    matched = offset
                    break

        if matched is None:
            raise ValueError(
                f"could not align turn for speaker {speaker!r}: {text[:80]!r}"
            )

        idx = candidate_indices[matched]
        unit = units[idx]
        aligned.append((unit["tu_idx"], unit["begin"], unit["end"]))
        pos = matched + 1

    return aligned


def load_translations(path):
    """Read a <name>.translations.json or .tsv file into a list of row dicts.

    Each row has tu_id, speaker, start, end, parent_tu_id, text (see
    tools/serialize.py TRANSLATIONS_FIELDNAMES). parent_tu_id refers to the
    real tu_id of the turn being translated, not a positional index.
    """
    path = Path(path)
    if path.suffix == ".json":
        with path.open(encoding="utf-8") as f:
            rows = json.load(f)
    else:
        with path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
    return [row for row in rows if row.get("text", "").strip()]


def build_translations_map(translation_rows, units):
    """Map each unit's tu_idx to its list of (speaker, text) translations.

    translation_rows come from load_translations(); units come from
    load_tsv_units(). Rows whose parent_tu_id does not match any unit's
    real tu_id are skipped with a warning.
    """
    tu_id_to_idx = {u["tu_id"]: u["tu_idx"] for u in units}
    translations_map = {}

    for row in translation_rows:
        parent_tu_id = row.get("parent_tu_id")
        if parent_tu_id in (None, "", "_"):
            continue
        parent_tu_id = str(parent_tu_id)
        tu_idx = tu_id_to_idx.get(parent_tu_id)
        if tu_idx is None:
            print(
                f"[warn] translation tu_id={row.get('tu_id')} references "
                f"unknown parent_tu_id={parent_tu_id}, skipping",
                file=sys.stderr,
            )
            continue
        translations_map.setdefault(tu_idx, []).append(
            (row.get("speaker", "").strip(), row["text"].strip())
        )

    return translations_map


def fmt_ms(ms):
    """Format milliseconds as M:SS or H:MM:SS."""
    if ms is None:
        return ""
    s = ms // 1000
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}:{m:02d}:{sec:02d}"
    return f"{m}:{sec:02d}"


# ── enriched markup ──────────────────────────────────────────────────────────

def markup_jefferson(text):
    placeholders = {}

    def store(html_fragment):
        token = f"\uFFF0{len(placeholders)}\uFFF1"
        placeholders[token] = html_fragment
        return token

    t = text
    t = re.sub(
        r'\(\((.+?)\)\)',
        lambda m: store(f'<span class="para">(({html.escape(m.group(1))}))</span>'),
        t,
    )
    t = re.sub(
        r'\[([^\[\]]+)\]',
        lambda m: store(f'<span class="overlap">[{html.escape(m.group(1))}]</span>'),
        t,
    )
    t = re.sub(
        r'°([^°]+)°',
        lambda m: store(f'<span class="quiet">°{html.escape(m.group(1))}°</span>'),
        t,
    )
    t = re.sub(
        r'\(\.{1,3}\)',
        lambda m: store(f'<span class="pause">{html.escape(m.group(0))}</span>'),
        t,
    )
    t = re.sub(
        r'(\S+~)',
        lambda m: store(f'<span class="trunc">{html.escape(m.group(1))}</span>'),
        t,
    )
    t = re.sub(
        r'(\w)(:{2,})',
        lambda m: store(f'{html.escape(m.group(1))}<span class="length">{html.escape(m.group(2))}</span>'),
        t,
    )
    t = mark_variation(t, store)

    t = html.escape(t)
    # Reverse insertion order: a "#_" unit's outer span (stored last, by
    # mark_variation) is resolved first, exposing the inner tokens it
    # wraps so their own (earlier-inserted) entries can resolve next.
    for token, fragment in reversed(list(placeholders.items())):
        t = t.replace(token, fragment)
    return t


def mark_variation(text, store):
    """Wrap markers in dedicated spans: code-switching ('# '/'#_' TU
    prefixes, per-word '#word'/'#*word') as 'variation'; '$word' (emerging,
    non-standard orthography — a different phenomenon, not code-switching)
    as 'emerging'.

    A "#_"-prefixed unit is entirely non-Italian, so the whole line is
    wrapped in one outer 'variation' span (not just the "#_ " prefix) —
    this nests any inner spans (per-word "#"/"$", or already-store()'d
    fragments earlier in the pipeline) inside it, which works because the
    final placeholder substitution in markup_jefferson/markup_orthographic
    resolves tokens in reverse (outer-to-inner) insertion order."""
    if text.startswith("#_ "):
        prefix, rest = text[:3], text[3:]
        inner = html.escape(prefix) + _mark_variation_words(rest, store)
        return store(f'<span class="variation">{inner}</span>')
    t = re.sub(
        r'^(# )',
        lambda m: store(f'<span class="variation">{html.escape(m.group(1))}</span>'),
        text,
    )
    return _mark_variation_words(t, store)


def _mark_variation_words(text, store):
    t = re.sub(
        r'#\S+',
        lambda m: store(f'<span class="variation">{html.escape(m.group(0))}</span>'),
        text,
    )
    t = re.sub(
        r'\$\S+',
        lambda m: store(f'<span class="emerging">{html.escape(m.group(0))}</span>'),
        t,
    )
    return t


def markup_orthographic(text):
    """Escape orthographic text, styling '# '/'#_'/'#word' variation markers."""
    placeholders = {}

    def store(html_fragment):
        token = f"￲{len(placeholders)}￳"
        placeholders[token] = html_fragment
        return token

    t = mark_variation(text, store)
    t = html.escape(t)
    for token, fragment in reversed(list(placeholders.items())):
        t = t.replace(token, fragment)
    return t


# ── HTML builder ──────────────────────────────────────────────────────────────

CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }

:root {
    --base-font-size: 15px;
    --transcript-font-size: 1rem;
    --timeline-handle-size: 14px;
    /* kiparla.it brand accent (theme customizer: link/button/nav colour) */
    --brand: #dd3333;
    --brand-dark: #ab0101;
}

/* ── speaker colours (assigned round-robin; see SPEAKER_COLOURS in
   linear2html.py) — set color only, .dot/.speaker-segment pick it up via
   currentColor so no per-turn inline style is needed ── */
.spk-0 { color: #3a6b8a; }
.spk-1 { color: #4f7a3a; }
.spk-2 { color: #7a4f8a; }
.spk-3 { color: #2f8a78; }
.spk-4 { color: #8a7a2f; }
.spk-5 { color: #4f4f8a; }
.spk-6 { color: #2f6b4f; }
.spk-7 { color: #8a4f6b; }
.spk-8 { color: #4f7a8a; }
.spk-9 { color: #6b5a3a; }
.spk-unknown { color: #767672; }  /* fixed grey for ???/?? */

body {
    font-family: 'Segoe UI', system-ui, sans-serif;
    font-size: var(--base-font-size);
    line-height: 1.6;
    background: #f8f8f6;
    color: #222;
}

body.has-timeline {
    padding-bottom: 6.5rem;
}

body.timeline-collapsed {
    padding-bottom: 0;
}

.page {
    max-width: 980px;
    margin: 0 auto 0 max(.25rem, calc((100vw - 980px) / 2 - 2.4rem));
    padding: 2rem 1.5rem 4rem 18rem;
}

/* ── left rail ── */
.left-rail {
    position: fixed;
    top: 2rem;
    left: max(.2rem, calc((100vw - 980px) / 2 - 2.2rem));
    width: 14.5rem;
    z-index: 90;
    background: rgba(255, 255, 255, .9);
    border: 1px solid #e3e0da;
    border-radius: 16px;
    padding: 1rem;
    box-shadow: 0 12px 30px rgba(35, 25, 15, .08);
    backdrop-filter: blur(10px);
}

.left-rail h1 {
    font-size: 1.15rem;
    font-weight: 600;
    letter-spacing: .02em;
    color: #333;
    margin-bottom: .85rem;
    line-height: 1.25;
    border-bottom: 2px solid var(--brand);
    padding-bottom: .5rem;
}

.left-rail .toggle-bar {
    display: flex;
    flex-direction: column;
    align-items: stretch;
    gap: .45rem;
    margin-bottom: 0;
}

.left-rail .toggle-bar button {
    width: 100%;
    text-align: left;
}

.left-rail .toggle-sep {
    display: none;
}

.download-links {
    display: flex;
    flex-direction: column;
    gap: .45rem;
    margin-top: .8rem;
}

.download-links a {
    display: block;
    padding: .45rem .7rem;
    border: 1px solid #d8d0c3;
    border-radius: 10px;
    background: #f8f4ed;
    color: #4f473d;
    text-decoration: none;
    font-size: .82rem;
}

.download-links a:hover {
    background: #f0e8dc;
    border-color: var(--brand);
}

/* ── sidebar ── */
.sidebar {
    position: fixed;
    top: 0;
    right: 0;
    width: 480px;
    height: 100vh;
    background: #fff;
    border-left: 1px solid #ddd;
    padding: 1.25rem 1.1rem 2rem;
    overflow-y: auto;
    z-index: 100;
    transform: translateX(100%);
    transition: transform .25s ease;
    box-shadow: -3px 0 12px rgba(0,0,0,.08);
}
.sidebar.open { transform: translateX(0); }

.sidebar-close {
    position: absolute;
    top: .7rem;
    left: .8rem;
    background: none;
    border: none;
    font-size: 1.1rem;
    cursor: pointer;
    color: #888;
    line-height: 1;
    padding: .2rem .4rem;
}
.sidebar-close:hover { color: #333; }

.sidebar h2 {
    font-size: .78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: .08em;
    color: #888;
    margin-bottom: .7rem;
    margin-top: 1.5rem;
}
.sidebar h2:first-of-type { margin-top: 2rem; }

.meta-grid {
    display: flex;
    flex-direction: column;
    gap: .25rem;
    font-size: .84rem;
    color: #555;
}
.meta-grid span::before {
    content: attr(data-label) ": ";
    font-weight: 600;
    color: #333;
}

.sidebar-section + .sidebar-section {
    margin-top: 1.4rem;
}

/* ── sidebar toggle button (fixed, top-right) ── */
.sidebar-toggle {
    position: fixed;
    top: .85rem;
    right: .85rem;
    z-index: 200;
    background: #fff;
    border: 1px solid #ccc;
    border-radius: 4px;
    padding: .3rem .55rem;
    cursor: pointer;
    font-size: .9rem;
    color: #555;
    line-height: 1;
    box-shadow: 0 1px 4px rgba(0,0,0,.1);
    transition: background .15s, color .15s;
}
.sidebar-toggle:hover,
.sidebar-toggle.active { background: var(--brand); color: #fff; border-color: var(--brand); }

/* ── participant table ── */
.table-scroll { overflow-x: auto; }
table {
    width: 100%;
    border-collapse: collapse;
    font-size: .76rem;
}
thead th {
    text-align: left;
    padding: .35rem .5rem;
    background: #eee;
    font-weight: 600;
    color: #444;
    border-bottom: 2px solid #ddd;
}
tbody tr:nth-child(odd) { background: #fafafa; }
tbody td {
    padding: .28rem .5rem;
    border-bottom: 1px solid #e8e8e8;
    vertical-align: middle;
}
tbody td { white-space: nowrap; }
.dot {
    display: inline-block;
    width: 9px; height: 9px;
    border-radius: 50%;
    margin-right: .35rem;
    vertical-align: middle;
    flex-shrink: 0;
    background: currentColor;
}

/* ── toggle bar ── */
.toggle-bar {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: .4rem;
    margin-bottom: 1.25rem;
}
.toggle-bar button {
    padding: .3rem .85rem;
    border-radius: 4px;
    border: 1px solid #ccc;
    cursor: pointer;
    font-size: .84rem;
    background: #fff;
    color: #444;
    transition: background .15s, color .15s;
}
.toggle-bar button.active {
    background: var(--brand);
    color: #fff;
    border-color: var(--brand);
}

.toggle-sep-bar { color: #ddd; margin: 0 .3rem; }

/* ── ortografico/enriched switch (two connected segments, not two buttons) ── */
.view-switch {
    display: inline-flex;
    border: 1px solid #ccc;
    border-radius: 999px;
    overflow: hidden;
}
.view-switch button {
    border: none;
    border-radius: 0;
}
.view-switch button.active {
    background: var(--brand);
    color: #fff;
}

/* ── transcript container ── */
.transcript-shell {
    background: #fff;
    border: 1px solid #e3e0da;
    border-radius: 14px;
    padding: 1.1rem 1.2rem;
    box-shadow: 0 14px 36px rgba(35, 25, 15, .06);
}

/* ── transcript panels ── */
.transcript { font-size: var(--transcript-font-size); }
.panel { display: none; }
.panel.visible { display: block; }

.turn {
    display: grid;
    grid-template-columns: 5.5rem 1fr;
    gap: 0 1rem;
    padding: .28rem 0;
    border-bottom: 1px solid #efefef;
    align-items: baseline;
}
.turn:last-child { border-bottom: none; }
.turn.hover-linked {
    background: #f5efe5;
    border-radius: 8px;
}

.turn-meta {
    min-width: 0;
}
.turn-speaker {
    display: block;
    font-size: .74rem;
    font-weight: 700;
    letter-spacing: .04em;
    padding-top: .1rem;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.turn-text {
    line-height: 1.65;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    word-break: break-word;
}

/* ── timings (hidden until .show-times on .transcript) ── */
.turn-time {
    display: none;
    white-space: nowrap;
    font-size: .7rem;
    color: #aaa;
    letter-spacing: .02em;
    font-variant-numeric: tabular-nums;
    margin-top: .1rem;
}
.show-times .turn-time { display: block; }

/* ── translations (hidden until .show-translations on .transcript) ── */
.turn-translation-label,
.turn-translation-text {
    display: none;
}
.show-translations .turn-translation-label,
.show-translations .turn-translation-text {
    display: block;
}
.turn-translation-label {
    grid-column: 1;
    font-size: .75rem;
    color: #999;
    padding-top: .1rem;
}
.turn-translation-label::after { content: "traduzione"; }
.turn-translation-text {
    grid-column: 2;
    font-style: italic;
    color: #666;
    margin-top: .15rem;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    word-break: break-word;
}

/* ── enriched notation ── */
.jtext { font: inherit; }
.overlap { color: #2060a0; }
.para    { color: #777; font-style: italic; }
.quiet   { opacity: .65; }
.pause   { color: #b05010; font-weight: 600; }
.trunc   { color: #999; }
.length  { color: #b05010; }
.variation { color: var(--brand); font-weight: 600; }
.emerging  { color: #7a3a8a; font-weight: 600; }

/* ── scroll timeline ── */
.timeline {
    position: fixed;
    left: 50%;
    bottom: 1rem;
    transform: translateX(-50%);
    width: min(960px, calc(100vw - 2rem));
    background: rgba(255, 255, 255, .96);
    border: 1px solid rgba(205, 199, 188, .95);
    border-radius: 16px;
    box-shadow: 0 14px 32px rgba(35, 25, 15, .12);
    padding: .8rem .95rem .9rem;
    z-index: 150;
    backdrop-filter: blur(10px);
}

.timeline.hidden {
    display: none;
}

.timeline-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 1rem;
    margin-bottom: .45rem;
    font-size: .78rem;
    color: #6c655d;
}

.timeline-current {
    font-weight: 700;
    color: #2f2a24;
    font-variant-numeric: tabular-nums;
}

.timeline-total {
    font-variant-numeric: tabular-nums;
}

.timeline-controls {
    display: inline-flex;
    align-items: center;
    gap: .35rem;
}

.timeline-controls button {
    min-width: 2rem;
    padding: .15rem .45rem;
    border: 1px solid #cfc6b9;
    border-radius: 999px;
    background: #fff;
    color: #5d5449;
    cursor: pointer;
    font-size: .78rem;
    line-height: 1.2;
}

.timeline-controls button:hover {
    background: #f4efe7;
}

.timeline-zoom-label {
    min-width: 2.6rem;
    text-align: center;
    font-variant-numeric: tabular-nums;
}

.timeline-track {
    position: relative;
    height: 18px;
    cursor: pointer;
    touch-action: none;
    margin-top: .35rem;
}

.timeline-track-inner {
    position: absolute;
    top: 0;
    bottom: 0;
    left: calc(var(--timeline-handle-size) / 2);
    right: calc(var(--timeline-handle-size) / 2);
}

.timeline-rail {
    position: absolute;
    top: 50%;
    left: 0;
    right: 0;
    height: 4px;
    transform: translateY(-50%);
    border-radius: 999px;
    background: linear-gradient(90deg, #e8e1d7 0%, #efeae1 100%);
}

.timeline-marker {
    position: absolute;
    top: 50%;
    width: 2px;
    height: 10px;
    transform: translate(-50%, -50%);
    border-radius: 999px;
    background: #b7afa3;
    opacity: .75;
    cursor: pointer;
}

.timeline-marker.active {
    height: 14px;
    background: var(--brand);
    opacity: 1;
}

.timeline-playhead {
    position: absolute;
    top: 50%;
    left: 0;
    width: var(--timeline-handle-size);
    height: var(--timeline-handle-size);
    transform: translate(-50%, -50%);
    border-radius: 50%;
    background: var(--brand);
    border: 2px solid #fff;
    box-shadow: 0 0 0 3px rgba(221, 51, 51, .18);
    cursor: grab;
}

.timeline-playhead.dragging {
    cursor: grabbing;
}

.speaker-map {
    display: flex;
    flex-direction: column;
    gap: .28rem;
}

.speaker-lane {
    display: grid;
    grid-template-columns: 4.5rem 1fr;
    align-items: center;
    gap: .55rem;
}

.speaker-label {
    font-size: .7rem;
    font-weight: 700;
    letter-spacing: .04em;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.speaker-track {
    position: relative;
    height: 14px;
    margin: 0 calc(var(--timeline-handle-size) / 2);
    border-radius: 999px;
    background: #f3eee7;
    overflow: hidden;
}

.speaker-segment {
    position: absolute;
    top: 1px;
    height: 12px;
    border-radius: 999px;
    opacity: .55;
    cursor: pointer;
    background: currentColor;
}

.speaker-segment.active {
    opacity: 1;
    box-shadow: 0 0 0 1px rgba(255, 255, 255, .75) inset;
}

.timeline-marker.hover-linked {
    height: 16px;
    background: var(--brand-dark);
    opacity: 1;
}

.speaker-segment.hover-linked {
    opacity: 1;
    box-shadow: 0 0 0 2px rgba(31, 79, 115, .22);
}

/* ── footer ── */
footer {
    margin-top: 3rem;
    padding-top: 1rem;
    border-top: 1px solid #ddd;
    font-size: .78rem;
    color: #aaa;
    text-align: center;
}
footer a { color: var(--brand); text-decoration: none; }
footer a:hover { text-decoration: underline; }

@media (max-width: 720px) {
    .page {
        margin: 0;
        padding: 1rem .9rem 2rem;
    }

    .left-rail {
        position: static;
        width: auto;
        margin-bottom: 1rem;
        left: auto;
        top: auto;
    }

    .left-rail .toggle-bar button {
        text-align: center;
    }

    .turn {
        grid-template-columns: 1fr;
        gap: .15rem;
    }

    .turn-speaker {
        white-space: normal;
        overflow: visible;
        text-overflow: clip;
    }

    .turn-time {
        white-space: normal;
    }

    .sidebar {
        width: min(95vw, 480px);
    }

    .timeline {
        width: calc(100vw - 1rem);
        bottom: .5rem;
        padding: .7rem .75rem .8rem;
    }

    .timeline-head {
        font-size: .72rem;
    }

    .speaker-lane {
        grid-template-columns: 3.6rem 1fr;
        gap: .4rem;
    }
}
"""

JS = """
var currentFontSize = 15;
var isTimelineDragging = false;
var isTimelineVisible = true;
var timelineZoom = 1;
var timelineWindowCenter = 0.5;

function showPanel(id) {
    document.querySelectorAll('.panel').forEach(p => p.classList.remove('visible'));
    document.querySelectorAll('.toggle-bar button[data-panel]').forEach(b => b.classList.remove('active'));
    document.getElementById(id).classList.add('visible');
    document.querySelector('[data-panel="' + id + '"]').classList.add('active');
    updateTimeline();
}
function toggleTimes(btn) {
    var t = document.querySelector('.transcript');
    var on = t.classList.toggle('show-times');
    btn.classList.toggle('active', on);
}
function toggleTranslations(btn) {
    var t = document.querySelector('.transcript');
    var on = t.classList.toggle('show-translations');
    btn.classList.toggle('active', on);
}
function toggleTimeline(btn) {
    isTimelineVisible = !isTimelineVisible;
    document.body.classList.toggle('timeline-collapsed', !isTimelineVisible);
    if (btn) btn.classList.toggle('active', isTimelineVisible);
    updateTimeline();
}
function toggleSidebar() {
    var sb = document.getElementById('sidebar');
    var btn = document.querySelector('.sidebar-toggle');
    var open = sb.classList.toggle('open');
    btn.classList.toggle('active', open);
    btn.setAttribute('aria-expanded', open ? 'true' : 'false');
}
function increaseFontSize() {
    currentFontSize = Math.min(currentFontSize + 1, 24);
    updateTranscriptFontSize();
}
function decreaseFontSize() {
    currentFontSize = Math.max(currentFontSize - 1, 11);
    updateTranscriptFontSize();
}
function updateTranscriptFontSize() {
    document.documentElement.style.setProperty('--transcript-font-size', currentFontSize + 'px');
}
function clearHoverLinked() {
    document.querySelectorAll('.hover-linked').forEach(function(node) {
        node.classList.remove('hover-linked');
    });
}
function setHoverLinked(tuIdx) {
    clearHoverLinked();
    if (tuIdx == null || tuIdx === '') return;
    document.querySelectorAll('[data-tu-idx="' + tuIdx + '"]').forEach(function(node) {
        node.classList.add('hover-linked');
    });
}
function setupHoverSync() {
    document.addEventListener('mouseover', function(event) {
        var target = event.target.closest('[data-tu-idx]');
        if (!target) return;
        setHoverLinked(target.dataset.tuIdx);
    });
    document.addEventListener('mouseout', function(event) {
        var target = event.target.closest('[data-tu-idx]');
        if (!target) return;
        var related = event.relatedTarget && event.relatedTarget.closest ? event.relatedTarget.closest('[data-tu-idx]') : null;
        if (related && related.dataset.tuIdx === target.dataset.tuIdx) return;
        clearHoverLinked();
    });
}
function clamp(value, min, max) {
    return Math.min(Math.max(value, min), max);
}
function getTimelineWindow() {
    var span = 1 / timelineZoom;
    var start = clamp(timelineWindowCenter - (span / 2), 0, 1 - span);
    return { start: start, end: start + span, span: span };
}
function ratioToWindowPercent(ratio) {
    var windowInfo = getTimelineWindow();
    return ((ratio - windowInfo.start) / windowInfo.span) * 100;
}
function updateTimelineGeometry(timeline, focusRatio) {
    if (!timeline) return;
    if (typeof focusRatio === 'number' && Number.isFinite(focusRatio)) {
        timelineWindowCenter = focusRatio;
    }
    var windowInfo = getTimelineWindow();
    timeline.querySelectorAll('.timeline-marker').forEach(function(marker) {
        var ratio = parseFloat(marker.dataset.ratio || '0');
        var visible = ratio >= windowInfo.start && ratio <= windowInfo.end;
        marker.style.display = visible ? 'block' : 'none';
        if (visible) {
            marker.style.left = ratioToWindowPercent(ratio) + '%';
        }
    });
    timeline.querySelectorAll('.speaker-segment').forEach(function(segment) {
        var startRatio = parseFloat(segment.dataset.startRatio || '0');
        var endRatio = parseFloat(segment.dataset.endRatio || startRatio);
        var clippedStart = Math.max(startRatio, windowInfo.start);
        var clippedEnd = Math.min(endRatio, windowInfo.end);
        var visible = clippedEnd > clippedStart;
        segment.style.display = visible ? 'block' : 'none';
        if (visible) {
            segment.style.left = ratioToWindowPercent(clippedStart) + '%';
            segment.style.width = Math.max(((clippedEnd - clippedStart) / windowInfo.span) * 100, 0.35) + '%';
        }
    });
    var zoomLabel = timeline.querySelector('.timeline-zoom-label');
    if (zoomLabel) {
        zoomLabel.textContent = timelineZoom.toFixed(1) + 'x';
    }
}
function zoomTimeline(factor) {
    var timeline = document.getElementById('timeline');
    if (!timeline) return;
    var playhead = timeline.querySelector('.timeline-playhead');
    var focusRatio = playhead ? parseFloat(playhead.dataset.ratio || '0') : timelineWindowCenter;
    timelineZoom = clamp(Math.round((timelineZoom * factor) * 10) / 10, 1, 12);
    updateTimelineGeometry(timeline, focusRatio);
    updateTimeline();
}
function getVisiblePanel() {
    return document.querySelector('.panel.visible');
}
function getTurnByTuIdx(tuIdx) {
    var panel = getVisiblePanel();
    return panel ? panel.querySelector('.turn[data-tu-idx="' + tuIdx + '"]') : null;
}
function scrollToTuIdx(tuIdx) {
    if (tuIdx == null || tuIdx === '') return;
    var turn = getTurnByTuIdx(tuIdx);
    if (!turn) return;
    setHoverLinked(tuIdx);
    scrollToTurn(turn);
}
function scrollToTimelineUnit(event) {
    event.stopPropagation();
    var target = event.currentTarget || event.target.closest('[data-tu-idx]');
    if (!target) return;
    scrollToTuIdx(target.dataset.tuIdx);
}
function getTimedTurns() {
    var panel = getVisiblePanel();
    return panel ? Array.from(panel.querySelectorAll('.turn[data-begin-ms], .turn[data-end-ms]')) : [];
}
function getTrackMetrics(turns) {
    if (!turns.length) return null;
    var maxEnd = 0;
    turns.forEach(function(turn) {
        var begin = parseInt(turn.dataset.beginMs || '0', 10);
        var end = parseInt(turn.dataset.endMs || turn.dataset.beginMs || '0', 10);
        if (end > maxEnd) maxEnd = end;
        if (begin > maxEnd) maxEnd = begin;
    });
    return maxEnd > 0 ? { maxEnd: maxEnd } : null;
}
function getCurrentTurnFromScroll(turns) {
    var current = turns[0];
    var targetY = window.innerHeight * 0.42;
    var bestDistance = Infinity;
    turns.forEach(function(turn) {
        var rect = turn.getBoundingClientRect();
        var center = rect.top + rect.height / 2;
        var distance = Math.abs(center - targetY);
        if (distance < bestDistance) {
            bestDistance = distance;
            current = turn;
        }
    });
    return current;
}
function setTimelineState(timeline, currentTurn, metrics) {
    if (!timeline || !currentTurn || !metrics) return;
    var begin = parseInt(currentTurn.dataset.beginMs || '0', 10);
    var end = parseInt(currentTurn.dataset.endMs || currentTurn.dataset.beginMs || '0', 10);
    var ratio = metrics.maxEnd ? Math.min(Math.max(begin / metrics.maxEnd, 0), 1) : 0;
    updateTimelineGeometry(timeline, ratio);
    var playhead = timeline.querySelector('.timeline-playhead');
    if (playhead) {
        playhead.dataset.ratio = ratio;
        playhead.style.left = ratioToWindowPercent(ratio) + '%';
    }

    var currentLabel = timeline.querySelector('.timeline-current');
    var totalLabel = timeline.querySelector('.timeline-total');
    if (currentLabel) {
        currentLabel.textContent = formatMsLabel(begin, end);
    }
    if (totalLabel) {
        totalLabel.textContent = formatSingleMs(metrics.maxEnd);
    }

    timeline.querySelectorAll('.timeline-marker').forEach(function(marker) {
        marker.classList.toggle('active', marker.dataset.tuIdx === currentTurn.dataset.tuIdx);
    });
    timeline.querySelectorAll('.speaker-segment').forEach(function(segment) {
        segment.classList.toggle('active', segment.dataset.tuIdx === currentTurn.dataset.tuIdx);
    });
}
function getTurnForRatio(turns, metrics, ratio) {
    if (!turns.length || !metrics) return null;
    var targetMs = ratio * metrics.maxEnd;
    var bestTurn = turns[0];
    var bestDistance = Infinity;
    turns.forEach(function(turn) {
        var begin = parseInt(turn.dataset.beginMs || turn.dataset.endMs || '0', 10);
        var end = parseInt(turn.dataset.endMs || turn.dataset.beginMs || '0', 10);
        var center = begin + ((end - begin) / 2);
        var distance = Math.abs(center - targetMs);
        if (distance < bestDistance) {
            bestDistance = distance;
            bestTurn = turn;
        }
    });
    return bestTurn;
}
function scrollToTurn(turn) {
    if (!turn) return;
    var rect = turn.getBoundingClientRect();
    var targetTop = window.scrollY + rect.top - (window.innerHeight * 0.28);
    window.scrollTo({ top: Math.max(targetTop, 0), behavior: 'smooth' });
}
function getRatioFromPointer(event, track) {
    var rect = track.getBoundingClientRect();
    var clientX = event.clientX;
    if (clientX == null && event.touches && event.touches[0]) {
        clientX = event.touches[0].clientX;
    }
    if (clientX == null) return 0;
    var handleSize = parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--timeline-handle-size')) || 14;
    var inset = handleSize / 2;
    var usableWidth = Math.max(rect.width - (inset * 2), 1);
    var localRatio = Math.min(Math.max((clientX - rect.left - inset) / usableWidth, 0), 1);
    var windowInfo = getTimelineWindow();
    return windowInfo.start + (localRatio * windowInfo.span);
}
function syncTimelineToRatio(ratio, shouldScroll) {
    var timeline = document.getElementById('timeline');
    if (!timeline) return;
    var turns = getTimedTurns();
    var metrics = getTrackMetrics(turns);
    if (!turns.length || !metrics) return;
    var turn = getTurnForRatio(turns, metrics, ratio);
    setTimelineState(timeline, turn, metrics);
    if (shouldScroll) {
        scrollToTurn(turn);
    }
}
function handleTimelinePointer(event) {
    var timeline = document.getElementById('timeline');
    if (!timeline) return;
    var track = timeline.querySelector('.timeline-track');
    if (!track) return;
    var ratio = getRatioFromPointer(event, track);
    syncTimelineToRatio(ratio, true);
}
function startTimelineDrag(event) {
    var timeline = document.getElementById('timeline');
    if (!timeline) return;
    isTimelineDragging = true;
    var playhead = timeline.querySelector('.timeline-playhead');
    if (playhead) playhead.classList.add('dragging');
    handleTimelinePointer(event);
}
function stopTimelineDrag() {
    if (!isTimelineDragging) return;
    isTimelineDragging = false;
    var timeline = document.getElementById('timeline');
    if (!timeline) return;
    var playhead = timeline.querySelector('.timeline-playhead');
    if (playhead) playhead.classList.remove('dragging');
}
function updateTimeline() {
    var timeline = document.getElementById('timeline');
    if (!timeline) return;
    if (!isTimelineVisible) {
        timeline.classList.add('hidden');
        return;
    }
    var turns = getTimedTurns();
    if (!turns.length) {
        timeline.classList.add('hidden');
        return;
    }
    timeline.classList.remove('hidden');
    var metrics = getTrackMetrics(turns);
    if (!metrics) {
        timeline.classList.add('hidden');
        return;
    }
    if (isTimelineDragging) return;
    setTimelineState(timeline, getCurrentTurnFromScroll(turns), metrics);
}
function formatSingleMs(ms) {
    if (!Number.isFinite(ms) || ms < 0) return '';
    var totalSeconds = Math.floor(ms / 1000);
    var hours = Math.floor(totalSeconds / 3600);
    var minutes = Math.floor((totalSeconds % 3600) / 60);
    var seconds = totalSeconds % 60;
    return hours
        ? hours + ':' + String(minutes).padStart(2, '0') + ':' + String(seconds).padStart(2, '0')
        : minutes + ':' + String(seconds).padStart(2, '0');
}
function formatMsLabel(begin, end) {
    var b = formatSingleMs(begin);
    var e = formatSingleMs(end);
    return b && e && b !== e ? (b + ' - ' + e) : (b || e);
}
// ── delegated event wiring (all markup uses data-action / classes, never
// inline onclick/onpointerdown) ──
var ACTIONS = {
    'show-panel':          function(btn) { showPanel(btn.dataset.panel); },
    'toggle-times':        function(btn) { toggleTimes(btn); },
    'toggle-translations': function(btn) { toggleTranslations(btn); },
    'toggle-timeline':     function(btn) { toggleTimeline(btn); },
    'toggle-sidebar':      function()    { toggleSidebar(); },
    'font-inc':            function()    { increaseFontSize(); },
    'font-dec':            function()    { decreaseFontSize(); },
    'zoom-in':             function()    { zoomTimeline(1.25); },
    'zoom-out':            function()    { zoomTimeline(0.8); },
};
document.addEventListener('click', function(event) {
    var actionEl = event.target.closest('[data-action]');
    if (actionEl && ACTIONS[actionEl.dataset.action]) {
        ACTIONS[actionEl.dataset.action](actionEl);
        return;
    }
    var jumpEl = event.target.closest('.timeline-marker, .speaker-segment');
    if (jumpEl) scrollToTimelineUnit(event);
});
document.addEventListener('pointerdown', function(event) {
    // Clicking a marker/segment jumps to it (handled on 'click'); it must
    // not also start a drag of the playhead underneath.
    if (event.target.closest('.timeline-marker, .speaker-segment')) return;
    if (event.target.closest('.timeline-track')) startTimelineDrag(event);
});

window.addEventListener('scroll', updateTimeline, { passive: true });
window.addEventListener('resize', updateTimeline);
window.addEventListener('load', function() {
    setupHoverSync();
    updateTimeline();
});
window.addEventListener('pointermove', function(event) {
    if (!isTimelineDragging) return;
    handleTimelinePointer(event);
});
window.addEventListener('pointerup', stopTimelineDrag);
window.addEventListener('pointercancel', stopTimelineDrag);

// Release label: <module>/version.json holds the latest release of the module,
// so a new release updates one file instead of every page. The text written
// at generation time stays as the fallback (no JS, file://, missing file).
(function() {
    var link = document.getElementById('release-link');
    if (!link || !link.dataset.versionJson || !window.fetch) return;
    fetch(link.dataset.versionJson).then(function(r) {
        return r.ok ? r.json() : null;
    }).then(function(v) {
        if (!v || !v.label) return;
        link.textContent = v.label;
        if (v.url) link.setAttribute('href', v.url);
    }).catch(function() {});
})();
"""


def render_turns(turns, colour_map, is_jefferson, timings=None, translations_map=None):
    parts = []
    prev_spk = None
    for i, (spk, text) in enumerate(turns):
        colour = colour_map.get(spk, "spk-unknown")
        show_speaker = spk != prev_spk
        if is_jefferson:
            rendered = f'<span class="jtext">{markup_jefferson(text)}</span>'
        else:
            rendered = markup_orthographic(text)

        time_html = ""
        data_tu = ""
        tu_idx = None
        if timings and i < len(timings):
            tu_idx, b, e = timings[i]
            b_str, e_str = fmt_ms(b), fmt_ms(e)
            if b_str or e_str:
                label = f"{b_str}–{e_str}" if b_str and e_str else (b_str or e_str)
                time_html = f'<span class="turn-time">{html.escape(label)}</span>'
            data_tu = f' data-tu-idx="{tu_idx}"'
            data_begin = f' data-begin-ms="{b}"' if b is not None else ""
            data_end = f' data-end-ms="{e}"' if e is not None else ""
        else:
            b = e = None
            data_begin = ""
            data_end = ""

        translation_html = ""
        if translations_map and tu_idx in translations_map:
            translation_html = "".join(
                f'<span class="turn-translation-label"></span>'
                f'<span class="turn-translation-text">{html.escape(trans_text)}</span>'
                for _trans_spk, trans_text in translations_map[tu_idx]
            )

        parts.append(
            f'<div class="turn"{data_tu}{data_begin}{data_end}>'
            f'<div class="turn-meta">'
            f'<span class="turn-speaker {colour}">{html.escape(spk) if show_speaker else ""}</span>'
            f'{time_html}'
            f'</div>'
            f'<span class="turn-text">{rendered}</span>'
            f'{translation_html}'
            f'</div>'
        )
        prev_spk = spk
    return "\n".join(parts)


def _latex_escape(text):
    text = str(text or "")
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


def _latex_cell(text):
    parts = [_latex_escape(part.strip()) for part in str(text or "").splitlines() if part.strip()]
    return r" \newline ".join(parts) if parts else ""


def _latex_key_value_table(rows):
    body = "\n".join(
        f"{_latex_cell(key)} & {_latex_cell(value)} \\\\"
        for key, value in rows
        if value
    )
    return rf"""
\begin{{longtable}}{{>{{\RaggedRight\arraybackslash}}p{{0.27\textwidth}} >{{\RaggedRight\arraybackslash}}p{{0.67\textwidth}}}}
\rowcolor{{kiparlaSand}}
\textbf{{Campo}} & \textbf{{Valore}} \\
\endfirsthead
\rowcolor{{kiparlaSand}}
\textbf{{Campo}} & \textbf{{Valore}} \\
\endhead
{body}
\end{{longtable}}
"""


def _latex_participants_table(headers, rows):
    # equal-width columns filling the page, whatever their number
    column = (r">{\RaggedRight\arraybackslash}p{\dimexpr "
              + f"{1 / len(headers):.4f}" + r"\textwidth-2\tabcolsep\relax}")
    header = " & ".join(rf"\textbf{{\hspace{{0pt}}{_latex_escape(h)}}}" for h in headers) + r" \\"
    body = "\n".join(
        " & ".join(_latex_cell(cell) for cell in row) + r" \\"
        for row in rows
    )
    size = r"\footnotesize" if len(headers) > 6 else r"\small"
    return rf"""
{size}
\setlength{{\tabcolsep}}{{3pt}}
\begin{{longtable}}{{{column * len(headers)}}}
\rowcolor{{kiparlaSand}}
{header}
\endfirsthead
\rowcolor{{kiparlaSand}}
{header}
\endhead
{body}
\end{{longtable}}
\normalsize
"""


def _latex_transcript_table(turns, timings, translations_map=None):
    rows = []
    prev_speaker = None
    for idx, (speaker, text) in enumerate(turns):
        time_label = ""
        tu_idx = None
        if timings and idx < len(timings):
            tu_idx, begin_ms, end_ms = timings[idx]
            b_str, e_str = fmt_ms(begin_ms), fmt_ms(end_ms)
            time_label = f"{b_str}–{e_str}" if b_str and e_str else (b_str or e_str)
        rows.append((speaker if speaker != prev_speaker else "", time_label, text, False))
        prev_speaker = speaker

        if translations_map and tu_idx in translations_map:
            for _trans_spk, trans_text in translations_map[tu_idx]:
                rows.append(("", "", trans_text, True))

    body_lines = []
    for spk_cell, time_cell, text_cell, is_translation in rows:
        if is_translation:
            text_latex = rf"\textit{{\small\color{{gray}}traduzione: {_latex_cell(text_cell)}}}"
        else:
            text_latex = _latex_cell(text_cell)
        body_lines.append(
            " & ".join([_latex_cell(spk_cell), _latex_cell(time_cell), text_latex]) + r" \\"
        )
    body = "\n".join(body_lines)
    return rf"""
\small
\setlength{{\tabcolsep}}{{5pt}}
\begin{{longtable}}{{>{{\RaggedRight\arraybackslash}}p{{0.14\textwidth}} >{{\RaggedRight\arraybackslash}}p{{0.18\textwidth}} >{{\RaggedRight\arraybackslash}}p{{0.58\textwidth}}}}
\rowcolor{{kiparlaSand}}
\textbf{{Parlante}} & \textbf{{Tempo unità}} & \textbf{{Testo}} \\
\endfirsthead
\rowcolor{{kiparlaSand}}
\textbf{{Parlante}} & \textbf{{Tempo unità}} & \textbf{{Testo}} \\
\endhead
{body}
\end{{longtable}}
\normalsize
"""


def build_pdf_markdown(code, label, turns, timings, conv, participants_map, speaker_order,
                        translations_map=None, release_label=None, release_url=None):
    meta_items = [
        ("Codice", code),
        ("Tipo", tr(conv.get("type", ""), TYPE_LABELS)),
        ("Durata", conv.get("duration", "")),
        ("Partecipanti", conv.get("participants-number", "")),
        ("Anno", conv.get("year", "")),
        ("Punto di raccolta", conv.get("collection-point", conv.get("point", ""))),
        ("Licenza", f"{LICENSE_LABEL} — {LICENSE_URL}"),
        # Which module release this PDF was generated from — omitted (not
        # "N/A") when generated outside the release pipeline, e.g. local dev.
        ("Release", f"{release_label} — {release_url}" if release_label and release_url else (release_label or "")),
    ]
    participant_headers, participant_rows = participant_table(participants_map, speaker_order)

    lines = [
        "---",
        "geometry: margin=1.6cm",
        "header-includes:",
        "  - \\usepackage{longtable}",
        "  - \\usepackage{array}",
        "  - \\usepackage[table]{xcolor}",
        "  - \\usepackage{booktabs}",
        "  - \\usepackage{microtype}",
        "  - \\usepackage{ragged2e}",
        "  - \\definecolor{kiparlaInk}{HTML}{24211C}",
        "  - \\definecolor{kiparlaAccent}{HTML}{7A5C36}",
        "  - \\definecolor{kiparlaSand}{HTML}{F2E8DA}",
        "  - \\definecolor{kiparlaLine}{HTML}{D9CCBA}",
        "  - \\AtBeginDocument{\\setlength{\\parindent}{0pt}\\setlength{\\parskip}{0.45em}\\renewcommand{\\arraystretch}{1.2}\\arrayrulecolor{kiparlaLine}\\color{kiparlaInk}}",
        "---",
        "",
        r"\begin{center}",
        rf"{{\LARGE\bfseries {_latex_escape(code)}}}",
        "",
        rf"{{\large\color{{kiparlaAccent}} {_latex_escape(label)}}}",
        r"\end{center}",
        "",
        "## Conversazione",
        "",
        _latex_key_value_table(meta_items),
        "",
        "## Partecipanti",
        "",
        _latex_participants_table(participant_headers, participant_rows),
        "",
        "## Trascrizione",
        "",
        _latex_transcript_table(turns, timings, translations_map),
    ]
    return "\n".join(lines) + "\n"


def ensure_pdfs(
    output_path, code, conv, participants_map, speaker_order,
    orth_turns=None, jeff_turns=None, orth_timings=None, jeff_timings=None,
    translations_map=None, release_label=None, release_url=None,
):
    """Generate transcript PDFs next to the HTML output tree and return relative hrefs."""
    output_path = Path(output_path).resolve()
    html_dir = output_path.parent
    html_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir = html_dir.parent / "pdf" if html_dir.name == "html" else html_dir / "pdf"
    pdf_dir.mkdir(parents=True, exist_ok=True)

    pdf_links = {}
    jobs = [
        ("orthographic", "ortografico", orth_turns, orth_timings),
        ("enriched", "enriched", jeff_turns, jeff_timings),
    ]

    for slug, label, turns, timings in jobs:
        if not turns:
            continue
        md_path = pdf_dir / f"{code}-{slug}.md"
        pdf_path = pdf_dir / f"{code}-{slug}.pdf"
        # Skip rebuilding an existing PDF only outside the release pipeline
        # (no release_label): nothing about its content has a reason to
        # differ then, so this is purely for an HTML/CSS/JS-only regeneration
        # pass. When release_label is given, the release tag is new by
        # definition on every real invocation, so always rebuild — otherwise
        # a cached PDF would keep citing whatever release first created it.
        if pdf_path.is_file() and not release_label:
            pdf_links[slug] = os.path.relpath(pdf_path, start=html_dir).replace(os.sep, "/")
            continue
        md_path.write_text(
            build_pdf_markdown(
                code, label, turns, timings, conv, participants_map, speaker_order,
                translations_map, release_label=release_label, release_url=release_url,
            ),
            encoding="utf-8",
        )
        subprocess.run(
            [
                "pandoc",
                md_path.name,
                "--pdf-engine=xelatex",
                "-V", "fontsize=11pt",
                "-o", pdf_path.name,
            ],
            cwd=pdf_dir,
            check=True,
        )
        md_path.unlink(missing_ok=True)
        pdf_links[slug] = os.path.relpath(pdf_path, start=html_dir).replace(os.sep, "/")

    return pdf_links


# Branch on which each module's linear-* files are published (default: main).
TXT_REPO_BRANCH = {"Stra-ParlaBO": "dev", "Stra-ParlaTO": "dev"}


def txt_repo_links(module_name, code, has_orth, has_jeff):
    """Return raw GitHub URLs of the linear .txt files in the module's repository."""
    base = (f"https://raw.githubusercontent.com/KIParla/{module_name}/"
            f"{TXT_REPO_BRANCH.get(module_name, 'main')}")
    links = {}
    if has_orth:
        links["orthographic"] = f"{base}/linear-orthographic/{code}.txt"
    if has_jeff:
        links["enriched"] = f"{base}/linear-enriched/{code}.txt"
    return links


def ensure_shared_assets(output_path):
    """Write shared CSS/JS assets next to the HTML output tree and return relative hrefs."""
    output_path = Path(output_path).resolve()
    html_dir = output_path.parent
    html_dir.mkdir(parents=True, exist_ok=True)
    if html_dir.name == "html" and html_dir.parent.parent != html_dir.parent:
        assets_root = html_dir.parent.parent
    else:
        assets_root = html_dir
    css_dir = assets_root / "css"
    js_dir = assets_root / "js"
    css_dir.mkdir(parents=True, exist_ok=True)
    js_dir.mkdir(parents=True, exist_ok=True)

    css_path = css_dir / "linear2html.css"
    js_path = js_dir / "linear2html.js"
    css_path.write_text(CSS, encoding="utf-8")
    js_path.write_text(JS, encoding="utf-8")

    css_href = os.path.relpath(css_path, start=html_dir).replace(os.sep, "/")
    js_href = os.path.relpath(js_path, start=html_dir).replace(os.sep, "/")
    return css_href, js_href


def build_html(
    code, conv, participants_map, all_turns, orth_turns, jeff_turns,
    orth_timings=None, jeff_timings=None, timeline_units=None,
    css_href="css/linear2html.css", js_href="js/linear2html.js", pdf_links=None, txt_links=None,
    translations_map=None, release_label=None, release_url=None,
):
    e = lambda s: html.escape(str(s)) if s else ""

    # Which module release this page was generated from — omitted entirely
    # (not "N/A") when generated outside the release pipeline, e.g. local dev.
    release_html = ""
    if release_label:
        release_html = (
            f'· <a id="release-link" data-version-json="../version.json" href="{e(release_url)}">{e(release_label)}</a>'
            if release_url
            else f'· <span>{e(release_label)}</span>'
        )

    # colour map across all speakers from both transcripts, keyed to a CSS
    # class (.spk-0.. / .spk-unknown) rather than a hex value — no per-turn
    # inline style. Placeholder codes ('?', '??', '???') always get the fixed
    # grey and don't consume a round-robin slot.
    colour_map = {}
    real_speakers = 0
    for spk, _ in all_turns:
        if spk in colour_map:
            continue
        if is_unknown_speaker(spk):
            colour_map[spk] = "spk-unknown"
        else:
            colour_map[spk] = f"spk-{real_speakers % len(SPEAKER_COLOURS)}"
            real_speakers += 1

    # ── metadata ──
    meta_items = [
        ("codice",          code),
        ("tipo",            tr(conv.get("type", ""), TYPE_LABELS)),
        ("durata",          conv.get("duration", "")),
        ("partecipanti",    conv.get("participants-number", "")),
        ("anno",            conv.get("year", "")),
        ("punto di raccolta", conv.get("collection-point", conv.get("point", ""))),
    ]
    meta_html = "\n".join(
        f'<span data-label="{e(lbl)}">{e(val)}</span>'
        for lbl, val in meta_items if val
    )

    # ── participant table ──
    speaker_list = list(colour_map.keys())
    headers, participant_rows = participant_table(participants_map, speaker_list)
    rows = []
    for spk, *values in participant_rows:
        rows.append(
            f'<tr>'
            f'<td><span class="dot {colour_map[spk]}"></span><strong>{e(spk)}</strong></td>'
            + "".join(f'<td>{e(value)}</td>' for value in values)
            + '</tr>'
        )
    table_html = (
        '<div class="table-scroll"><table><thead><tr>'
        + "".join(f'<th>{e(h)}</th>' for h in headers)
        + '</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
    ) if rows else ""

    pdf_links = pdf_links or {}
    downloads_html = ""
    download_items = []
    if pdf_links.get("orthographic"):
        download_items.append(f'<a href="{e(pdf_links["orthographic"])}" download>{e(code)} ortografico PDF</a>')
    if pdf_links.get("enriched"):
        download_items.append(f'<a href="{e(pdf_links["enriched"])}" download>{e(code)} Enriched PDF</a>')
    txt_links = txt_links or {}
    if txt_links.get("orthographic"):
        download_items.append(f'<a href="{e(txt_links["orthographic"])}" target="_blank" rel="noopener">{e(code)} ortografico TXT</a>')
    if txt_links.get("enriched"):
        download_items.append(f'<a href="{e(txt_links["enriched"])}" target="_blank" rel="noopener">{e(code)} Enriched TXT</a>')
    if download_items:
        downloads_html = f'<div class="download-links">{"".join(download_items)}</div>'

    # ── panels ──
    panels = []
    default_panel = None

    if orth_turns is not None:
        panels.append(("panel-orth", "ortografico", render_turns(orth_turns, colour_map, False, orth_timings, translations_map)))
        default_panel = default_panel or "panel-orth"

    if jeff_turns is not None:
        panels.append(("panel-jeff", "Enriched", render_turns(jeff_turns, colour_map, True, jeff_timings, translations_map)))
        default_panel = default_panel or "panel-jeff"

    toggle_html = ""
    panels_html = ""

    transcript_buttons = []
    if len(panels) > 1:
        transcript_buttons = [
            f'<button data-panel="{pid}" data-action="show-panel"'
            f'{" class=\"active\"" if pid == default_panel else ""}>{lbl}</button>'
            for pid, lbl, _ in panels
        ]
        transcript_buttons = [
            f'<span class="view-switch">{"".join(transcript_buttons)}</span>'
        ]

    time_button = ""
    if orth_timings or jeff_timings:
        time_button = '<button data-action="toggle-times">tempi</button>'

    translations_button = ""
    if translations_map:
        translations_button = '<button data-action="toggle-translations">traduzioni</button>'

    timeline_button = ""
    if timeline_units:
        timeline_button = '<button type="button" class="active" data-action="toggle-timeline">timeline</button>'

    font_controls = (
        '<button type="button" data-action="font-dec">A-</button>'
        '<button type="button" data-action="font-inc">A+</button>'
    )

    if transcript_buttons or time_button or translations_button or timeline_button or font_controls:
        sep = '<span class="toggle-sep-bar">|</span>' if transcript_buttons and (time_button or translations_button) else ""
        toggle_html = (
            f'<div class="toggle-bar">'
            f'{"".join(transcript_buttons)}<span class="toggle-sep">{sep}</span>{time_button}{translations_button}{timeline_button}{font_controls}'
            f'</div>'
        )

    for pid, _, content in panels:
        visible = ' visible' if pid == default_panel else ''
        panels_html += f'<div class="panel{visible}" id="{pid}">\n{content}\n</div>\n'

    timeline_html = ""
    if timeline_units:
        valid_points = []
        max_end = 0
        for unit in timeline_units:
            begin_ms = unit["begin"]
            end_ms = unit["end"]
            point = begin_ms if begin_ms is not None else end_ms
            finish = end_ms if end_ms is not None else begin_ms
            if point is None or finish is None:
                continue
            valid_points.append((unit["tu_idx"], point))
            max_end = max(max_end, finish)

        if valid_points and max_end > 0:
            marker_html = "".join(
                f'<span class="timeline-marker" data-tu-idx="{tu_idx}" data-ratio="{(point / max_end):.6f}"></span>'
                for tu_idx, point in valid_points
            )
            speaker_rows = []
            for spk in speaker_list:
                segments = []
                for unit in timeline_units:
                    if unit["speaker"] != spk:
                        continue
                    seg_start = unit["begin"] if unit["begin"] is not None else unit["end"]
                    seg_end = unit["end"] if unit["end"] is not None else unit["begin"]
                    if seg_start is None or seg_end is None:
                        continue
                    seg_width = max(((seg_end - seg_start) / max_end) * 100, 0.35)
                    segments.append(
                        f'<span class="speaker-segment {colour_map[spk]}" data-tu-idx="{unit["tu_idx"]}" '
                        f'data-start-ratio="{(seg_start / max_end):.6f}" '
                        f'data-end-ratio="{(seg_end / max_end):.6f}"></span>'
                    )
                if segments:
                    speaker_rows.append(
                        f'<div class="speaker-lane">'
                        f'<span class="speaker-label {colour_map[spk]}">{e(spk)}</span>'
                        f'<div class="speaker-track">{"".join(segments)}</div>'
                        f'</div>'
                    )
            speaker_map_html = f'<div class="speaker-map">{"".join(speaker_rows)}</div>' if speaker_rows else ""
            timeline_html = f"""
<div class="timeline" id="timeline">
  <div class="timeline-head">
    <span class="timeline-current">0:00</span>
    <span class="timeline-controls">
      <button type="button" data-action="zoom-out">−</button>
      <span class="timeline-zoom-label">1.0x</span>
      <button type="button" data-action="zoom-in">+</button>
      <span class="timeline-total">{e(fmt_ms(max_end))}</span>
    </span>
  </div>
  {speaker_map_html}
  <div class="timeline-track">
    <div class="timeline-track-inner">
      <div class="timeline-rail"></div>
      {marker_html}
      <div class="timeline-playhead"></div>
    </div>
  </div>
</div>
"""

    sidebar_html = f"""
<aside class="sidebar" id="sidebar">
  <button class="sidebar-close" type="button" data-action="toggle-sidebar" aria-label="Chiudi informazioni">×</button>
  <section class="sidebar-section">
    <h2>Conversazione</h2>
    <div class="meta-grid">{meta_html}</div>
  </section>
  <section class="sidebar-section participants">
    <h2>Partecipanti</h2>
    {table_html}
  </section>
</aside>
"""

    return f"""<!DOCTYPE html>
<html lang="it">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(code)} – KIParla</title>
<link rel="stylesheet" href="{e(css_href)}">
</head>
<body{(' class="has-timeline"' if timeline_html else '')}>
<button class="sidebar-toggle" type="button" data-action="toggle-sidebar" aria-controls="sidebar" aria-expanded="false">info</button>
{sidebar_html}
<div class="page">
  <aside class="left-rail">
    <h1>{e(code)}</h1>
    {toggle_html}
    {downloads_html}
  </aside>

  <div class="transcript-shell">
    <section class="transcript">
      {panels_html}
    </section>
  </div>

  <footer>
    KIParla – <a href="https://www.kiparla.it/">kiparla.it</a>
    · <a href="https://github.com/KIParla/KIParla-artifacts">GitHub</a>
    · <a href="{e(LICENSE_URL)}">{e(LICENSE_LABEL)}</a>
    {release_html}
  </footer>

</div>
{timeline_html}
<script src="{e(js_href)}"></script>
</body>
</html>
"""


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--orthographic",  help="Orthographic linear .txt file")
    ap.add_argument("--enriched",     help="Enriched linear .txt file")
    ap.add_argument("--tsv",           help="vert.tsv file for per-turn begin/end timings (optional)")
    ap.add_argument(
        "--translations",
        help="<name>.translations.json or .tsv file (optional, requires --tsv); "
             "rendered as a toggleable per-turn translation line",
    )
    ap.add_argument("--conversations", required=True, help="conversations.tsv")
    ap.add_argument("--participants",  required=True, help="participants.tsv")
    ap.add_argument("--output",        help="Output .html file")
    ap.add_argument(
        "--artifacts-root",
        help="Root of KIParla-artifacts; writes to MODULE/html/CODE.html if --output is omitted",
    )
    ap.add_argument(
        "--module",
        help="Module name for artifacts layout, e.g. KIP or ParlaTO. Defaults to metadata directory name.",
    )
    ap.add_argument(
        "--release-label",
        help="Module release this page/PDF was generated from, e.g. 'ParlaBO@v1.4.0' "
             "(shown in the HTML footer and PDF metadata table; omitted entirely, not "
             "shown as N/A, when not given — e.g. a local/manual run).",
    )
    ap.add_argument(
        "--release-url",
        help="Link target for --release-label, e.g. the GitHub release page. "
             "Ignored if --release-label is not also given.",
    )
    args = ap.parse_args()

    if not args.orthographic and not args.enriched:
        ap.error("at least one of --orthographic or --enriched is required")
    if not args.output and not args.artifacts_root:
        ap.error("either --output or --artifacts-root is required")

    src = args.orthographic or args.enriched
    code = Path(src).stem.split("_")[0]
    module_name = args.module or infer_module_name(args.conversations)
    output_path = args.output
    if not output_path:
        output_path = str(
            Path(args.artifacts_root).resolve() / module_name / "html" / f"{code}.html"
        )

    conversations = load_tsv(args.conversations)
    participants  = load_tsv(args.participants)
    conv          = conversations.get(code, {})
    if not conv:
        print(f"[warn] conversation {code} not found in {args.conversations}", file=sys.stderr)

    orth_turns = load_turns(args.orthographic) if args.orthographic else None
    jeff_turns = load_turns(args.enriched)    if args.enriched    else None

    # build unified turn list for colour assignment (preserve first-appearance order)
    all_turns: list[tuple[str, str]] = []
    seen: set[str] = set()
    for turns in filter(None, [orth_turns, jeff_turns]):
        for spk, text in turns:
            if spk not in seen:
                all_turns.append((spk, text))
                seen.add(spk)

    orth_timings = None
    jeff_timings = None
    timeline_units = None
    if args.tsv:
        timeline_units = load_tsv_units(args.tsv)
        if jeff_turns is not None:
            jeff_timings = align_turns_to_units(jeff_turns, timeline_units, "jeff_text")
        if orth_turns is not None:
            orth_timings = align_turns_to_units(orth_turns, timeline_units, "orth_text")

    translations_map = None
    if args.translations:
        if timeline_units is None:
            print("[warn] --translations requires --tsv, ignoring --translations", file=sys.stderr)
        else:
            translation_rows = load_translations(args.translations)
            translations_map = build_translations_map(translation_rows, timeline_units)

    css_href, js_href = ensure_shared_assets(output_path)
    speaker_order = list(dict.fromkeys(spk for spk, _ in all_turns))
    pdf_links = ensure_pdfs(
        output_path, code, conv, participants, speaker_order,
        orth_turns=orth_turns, jeff_turns=jeff_turns,
        orth_timings=orth_timings, jeff_timings=jeff_timings,
        translations_map=translations_map,
        release_label=args.release_label, release_url=args.release_url,
    )

    txt_links = txt_repo_links(module_name, code, args.orthographic, args.enriched)

    out = build_html(
        code, conv, participants, all_turns, orth_turns, jeff_turns,
        orth_timings=orth_timings, jeff_timings=jeff_timings, timeline_units=timeline_units,
        css_href=css_href, js_href=js_href, pdf_links=pdf_links, txt_links=txt_links,
        translations_map=translations_map,
        release_label=args.release_label, release_url=args.release_url,
    )

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(out)
    print(f"  wrote {output_path}")


if __name__ == "__main__":
    main()
