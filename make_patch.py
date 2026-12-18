#!/usr/bin/env python3
"""
make_patch.py — Generate a .patch file for a KIParla TSV from a lemmatization CSV.

Usage:
    python make_patch.py <wip_csv> <source_tsv> [<output_patch>]
    python make_patch.py --batch <wip_subdir> [<source_root>]

The lemmatization CSV (from wip/) carries corrected form/span alongside lemma/upos
annotations. This script extracts the transcription-level corrections and generates
a unified diff patch for the source TSV.

What is patched:
  - form, span columns (shared between CSV and TSV); values are stripped
  - missing speaker/tu_id values are auto-filled from CSV or neighboring tokens
  - jefferson_feats: only Lang=XXX entries from the CSV are merged in; if span
    changed, span-derived features (Intonation, Interrupted, Truncated, Volume)
    are recomputed from the new span; all other TSV features are preserved
  - Token deletions: TSV tokens absent from the CSV (e.g. second half of a merge)
    - Begin=/End= alignment is auto-transferred to neighboring tokens where possible
    - prolongations/pace/guesses/overlaps are auto-transferred to the preceding
      kept token when its form was extended by exactly the dropped token's form
      (a clean merge), with char positions shifted by the length gained
  - Token additions: CSV tokens absent from the TSV are listed in the recap only
  - `id`: recomputed as a monotonic 0-based position within each TU, from final
    row order — independent of `token_id`, whose numeric suffix stays stable/
    creation-order and can go out of sequence after a split or add
  - `unit` column: dropped from the output (pure duplicate of `tu_id`)

What is NOT patched:
  - `type` (annotation-only classification, not derived here)
  - Lemma/upos (annotation-only, not in source TSV)
  - Annotation sub-token rows (numeric token_id + letter suffix, e.g. 4-7a)

Output:
  patches/<CORPUS>/<FILE>.vert.tsv.patch   — apply with: git apply <patch>
  patches/<CORPUS>/<FILE>.vert.tsv.recap.md — manual follow-up actions, ordered by row

Validation:
  - Every token in both CSV and TSV must have non-empty span and form values

Batch mode:
  - Given a wip subfolder (e.g. wip/KIP), patches all *.csv files inside it
  - Source TSV paths are inferred as ../<CORPUS>/tsv/<FILE>.vert.tsv unless
    <source_root> is provided explicitly

The output patch can be applied with:
    cd <KIP-module-dir> && git apply ../lemmatization-project/patches/KIP/BOA1007.vert.tsv.patch
"""

import csv
import io
import sys
import difflib
import re
import tempfile
from datetime import date
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from unit_check import check_units
from variety import is_syntactic
from wip2tsv import annotate as annotate_pos
from jefferson_feats import (
    SPAN_DERIVED_FEAT_KEYS,
    parse_feats,
    format_feats,
    feats_from_span,
    form_from_span,
    has_space_after_no,
    row_transcription_feats,
)

PATCHABLE_COLS = ['span', 'form']
# Feature columns the wip CSV owns key by key: the CSV value of each of these keys
# replaces the TSV's (and a key absent from the CSV is removed), every other key of
# the TSV column is kept as it is and in its order.
CSV_OWNED_KEYS = {
    'code_variation': ('Language', 'Dialect', 'ItalianLemma'),
    'meta_label': ('NormForm',),
}
# Variation keys that used to be written to jefferson_feats (old wip schema, before
# the CSV had a code_variation column): removed from it once the CSV has the column.
LEGACY_JF_VARIATION_KEYS = ('Lang', 'Language', 'Dialect', 'ItalianLemma')


def update_owned_feats(tsv_value: str, csv_value: str, keys: tuple[str, ...]) -> str:
    """Merge the CSV-owned `keys` of a feature column into the TSV value."""
    merged = parse_feats(tsv_value)
    csv_feats = parse_feats(csv_value)
    for key in keys:
        if key in csv_feats:
            merged[key] = csv_feats[key]
        else:
            merged.pop(key, None)
    return format_feats(merged)
# TSV-only columns that may need manual attention after structural changes
MANUAL_COLS = ['prolongations', 'pace', 'guesses', 'overlaps']

# pace/guesses/overlaps encode zero-based char positions over `form` as
# `<start>-<end>`, optionally with a `Fast=`/`Slow=` prefix (pace) or a
# `(group_id)` suffix (pace/overlaps) — see README's vert.tsv column
# reference. prolongations uses `<char_id>x<count>`.
_POS_PAIR_RE = re.compile(r'(\d+)-(\d+)')
_PROLONG_RE = re.compile(r'(\d+)x(\d+)')


def _shift_positions(value: str, offset: int) -> str:
    """Shift every `<start>-<end>` char-position pair in *value* by *offset*."""
    return _POS_PAIR_RE.sub(lambda m: f'{int(m.group(1)) + offset}-{int(m.group(2)) + offset}', value)


def _shift_prolongations(value: str, offset: int) -> str:
    """Shift every `<char_id>x<count>` pair in *value* by *offset*."""
    return _PROLONG_RE.sub(lambda m: f'{int(m.group(1)) + offset}x{m.group(2)}', value)


_POSITIONAL_COL_SHIFTERS = {
    'pace': _shift_positions,
    'guesses': _shift_positions,
    'overlaps': _shift_positions,
    'prolongations': _shift_prolongations,
}


# One span entry: optional `Fast=`/`Slow=` prefix (pace), `<start>-<end>`,
# optional `(group_id)` suffix (pace/overlaps).
_SPAN_ENTRY_RE = re.compile(r'^(?P<prefix>[A-Za-z]+=)?(?P<start>\d+)-(?P<end>\d+)(?P<suffix>\(.*\))?$')


def _merge_positional_feature(prev_value: str, dropped_value: str, offset: int, col: str) -> str:
    """Shift *dropped_value* (from a token being merged away) by *offset*
    characters and append it to *prev_value*.

    For pace/guesses/overlaps, if the shifted span picks up exactly where
    the kept token's last span of the same kind (prefix + group id) left
    off, or starts inside it (the kept span can run past the original form,
    e.g. `0-8` on a 7-char form) — the normal case for a token that was itself one continuous
    slow/fast/overlap span — the two are collapsed into one continuous
    span instead of two adjacent comma-separated entries (`Slow=0-4(0)` +
    `Slow=4-7(0)` → `Slow=0-7(0)`, not `Slow=0-4(0),Slow=4-7(0)`).
    """
    shifted = _POSITIONAL_COL_SHIFTERS[col](dropped_value, offset)
    if prev_value in ('_', ''):
        return shifted
    if col == 'prolongations':
        return f'{prev_value},{shifted}'

    prev_entries = prev_value.split(',')
    shifted_entries = shifted.split(',')
    last = _SPAN_ENTRY_RE.match(prev_entries[-1])
    first_new = _SPAN_ENTRY_RE.match(shifted_entries[0])
    if (last and first_new
            and last.group('prefix') == first_new.group('prefix')
            and last.group('suffix') == first_new.group('suffix')
            and int(first_new.group('start')) <= int(last.group('end'))):
        prev_entries[-1] = (
            f"{last.group('prefix') or ''}{last.group('start')}-"
            f"{max(int(last.group('end')), int(first_new.group('end')))}"
            f"{last.group('suffix') or ''}"
        )
        shifted_entries = shifted_entries[1:]
    return ','.join(prev_entries + shifted_entries)

# Legacy curly-brace enriched notation: {P} for shortpause, {tag}/{multi_word_tag}
# for non-verbal-behavior (spaces stored as underscores). normalize.py's decision
# is to preserve literal (.)/((tag)) notation rather than rewrite it — see
# meta_tag()'s docstring. Some wip/*.csv rows a lemmatizer never touched still
# carry the legacy form copied verbatim from an older TSV pull; without this,
# comparing them against a (correctly literal) source TSV would look like a
# genuine edit and silently reintroduce the legacy notation into the corpus.
_LEGACY_TAG_RE = re.compile(r'^\{([^{}]+)\}$')


def normalize_legacy_pause_nvb(value: str) -> str:
    """Canonicalize legacy {P}/{tag} notation to literal (.)/((tag)).

    Leaves everything else untouched, including the lemmatization project's
    own CoNLL-U placeholder forms ([PAUSE]/[NVB]), which are a distinct,
    intentional convention for the `form` column and not a legacy notation.
    """
    if value == '{P}':
        return '(.)'
    m = _LEGACY_TAG_RE.match(value)
    if m:
        return '((' + m.group(1).replace('_', ' ') + '))'
    return value


def is_missing(value: str | None) -> bool:
    return value is None or value.strip() in {'', '_'}


def source_has_pos(tsv_rows: list[dict]) -> bool:
    """True if the source TSV already carries lemma/upos (or syntactic rows)."""
    return any(
        is_syntactic(r) or not is_missing(r.get('lemma')) or not is_missing(r.get('upos'))
        for r in tsv_rows
    )


def add_pos(csv_p: Path, lines: list[str], eol: str) -> tuple[list[str] | None, list[str]]:
    """Add lemma/upos from the CSV to TSV `lines`, with wip2tsv.annotate.

    Returns (new_lines, []) or (None, problems) if CSV and TSV disagree on the tokens.
    """
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / 'in.tsv', Path(tmp) / 'out.tsv'
        src.write_bytes(''.join(lines).encode('utf-8'))
        stats = annotate_pos(csv_p, src, dst)
        if stats['problems']:
            return None, stats['problems']
        out = dst.read_bytes().decode('utf-8')
    if eol != '\n':
        out = out.replace('\n', eol)
    return out.splitlines(keepends=True), []


def is_subtoken(token_id: str) -> bool:
    """Annotation sub-token rows (4-7a, 4-7b) are not source TSV tokens.

    Keep lexical token ids such as ``12bis``; only the numeric-hyphen-letter
    pattern is treated as an annotation-internal subtoken.
    """
    return bool(re.fullmatch(r'\d+-\d+[A-Za-z]', token_id))


def read_csv(path: Path) -> dict[str, dict]:
    """Return {token_id: row_dict} in insertion order, skipping sub-token rows.
    Handles BOM. All values are stripped of leading/trailing whitespace.
    """
    rows = {}
    with open(path, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            tid = row['token_id'].strip()
            if not is_subtoken(tid):
                row = {k: (v or '').strip() for k, v in row.items()}
                # Fold `space_after` into the working feature string if SpaceAfter=No
                # isn't already there so update_jefferson_feats checks elisions uniformly.
                if row.get('space_after') == 'SpaceAfter=No':
                    feat_key = 'transcription_feats' if 'transcription_feats' in row else 'jefferson_feats'
                    jf = [x for x in row.get(feat_key, '_').split('|') if x not in ('', '_')]
                    if 'SpaceAfter=No' not in jf:
                        jf.append('SpaceAfter=No')
                    row[feat_key] = '|'.join(jf)
                rows[tid] = row
    return rows


def validate_required_token_fields(rows: list[dict] | dict[str, dict], source_name: str) -> None:
    """Fail if any token has an empty span/form after normalization."""
    items = rows.items() if isinstance(rows, dict) else (
        (row.get('token_id', '?'), row) for row in rows
    )
    for token_id, row in items:
        for field in ('span', 'form'):
            value = row.get(field, '')
            if not value.strip():
                raise ValueError(
                    f"{source_name}: token `{token_id}` has empty `{field}`"
                )


def read_tsv(path: Path) -> tuple[list[str], list[dict], list[str], str]:
    """Return (header_cols, row_dicts_ordered, raw_lines, eol).
    Opens in binary mode to preserve original line endings (CRLF or LF).
    """
    raw_bytes = path.read_bytes()
    eol = '\r\n' if b'\r\n' in raw_bytes else '\n'
    lines = raw_bytes.decode('utf-8').splitlines(keepends=True)
    header = lines[0].rstrip('\r\n').split('\t')
    rows = []
    for line in lines[1:]:
        parts = line.rstrip('\r\n').split('\t')
        rows.append(dict(zip(header, parts)))
    return header, rows, lines, eol


def parse_align(s: str) -> dict[str, str]:
    """'Begin=4.696|End=5.034' → {'Begin': '4.696', 'End': '5.034'}"""
    if not s or s == '_':
        return {}
    d = {}
    for part in s.split('|'):
        if '=' in part:
            k, v = part.split('=', 1)
            d[k] = v
    return d


def format_align(d: dict[str, str]) -> str:
    """{'Begin': '4.696', 'End': '5.034'} → 'Begin=4.696|End=5.034'"""
    if not d:
        return '_'
    parts = []
    for k in ('Begin', 'End'):
        if k in d:
            parts.append(f'{k}={d[k]}')
    for k, v in d.items():
        if k not in ('Begin', 'End'):
            parts.append(f'{k}={v}')
    return '|'.join(parts)


def row_to_line(row: dict, header: list[str], eol: str) -> str:
    return '\t'.join(row.get(c, '_') for c in header) + eol



def update_jefferson_feats(tsv_value: str, csv_value: str, span_changed: bool,
                           new_span: str, old_span: str = '',
                           old_form: str = '', new_form: str = '',
                           csv_has_variation: bool = False) -> str:
    """Compute the patched jefferson_feats / transcription_feats for a kept token.

    Rules:
    - If the CSV has no `code_variation` column, only `Lang=XXX` from the CSV is
      considered. Once it does, variation keys are owned by `code_variation` and
      legacy keys left in `jefferson_feats` (`LEGACY_JF_VARIATION_KEYS`) are removed.
    - If span changed: span-derived features (SPAN_DERIVED_FEAT_KEYS) are recomputed
      from new_span and replace their counterparts in the TSV value — *unless* a
      feature (Volume, in practice) wasn't derivable from old_span either, meaning
      it was inherited from a wider multi-token °...° span the edited token merely
      sits inside (only that span's boundary tokens carry a literal `°` — see
      feats_from_span); in that case this token-local edit tells us nothing new
      about it, so it's carried over rather than silently dropped.
    - Non-span features (ProsodicLink, SpaceAfter, NormForm, …) are preserved from
      the TSV (NormForm= is synced separately from CSV).
    - SpaceAfter=No from the CSV is also merged in (an elision such as "l'" is
      glued to the next token). A token carrying SpaceAfter=No is an elision, not
      a truncated word, so a Truncated=Yes derived only from its trailing
      apostrophe is dropped.
    - An elision replaced by a full word (form `c'` → `cioè`) loses the SpaceAfter=No
      it had, unless the CSV carries it: the word is not glued to the next token.
    """
    tsv_feats = parse_feats(tsv_value)
    csv_feats = parse_feats(csv_value)

    if span_changed:
        derived = feats_from_span(new_span)
        old_derived = feats_from_span(old_span)
        merged = {k: v for k, v in tsv_feats.items() if k not in SPAN_DERIVED_FEAT_KEYS}
        for key in SPAN_DERIVED_FEAT_KEYS:
            if key in derived:
                merged[key] = derived[key]
            elif key not in old_derived and key in tsv_feats:
                merged[key] = tsv_feats[key]
    else:
        merged = dict(tsv_feats)

    if csv_has_variation:
        for key in LEGACY_JF_VARIATION_KEYS:
            merged.pop(key, None)
    elif 'Lang' in csv_feats:
        merged['Lang'] = csv_feats['Lang']

    if csv_feats.get('SpaceAfter') == 'No':
        merged['SpaceAfter'] = 'No'
    elif old_form.endswith("'") and new_form and not new_form.endswith("'"):
        merged.pop('SpaceAfter', None)
    if merged.get('SpaceAfter') == 'No':
        merged.pop('Truncated', None)
    if ('Continues' in merged or 'CoCompletes' in merged) and not new_form.endswith('~'):
        merged.pop('Interrupted', None)
    return format_feats(merged)


def infer_type(csv_row: dict) -> str:
    """Infer a sensible TSV type for a newly inserted token."""
    span = csv_row.get('span', '')
    form = csv_row.get('form', '')
    # Accept both the current (.)/((...)) notation and the legacy {P}/{tag}
    # notation, since wip/*.csv files not yet reprocessed through the
    # tools/ pipeline may still use the old form.
    if span in ('(.)', '{P}') or form in ('(.)', '{P}', '[PAUSE]'):
        return 'shortpause'
    if (
        (span.startswith('((') and span.endswith('))'))
        or (span.startswith('{') and span.endswith('}'))
        or form in ('[NVB]',)
    ):
        return 'nonverbalbehavior'
    if form == 'x':
        return 'unknown'
    return 'linguistic'


def infer_missing_metadata(
    field: str,
    csv_row: dict,
    current_row: dict | None = None,
    prev_row: dict | None = None,
    next_row: dict | None = None,
) -> str:
    """Fill missing speaker/tu_id conservatively from CSV or neighboring rows."""
    current_row = current_row or {}

    csv_value = csv_row.get(field, '_')
    if not is_missing(csv_value):
        return csv_value

    current_value = current_row.get(field, '_')
    if not is_missing(current_value):
        return current_value

    prev_value = prev_row.get(field, '_') if prev_row is not None else '_'
    next_value = next_row.get(field, '_') if next_row is not None else '_'

    if field == 'speaker':
        current_tu = current_row.get('tu_id', '_')
        prev_same_tu = (
            prev_row is not None and not is_missing(current_tu)
            and prev_row.get('tu_id') == current_tu
            and not is_missing(prev_value)
        )
        next_same_tu = (
            next_row is not None and not is_missing(current_tu)
            and next_row.get('tu_id') == current_tu
            and not is_missing(next_value)
        )
        if prev_same_tu:
            return prev_value
        if next_same_tu:
            return next_value

    if not is_missing(prev_value) and prev_value == next_value:
        return prev_value
    if not is_missing(prev_value) and is_missing(next_value):
        return prev_value
    if not is_missing(next_value) and is_missing(prev_value):
        return next_value

    return '_'


def make_added_row(
    csv_row: dict,
    tsv_header: list[str],
    prev_row: dict | None = None,
    next_row: dict | None = None,
) -> dict:
    """Build a new TSV row for a token present in CSV but absent in TSV."""
    row = {c: '_' for c in tsv_header}
    row['token_id'] = csv_row['token_id']
    row['span'] = normalize_legacy_pause_nvb(csv_row.get('span', '_') or '_')
    csv_form = csv_row.get('form', '_') or '_'
    if csv_form in ('[PAUSE]', '[NVB]'):
        row['form'] = row['span']  # CoNLL-U placeholder — mirror span, see PATCHABLE_COLS loop
    else:
        row['form'] = normalize_legacy_pause_nvb(csv_form)
    row['tu_id'] = infer_missing_metadata(
        field='tu_id',
        csv_row=csv_row,
        current_row=row,
        prev_row=prev_row,
        next_row=next_row,
    )

    # transcription_feats / jefferson_feats for new tokens: span-derived features + Lang/NormForm
    feat_col = 'transcription_feats' if 'transcription_feats' in row else 'jefferson_feats'
    span_feats = feats_from_span(row['span'])
    csv_jf = parse_feats(row_transcription_feats(csv_row))
    if 'code_variation' not in csv_row and 'Lang' in csv_jf:
        span_feats['Lang'] = csv_jf['Lang']
    if 'code_variation' in row and 'code_variation' in csv_row:
        row['code_variation'] = update_owned_feats('_', csv_row.get('code_variation', '_'), CSV_OWNED_KEYS['code_variation'])
    csv_norm = (
        parse_feats(csv_row.get('meta_label', '_')).get('NormForm')
        or csv_jf.get('NormForm')
    )
    if 'meta_label' in row:
        if csv_norm:
            row['meta_label'] = format_feats({'NormForm': csv_norm})
    elif csv_norm:
        span_feats['NormForm'] = csv_norm
    if 'space_after' in row:
        row['space_after'] = 'SpaceAfter=No' if has_space_after_no(csv_row) else '_'
    elif has_space_after_no(csv_row):
        span_feats['SpaceAfter'] = 'No'
    if has_space_after_no(csv_row):
        # Match update_jefferson_feats: SpaceAfter=No marks an elision, not a truncated word.
        span_feats.pop('Truncated', None)
    if feat_col in row:
        row[feat_col] = format_feats(span_feats)
    if 'type' in row:
        row['type'] = infer_type(csv_row)

    row['speaker'] = infer_missing_metadata(
        field='speaker',
        csv_row=csv_row,
        current_row=row,
        prev_row=prev_row,
        next_row=next_row,
    )

    return row


def _build_new_rows(
    csv_rows: dict[str, dict],
    tsv_header: list[str],
    tsv_rows: list[dict],
    eol: str,
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """
    Produce corrected row dicts and structured recap data grouped by change type.

    Returns:
        final_rows:   list of dicts in TSV column order (with corrections applied)
        change_items: one dict per changed field  — {token_id, field, before, after}
        drop_items:   one dict per dropped token  — {token_id, tu_id, span, form,
                                                      jefferson_feats, notes: list[str]}
        add_items:    one dict per added token    — {token_id, tu_id, span, form,
                                                      jefferson_feats, type, notes: list[str]}
    """
    col_set = set(tsv_header)
    change_items: list[dict] = []
    drop_items: list[dict] = []
    add_items: list[dict] = []

    new_rows: list[dict] = []
    kept_rows_by_id: dict[str, dict] = {}
    pending_begin: str | None = None
    pending_begin_tu: str | None = None
    pending_begin_source: dict | None = None   # drop_item that owns the pending Begin

    # Units that retain at least one token (kept or added) in the CSV.
    # When an entire unit is removed, its Begin=/End= timestamps vanish with it
    # and must never be transferred across unit boundaries.
    surviving_tus: set[str] = {
        r.get('tu_id', '') for r in csv_rows.values() if not is_missing(r.get('tu_id'))
    }
    surviving_tus |= {
        r.get('tu_id', '') for r in tsv_rows if r.get('token_id', '') in csv_rows
    }

    tsv_ids_seen: set[str] = set()

    for idx, tsv_row in enumerate(tsv_rows):
        tid = tsv_row.get('token_id', '')
        cur_tu = tsv_row.get('tu_id', '')

        if tid not in csv_rows:
            # ── DROPPED token ────────────────────────────────────────────────
            align_d = parse_align(tsv_row.get('align', '_'))
            notes: list[str] = []
            whole_unit_dropped = bool(cur_tu) and cur_tu not in surviving_tus

            if whole_unit_dropped:
                notes.append(f"✅ unità `{cur_tu}` eliminata")
            else:
                if 'End' in align_d:
                    prev_same_tu = (
                        new_rows[-1]
                        if new_rows and new_rows[-1].get('tu_id') == cur_tu
                        else None
                    )
                    if prev_same_tu is not None:
                        prev_align = parse_align(prev_same_tu.get('align', '_'))
                        if 'End' not in prev_align:
                            prev_align['End'] = align_d['End']
                            prev_same_tu['align'] = format_align(prev_align)
                            notes.append(f"✅ End={align_d['End']} → `{prev_same_tu['token_id']}`")
                        else:
                            notes.append(
                                f"❌ End conflict: End={align_d['End']} but "
                                f"`{prev_same_tu['token_id']}` already has End={prev_align['End']}"
                            )
                    else:
                        notes.append(f"❌ End={align_d['End']} — no previous token")

                if 'Begin' in align_d:
                    if pending_begin is not None and pending_begin_tu == cur_tu:
                        notes.append(
                            f"❌ Begin conflict: pending Begin={pending_begin} "
                            f"overwritten by Begin={align_d['Begin']}"
                        )
                    pending_begin = align_d['Begin']
                    pending_begin_tu = cur_tu

            manual_losses = {c: tsv_row[c] for c in MANUAL_COLS if c in tsv_row and tsv_row[c] != '_'}

            # If this token's content was appended onto the immediately
            # preceding kept token's form (a clean merge, e.g. "elle"+"due"
            # → "elledue" — the documented "second half of a merge" case),
            # transfer its positional features instead of just losing them,
            # shifting char positions by the length of the kept token's
            # original form.
            transferred: set[str] = set()
            if manual_losses and not whole_unit_dropped and new_rows and new_rows[-1].get('tu_id') == cur_tu:
                prev = new_rows[-1]
                dropped_form = tsv_row.get('form', '')
                prev_form = prev.get('form', '')
                if dropped_form and prev_form.endswith(dropped_form) and len(prev_form) > len(dropped_form):
                    offset = len(prev_form) - len(dropped_form)
                    for col, value in manual_losses.items():
                        prev[col] = _merge_positional_feature(prev.get(col, '_'), value, offset, col)
                        notes.append(f"✅ {col}=`{value}` → `{prev['token_id']}` (shifted +{offset})")
                        transferred.add(col)

            # A pace/guess span is stored per token (`Slow=0-4(0)` on every
            # token it covers). A dropped token that sits inside such a span,
            # with the same span continuing on the kept tokens on both sides,
            # takes nothing with it: the neighbours already carry the span.
            def _span_keys(value: str) -> set[tuple]:
                keys = set()
                for entry in value.split(','):
                    m = _SPAN_ENTRY_RE.match(entry)
                    if m:
                        keys.add((m.group('prefix'), m.group('suffix')))
                return keys

            prev_kept = new_rows[-1] if new_rows else None
            next_kept = next((r for r in tsv_rows[idx + 1:] if r.get('token_id', '') in csv_rows), None)
            for c in ('pace', 'guesses'):
                if c in manual_losses and c not in transferred and prev_kept and next_kept:
                    keys = _span_keys(manual_losses[c])
                    if keys and keys <= _span_keys(prev_kept.get(c, '_')) \
                            and keys <= _span_keys(next_kept.get(c, '_')):
                        notes.append(f"✅ {c}=`{manual_losses[c]}` già coperto dai token vicini")
                        transferred.add(c)

            for c, v in manual_losses.items():
                if c not in transferred:
                    notes.append(f"⚠️ {c}=`{v}`")

            drop_item: dict = {
                'token_id': tid,
                'tu_id': tsv_row.get('tu_id', '?'),
                'span': tsv_row.get('span', '_'),
                'form': tsv_row.get('form', '_'),
                'jefferson_feats': row_transcription_feats(tsv_row),
                'old_row': dict(tsv_row),
                'notes': notes,
                # CSV row that absorbed this drop (for the `merge` column)
                'anchor': (
                    new_rows[-1]['token_id']
                    if not whole_unit_dropped and new_rows and new_rows[-1].get('tu_id') == cur_tu
                    else None
                ),
            }
            drop_items.append(drop_item)
            if not whole_unit_dropped and 'Begin' in align_d:
                pending_begin_source = drop_item
            continue

        # ── KEPT token ────────────────────────────────────────────────────────
        new_row = dict(tsv_row)
        old_row_snapshot = dict(tsv_row)
        tsv_ids_seen.add(tid)
        csv_row = csv_rows[tid]

        any_content_changed = False
        span_changed = False
        form_changed = False
        span_pending = False
        for col in PATCHABLE_COLS:
            if col in col_set and col in csv_row:
                raw_val = csv_row[col]
                if col == 'span' and raw_val == '_':
                    # span still to be filled in by hand in the CSV: it is a
                    # placeholder, never a value to write into the corpus.
                    span_pending = True
                    continue
                if col == 'form' and raw_val in ('[PAUSE]', '[NVB]'):
                    # [PAUSE]/[NVB] are the lemmatization project's own
                    # CoNLL-U placeholder forms (see conllu2wip.py) — not
                    # meant for the corpus `form` column. Per the
                    # normalize.py decision (literal notation, form==span
                    # for pause/NVB tokens), mirror the token's own span
                    # instead of writing the placeholder into the corpus.
                    # `span` is processed first (PATCHABLE_COLS order), so
                    # new_row['span'] already reflects this same update.
                    new_val = new_row.get('span', '')
                else:
                    new_val = normalize_legacy_pause_nvb(raw_val)
                old_val = new_row.get(col, '')
                if new_val and new_val != old_val:
                    new_row[col] = new_val
                    any_content_changed = True
                    if col == 'span':
                        span_changed = True
                    elif col == 'form':
                        form_changed = True

        # An `unknown` token whose span was transcribed (no longer x-only)
        # is now an ordinary linguistic token.
        if (
            'type' in col_set
            and span_changed
            and old_row_snapshot.get('type') == 'unknown'
            and not re.fullmatch(r'x+', new_row.get('span', ''))
        ):
            new_row['type'] = 'linguistic'

        feat_col = (
            'transcription_feats' if 'transcription_feats' in col_set
            else ('jefferson_feats' if 'jefferson_feats' in col_set else None)
        )
        if feat_col is not None:
            old_jf = new_row.get(feat_col, '_')
            old_sa = new_row.get('space_after', '_')
            combined_old_jf = old_jf
            if 'space_after' in col_set and old_sa == 'SpaceAfter=No':
                d_old = parse_feats(old_jf)
                d_old['SpaceAfter'] = 'No'
                combined_old_jf = format_feats(d_old)
            new_jf = update_jefferson_feats(
                tsv_value=combined_old_jf,
                csv_value=row_transcription_feats(csv_row),
                span_changed=span_changed,
                new_span=new_row.get('span', '_'),
                old_span=old_row_snapshot.get('span', '_'),
                old_form=old_row_snapshot.get('form', ''),
                new_form=new_row.get('form', ''),
                csv_has_variation='code_variation' in csv_row,
            )
            if 'space_after' in col_set:
                d_new = parse_feats(new_jf)
                new_sa = 'SpaceAfter=No' if d_new.pop('SpaceAfter', None) == 'No' else '_'
                new_jf = format_feats(d_new)
                if new_sa != old_sa:
                    new_row['space_after'] = new_sa
                    any_content_changed = True
            # On v2 TSVs (no `meta_label` column), NormForm= lives in transcription_feats
            if 'meta_label' not in col_set and ('meta_label' in csv_row or 'transcription_feats' in csv_row):
                norm_val = (
                    parse_feats(csv_row.get('meta_label', '_')).get('NormForm')
                    or parse_feats(row_transcription_feats(csv_row)).get('NormForm')
                )
                d_norm = parse_feats(new_jf)
                if norm_val:
                    d_norm['NormForm'] = norm_val
                else:
                    d_norm.pop('NormForm', None)
                new_jf = format_feats(d_norm)
            if new_jf != old_jf:
                new_row[feat_col] = new_jf
                any_content_changed = True

        for owned_col, owned_keys in CSV_OWNED_KEYS.items():
            if owned_col in col_set and owned_col in csv_row:
                old_val = new_row.get(owned_col, '_')
                new_val = update_owned_feats(old_val, csv_row.get(owned_col, '_'), owned_keys)
                if new_val != old_val:
                    new_row[owned_col] = new_val
                    any_content_changed = True

        prev_kept_row = new_rows[-1] if new_rows else None
        next_kept_row = None
        for lookahead_row in tsv_rows[idx + 1:]:
            lookahead_tid = lookahead_row.get('token_id', '')
            if lookahead_tid in csv_rows:
                next_kept_row = lookahead_row
                break

        for field in ('tu_id', 'speaker'):
            if field in col_set and is_missing(new_row.get(field, '_')):
                inferred_value = infer_missing_metadata(
                    field=field,
                    csv_row=csv_row,
                    current_row=new_row,
                    prev_row=prev_kept_row,
                    next_row=next_kept_row,
                )
                if not is_missing(inferred_value):
                    new_row[field] = inferred_value
                    any_content_changed = True

        if pending_begin is not None:
            if pending_begin_tu == cur_tu:
                align_d = parse_align(new_row.get('align', '_'))
                if 'Begin' not in align_d:
                    align_d['Begin'] = pending_begin
                    new_row['align'] = format_align(align_d)
                    if pending_begin_source is not None:
                        pending_begin_source['notes'].append(
                            f"✅ Begin={pending_begin} → `{tid}`"
                        )
                else:
                    if pending_begin_source is not None:
                        pending_begin_source['notes'].append(
                            f"❌ Begin={pending_begin} conflict: `{tid}` already has "
                            f"Begin={align_d['Begin']}"
                        )
            pending_begin = None
            pending_begin_tu = None
            pending_begin_source = None

        new_rows.append(new_row)
        kept_rows_by_id[tid] = new_row

        # Snapshot deferred: new_row may still be modified by ADD section (align)
        if any_content_changed:
            change_notes: list[str] = []
            if span_pending:
                change_notes.append('⚠️ span `_` nel CSV: da compilare, span del TSV non toccato')
            if form_changed and not span_changed:
                # Check whether the new form is derivable from the (unchanged) span
                span = new_row.get('span', '_')
                expected_form = form_from_span(span)
                if expected_form is not None and new_row.get('form') != expected_form:
                    change_notes.append('⚠️ forma non derivabile dallo span — verifica manuale')
            change_items.append({
                'token_id': tid,
                'tu_id': tsv_row.get('tu_id', '?'),
                'old_row': old_row_snapshot,
                'new_row': new_row,   # mutable ref — finalized after ADD section
                'notes': change_notes,
            })

    # Tokens in CSV but not in TSV (ADD)
    final_rows: list[dict] = []
    final_ids = list(csv_rows)
    for pos, tid in enumerate(final_ids):
        if tid in kept_rows_by_id:
            final_rows.append(kept_rows_by_id[tid])
            continue

        csv_row = csv_rows[tid]
        prev_row = final_rows[-1] if final_rows else None
        next_row = None
        for next_tid in final_ids[pos + 1:]:
            if next_tid in kept_rows_by_id:
                next_row = kept_rows_by_id[next_tid]
                break

        new_row = make_added_row(csv_row, tsv_header, prev_row=prev_row, next_row=next_row)
        notes = []

        if prev_row is not None and prev_row.get('tu_id') == new_row.get('tu_id'):
            prev_align = parse_align(prev_row.get('align', '_'))
            if 'End' in prev_align:
                new_align = parse_align(new_row.get('align', '_'))
                new_align['End'] = prev_align.pop('End')
                prev_row['align'] = format_align(prev_align)
                new_row['align'] = format_align(new_align)
                notes.append(f"✅ End={new_align['End']} ← `{prev_row['token_id']}`")

        if next_row is not None and next_row.get('tu_id') == new_row.get('tu_id'):
            next_align = parse_align(next_row.get('align', '_'))
            new_align = parse_align(new_row.get('align', '_'))
            if 'Begin' in next_align and 'Begin' not in new_align:
                new_align['Begin'] = next_align.pop('Begin')
                next_row['align'] = format_align(next_align)
                new_row['align'] = format_align(new_align)
                notes.append(f"✅ Begin={new_align['Begin']} ← `{next_row['token_id']}`")

        # Only the first/last token of a TU is expected to carry Begin=/End=
        # at all (see README's `align` column) — an added token strictly
        # inside a TU has correct (empty) alignment as-is and needs no
        # manual check.
        is_tu_first = prev_row is None or prev_row.get('tu_id') != new_row.get('tu_id')
        is_tu_last = next_row is None or next_row.get('tu_id') != new_row.get('tu_id')
        final_align = parse_align(new_row.get('align', '_'))
        if (is_tu_first and 'Begin' not in final_align) or (is_tu_last and 'End' not in final_align):
            notes.append("⚠️ verifica allineamento manualmente")

        final_rows.append(new_row)
        add_items.append({
            'token_id': tid,
            'tu_id': new_row.get('tu_id', '?'),
            'span': new_row.get('span', '_'),
            'form': new_row.get('form', '_'),
            'jefferson_feats': row_transcription_feats(new_row),
            'type': new_row.get('type', '_'),
            'new_row': dict(new_row),
            'notes': notes,
        })

    # `id` is recomputed as a monotonic per-TU position, independent of
    # `token_id`'s suffix — splits/adds keep token_id stable (creation-order,
    # possibly out of sequence) while `id` always reflects true row order.
    if 'id' in col_set:
        next_id_by_tu: dict[str, int] = {}
        for row in final_rows:
            tu = row.get('tu_id', '_')
            row['id'] = str(next_id_by_tu.get(tu, 0))
            next_id_by_tu[tu] = int(row['id']) + 1

    return final_rows, change_items, drop_items, add_items


def build_new_rows(
    csv_rows: dict[str, dict],
    tsv_header: list[str],
    tsv_rows: list[dict],
    eol: str,
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """``_build_new_rows`` on the transcription rows, then the syntactic rows back.

    The ``syntactic`` rows of the TSV (components of multiword tokens, ``5-7a``) are not
    in the transcription and the CSV sub-token rows are skipped by ``read_csv``, so the
    diff must not see them: they would all look like dropped tokens. They travel with
    their surface token; those of a token that no longer exists are reported as dropped.
    `id` is computed on the transcription rows only (a syntactic row keeps its own).
    """
    main_rows = [r for r in tsv_rows if not is_syntactic(r)]
    children: dict[str, list[dict]] = {}
    for r in tsv_rows:
        if is_syntactic(r):
            children.setdefault(r['token_id'][:-1], []).append(r)

    final_rows, change_items, drop_items, add_items = _build_new_rows(
        csv_rows, tsv_header, main_rows, eol)
    if not children:
        return final_rows, change_items, drop_items, add_items

    out: list[dict] = []
    for row in final_rows:
        out.append(row)
        out.extend(children.pop(row['token_id'], []))
    for orphans in children.values():
        for r in orphans:
            drop_items.append({
                'token_id': r['token_id'], 'tu_id': r.get('tu_id', '_'),
                'span': r.get('span', '_'), 'form': r.get('form', '_'),
                'jefferson_feats': row_transcription_feats(r),
                'notes': ['❌ syntactic row of a token that no longer exists'],
            })
    return out, change_items, drop_items, add_items


def _mc(value: str) -> str:
    """Escape | in a Markdown table cell (| breaks column parsing)."""
    return value.replace('|', '\\|')


def _row_to_tsv(row: dict, header: list[str]) -> str:
    return '\t'.join(row.get(c, '_') for c in header)


def _status_icon(notes: list[str]) -> str:
    if any(note.startswith('❌') for note in notes):
        return '❌'
    if any(note.startswith('⚠️') for note in notes):
        return '⚠️'
    return '✅'


# Plain-text tags, not emoji: emoji glyph width is inconsistent across
# fonts/renderers (variation selectors, ambiguous East Asian Width), which
# breaks monospace column alignment in the raw Markdown source. ASCII tags
# align predictably with any character-counting formatter.
LIVELLO_LABEL = {
    '✅': '[OK] gestito automaticamente',
    '⚠️': '[WARN] verifica manuale',
    '❌': '[FAIL] conflitto',
}

TIPO_LABEL = {
    'change': '[MOD] modifica',
    'drop':   '[DEL] eliminazione',
    'add':    '[ADD] aggiunta',
}

# Columns shown in their own dedicated table columns; everything else that
# differs lands in "altro".
_RECAP_OWN_COLS = {'token_id', 'id', 'span', 'form'}


def _cell(type_: str, col: str, old_row: dict | None, new_row: dict | None) -> str:
    """Render one field as a recap table cell: `prima` → `dopo` for a change,
    a single backticked value for add/drop, or '' if there's nothing to show."""
    if type_ == 'change':
        ov, nv = old_row.get(col, '_'), new_row.get(col, '_')
        if ov == nv:
            return f'`{_mc(ov)}`' if ov not in ('_', '') else ''
        return f'`{_mc(ov)}` → `{_mc(nv)}`'
    row = old_row if type_ == 'drop' else new_row
    v = row.get(col, '_')
    return f'`{_mc(v)}`' if v not in ('_', '') else ''


def _altro_cell(type_: str, old_row: dict | None, new_row: dict | None,
                 tsv_header: list[str], notes: list[str]) -> str:
    """Everything that changed (or is set) outside token_id/id/span/form,
    plus any ⚠️/❌ notes, as one cell — one `campo: prima → dopo` per line.

    ✅ notes (successful automatic Begin/End or positional-feature transfer)
    are dropped here: what they report is already visible from the field
    diffs themselves (the receiving token's own row shows the field
    changing), so repeating it as a note is just noise. ⚠️/❌ notes carry
    information the diffs don't (why something needs a manual look, or a
    conflict), so those stay.
    """
    parts: list[str] = []
    for col in tsv_header:
        if col in _RECAP_OWN_COLS or col == 'tu_id':
            continue
        if type_ == 'change':
            ov, nv = old_row.get(col, '_'), new_row.get(col, '_')
            if ov != nv:
                parts.append(f'{col}: `{_mc(ov)}` → `{_mc(nv)}`')
        else:
            row = old_row if type_ == 'drop' else new_row
            v = row.get(col, '_')
            if v not in ('_', ''):
                parts.append(f'{col}: `{_mc(v)}`')
    parts.extend(_mc(note) for note in notes if not note.startswith('✅'))
    return ' · '.join(parts)


def merge_status_by_token(change_items, drop_items, add_items, csv_ids):
    """{csv token_id: (status, note)} for every CSV row touched by the patch.

    status is 'OK' (merged automatically), 'WARN' (needs a manual look) or
    'FAIL' (a conflict the patch could not resolve). A change or an add is
    judged by its own notes. A dropped TSV token has no CSV row, so a problem
    with it is flagged on the CSV row that absorbed it (the previous kept
    token, or the first row if there is none). Untouched rows are absent.
    """
    rank = {'OK': 0, 'WARN': 1, 'FAIL': 2}
    status: dict[str, tuple[str, list[str]]] = {}

    def clean(note):
        return re.sub(r'^[^\w`(]+', '', note).replace('`', '').strip()

    def mark(tid, icon, notes, prefix=''):
        if tid is None:
            return
        st = {'✅': 'OK', '⚠️': 'WARN', '❌': 'FAIL'}[icon]
        texts = [prefix + clean(n) for n in notes if not n.startswith('✅')]
        old_st, old_notes = status.get(tid, ('OK', []))
        status[tid] = (st if rank[st] > rank[old_st] else old_st, old_notes + texts)

    for item in (*change_items, *add_items):
        mark(item['token_id'], _status_icon(item.get('notes', [])), item.get('notes', []))
    first = csv_ids[0] if csv_ids else None
    for item in drop_items:
        mark(item.get('anchor') or first, _status_icon(item.get('notes', [])),
             item.get('notes', []), prefix=f"del {item['token_id']}: ")
    return status


def write_review_csv(csv_p: Path, out_p: Path, status: dict) -> None:
    """Copy of the wip CSV with `merge` (OK / WARN / FAIL / _) and `note` as
    the first two columns, for scanning the rows that need a manual look.
    A derived file: the wip CSV itself is never touched. Sub-token rows
    (4-7a) follow their parent."""
    raw = csv_p.read_bytes().decode('utf-8').lstrip('\ufeff')
    eol = '\r\n' if '\r\n' in raw else '\n'
    rows = list(csv.reader(io.StringIO(raw, newline='')))
    if not rows:
        return
    header = rows[0]
    ti = header.index('token_id')
    out = [['merge', 'note'] + header]
    for r in rows[1:]:
        tid = r[ti].strip()
        m = re.fullmatch(r'(\d+-\d+)[A-Za-z]', tid)
        st, notes = status.get(m.group(1) if m else tid, ('_', []))
        out.append([st, ' | '.join(notes) or '_'] + r)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    csv.writer(buf, lineterminator=eol).writerows(out)
    out_p.write_bytes(buf.getvalue().encode('utf-8'))
    # snapshot of the wip CSV as it was when this review was generated: the
    # common ancestor for pull_review_edits' three-way merge.
    base_p = review_base_path(out_p)
    base_p.parent.mkdir(parents=True, exist_ok=True)
    base_p.write_bytes(raw.encode('utf-8'))


def review_base_path(review_p: Path) -> Path:
    return review_p.parent / '.review-base' / (review_p.name.removesuffix('.review.csv') + '.csv')


def pull_review_edits(csv_p: Path, review_p: Path) -> bool:
    """Carry edits made in <FILE>.review.csv back into the wip CSV.

    The review file is a generated copy with two extra leading columns
    (`merge`, `note`), and the place where the work is done: cells, rows
    added, removed or moved, token merges and a/b splits are all edited
    there. The snapshot taken at generation time is the common ancestor.

    * wip unchanged since the snapshot: the review's rows become the wip
      CSV (any edit, structural or not).
    * wip also edited: a three-way merge per cell, possible only if the
      review kept the same rows in the same order. A cell edited only in the
      review is written to the wip CSV; edited only in wip is kept; edited in
      both to different values is a conflict and wip wins (reported).
    * wip edited AND rows changed in the review: nothing can be merged
      safely. Returns False and leaves every file untouched (the review too,
      so no work is lost): the caller must not regenerate.
    """
    base_p = review_base_path(review_p)
    if not (review_p.exists() and base_p.exists() and csv_p.exists()):
        return True

    def load(path, skip=0, aligned=False):
        raw = path.read_bytes().decode('utf-8').lstrip('\ufeff')
        rows = csv.reader(io.StringIO(raw, newline=''), skipinitialspace=aligned)
        if aligned:
            # a CSV editor may have padded the columns to align them
            rows = [[c.strip() for c in r][skip:] for r in rows]
            return [r for r in rows if any(r)], raw  # and added blank lines
        return [r[skip:] for r in rows], raw

    review, _ = load(review_p, skip=2, aligned=True)
    base, _ = load(base_p)
    wip, wip_raw = load(csv_p)
    base_s = [[c.strip() for c in r] for r in base]
    if not review or review[0] != base_s[0] or wip[0] != base[0]:
        print(f"ERRORE {review_p.name}: colonne cambiate, modifiche NON riportate in wip "
              f"(il review non e' stato toccato)", file=sys.stderr)
        return False
    if review == base_s:
        return True
    ti = base[0].index('token_id')

    def write_wip(rows):
        eol = '\r\n' if '\r\n' in wip_raw else '\n'
        buf = io.StringIO()
        csv.writer(buf, lineterminator=eol).writerows(rows)
        bom = b'\xef\xbb\xbf' if csv_p.read_bytes().startswith(b'\xef\xbb\xbf') else b''
        csv_p.write_bytes(bom + buf.getvalue().encode('utf-8'))

    if wip == base:
        added = [r[ti] for r in review if r[ti] not in {b[ti] for b in base}]
        removed = [b[ti] for b in base if b[ti] not in {r[ti] for r in review}]
        write_wip(review)
        print(f"Riportate in {csv_p.name} le modifiche di {review_p.name} "
              f"({len(added)} righe aggiunte, {len(removed)} tolte)")
        return True

    same_rows = len(review) == len(base) == len(wip) and \
        [r[ti] for r in review] == [r[ti] for r in base_s] == [r[ti] for r in wip]
    if not same_rows:
        print(f"ERRORE {review_p.name}: righe cambiate nel review E modifiche al wip dopo la "
              f"generazione del review. Non posso unirle: modifiche NON riportate, review e wip "
              f"non toccati. Rigenera il review dal wip (tenendone una copia) oppure sposta a "
              f"mano le modifiche.", file=sys.stderr)
        return False

    pulled = conflicts = 0
    for i in range(1, len(base)):
        for j, name in enumerate(base[0]):
            b, r, w = base[i][j], review[i][j], wip[i][j]
            if r == b.strip():
                continue
            if w == b:
                wip[i][j] = r
                pulled += 1
            elif w != r:
                conflicts += 1
                print(f"CONFLITTO {csv_p.name} {base[i][ti]} {name}: wip `{w}` vs review `{r}` (tengo wip)",
                      file=sys.stderr)
    if pulled:
        write_wip(wip)
        print(f"Riportate in {csv_p.name} {pulled} modifiche da {review_p.name}"
              + (f" ({conflicts} conflitti)" if conflicts else ''))
    return True


def write_recap(
    recap_p: Path,
    tsv_name: str,
    csv_name: str,
    change_items: list[dict],
    drop_items: list[dict],
    add_items: list[dict],
    tsv_header: list[str],
    tsv_ids: list[str],
    csv_ids: list[str],
    final_rows: list[dict],
) -> bool:
    """Render structured recap data as a single Markdown table, ordered by row.

    Columns: token_id, id, tipo (modifica/aggiunta/eliminazione), livello
    (gestito automaticamente/verifica manuale/conflitto), span, form,
    altro (every other field that changed, plus notes). span/form/altro use
    `prima` → `dopo` for changes.

    Returns True if the file was written, False if there is nothing to report.
    """
    if not (change_items or drop_items or add_items):
        return False

    change_by_id = {item['token_id']: item for item in change_items}
    drop_by_id = {item['token_id']: item for item in drop_items}
    add_by_id = {item['token_id']: item for item in add_items}

    # `id` is recomputed on final_rows after change/add items are built (see
    # build_new_rows), and 'add' items only hold a snapshot copy — so the
    # authoritative final id per surviving token has to come from final_rows.
    final_id_by_token = {r['token_id']: r.get('id', '_') for r in final_rows}

    n_check = sum(1 for it in (*change_items, *drop_items, *add_items)
                  if _status_icon(it.get('notes', [])) != '✅')
    n_fail = sum(1 for it in (*change_items, *drop_items, *add_items)
                 if _status_icon(it.get('notes', [])) == '❌')
    lines: list[str] = [
        f"# Patch recap — {tsv_name}",
        f"CSV `{csv_name}` · {date.today()} · {len(change_items)} modifiche · "
        f"{len(drop_items)} eliminazioni · {len(add_items)} aggiunte · "
        f"**{n_check} da verificare** ({n_fail} conflitti)",
        "",
    ]

    # Build ordered list of (type, item) following TSV/CSV token order.
    ordered: list[tuple[str, dict]] = []
    matcher = difflib.SequenceMatcher(a=tsv_ids, b=csv_ids)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == 'equal':
            for token_id in tsv_ids[i1:i2]:
                item = change_by_id.get(token_id)
                if item is not None:
                    ordered.append(('change', item))
        if tag in ('delete', 'replace'):
            for token_id in tsv_ids[i1:i2]:
                item = drop_by_id.get(token_id)
                if item is not None:
                    ordered.append(('drop', item))
        if tag in ('insert', 'replace'):
            for token_id in csv_ids[j1:j2]:
                item = add_by_id.get(token_id)
                if item is not None:
                    ordered.append(('add', item))

    for type_, item in ordered:
        tid = item['token_id']
        old_row = item.get('old_row')
        new_row = item.get('new_row')
        notes = item.get('notes', [])
        icon = _status_icon(notes)

        span_cell = _cell(type_, 'span', old_row, new_row)
        form_cell = _cell(type_, 'form', old_row, new_row)
        if type_ == 'change':
            # only what changed; an unchanged value is not news
            if old_row.get('span') == new_row.get('span'):
                span_cell = ''
            if old_row.get('form') == new_row.get('form'):
                form_cell = ''
        # span and form usually change together: show them once when equal
        if span_cell == form_cell:
            what = span_cell
        else:
            what = ' · '.join(c for c in (
                f'span {span_cell}' if span_cell else '',
                f'form {form_cell}' if form_cell else '') if c)
        altro_cell = _altro_cell(type_, old_row, new_row, tsv_header, notes)

        box = '[x]' if icon == '✅' else '[ ]'
        tag = {'change': 'mod', 'drop': 'del', 'add': 'agg'}[type_]
        text = f"- {box} `{_mc(tid)}` {tag} {what}".rstrip()
        if altro_cell:
            text += f" — {altro_cell}"
        if type_ == 'drop' and icon != '✅' and item.get('anchor'):
            text += f" · nel CSV vicino a `{_mc(item['anchor'])}`"
        text = text.replace('\\|', '|')  # no table here: pipes need no escaping
        lines.append(text)

    recap_p.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return True


def pos_recap_section(mode: str, patch_name: str, before: list[str], after: list[str] | None,
                      problems: list[str], max_items: int = 40) -> list[str]:
    """Markdown lines for the "Lemma e upos" section of the recap."""
    lines = ['## Lemma e upos', '']
    if mode == 'none':
        lines += [f"⚠️ **Non calcolati**: CSV e TSV non coincidono su {len(problems)} token "
                  "(es. token da aggiungere a mano, vedi sopra). Applicata la patch di "
                  "trascrizione e aggiunti i token, rilanciare `make_patch.py`.", '']
        lines += [f"- {pr}" for pr in problems[:10]]
        return lines + ['']

    def parse(ls):
        header = ls[0].rstrip('\r\n').split('\t')
        return {r.get('token_id', ''): r for r in (
            dict(zip(header, l.rstrip('\r\n').split('\t'))) for l in ls[1:])}

    b_rows, a_rows = parse(before), parse(after)
    changed, annotated = [], 0
    syn_added = sum(1 for t, r in a_rows.items() if is_syntactic(r) and t not in b_rows)
    syn_removed = sum(1 for t, r in b_rows.items() if is_syntactic(r) and t not in a_rows)
    for t, a in a_rows.items():
        b = b_rows.get(t)
        if b is None or is_syntactic(a):
            continue
        if (b.get('lemma'), b.get('upos')) == (a.get('lemma'), a.get('upos')):
            continue
        if is_missing(b.get('lemma')) and is_missing(b.get('upos')):
            annotated += 1
        else:
            changed.append((t, b, a))
    if mode == 'single' and not (changed or annotated or syn_added or syn_removed):
        return []

    if mode == 'two':
        lines += [f"Patch separata: `{patch_name}`, da applicare **dopo** la patch di trascrizione.", '']
    else:
        lines += ["Incluse nella patch unica (il TSV ha già lemma/upos).", '']
    lines += [f"- {annotated} token annotati per la prima volta",
              f"- {len(changed)} token con lemma/upos modificati",
              f"- {syn_added} righe sintattiche aggiunte, {syn_removed} tolte "
              "(parti dei token composti)", '']
    for t, b, a in changed[:max_items]:
        lines.append(f"- [ ] `{_mc(t)}` {a.get('form', '')} — lemma: `{b.get('lemma')}` → "
                     f"`{a.get('lemma')}` · upos: `{b.get('upos')}` → `{a.get('upos')}`")
    if len(changed) > max_items:
        lines.append(f"- … e altri {len(changed) - max_items}")
    return lines + ['']


def default_patch_path(csv_path: Path) -> Path:
    """wip/KIP/BOA1007.csv → patches/KIP/BOA1007.vert.tsv.patch"""
    parts = csv_path.parts
    try:
        wip_idx = parts.index('wip')
    except ValueError:
        return csv_path.parent / f'{csv_path.stem}.vert.tsv.patch'
    root = Path(*parts[:wip_idx])
    corpus = parts[wip_idx + 1]
    return root / 'patches' / corpus / f'{csv_path.stem}.vert.tsv.patch'


def infer_tsv_path(csv_path: Path, source_root: str | Path | None = None) -> Path:
    """Infer the source TSV for a CSV inside wip/CORPUS/FILE.csv."""
    parts = csv_path.parts
    try:
        wip_idx = parts.index('wip')
    except ValueError as exc:
        raise ValueError(f"Cannot infer TSV path from `{csv_path}`: missing `wip/`") from exc

    if wip_idx + 1 >= len(parts):
        raise ValueError(f"Cannot infer TSV path from `{csv_path}`: missing corpus folder")

    corpus = parts[wip_idx + 1]
    root = Path(*parts[:wip_idx])
    base = Path(source_root) if source_root is not None else root.parent
    return base / corpus / 'tsv' / f'{csv_path.stem}.vert.tsv'


def duplicate_token_ids(path: Path) -> list[str]:
    """token_ids that appear on more than one CSV row (sub-token ids included)."""
    with open(path, newline='', encoding='utf-8-sig') as f:
        ids = [(r['token_id'] or '').strip() for r in csv.DictReader(f)]
    counts = {}
    for tid in ids:
        if tid not in ('', '_'):
            counts[tid] = counts.get(tid, 0) + 1
    return [tid for tid, n in counts.items() if n > 1]


def make_patch(csv_path: str, tsv_path: str, output_patch: str | None = None,
               allow_unit_mismatch: bool = False) -> bool:
    csv_p = Path(csv_path)
    tsv_p = Path(tsv_path)
    out_p = Path(output_patch) if output_patch else default_patch_path(csv_p)
    recap_p = out_p.parent / (out_p.stem + '.recap.md')  # e.g. BOA1007.vert.tsv.recap.md

    print(f"CSV:   {csv_p}")
    print(f"TSV:   {tsv_p}")
    print(f"Patch: {out_p}")
    print()

    if not pull_review_edits(csv_p, out_p.parent / f'{csv_p.stem}.review.csv'):
        return False
    csv_rows = read_csv(csv_p)
    tsv_header, tsv_rows, tsv_lines, eol = read_tsv(tsv_p)
    validate_required_token_fields(csv_rows, str(csv_p))
    validate_required_token_fields(tsv_rows, str(tsv_p))
    unit_problems = check_units(csv_rows.values(), tsv_rows)
    if unit_problems:
        for problem in unit_problems:
            print(f"  ❌ {problem}")
        if not allow_unit_mismatch:
            raise ValueError(
                f"{len(unit_problems)} units of {csv_p.name} do not correspond to {tsv_p.name}: "
                "no patch written (check the unit numbering; --allow-unit-mismatch to override)")
    new_rows, change_items, drop_items, add_items = build_new_rows(
        csv_rows, tsv_header, tsv_rows, eol
    )

    # `unit` is a pure duplicate of `tu_id` (superseded by monotonic `id`,
    # see build_new_rows) — drop it from the output so patched files migrate
    # off the old schema as they're touched.
    output_header = [c for c in tsv_header if c != 'unit']

    # Serialize new rows back to lines
    header_line = '\t'.join(output_header) + eol
    new_lines = [header_line] + [row_to_line(r, output_header, eol) for r in new_rows]

    # Generate unified diff
    tsv_rel = f'tsv/{tsv_p.name}'
    diff = list(difflib.unified_diff(
        tsv_lines, new_lines,
        fromfile=f'a/{tsv_rel}',
        tofile=f'b/{tsv_rel}',
    ))

    # Lemma/upos: one patch with everything if the source already has them,
    # otherwise a second patch (.pos.patch) to apply after the transcription one.
    pos_out_p = out_p.with_name(out_p.name.removesuffix('.patch') + '.pos.patch')
    pos_diff = []
    pos_mode = 'none'
    pos_lines, pos_problems = (None, [])
    if 'lemma' in output_header and 'upos' in output_header:
        pos_lines, pos_problems = add_pos(csv_p, new_lines, eol)
    if pos_lines is None:
        if pos_problems:
            print(f"⚠️  Lemma/upos NOT added ({len(pos_problems)} disagreements between CSV and TSV, "
                  f"e.g. {pos_problems[0]}): transcription patch only")
    elif source_has_pos(tsv_rows):
        pos_mode = 'single'
        diff = list(difflib.unified_diff(
            tsv_lines, pos_lines, fromfile=f'a/{tsv_rel}', tofile=f'b/{tsv_rel}',
        ))
    else:
        pos_mode = 'two'
        pos_diff = list(difflib.unified_diff(
            new_lines, pos_lines, fromfile=f'a/{tsv_rel}', tofile=f'b/{tsv_rel}',
        ))

    status = merge_status_by_token(change_items, drop_items, add_items, list(csv_rows))
    for tid in duplicate_token_ids(csv_p):
        _, notes = status.get(tid, ('OK', []))
        status[tid] = ('FAIL', notes + ['token_id duplicato nel CSV'])
        print(f"  ❌ token_id duplicato nel CSV: {tid}")
    write_review_csv(
        csv_p, out_p.parent / f'{csv_p.stem}.review.csv', status,
    )

    out_p.parent.mkdir(parents=True, exist_ok=True)

    if diff:
        out_p.write_text(''.join(diff), encoding='utf-8')
        additions = sum(1 for l in diff if l.startswith('+') and not l.startswith('+++'))
        deletions = sum(1 for l in diff if l.startswith('-') and not l.startswith('---'))
        print(f"Patch written: {out_p}  (+{additions} / -{deletions} lines)")
    else:
        print("No differences — no patch written.")

    if pos_diff:
        pos_out_p.write_text(''.join(pos_diff), encoding='utf-8')
        print(f"Patch (lemma/upos, apply AFTER the first): {pos_out_p}")
    elif pos_out_p.exists():
        pos_out_p.unlink()  # stale: the annotation is now in the single patch, or absent

    # Write recap
    n_recap = len(change_items) + len(drop_items) + len(add_items)
    tsv_ids = [row.get('token_id', '') for row in tsv_rows]
    csv_ids = list(csv_rows)
    if write_recap(recap_p, tsv_p.name, csv_p.name,
                   change_items, drop_items, add_items, tsv_header, tsv_ids, csv_ids,
                   new_rows):
        print(f"Recap written: {recap_p}  ({n_recap} items)")
    else:
        print("No structural changes — no recap written.")

    # "Lemma e upos" section: appended to the recap, or a recap of its own when there
    # are no structural changes (otherwise an old recap would stay next to a new patch)
    pos_section = (
        pos_recap_section(pos_mode, pos_out_p.name, new_lines, pos_lines, pos_problems)
        if (pos_lines is not None or pos_problems)
        else []
    )
    if pos_section:
        if recap_p.exists() and n_recap:
            text = recap_p.read_text(encoding='utf-8').rstrip('\n') + '\n\n'
        else:
            text = (f"# Patch recap — {tsv_p.name}\n"
                    f"CSV `{csv_p.name}` · {date.today()} · nessuna modifica strutturale\n\n")
        recap_p.write_text(text + '\n'.join(pos_section), encoding='utf-8')
        print(f"Recap (lemma/upos section): {recap_p}")

    return bool(diff) or bool(pos_diff)


def make_patches_in_dir(wip_dir: str, source_root: str | None = None,
                        allow_unit_mismatch: bool = False) -> int:
    """Run make_patch on every CSV in a wip subfolder. Return number of failures."""
    wip_p = Path(wip_dir)
    csv_paths = sorted(wip_p.glob('*.csv'))
    if not csv_paths:
        raise ValueError(f"No CSV files found in `{wip_p}`")

    failures = 0
    written = 0
    for csv_path in csv_paths:
        try:
            tsv_path = infer_tsv_path(csv_path, source_root=source_root)
            if not tsv_path.exists():
                raise FileNotFoundError(f"Missing TSV: {tsv_path}")
            if make_patch(str(csv_path), str(tsv_path), allow_unit_mismatch=allow_unit_mismatch):
                written += 1
        except Exception as exc:
            failures += 1
            print(f"ERROR {csv_path.name}: {exc}", file=sys.stderr)

    print(
        f"Batch completed: {len(csv_paths) - failures}/{len(csv_paths)} files processed, "
        f"{written} patch files written, {failures} failures"
    )
    return failures


if __name__ == '__main__':
    allow_unit_mismatch = '--allow-unit-mismatch' in sys.argv
    if allow_unit_mismatch:
        sys.argv.remove('--allow-unit-mismatch')
    if len(sys.argv) >= 3 and sys.argv[1] == '--batch':
        failures = make_patches_in_dir(
            sys.argv[2],
            sys.argv[3] if len(sys.argv) > 3 else None,
            allow_unit_mismatch=allow_unit_mismatch,
        )
        sys.exit(1 if failures else 0)

    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    try:
        make_patch(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None,
                   allow_unit_mismatch)
    except ValueError as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        sys.exit(1)
