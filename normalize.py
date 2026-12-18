"""
Validation and normalization pipeline for KIParla transcription units.

Rules are registered in WARNING_RULES and ERROR_RULES. To add a new rule:
  1. Write the check/fix function in this module (or import it).
  2. Append a ValidationRule to the appropriate registry.
  3. Add it to the default YAML config schema (Step 4).

Warning rule functions must have signature:  (str) -> tuple[int, str]
  returning (substitution_count, new_annotation).

Error rule functions must have signature:    (str) -> bool
  returning True if the annotation is valid, False if an error is detected.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Callable
import regex as re
import num2words as _num2words


@dataclass
class ValidationRule:
    name: str
    function: Callable
    enabled_by_default: bool = True


# Warning rules: applied in order to the annotation string; order is load-bearing.
WARNING_RULES: list[ValidationRule] = []

# Error rules: applied after all warnings; each checks the final annotation.
ERROR_RULES: list[ValidationRule] = []


def _is_enabled(rule: ValidationRule, config: dict[str, bool]) -> bool:
    return config.get(rule.name, rule.enabled_by_default)


def validate_and_normalize(
    annotation: str,
    config: dict[str, bool] | None = None,
) -> tuple[str, dict[str, int], dict[str, bool]]:
    """
    Apply all enabled rules to *annotation*.

    Args:
        annotation: raw transcription unit text.
        config:     optional mapping of rule name -> enabled. Missing keys
                    fall back to each rule's ``enabled_by_default``.

    Returns:
        normalized  -- the (possibly modified) annotation string
        warnings    -- {rule_name: total_substitution_count} for rules that fired
        errors      -- {rule_name: True} for error rules that detected a problem
    """
    if config is None:
        config = {}

    warnings: dict[str, int] = {}
    errors: dict[str, bool] = {}
    normalized = annotation

    for rule in WARNING_RULES:
        if not _is_enabled(rule, config):
            continue
        count, normalized = rule.function(normalized)
        if count > 0:
            warnings[rule.name] = warnings.get(rule.name, 0) + count

    for rule in ERROR_RULES:
        if not _is_enabled(rule, config):
            continue
        if not rule.function(normalized):
            errors[rule.name] = True

    return normalized, warnings, errors


# ---------------------------------------------------------------------------
# Warning functions  (str) -> tuple[int, str]
# ---------------------------------------------------------------------------

def remove_spaces(annotation: str) -> tuple[int, str]:
    """Collapse tabs, newlines, and repeated spaces into a single space."""
    total = 0
    for pattern, replacement in [(r"\t+", " "), (r"\n+", " "), (r"\s\s+", " ")]:
        annotation, n = re.subn(pattern, replacement, annotation)
        total += n
    return total, annotation.strip()


# Shortpause: literal enriched `(.)`.
PAUSE_RE = re.compile(r"\(\.\)")
# Non-verbal behavior: literal enriched `((...))`, non-nested.
NVB_RE = re.compile(r"\(\(([^()]*)\)\)")
# Either marker, used where callers need to treat both the same way.
NVB_OR_PAUSE_RE = re.compile(r"\(\([^()]*\)\)|\(\.\)")


def _replace_spaces_in_nvb(match: re.Match) -> str:
    return "((" + match.group(1).replace(" ", "_") + "))"


def meta_tag(annotation: str) -> tuple[int, str]:
    """Normalize spacing inside enriched NVB spans: `((ride forte))` becomes
    a single `((ride_forte))` token. Shortpause `(.)` and NVB `((...))` are
    otherwise left as literal enriched notation (not rewritten to {P}/{...})."""
    annotation, total = NVB_RE.subn(_replace_spaces_in_nvb, annotation)
    return total, annotation


def is_reduction_candidate_span(annotation: str, start: int, end: int) -> bool:
    """True if the (start, end) guess span could be a phonetic reduction
    marker rather than a genuine 'hard to understand' span (e.g. `(non lo
    so)`): letters immediately before `(` and after `)`.

    Covers both the single-token case (`c(io)è`) and the multi-token case
    (`m(e l)o`, i.e. "me lo" contracted across a word boundary) — the
    parens content may contain whitespace. Being a candidate isn't
    sufficient on its own: the caller still checks the reconstructed
    word/phrase against the reduction_words config whitelist.
    """
    if start == 0 or end >= len(annotation):
        return False
    return annotation[start - 1].isalpha() and annotation[end].isalpha()


def _mask_non_guess_parens(annotation: str) -> str:
    """Blank out shortpause `(.)` and NVB `((...))` spans (same length, so
    offsets are preserved) so guess-span detection only sees genuine
    single-parenthesis 'hard to understand' spans."""
    return NVB_OR_PAUSE_RE.sub(lambda m: "_" * len(m.group(0)), annotation)


def check_spaces(annotation: str) -> tuple[int, str]:
    """Fix spacing errors around brackets and punctuation."""
    total = 0
    rules = [
        # Space is on the wrong side of an opening bracket: move it outside.
        # e.g. "bla[ ciao]" → "bla [ciao]"
        (r"([^ \[\(<>°])([\[\(]) ([^ ])",   r"\1 \2\3"),
        # Space after opening bracket when nothing precedes it (or preceded by space).
        # e.g. "[ ciao]" → "[ciao]"
        (r"([\[\(]) ([^ ])",                 r"\1\2"),
        # Space is on the wrong side of a closing bracket: move it outside.
        # e.g. "[ciao ]bla" → "[ciao] bla"
        (r"([^ ]) ([\)\]])([^ ])",           r"\1\2 \3"),
        # Space before closing bracket when nothing follows it (or followed by space).
        # e.g. "[ciao ]" → "[ciao]"
        (r"([^ ]) ([\)\]])",                 r"\1\2"),
        # Space before punctuation with a word following: move space to after.
        # e.g. "ciao ,bla" → "ciao, bla"
        # Not for an inhalation `.h` / `.hh` (Jefferson), which is a word of its own.
        (r"([^ ]) (?!\.h+(?![^\W\d_]))([.,:?])([^ ])", r"\1\2 \3"),
        # Space before punctuation at end (or before another space).
        # e.g. "ciao ," → "ciao,"
        (r"([^ ]) (?!\.h+(?![^\W\d_]))([.,:?])",       r"\1\2"),
        # Missing space before NVB/pause tag.
        (r"([^ \[\(<>°])(\(\([^()]*\)\)|\(\.\))",        r"\1 \2"),
        # Missing space after NVB/pause tag.
        (r"(\(\([^()]*\)\)|\(\.\))([^ \]\)<>°])",        r"\1 \2"),
    ]
    for pattern, replacement in rules:
        annotation, n = re.subn(pattern, replacement, annotation)
        total += n
    return total, annotation.strip()


PAUSE_LABEL_RE = re.compile(r"\(\(P\)\)")


def pause_label(annotation: str) -> tuple[int, str]:
    """`((P))` is a short pause written as a non-verbal tag: use the standard `(.)`."""
    annotation, n = PAUSE_LABEL_RE.subn("(.)", annotation)
    return n, annotation


def remove_pauses(annotation: str) -> tuple[int, str]:
    """Strip leading and trailing short-pause markers (.)."""
    annotation, n = re.subn(
        r"^([\[\]()<>°]?)\s*\(\.\)\s*|\s*\(\.\)\s*([\[\]()<>°]?)$",
        r"\1\2",
        annotation,
    )
    return n, annotation.strip()


def remove_prosodiclinks(annotation: str) -> tuple[int, str]:
    """Strip leading and trailing prosodic-link markers =."""
    annotation, n = re.subn(
        r"^([\[\]()<>°]?)\s*=\s*|\s*=\s*([\[\]()<>°]?)$",
        r"\1\2",
        annotation,
    )
    return n, annotation.strip()


def space_prosodiclink(annotation: str) -> tuple[int, str]:
    """Remove stray spaces immediately before or after = markers."""
    annotation, n = re.subn(r" =|= ", "=", annotation)
    return n, annotation.strip()


def overlap_prolongations(annotation: str) -> tuple[int, str]:
    """Fix malformed overlap+prolongation sequences: word:[: → [word::."""
    annotation, n = re.subn(r"(\w:*)\[:", r"[\1:", annotation)
    return n, annotation


def clean_non_jefferson_symbols(annotation: str) -> tuple[int, str]:
    """Remove characters that are not part of the transcription system.

    ``*`` is kept alongside ``$``/``#``/``@`` because it's half of the ``#*word``
    "doubtful variation" marker (tokens.py's ``hash_doubtful``); like ``$``/``#``,
    it's always preserved here regardless of whether the module actually enables
    that marker — interpretation is gated later, at tokenization.
    """
    annotation, n = re.subn(
        r"[^{}_,\?.:=°><\[\]\(\)\w\s'\-~$#@*]",
        "",
        annotation,
    )
    return n, annotation.strip()


# Accent substitution tables — defined as module-level constants so they can
# be replaced or extended by a YAML config in a later step.

# Words where -chè should become -ché (the regex allows enriched markers
# interspersed between letters, e.g. per[chè → per[ché).
ACCENT_CHE_MAP: dict[str, str] = {
    "perchè":   "perché",
    "benchè":   "benché",
    "finchè":   "finché",
    "poichè":   "poiché",
    "anzichè":  "anziché",
    "dopodichè":"dopodiché",
    "granchè":  "granché",
    "fuorchè":  "fuorché",
    "affinchè": "affinché",
    "pressochè":"pressoché",
    "nè":       "né",
}

# Words where a trailing apostrophe-accent should become the proper accent.
ACCENT_PERO_MAP: dict[str, str] = {
    "pero'":   "però",
    "perche'": "perché",
    "puo'":    "può",
}


def replace_che(annotation: str, accent_map: dict[str, str] | None = None) -> tuple[int, str]:
    """Replace common Italian accent errors of the -chè/-né family."""
    if accent_map is None:
        accent_map = ACCENT_CHE_MAP
    total = 0
    for word in accent_map:
        # Build a pattern that tolerates enriched markers between letters.
        pattern = r"\b" + "".join(f"([^ =']*){ch}" for ch in word) + r"\b"
        back_refs = "".join(f"\\{i+1}{ch}" for i, ch in enumerate(word))
        replacement = back_refs[:-1] + "é"  # swap last char with é
        annotation, n = re.subn(re.compile(pattern), replacement, annotation)
        total += n
    return total, annotation


def replace_po(annotation: str) -> tuple[int, str]:
    """Replace pò (and prolonged variants like p:ò) with po'."""
    annotation, n = re.subn(r"\bp([^ =\p{L}]*)ò\b", r"p\1o'", annotation)
    return n, annotation.strip()


def replace_pero(annotation: str, accent_map: dict[str, str] | None = None) -> tuple[int, str]:
    """Replace apostrophe-accent words (pero', puo', perche') with accented forms."""
    if accent_map is None:
        accent_map = ACCENT_PERO_MAP
    total = 0
    for word, substitute in accent_map.items():
        pattern = r"\b" + word[0]
        back_refs = word[0]
        for i, ch in enumerate(word[1:-1]):
            pattern += f"([^ =]*){ch}"
            back_refs += f"\\{i+1}{ch}"
        pattern += f"([^ =]*){word[-1]}"
        back_refs = back_refs[:-1] + substitute[-1]
        annotation, n = re.subn(re.compile(pattern), back_refs, annotation)
        total += n
    return total, annotation


_MARK = r"[\[\]()<>°:]*"
_CIOE_RE = re.compile(
    rf"\b([cC])({_MARK})([iI])({_MARK})([oO])({_MARK})(?:e'|E'|é|É|e|E)(?!\p{{L}})"
)


def replace_cioe(annotation: str) -> tuple[int, str]:
    """Normalize cioé, cioe' and unaccented cioe (including marked forms like c(io)é) to cioè."""
    def _repl(m: re.Match) -> str:
        c, s1, i, s2, o, s3 = m.group(1, 2, 3, 4, 5, 6)
        tail = m.group(0)[len(c) + len(s1) + len(i) + len(s2) + len(o) + len(s3):]
        upper = tail[0].isupper() or (c.isupper() and i.isupper() and o.isupper())
        return f"{c}{s1}{i}{s2}{o}{s3}{'È' if upper else 'è'}"

    annotation, n = _CIOE_RE.subn(_repl, annotation)
    return n, annotation


_STO_RE = re.compile(
    rf"(?<!\p{{L}})'(?=[sS]{_MARK}[tT]{_MARK}(?:[oaieuOAIEU](?!{_MARK}\p{{L}})|'(?={_MARK}\p{{L}})))"
)

_NDO_RE = re.compile(
    rf"(?<!\p{{L}})('?)([nN])({_MARK})(?:('[ ]?)({_MARK}))?([dD])({_MARK})([oOòÒóÓ])('?)(?!{_MARK}\p{{L}})"
)


def replace_sto(annotation: str) -> tuple[int, str]:
    """Strip leading apostrophe from apheretic demonstrative forms ('sto, 'sta, 'sti, 'ste, 'stu, 'st'...)."""
    annotation, n = _STO_RE.subn("", annotation)
    return n, annotation


def replace_ndo(annotation: str) -> tuple[int, str]:
    """Normalize 'ndo, ndò, ndo', n'do', n' do', etc. (including marked/uppercase forms) to ndo."""
    count = 0

    def _repl(m: re.Match) -> str:
        nonlocal count
        lead_apos, n_ch, s1, mid_apos, s1b, d_ch, s2, o_ch, trail_apos = m.groups()
        o_norm = "O" if o_ch in ("O", "Ò", "Ó") else "o"
        if not lead_apos and not mid_apos and not trail_apos and o_ch == o_norm:
            return m.group(0)
        count += 1
        return f"{n_ch}{s1}{s1b or ''}{d_ch}{s2}{o_norm}"

    annotation = _NDO_RE.sub(_repl, annotation)
    return count, annotation


# Discourse-marker/interjection spelling normalizations — flat literal
# word-or-phrase replacements (unlike ACCENT_*_MAP, no final-character-only
# constraint, and entries may be multi-word). Modules may replace this list
# entirely or extend it.
WORD_CORRECTIONS: list[tuple[str, str]] = [
    ("va beh", "vabbè"),
    ("va be'", "vabbè"),
    ("va be", "vabbè"),
    ("ma va'", "ma va"),
    ("vabbe", "vabbè"),
    ("cè", "c(io)è"),
    ("ceh", "c(io)è"),
    ("mha", "mah"),
    ("emh", "ehm"),
    ("hem", "ehm"),
    ("he", "eh"),
    ("hmhm", "mhmh"),
    ("mhm", "mhmh"),
    ("mmh", "mhmh"),
    ("hm", "mh"),
    ("m", "mh"),
    ("ih", "hi"),
    ("vah", "va"),
    ("và", "va"),
]


def apply_word_corrections(annotation: str, corrections: list[tuple[str, str]] | None = None) -> tuple[int, str]:
    """Replace known misspelled discourse markers/interjections with their
    canonical spelling (e.g. "mha" -> "mah", "va beh" -> "vabbè").

    Entries are literal word/phrase matches on word boundaries — no
    Enriched-marker tolerance (unlike ACCENT_CHE_MAP/ACCENT_PERO_MAP, which
    only ever swap a word's final character). Longer/phrase entries are
    checked first, so e.g. "va beh" is replaced before a hypothetical
    standalone "va" rule could interfere.
    """
    if corrections is None:
        corrections = WORD_CORRECTIONS
    total = 0
    for wrong, right in corrections:
        # Boundaries are space/"="/string-edge only — the same delimiters
        # tokenize_tu itself splits on (`re.split(r"( |=)", annotation)`) —
        # not a generic \w/\W transition. A \b-style check would treat
        # Enriched brackets as boundaries too, wrongly matching e.g. the
        # "m" in "m(e l)o" (a reduction span, not the standalone word "m").
        pattern = re.compile(
            r"(?:(?<=^)|(?<=[ =]))" + re.escape(wrong) + r"(?:(?=$)|(?=[ =]))"
        )
        annotation, n = pattern.subn(right, annotation)
        total += n
    return total, annotation


def check_numbers(annotation: str) -> tuple[int, str]:
    """Convert digit sequences to Italian words (2 → due)."""
    matches = list(re.finditer(r"\b[0-9]+\b", annotation))
    if not matches:
        return 0, annotation

    parts = []
    prev = 0
    for m in matches:
        start, end = m.span()
        parts.append(annotation[prev:start])
        word = _num2words.num2words(m.group(0), lang="it")
        if word.endswith("tre") and len(word) > 3:
            word = word[:-1] + "é"
        parts.append(word)
        prev = end
    parts.append(annotation[prev:])

    return len(matches), "".join(parts)


def switch_symbols(annotation: str) -> tuple[int, str]:
    """Move intonation markers before prosodic/interruption symbols: .,? must follow :, -, ~."""
    # `[:\-~]` is a set of three characters. (`[:-~]` is a range from ':' to '~', which
    # also covers `<`, `>`, `[`, `]`, `=` and every lowercase letter: it moved the mark
    # across them, e.g. `n.ove` -> `no.ve` or `[h.]` -> `[h].`)
    annotation, n = re.subn(r"([.,?])([:\-~])", r"\2\1", annotation)
    return n, annotation.strip()


def switch_NVB(annotation: str) -> tuple[int, str]:
    """Move NVB tags and shortpause outside bracket spans of any kind --
    except overlap spans `[...]`, where both are always left in place.

    NVB tags and shortpause `(.)` found immediately after an opening `(`/`<`/`°`
    or immediately before a closing `)`/`>`/`<`/`°` are relocated to just
    outside that span — those markers (guess/pace/volume) are unrelated to
    overlaps.

    `[`/`]` (overlap spans) are different: an NVB tag or `(.)` immediately
    inside one is always left in place, unconditionally. A tag or pause
    coinciding with an overlap boundary is transcriptionally valid content,
    not something to relocate — relocating it would otherwise leave a bracket
    pair with no content of its own, which a later rule then deletes as an
    empty span, silently destroying the overlap annotation.

    Note: whether an NVB-only or shortpause-only TU is treated as
    *participating* in overlaps at all (for the purposes of the time-based
    overlap graph) is a separate, TU-level decision gated by the module's
    `overlaps.nvb_participates_in_overlaps` config — see
    Transcript.check_overlaps in data.py. This function only concerns itself
    with position within the annotation text.
    """
    total = 0
    # ( < > ° : move any NVB/pause to before the bracket. [ ] is exempt.
    annotation, n = re.subn(r"([(<>°])(\(\([^()]*\)\)|\(\.\))", r"\2 \1", annotation)
    total += n
    # ) > < ° : move any NVB/pause to after the bracket. [ ] is exempt.
    annotation, n = re.subn(r"(\(\([^()]*\)\)|\(\.\))([)><°])", r"\2 \1", annotation)
    total += n
    return total, annotation.strip()


def check_spaces_dots(annotation: str) -> tuple[int, str]:
    """Remove stray spaces immediately inside °...° low-volume markers."""
    segments = re.split(r"(°[^°]+°)", annotation)
    subs = 0
    for i, seg in enumerate(segments):
        # Only touch actual °...° matches (regex-guaranteed len >= 3);
        # non-matched leftover text can also start with a stray/unpaired °
        # (e.g. doubled °° markers), which must not be treated as a span.
        if len(seg) < 3 or not seg.startswith("°") or not seg.endswith("°"):
            continue
        if seg[1] == " ":
            seg = seg[0] + seg[2:]
            subs += 1
        if seg[-2] == " ":
            seg = seg[:-2] + seg[-1]
            subs += 1
        segments[i] = seg
    return subs, "".join(segments).strip()


def check_spaces_angular(annotation: str) -> tuple[int, str]:
    """Remove stray spaces immediately inside <...> and >...< pace markers."""
    segments = _split_angular(annotation)
    subs = 0
    for i, seg in enumerate(segments):
        if not seg or seg[0] not in ("<", ">"):
            continue
        if len(seg) > 1 and seg[1] == " ":
            seg = seg[0] + seg[2:]
            subs += 1
        if len(seg) > 1 and seg[-2] == " ":
            seg = seg[:-2] + seg[-1]
            subs += 1
        segments[i] = seg
    return subs, "".join(segments).strip()


def _split_angular(annotation: str) -> list[str]:
    """Split annotation into segments delimited by angular-bracket pace markers."""
    fast = False   # >...<
    slow = False   # <...>
    cur: list[str] = []
    segs: list[list[str]] = []
    for ch in annotation:
        if ch == "<":
            if fast:
                cur.append(ch)
                segs.append(cur)
                cur = []
                fast = False
            elif not slow:
                segs.append(cur)
                cur = [ch]
                slow = True
            else:
                cur.append(ch)
        elif ch == ">":
            if slow:
                cur.append(ch)
                segs.append(cur)
                cur = []
                slow = False
            elif not fast:
                segs.append(cur)
                cur = [ch]
                fast = True
            else:
                cur.append(ch)
        else:
            cur.append(ch)
    if cur:
        segs.append(cur)
    return ["".join(s) for s in segs if s]


def extract_pace_spans(annotation: str) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Return (slow_spans, fast_spans) as (start, end) offsets for <...> and >...<."""
    slow_spans: list[tuple[int, int]] = []
    fast_spans: list[tuple[int, int]] = []
    mode: str | None = None
    start = 0
    for i, ch in enumerate(annotation):
        if ch == "<":
            if mode == "fast":
                fast_spans.append((start, i + 1))
                mode = None
            elif mode is None:
                mode = "slow"
                start = i
        elif ch == ">":
            if mode == "slow":
                slow_spans.append((start, i + 1))
                mode = None
            elif mode is None:
                mode = "fast"
                start = i
    return slow_spans, fast_spans


# ---------------------------------------------------------------------------
# Error functions  (str) -> bool   (True = valid, False = error detected)
# ---------------------------------------------------------------------------

def check_even_dots(annotation: str) -> bool:
    """Return True if the number of ° characters is even (i.e. all pairs are closed)."""
    return annotation.count("°") % 2 == 0


def check_normal_parentheses(annotation: str, open_char: str, close_char: str) -> bool:
    """Return True if open_char/close_char pairs are balanced and non-nested."""
    is_open = False
    for ch in annotation:
        if ch == open_char:
            if is_open:
                return False
            is_open = True
        elif ch == close_char:
            if not is_open:
                return False
            is_open = False
    return not is_open


def check_guess_parentheses(annotation: str) -> bool:
    """Return True if guess-span parentheses are balanced and non-nested.

    Shortpause `(.)` and NVB `((...))` also use parentheses but aren't guess
    spans, and NVB's `((` looks "nested" to a naive scanner — both are masked
    out first so only genuine `(word)` guess spans are checked.
    """
    return check_normal_parentheses(_mask_non_guess_parens(annotation), "(", ")")


def check_angular_parentheses(annotation: str) -> bool:
    """Return True if <...> (slow) and >...< (fast) pace markers are balanced."""
    fast = False
    slow = False
    for ch in annotation:
        if ch == "<":
            if fast:
                fast = False
            elif not slow:
                slow = True
            else:
                return False  # nested slow
        elif ch == ">":
            if slow:
                slow = False
            elif not fast:
                fast = True
            else:
                return False  # nested fast
    return not fast and not slow


# ---------------------------------------------------------------------------
# Post-normalization functions
# ---------------------------------------------------------------------------

def remove_empty_spans(annotation: str) -> tuple[int, str]:
    """Remove empty bracket spans left behind by earlier rules.

    Handles: [], (), <>, ><, °° — all with optional internal whitespace.
    Double spaces created by the removal are collapsed.
    """
    annotation, n = re.subn(r"\[\s*\]|\(\s*\)|<\s*>|>\s*<|°\s*°", "", annotation)
    annotation = re.sub(r" {2,}", " ", annotation)
    return n, annotation.strip()


def flag_empty_unit(annotation: str) -> tuple[int, str]:
    """Return (1, '') when the annotation has no transcription content.

    An annotation is empty when every character is a structural marker or
    whitespace — nothing that could be a word, pause token, or NVB tag.
    The caller should treat a normalized result of '' as a unit to exclude.
    """
    content = re.sub(r"[\[\]()<>°\-'#\s]", "", annotation)
    if len(content) == 0:
        return 1, ""
    return 0, annotation


def hash_unit_space(annotation: str) -> tuple[int, str]:
    """Make the ``#_`` marker a standalone, whitespace-delimited token.

    ``#_`` means "from here to the end of the unit is non-Italian", so it
    has to be recognisable as its own token wherever it appears:

      * ``[#_ word]``  -> ``#_ [word]``  (the overlap bracket moves after
        the marker, so the marker itself is never inside an overlap span)
      * ``word#_``     -> ``word #_``
      * ``#_word``     -> ``#_ word``

    Not part of WARNING_RULES: it must run *before* the TU-level ``#_``
    detection in ``TranscriptionUnit.__post_init__`` (step 2b), which
    otherwise skips normalization for non-Italian text. Applied there,
    gated by the ``HASH_UNIT_SPACE`` normalization key.
    """
    count = 0
    annotation, n = re.subn(r"\[#_ ?", "#_ [", annotation)
    count += n
    annotation, n = re.subn(r"(?<=\S)#_(?=\s|$)", " #_", annotation)
    count += n
    annotation, n = re.subn(r"(?<!\S)#_(?=\S)", "#_ ", annotation)
    count += n
    return count, annotation


# ---------------------------------------------------------------------------
# Rule registry
#
# WARNING_RULES are applied in order — order is load-bearing.
# See normalize.adoc for the rationale behind each position.
# ---------------------------------------------------------------------------

WARNING_RULES.extend([
    # Remove illegal symbols first so later rules see clean input.
    ValidationRule("SYMBOL_NOT_ALLOWED",   clean_non_jefferson_symbols),
    # `((P))` is the same thing as a shortpause: from here on only `(.)` exists.
    ValidationRule("PAUSE_LABEL",          pause_label),
    # Normalize spacing inside NVB spans before trimming pauses, so TRIM_PAUSES
    # sees a single well-formed (.) / ((...)) token.
    ValidationRule("META_TAGS",            meta_tag),
    # Fix bracket/punctuation spacing before trimming leading/trailing markers,
    # so the trim patterns see normalized whitespace.
    ValidationRule("UNEVEN_SPACES",        check_spaces),
    ValidationRule("TRIM_PAUSES",          remove_pauses),
    ValidationRule("TRIM_PROSODICLINKS",   remove_prosodiclinks),
    ValidationRule("UNEVEN_SPACES",        space_prosodiclink),
    ValidationRule("OVERLAP_PROLONGATION", overlap_prolongations),
    ValidationRule("MULTIPLE_SPACES",      remove_spaces),
    # Accent normalization runs after structural cleanup.
    ValidationRule("ACCENTS",              replace_che),
    ValidationRule("ACCENTS",              replace_po),
    ValidationRule("ACCENTS",              replace_pero),
    ValidationRule("ACCENTS",              replace_cioe),
    ValidationRule("WORD_CORRECTIONS",     apply_word_corrections),
    ValidationRule("WORD_CORRECTIONS",     replace_sto),
    ValidationRule("WORD_CORRECTIONS",     replace_ndo),
    ValidationRule("NUMBERS",              check_numbers),
    # Span-internal spacing fixed after the annotation is otherwise clean.
    ValidationRule("UNEVEN_SPACES",        check_spaces_dots),
    ValidationRule("UNEVEN_SPACES",        check_spaces_angular),
    # Symbol-order corrections run last, after all content is in final form.
    ValidationRule("SWITCHES",             switch_symbols),
    ValidationRule("SWITCHES",             switch_NVB),
    # Re-run space normalization after switch_NVB, because moving an NVB tag
    # out of a bracket can leave a stray space inside it.
    ValidationRule("UNEVEN_SPACES",        check_spaces),
    # Remove empty bracket spans created by earlier rules (e.g. [(.)] → []
    # after TRIM_PAUSES strips a pause that was the sole content of a span).
    ValidationRule("EMPTY_SPANS",          remove_empty_spans),
    # Flag annotation-level units that have no content left after normalization.
    # Callers should exclude any TU whose normalized result is ''.
    ValidationRule("EMPTY_UNIT",           flag_empty_unit),
])

ERROR_RULES.extend([
    ValidationRule("UNBALANCED_DOTS",
                   check_even_dots),
    ValidationRule("UNBALANCED_PACE",
                   check_angular_parentheses),
    ValidationRule("UNBALANCED_GUESS",
                   check_guess_parentheses),
    ValidationRule("UNBALANCED_OVERLAP",
                   partial(check_normal_parentheses, open_char="[", close_char="]")),
])
