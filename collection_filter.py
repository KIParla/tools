#!/usr/bin/env python3
"""
collection_filter.py - Reduce the files of KIParla-collection to the annotation that
every module offers, as in the aggregated `KIParla` NoSketch corpus (registry_attrs.py).

Language variation and translations are not marked in all modules, so they are removed:

  tsv/*.vert.tsv  `code_variation` is emptied (`_`; the column stays, so the files keep
                  the module format) and the markers (#word, #*word, $word, "# ", "#_ ")
                  are cut from `span` and `form`
  eaf/*.eaf       the translation tiers (ft@<speaker>, *_trad) are removed and the
                  markers are cut from the transcription

The linear files need no treatment: they are generated from the filtered tsv/. Module
metadata are reduced by merge_metadata.py.

The files are modified in place: run it only on the copies in KIParla-collection
(regenerate_local.py does), never on a module.

Usage:
    python collection_filter.py <KIParla-collection dir>
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from textutil import ENCODING_READ, ENCODING_WRITE

# "#_ " and "# " (with the space that follows them), "#*word", "#word", "$word"
_MARKER = re.compile(r"#_ ?|#\*|# ?|\$")

_TRANSLATION_ID = r'(?=[^>]*\bTIER_ID="(?:ft@[^"]*|[^"]*_trad)")'
_TRANSLATION_TIER = re.compile(
    rf"[ \t]*<TIER\b{_TRANSLATION_ID}(?:[^>]*/>|[^>]*(?<!/)>.*?</TIER>)[ \t]*\r?\n?", re.S)
_ANNOTATION_VALUE = re.compile(r"(<ANNOTATION_VALUE>)(.*?)(</ANNOTATION_VALUE>)", re.S)


def strip_markers(text: str) -> str:
    if not _MARKER.search(text):
        return text
    return _MARKER.sub("", text).strip()


def filter_vert(text: str) -> str:
    """A vert.tsv without language-variation information. Only the cells concerned
    change; line endings are preserved."""
    lines = text.split("\n")
    header = lines[0].rstrip("\r").split("\t")
    columns = {name: header.index(name) for name in ("span", "form", "code_variation")}
    for i in range(1, len(lines)):
        if not lines[i].rstrip("\r"):
            continue
        end = "\r" if lines[i].endswith("\r") else ""
        cells = lines[i].rstrip("\r").split("\t")
        for name in ("span", "form"):
            cells[columns[name]] = strip_markers(cells[columns[name]]) or "_"
        cells[columns["code_variation"]] = "_"
        lines[i] = "\t".join(cells) + end
    return "\n".join(lines)


def filter_eaf(text: str) -> str:
    """An EAF document without translation tiers and language-variation markers."""
    text = _TRANSLATION_TIER.sub("", text)
    return _ANNOTATION_VALUE.sub(lambda m: m[1] + strip_markers(m[2]) + m[3], text)


def filter_collection(collection: Path) -> dict[str, int]:
    """Filter tsv/ and eaf/ in place; return the number of files changed per folder."""
    changed = {}
    for folder, pattern, function in (("tsv", "*.vert.tsv", filter_vert), ("eaf", "*.eaf", filter_eaf)):
        changed[folder] = 0
        for path in sorted((collection / folder).glob(pattern)):
            with path.open(encoding=ENCODING_READ, newline="") as f:
                old = f.read()
            new = function(old)
            if new != old:
                with path.open("w", encoding=ENCODING_WRITE, newline="") as f:
                    f.write(new)
                changed[folder] += 1
    return changed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("collection", type=Path, help="the KIParla-collection directory")
    args = parser.parse_args(argv)
    if args.collection.resolve().name != "KIParla-collection":
        parser.error("refusing to run outside a directory named KIParla-collection: files are modified in place")
    for folder, n in filter_collection(args.collection).items():
        print(f"{folder}: {n} file(s) filtered")
    return 0


if __name__ == "__main__":
    sys.exit(main())
