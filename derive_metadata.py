#!/usr/bin/env python3
"""
derive_metadata.py - Compute the derived metadata columns of a KIParla module.

Derived columns are not collected by hand: they follow from the module data.

  conversations.tsv
    participants         speakers of tsv/<code>.vert.tsv, without unidentified-speaker
                         placeholders (??, ???, ...) and non-participant tiers
                         (environment, ...)
    participants-number  number of codes in `participants`
    unknown-participant  yes if the transcript has at least one placeholder, else no
    duration             length of the recording (hh:mm:ss), read from the audio file
                         with ffprobe; only with --audio-dir
  participants.tsv
    conversations        conversations whose transcript includes the participant

By default nothing is written: the script reports the cells that differ from the
computed values. With --write it updates them. A list that already holds the right
codes keeps its order; otherwise it is rewritten (order of first appearance for
`participants`, order of conversations.tsv for `conversations`). A value that cannot
be computed (no transcript, no audio file) is left as it is.

Usage:
    python derive_metadata.py <module_dir> [...] [--audio-dir DIR] [--write]

Exit code: 1 if differences were found and not written, 0 otherwise.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

from check_participants import is_placeholder_speaker

AUDIO_SUFFIXES = (".mp3", ".wav", ".m4a", ".flac")
# metadata durations and ffprobe may differ by rounding
DURATION_TOLERANCE = 1.0


def speakers_in_order(path: Path) -> list[str]:
    """Speakers of a vert.tsv file, in order of first appearance."""
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        return list(dict.fromkeys(row["speaker"].strip() for row in reader if row["speaker"].strip()))


def split_list(value: str) -> list[str]:
    return [v.strip() for v in (value or "").split(";") if v.strip() not in ("", "N/A")]


def merge_list(current: str, computed: list[str]) -> str:
    """`current` if it already holds exactly the computed codes, once each."""
    if sorted(split_list(current)) == sorted(computed):
        return current
    return ";".join(computed) or "N/A"


def parse_duration(value: str) -> float | None:
    try:
        h, m, s = (int(x) for x in value.split(":"))
    except ValueError:
        return None
    return h * 3600 + m * 60 + s


def format_duration(seconds: float) -> str:
    s = round(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def audio_duration(audio_dir: Path, code: str) -> float | None:
    for path in sorted(audio_dir.rglob(f"{code}.*")):
        if path.suffix.lower() in AUDIO_SUFFIXES:
            out = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration",
                 "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
                capture_output=True, text=True, check=True).stdout.strip()
            return float(out)
    return None


def read_table(path: Path) -> tuple[list[str], list[dict], str]:
    with path.open(encoding="utf-8", newline="") as f:
        eol = "\r\n" if f.readline().endswith("\r\n") else "\n"
        f.seek(0)
        reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        return list(reader.fieldnames), list(reader), eol


def write_table(path: Path, header: list[str], rows: list[dict], eol: str) -> None:
    lines = ["\t".join(header)] + ["\t".join(row[c] for c in header) for row in rows]
    path.write_bytes((eol.join(lines) + eol).encode("utf-8"))


def derive_module(module_dir: Path, audio_dir: Path | None = None) -> tuple[dict, list[tuple]]:
    """Return ({filename: (header, rows, eol)} with computed values filled in,
    [(filename, code, column, old, new)])."""
    meta = module_dir / "metadata"
    tables = {name: read_table(meta / name) for name in ("conversations.tsv", "participants.tsv")}
    changes: list[tuple] = []
    appearances: dict[str, list[str]] = {}
    transcribed: set[str] = set()

    def update(filename, row, column, value):
        if column in row and row[column] != value:
            changes.append((filename, row["code"], column, row[column], value))
            row[column] = value

    for row in tables["conversations.tsv"][1]:
        code = row["code"]
        vert = module_dir / "tsv" / f"{code}.vert.tsv"
        if vert.is_file():
            transcribed.add(code)
            speakers = speakers_in_order(vert)
            for speaker in speakers:
                appearances.setdefault(speaker, []).append(code)
            real = [s for s in speakers if not is_placeholder_speaker(s)]
            unknown = any(set(s) == {"?"} for s in speakers)
            update("conversations.tsv", row, "participants",
                   merge_list(row.get("participants", ""), real))
            update("conversations.tsv", row, "participants-number", str(len(real)))
            update("conversations.tsv", row, "unknown-participant", "yes" if unknown else "no")
        if audio_dir is not None and "duration" in row:
            actual = audio_duration(audio_dir, code)
            if actual is not None:
                current = parse_duration(row["duration"])
                if current is None or abs(current - actual) > DURATION_TOLERANCE:
                    update("conversations.tsv", row, "duration", format_duration(actual))

    for row in tables["participants.tsv"][1]:
        found = appearances.get(row["code"], [])
        # keep conversations that have no transcript here: they cannot be checked
        untranscribed = [c for c in split_list(row.get("conversations", "")) if c not in transcribed]
        update("participants.tsv", row, "conversations",
               merge_list(row.get("conversations", ""), found + untranscribed))

    return tables, changes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("module_dirs", nargs="+", type=Path)
    parser.add_argument("--audio-dir", type=Path,
                        help="directory with <code>.mp3/.wav (searched recursively), to compute `duration`")
    parser.add_argument("--write", action="store_true", help="update the metadata files")
    args = parser.parse_args(argv)
    if args.audio_dir is not None:
        if len(args.module_dirs) > 1:
            parser.error("--audio-dir applies to one module at a time")
        if not args.audio_dir.is_dir():
            parser.error(f"{args.audio_dir} is not a directory")

    total = 0
    for module_dir in args.module_dirs:
        tables, changes = derive_module(module_dir, args.audio_dir)
        total += len(changes)
        print(f"{module_dir.name}: {len(changes)} cell(s) differ")
        for filename, code, column, old, new in changes:
            print(f"  {filename}\t{code}\t{column}\t{old!r} -> {new!r}")
        if args.write:
            for filename in {c[0] for c in changes}:
                write_table(module_dir / "metadata" / filename, *tables[filename])
    return 1 if total and not args.write else 0


if __name__ == "__main__":
    sys.exit(main())
