#!/usr/bin/env python3
"""regenerate_local.py - Rebuild the derived repositories from released modules, locally.

After one or more modules are released (tag `vX.Y.Z` on `main`), this script does what the
former GitHub workflows did (module `notify-*.yml` -> `KIParla-collection/build.yml` and
`KIParla-NoSketch-Data/regenerate-on-release.yml`), in one go and on the local machine, so that
nothing races and the result can be inspected before it is pushed:

1. **KIParla-collection**: copies `tsv/` and `eaf/` of the modules at their release tag, removes
   language variation and translations (collection_filter.py), rebuilds the linear files, merges the metadata, regenerates `csv-metadata.json`, bumps the patch
   version in `CITATION.cff` and commits (one commit for all the modules).
2. **KIParla-NoSketch-Data**: for each module, translates the metadata, regenerates
   `<Corpus>/vertical/conversations/<CODE>.vert` and updates INFO/INFOHREF in the registry; then the aggregate
   `KIParla` corpus from the collection just built. One commit.
3. With `--push`: pushes both repositories, tags the collection and creates its GitHub Release
   (`gh`). Without `--push` nothing leaves the machine: the commands are printed.

The module repositories are read at their tag with `git archive`, so their working trees
(and any local, unpushed work in them) are never touched.

Expected layout (override with --root): <root>/tools (this script), <root>/moduli/<Module>,
<root>/KIParla-collection, <root>/KIParla-NoSketch-Data.

Not covered: recompiling the running NoSketch Engine instance and the HTML/PDF pages of
`KIParla-artifacts` (`generate_artifacts.py`, which needs pandoc and xelatex). The commands for
the pages are printed at the end.

Examples:
    python regenerate_local.py                      # every module at its latest tag, no push
    python regenerate_local.py --modules KIP ParlaBZ
    python regenerate_local.py --tag KIP=v2.1.0 --push
"""
from __future__ import annotations

import argparse
import csv
import datetime
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
MODULES = ["KIP", "KIPasti", "ParlaBO", "ParlaTO", "ParlaBZ", "Stra-ParlaBO", "Stra-ParlaTO"]
PROFILE_MODULES = ["KIP", "ParlaBO", "ParlaTO", "KIPasti", "ParlaBZ", "Stra-ParlaBO", "Stra-ParlaTO"]
ANNOTATION_LEVELS_URL = "https://kiparla.github.io/kiparla-docs/core/annotation/levels.html"
ARTIFACTS_URL = "https://kiparla.github.io/KIParla-artifacts"


def run(cmd, cwd=None, stdout=None, check=True):
    cmd = [str(c) for c in cmd]
    return subprocess.run(cmd, cwd=cwd, stdout=stdout, check=check, text=True,
                          capture_output=stdout is None).stdout


def git(repo: Path, *args, check=True) -> str:
    return (run(["git", "-C", repo, *args], check=check) or "").strip()


def corpus_name(module: str) -> str:
    return module.replace("-", "")


def version_key(tag: str):
    return tuple(int(x) for x in re.findall(r"\d+", tag))


def all_tags(repo: Path) -> list[str]:
    tags = [t for t in git(repo, "tag", "--list", "v[0-9]*").splitlines() if re.fullmatch(r"v\d+\.\d+\.\d+", t)]
    return sorted(tags, key=version_key, reverse=True)


def latest_tag(repo: Path) -> str:
    tags = all_tags(repo)
    if not tags:
        sys.exit(f"{repo}: no release tag (vX.Y.Z)")
    return tags[0]


def require_clean_main(repo: Path, fetch: bool) -> None:
    if git(repo, "branch", "--show-current") != "main":
        sys.exit(f"{repo.name}: checkout `main` first (currently on {git(repo, 'branch', '--show-current')!r})")
    if git(repo, "status", "--porcelain", "--untracked-files=no"):
        sys.exit(f"{repo.name}: uncommitted changes to tracked files; commit or stash them first")
    if fetch:
        git(repo, "pull", "--ff-only", "origin", "main")


def export_module(repo: Path, tag: str, dest: Path) -> Path:
    """The module as of `tag` (tracked files only), without touching its working tree."""
    dest.mkdir(parents=True)
    archive = subprocess.run(["git", "-C", str(repo), "archive", tag], check=True, capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", str(dest)], input=archive, check=True)
    return dest


def py(*args, cwd=None, stdout=None):
    return run([sys.executable, *args], cwd=cwd, stdout=stdout)


# -- collection ---------------------------------------------------------------------------

def rebuild_collection(coll: Path, exported: dict[str, Path], tags: dict[str, str]) -> tuple[str, bool]:
    """Returns (version, changed)."""
    for sub in ("tsv", "eaf"):
        (coll / sub).mkdir(exist_ok=True)
    for module, src in exported.items():
        for sub, pattern in (("tsv", "*.tsv"), ("eaf", "*.eaf")):
            for f in (src / sub).glob(pattern):
                shutil.copy2(f, coll / sub / f.name)
    # only the annotation every module offers, as in the aggregated NoSketch corpus
    py(TOOLS / "collection_filter.py", coll.resolve())
    py(TOOLS / "tsv2formats.py", "-i", "tsv/", "--out_enriched", "linear-enriched",
       "--out_orthographic", "linear-orthographic", cwd=coll)
    py(TOOLS / "merge_metadata.py", "--modules", *[str(p) for p in exported.values()],
       "--output-dir", "metadata/", cwd=coll)
    py(TOOLS / "csvw" / "generate_csvw.py", ".", cwd=coll)

    cff = coll / "CITATION.cff"
    text = cff.read_text(encoding="utf-8")
    major, minor, patch = re.search(r"^version:\s*(\d+)\.(\d+)\.(\d+)", text, re.M).groups()
    if not git(coll, "status", "--porcelain", "--", "tsv", "eaf", "linear-enriched", "linear-orthographic",
               "metadata", "csv-metadata.json"):
        return f"{major}.{minor}.{patch}", False   # data already up to date: no new version
    version = f"{major}.{minor}.{int(patch) + 1}"
    text = re.sub(r"^version:.*$", f"version: {version}", text, flags=re.M)
    text = re.sub(r"^date-released:.*$", f"date-released: {datetime.date.today():%Y-%m-%d}", text, flags=re.M)
    cff.write_text(text, encoding="utf-8")

    git(coll, "add", "tsv/", "eaf/", "linear-enriched/", "linear-orthographic/", "metadata/",
        "csv-metadata.json", "CITATION.cff")
    trigger = ", ".join(f"{m}@{tags[m]}" for m in exported)
    git(coll, "commit", "-m", f"chore: rebuild collection v{version} (trigger: {trigger})")
    git(coll, "tag", "-a", f"v{version}", "-m", f"Release v{version}")
    return version, True


# -- NoSketch data ------------------------------------------------------------------------

def update_info(registry: Path, label: str) -> None:
    level = py(TOOLS / "registry_attrs.py", "level", registry).strip()
    text = registry.read_text(encoding="utf-8")
    text = re.sub(r"^INFO .*$", f'INFO       "{registry.name} (release {label}, annotation level {level})"', text, flags=re.M)
    text = re.sub(r"^INFOHREF .*$", f'INFOHREF   "{ANNOTATION_LEVELS_URL}"', text, flags=re.M)
    registry.write_text(text, encoding="utf-8")


def nosketch_module(data: Path, module: str, src: Path, tag: str) -> None:
    corpus = corpus_name(module)
    meta = data / "metadata" / corpus
    py(TOOLS / "translate_metadata.py", "--input-dir", src / "metadata", "--output-dir", meta,
       "--translations", data / "translations.tsv")
    vertical = f"{corpus}/vertical/conversations"
    py(TOOLS / "tsv2vert.py", "--artifacts-base-url", ARTIFACTS_URL, "--artifacts-module", module,
       "--output-dir", data / vertical,
       meta / "conversations.tsv", meta / "participants.tsv", *sorted((src / "tsv").glob("*.vert.tsv")))
    update_info(data / "registry" / corpus, tag)
    git(data, "add", f"metadata/{corpus}", vertical, f"registry/{corpus}")


def nosketch_aggregate(data: Path, coll: Path, version: str) -> None:
    meta = data / "metadata" / "KIParla"
    py(TOOLS / "translate_metadata.py", "--input-dir", coll / "metadata", "--output-dir", meta,
       "--translations", data / "translations.tsv")
    registries = [data / "registry" / corpus_name(m) for m in MODULES]
    common = [arg for r in registries for arg in ("--common-attrs-of", r)]
    py(TOOLS / "tsv2vert.py", "--artifacts-base-url", ARTIFACTS_URL, "--artifacts-module", "KIParla",
       *common, "--output-dir", data / "KIParla" / "vertical" / "conversations",
       meta / "conversations.tsv", meta / "participants.tsv",
       *sorted((coll / "tsv").glob("*.vert.tsv")))
    aggregate = data / "registry" / "KIParla"
    py(TOOLS / "registry_attrs.py", "prune", "--modules", *[str(r) for r in registries],
       "--registry", aggregate)
    update_info(aggregate, f"v{version}")
    git(data, "add", "metadata/KIParla", "KIParla/vertical/conversations", "registry/KIParla")


# -- org profile README (.github/profile/README.md) ---------------------------------------

def _corpus_size(src: Path) -> tuple[int, float, int]:
    """Return ``(conversations, hours, linguistic_tokens)`` for a module or collection."""
    secs = 0
    convs = 0
    with (src / "metadata" / "conversations.tsv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            convs += 1
            parts = (row.get("duration") or "").strip().split(":")
            if len(parts) == 3 and all(p.isdigit() for p in parts):
                secs += int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    tokens = 0
    for p in sorted((src / "tsv").glob("*.vert.tsv")):
        with p.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                if row.get("type") == "linguistic":
                    tokens += 1
    return convs, secs / 3600.0, tokens


def update_org_profile(org_repo: Path, root: Path, exported: dict[str, Path], coll: Path,
                       tags: dict[str, str]) -> bool:
    """Refresh the Released versions and Size of the corpus tables in .github/profile/README.md."""
    readme = org_repo / "profile" / "README.md"
    if not readme.is_file():
        return False

    rel_lines = [
        "| Module | Repository | Released versions |",
        "| --- | --- | --- |",
    ]
    for m in PROFILE_MODULES:
        m_tags = all_tags(root / "moduli" / m)
        links = ", ".join(f"[{t}](https://github.com/KIParla/{m}/releases/tag/{t})" for t in m_tags)
        rel_lines.append(f"| {m} | https://github.com/KIParla/{m} | {links} |")
    rel_table = "\n".join(rel_lines)

    size_lines = [
        "| Module | Conversations | Hours | Linguistic tokens |",
        "| --- | ---: | ---: | ---: |",
    ]
    for m in PROFILE_MODULES:
        convs, hours, toks = _corpus_size(exported[m])
        size_lines.append(f"| {m} | {convs} | {hours:.1f} | {toks:,} |")
    c_convs, c_hours, c_toks = _corpus_size(coll)
    size_lines.append(f"| **KIParla collection** | **{c_convs}** | **{c_hours:.1f}** | **{c_toks:,}** |")
    size_table = "\n".join(size_lines)

    text = readme.read_text(encoding="utf-8")
    new_text = re.sub(
        r"\| Module \| Repository \| Released versions \|\n(?:\|[^\n]*\n)+",
        rel_table + "\n",
        text,
        count=1,
    )
    new_text = re.sub(
        r"\| Module \| Conversations \| Hours \| Linguistic tokens \|\n(?:\|[^\n]*\n)+",
        size_table + "\n",
        new_text,
        count=1,
    )
    if new_text == text:
        return False

    readme.write_text(new_text, encoding="utf-8")
    git(org_repo, "add", "profile/README.md")
    trigger = ", ".join(f"{m}@{tags[m]}" for m in PROFILE_MODULES)
    git(org_repo, "commit", "-m", f"docs(profile): update released versions and corpus sizes ({trigger})")
    return True


# -- main ---------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=TOOLS.parent,
                    help="directory holding tools/, moduli/, KIParla-collection/, KIParla-NoSketch-Data/")
    ap.add_argument("--modules", nargs="+", default=MODULES, choices=MODULES,
                    help="modules whose release to pick up (default: all). The collection is always "
                         "rebuilt from all seven, so a module not listed is taken at its latest tag too.")
    ap.add_argument("--tag", action="append", default=[], metavar="MODULE=vX.Y.Z",
                    help="use this tag for a module instead of its latest")
    ap.add_argument("--no-fetch", action="store_true", help="do not fetch tags / pull before starting")
    ap.add_argument("--skip-nosketch", action="store_true",
                    help="skip regenerating KIParla-NoSketch-Data (e.g. when its PR is still open)")
    ap.add_argument("--push", action="store_true",
                    help="push the updated repositories, the collection tag, and create the collection release")
    args = ap.parse_args()

    root = args.root.resolve()
    coll, data, org = root / "KIParla-collection", root / "KIParla-NoSketch-Data", root / ".github"
    required_repos = [coll] + ([] if args.skip_nosketch else [data])
    for repo in required_repos:
        if not (repo / ".git").exists():
            sys.exit(f"{repo} is not a git repository")
        require_clean_main(repo, fetch=not args.no_fetch)
    has_org = (org / ".git").exists() and (org / "profile" / "README.md").is_file()
    if has_org:
        require_clean_main(org, fetch=not args.no_fetch)

    wanted = {t.split("=", 1)[0]: t.split("=", 1)[1] for t in args.tag}
    tags: dict[str, str] = {}
    for module in MODULES:
        repo = root / "moduli" / module
        if not (repo / ".git").exists():
            sys.exit(f"{repo} is not a git repository")
        if not args.no_fetch:
            git(repo, "fetch", "--tags", "--quiet", "origin")
        tags[module] = wanted.get(module) or latest_tag(repo)
    print("Modules:", ", ".join(f"{m}@{t}" for m, t in tags.items()))

    nosketch_changed = False
    org_changed = False
    with tempfile.TemporaryDirectory() as tmp:
        exported = {m: export_module(root / "moduli" / m, tags[m], Path(tmp) / m) for m in MODULES}

        version, collection_changed = rebuild_collection(coll, exported, tags)
        print(f"KIParla-collection: committed v{version}" if collection_changed
              else f"KIParla-collection: already up to date (v{version})")

        if not args.skip_nosketch:
            for module in args.modules:
                nosketch_module(data, module, exported[module], tags[module])
                print(f"KIParla-NoSketch-Data: {corpus_name(module)} regenerated")
            nosketch_aggregate(data, coll, version)
            print("KIParla-NoSketch-Data: KIParla aggregate regenerated")

        if has_org:
            org_changed = update_org_profile(org, root, exported, coll, tags)
            print(".github: committed profile/README.md" if org_changed else ".github: already up to date")

    if not args.skip_nosketch:
        run([data / "build-sources.sh"])   # the local vertical/source files, not tracked

        if subprocess.run(["git", "-C", str(data), "diff", "--cached", "--quiet"]).returncode != 0:
            label = ", ".join(f"{m}@{tags[m]}" for m in args.modules)
            git(data, "commit", "-m", f"Regenerate {label} and the KIParla aggregate @ v{version}")
            nosketch_changed = True
            print("KIParla-NoSketch-Data: committed")
        else:
            print("KIParla-NoSketch-Data: nothing changed")

    if args.push:
        if collection_changed:
            git(coll, "push", "origin", "main", f"v{version}")
            run(["gh", "release", "create", f"v{version}", "-R", "KIParla/KIParla-collection", "--verify-tag",
                 "--title", f"v{version}", "--notes", "Rebuilt from " + ", ".join(f"{m}@{tags[m]}" for m in tags)])
        if nosketch_changed:
            git(data, "push", "origin", "main")
        if org_changed:
            git(org, "push", "origin", "main")
        print("Pushed.")
    else:
        print("\nNothing pushed. Inspect, then:")
        if collection_changed:
            print(f"  git -C {coll} push origin main v{version}")
            print(f"  gh release create v{version} -R KIParla/KIParla-collection --verify-tag --title v{version}")
        if nosketch_changed:
            print(f"  git -C {data} push origin main")
        if org_changed:
            print(f"  git -C {org} push origin main")

    print("\nStill to do by hand:")
    print("  - recompile the NoSketch Engine corpora on the server (see the NoSketch technical docs);")
    print("  - regenerate the HTML/PDF pages, for each module:")
    for module in args.modules:
        print(f"      python3 tools/generate_artifacts.py --module-root moduli/{module} "
              f"--artifacts-root KIParla-artifacts --release-label \"{module}@{tags[module]}\" "
              f"--release-url \"https://github.com/KIParla/{module}/releases/tag/{tags[module]}\"")


if __name__ == "__main__":
    main()
