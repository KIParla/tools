"""Tests for split-word continuation handling (`word~ ... ~word`)."""
from __future__ import annotations

import csv
import io
from pathlib import Path

import config
import make_patch
import realign_token_ids
import reconcile
import refresh_positions as rp
import serialize
import tsv2formats
import tsv2vert
from data import Transcript, TranscriptionUnit


def _build_transcript(units: list[tuple[int, str, float, float, str]], cfg=None) -> Transcript:
    cfg = cfg or {}
    t = Transcript("TEST")
    for tu_id, spk, start, end, text in units:
        t.add(TranscriptionUnit(
            tu_id=tu_id, speaker=spk, start=start, end=end,
            duration=end - start, annotation=text, cfg=cfg,
        ))
    t.sort()
    for tu in t.transcription_units:
        tu.tokenize(cfg)
    t.find_overlaps(0.1)
    t.check_overlaps(0.1)
    for tu in t.transcription_units:
        if tu.include:
            tu.add_token_features()
    t.resolve_continuations(cfg)
    return t


def _rows_from_transcript(t: Transcript, tmp_path: Path) -> list[dict]:
    out = tmp_path / "out.vert.tsv"
    serialize.conversation_to_conll(t, out)
    with out.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


# ---------------------------------------------------------------------------
# Transcript.resolve_continuations + serialize.py
# ---------------------------------------------------------------------------

class TestResolveContinuations:
    def test_adjacent_same_tu(self, tmp_path):
        t = _build_transcript([(0, "A", 0.0, 2.0, "bevo alco~ ~ol qui")])
        rows = _rows_from_transcript(t, tmp_path)
        assert [(r["token_id"], r["span"], r["form"], r["transcription_feats"]) for r in rows] == [
            ("0-0", "bevo", "bevo", "_"),
            ("0-1", "alco~", "alcool", "Interrupted=Yes"),
            ("0-2", "~ol", "_", "Continues=0-1"),
            ("0-3", "qui", "qui", "_"),
        ]

    def test_same_tu_with_pause_and_nvb(self, tmp_path):
        t = _build_transcript([
            (0, "A", 0.0, 3.0, "sono abi~ (.) ~tuato e fa~ ((ride)) ~re"),
        ])
        rows = _rows_from_transcript(t, tmp_path)
        by_id = {r["token_id"]: r for r in rows}

        assert by_id["0-1"]["span"] == "abi~"
        assert by_id["0-1"]["form"] == "abituato"
        assert by_id["0-1"]["transcription_feats"] == "Interrupted=Yes|PauseAfter=Yes"
        assert by_id["0-2"]["type"] == "shortpause"
        assert by_id["0-3"]["span"] == "~tuato"
        assert by_id["0-3"]["form"] == "_"
        assert by_id["0-3"]["transcription_feats"] == "Continues=0-1"

        assert by_id["0-5"]["span"] == "fa~"
        assert by_id["0-5"]["form"] == "fare"
        assert by_id["0-5"]["transcription_feats"] == "Interrupted=Yes"
        assert by_id["0-6"]["type"] == "nonverbalbehavior"
        assert by_id["0-7"]["span"] == "~re"
        assert by_id["0-7"]["form"] == "_"
        assert by_id["0-7"]["transcription_feats"] == "Continues=0-5"

    def test_cross_tu_same_speaker_adjacent(self, tmp_path):
        t = _build_transcript([
            (0, "A", 0.0, 1.0, "è mol~"),
            (1, "A", 1.2, 2.0, "~to::: bello."),
        ])
        rows = _rows_from_transcript(t, tmp_path)
        by_id = {r["token_id"]: r for r in rows}

        assert by_id["0-1"]["span"] == "mol~"
        assert by_id["0-1"]["form"] == "molto"
        assert by_id["0-1"]["transcription_feats"] == "Interrupted=Yes"

        assert by_id["1-0"]["span"] == "~to:::"
        assert by_id["1-0"]["form"] == "_"
        assert by_id["1-0"]["transcription_feats"] == "Continues=0-1"
        assert by_id["1-0"]["prolongations"] == "1x3"

    def test_cross_tu_with_other_speaker_between_does_not_join(self, tmp_path):
        t = _build_transcript([
            (0, "A", 0.0, 1.0, "è so~"),
            (1, "B", 1.1, 1.5, "rottamata"),
            (2, "A", 1.6, 2.5, "~mata"),
        ])
        rows = _rows_from_transcript(t, tmp_path)
        by_id = {r["token_id"]: r for r in rows}

        assert by_id["0-1"]["form"] == "so~"
        assert by_id["0-1"]["transcription_feats"] == "Interrupted=Yes"
        assert by_id["1-0"]["form"] == "rottamata"
        assert by_id["2-0"]["form"] == "~mata"
        assert by_id["2-0"]["transcription_feats"] == "Interrupted=Yes"

    def test_same_tu_with_interjection_from_closed_list(self, tmp_path):
        t = _build_transcript([
            (0, "A", 0.0, 2.0, "paradossal~ eh ~mente"),
        ])
        rows = _rows_from_transcript(t, tmp_path)
        by_id = {r["token_id"]: r for r in rows}
        assert by_id["0-0"]["form"] == "paradossalmente"
        assert by_id["0-0"]["transcription_feats"] == "Interrupted=Yes"
        assert by_id["0-1"]["form"] == "eh"
        assert by_id["0-2"]["form"] == "_"
        assert by_id["0-2"]["transcription_feats"] == "Continues=0-0"

    def test_custom_interjection_list_in_cfg(self, tmp_path):
        t = _build_transcript(
            [(0, "A", 0.0, 2.0, "paradossal~ eh ~mente")],
            cfg={"continuation_interjections": []},
        )
        rows = _rows_from_transcript(t, tmp_path)
        assert [r["form"] for r in rows] == ["paradossal~", "eh", "~mente"]

    def test_different_speakers_do_not_join(self, tmp_path):
        t = _build_transcript([
            (0, "A", 0.0, 1.0, "mol~"),
            (1, "B", 1.1, 2.0, "~to"),
        ])
        rows = _rows_from_transcript(t, tmp_path)
        assert rows[0]["form"] == "mol~"
        assert rows[0]["transcription_feats"] == "Interrupted=Yes"
        assert rows[1]["form"] == "~to"
        assert rows[1]["transcription_feats"] == "Interrupted=Yes"

    def test_intervening_linguistic_word_breaks_chain(self, tmp_path):
        t = _build_transcript([
            (0, "A", 0.0, 2.0, "vola~ ciao ~ascia"),
        ])
        rows = _rows_from_transcript(t, tmp_path)
        assert [r["form"] for r in rows] == ["vola~", "ciao", "~ascia"]
        assert rows[0]["transcription_feats"] == "Interrupted=Yes"
        assert rows[2]["transcription_feats"] == "Interrupted=Yes"

    def test_three_part_split(self, tmp_path):
        t = _build_transcript([
            (0, "A", 0.0, 3.0, "pa~ (.) ~ro~ (.) ~la"),
        ])
        rows = _rows_from_transcript(t, tmp_path)
        by_id = {r["token_id"]: r for r in rows}
        assert by_id["0-0"]["form"] == "parola"
        assert by_id["0-0"]["transcription_feats"] == "Interrupted=Yes|PauseAfter=Yes"
        assert by_id["0-2"]["form"] == "_"
        assert by_id["0-2"]["transcription_feats"] == "Continues=0-0|PauseAfter=Yes"
        assert by_id["0-4"]["form"] == "_"
        assert by_id["0-4"]["transcription_feats"] == "Continues=0-0"

    def test_preserves_intonation_and_volume_on_continuation(self, tmp_path):
        t = _build_transcript([
            (0, "A", 0.0, 2.0, "PEC~ (.) ~CATO,"),
        ])
        rows = _rows_from_transcript(t, tmp_path)
        by_id = {r["token_id"]: r for r in rows}
        assert by_id["0-0"]["form"] == "peccato"
        assert "Interrupted=Yes" in by_id["0-0"]["transcription_feats"]
        assert "Volume=High" in by_id["0-0"]["transcription_feats"]
        assert by_id["0-2"]["form"] == "_"
        assert by_id["0-2"]["transcription_feats"] == "Intonation=WeaklyRising|Continues=0-0|Volume=High"

    def test_full_pipeline_process_and_conllu(self, tmp_path):
        csv_path = tmp_path / "CONV.csv"
        csv_path.write_text(
            "tu_id\tspeaker\tstart\tend\tduration\ttext\n"
            "0\tA\t0.0\t2.0\t2.0\tsinceramen~ (.) ~te,\n",
            encoding="utf-8",
        )
        out_dir = tmp_path / "out"
        _, tr = serialize.process(csv_path, out_dir, return_transcript=True)

        vert_path = out_dir / "CONV.vert.tsv"
        with vert_path.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        assert rows[0]["form"] == "sinceramente"
        assert rows[0]["transcription_feats"] == "Interrupted=Yes|PauseAfter=Yes"
        assert rows[2]["form"] == "_"
        assert rows[2]["transcription_feats"] == "Intonation=WeaklyRising|Continues=0-0"

        # conversation_to_linear omits "_" from orthographic
        lin_path = tmp_path / "CONV.lin.csv"
        serialize.conversation_to_linear(tr, lin_path)
        with lin_path.open(encoding="utf-8", newline="") as f:
            lin_rows = list(csv.DictReader(f, delimiter="\t"))
        assert lin_rows[0]["orthographic"] == "sinceramente (.)"

        # conll2conllu keeps Continues= in MISC and omits "_" from # text
        conllu_path = tmp_path / "CONV.conllu"
        serialize.conll2conllu(vert_path, conllu_path)
        conllu = conllu_path.read_text(encoding="utf-8")
        assert "# text = sinceramente\n" in conllu
        assert "# jefferson_text = sinceramen~ (.) ~te,\n" in conllu
        assert "Continues=0-0" in conllu
        assert "KID=0-0" in conllu


# ---------------------------------------------------------------------------
# reconcile.py — remapping & syncing Continues=<KID>
# ---------------------------------------------------------------------------

V2_FIELDS = serialize.VERT_FIELDNAMES


def _v2_tok(tu, idx, span, form=None, speaker="A", begin=None, end=None, **over):
    row = dict.fromkeys(V2_FIELDS, "_")
    row.update(
        token_id=f"{tu}-{idx}", speaker=speaker, tu_id=str(tu), id=str(idx),
        span=span, form=span.lower() if form is None else form, type="linguistic",
    )
    align = []
    if begin is not None:
        align.append(f"Begin={begin}")
    if end is not None:
        align.append(f"End={end}")
    if align:
        row["align"] = "|".join(align)
    row.update(over)
    return row


class TestReconcileContinuations:
    def test_unchanged_continuation_keeps_old_ids(self):
        old = [
            _v2_tok(10, 4, "abi~", form="abituato", begin=1.0,
                    transcription_feats="Interrupted=Yes|PauseAfter=Yes", lemma="abituare", upos="VERB"),
            _v2_tok(10, 5, "(.)", form="(.)", type="shortpause"),
            _v2_tok(10, 6, "~tuato", form="_", end=2.0, transcription_feats="Continues=10-4"),
        ]
        new = [
            _v2_tok(1, 0, "abi~", form="abituato", begin=1.0,
                    transcription_feats="Interrupted=Yes|PauseAfter=Yes"),
            _v2_tok(1, 1, "(.)", form="(.)", type="shortpause"),
            _v2_tok(1, 2, "~tuato", form="_", end=2.0, transcription_feats="Continues=1-0"),
        ]
        rows, _, _ = reconcile.reconcile_rows(old, new)
        assert rows[0]["token_id"] == "10-4"
        assert rows[0]["form"] == "abituato"
        assert rows[0]["lemma"] == "abituare"
        assert rows[2]["token_id"] == "10-6"
        assert rows[2]["form"] == "_"
        assert rows[2]["transcription_feats"] == "Continues=10-4"

    def test_new_unit_remaps_continues_to_fresh_tu_id(self):
        old = [_v2_tok(10, 0, "ciao", begin=0.0, end=1.0)]
        new = [
            _v2_tok(0, 0, "ciao", begin=0.0, end=1.0),
            _v2_tok(1, 0, "mol~", form="molto", begin=2.0, end=2.5,
                    transcription_feats="Interrupted=Yes"),
            _v2_tok(2, 0, "~to", form="_", begin=2.6, end=3.0,
                    transcription_feats="Continues=1-0"),
        ]
        rows, mapping, _ = reconcile.reconcile_rows(old, new)
        assert mapping[1] == 11 and mapping[2] == 12
        assert rows[1]["token_id"] == "11-0"
        assert rows[2]["token_id"] == "12-0"
        assert rows[2]["transcription_feats"] == "Continues=11-0"

    def test_inserted_tokens_in_existing_unit_remap_continues(self):
        old = [_v2_tok(5, 0, "ecco", begin=0.0, end=2.0)]
        new = [
            _v2_tok(0, 0, "ecco", begin=0.0),
            _v2_tok(0, 1, "alco~", form="alcool", transcription_feats="Interrupted=Yes"),
            _v2_tok(0, 2, "~ol", form="_", end=2.0, transcription_feats="Continues=0-1"),
        ]
        rows, _, _ = reconcile.reconcile_rows(old, new)
        assert [r["token_id"] for r in rows] == ["5-0", "5-1", "5-2"]
        assert rows[2]["transcription_feats"] == "Continues=5-1"

    def test_pre_feature_tsv_upgrades_and_clears_stale_fragment_lemma(self):
        old = [
            _v2_tok(10, 0, "abi~", form="abi~", begin=1.0,
                    transcription_feats="Interrupted=Yes|PauseAfter=Yes", lemma="x", upos="X"),
            _v2_tok(10, 1, "(.)", form="(.)", type="shortpause"),
            _v2_tok(10, 2, "~tuato", form="~tuato", end=2.0,
                    transcription_feats="Interrupted=Yes", lemma="x", upos="X"),
        ]
        new = [
            _v2_tok(0, 0, "abi~", form="abituato", begin=1.0,
                    transcription_feats="Interrupted=Yes|PauseAfter=Yes"),
            _v2_tok(0, 1, "(.)", form="(.)", type="shortpause"),
            _v2_tok(0, 2, "~tuato", form="_", end=2.0, transcription_feats="Continues=0-0"),
        ]
        rows, _, _ = reconcile.reconcile_rows(old, new)
        assert rows[0]["form"] == "abituato"
        assert rows[0]["lemma"] == "_"
        assert rows[2]["form"] == "_"
        assert rows[2]["lemma"] == "_"
        assert rows[2]["transcription_feats"] == "Continues=10-0"

    def test_breaking_a_continuation_restores_head_form(self):
        old = [
            _v2_tok(10, 0, "abi~", form="abituato", begin=1.0, end=1.5,
                    transcription_feats="Interrupted=Yes", lemma="abituare", upos="VERB"),
            _v2_tok(11, 0, "~tuato", form="_", begin=1.6, end=2.0,
                    transcription_feats="Continues=10-0"),
        ]
        new = [
            _v2_tok(0, 0, "abi~", form="abi~", begin=1.0, end=1.5,
                    transcription_feats="Interrupted=Yes"),
            _v2_tok(1, 0, "tutto", form="tutto", begin=1.6, end=2.0),
        ]
        rows, _, _ = reconcile.reconcile_rows(old, new)
        assert rows[0]["token_id"] == "10-0"
        assert rows[0]["form"] == "abi~"
        assert rows[0]["lemma"] == "_"
        assert rows[1]["form"] == "tutto"
        assert rows[1]["transcription_feats"] == "_"

    def test_manual_head_form_on_self_repair_is_preserved_when_spans_unchanged(self):
        old = [
            _v2_tok(440, 8, "strad~", form="strategia", begin=1.0,
                    transcription_feats="Interrupted=Yes|ProsodicLink=Yes",
                    lemma="strategia", upos="NOUN"),
            _v2_tok(440, 9, "~tegia", form="_", end=2.0,
                    transcription_feats="Continues=440-8"),
        ]
        new = [
            _v2_tok(0, 0, "strad~", form="stradtegia", begin=1.0,
                    transcription_feats="Interrupted=Yes|ProsodicLink=Yes"),
            _v2_tok(0, 1, "~tegia", form="_", end=2.0,
                    transcription_feats="Continues=0-0"),
        ]
        rows, _, _ = reconcile.reconcile_rows(old, new)
        assert rows[0]["token_id"] == "440-8"
        assert rows[0]["form"] == "strategia"
        assert rows[0]["lemma"] == "strategia"
        assert rows[1]["transcription_feats"] == "Continues=440-8"


# ---------------------------------------------------------------------------
# realign_token_ids.py, refresh_positions.py, make_patch.py, downstream
# ---------------------------------------------------------------------------

def test_realign_rewrites_continues_references(tmp_path):
    csv_path = tmp_path / "wip.csv"
    csv_path.write_text(
        "token_id,speaker,tu_id,span,form,transcription_feats\n"
        "1-0,A,1,uno,uno,_\n"
        "1-2,A,1,alco~,alcool,Interrupted=Yes\n"
        "1-1,A,1,~ol,_,Continues=1-2\n",
        encoding="utf-8",
    )
    rows = realign_token_ids.read_table(csv_path)
    tsv = [
        {"token_id": "1-0", "tu_id": "1", "span": "uno", "form": "uno", "type": "linguistic"},
        {"token_id": "1-1", "tu_id": "1", "span": "alco~", "form": "alcool", "type": "linguistic"},
        {"token_id": "1-2", "tu_id": "1", "span": "~ol", "form": "_", "type": "linguistic"},
    ]
    new_ids, _ = realign_token_ids.realign(rows, tsv)
    id_map = {r["token_id"]: n for r, n in zip(rows, new_ids)}
    realign_token_ids.rewrite_ids(csv_path, new_ids, id_map=id_map)
    updated = realign_token_ids.read_table(csv_path)
    assert [r["token_id"] for r in updated] == ["1-0", "1-1", "1-2"]
    assert updated[2]["transcription_feats"] == "Continues=1-1"


def test_refresh_positions_handles_joined_head_and_underscore_continuation():
    rows = [
        {"token_id": "0-0", "speaker": "A", "tu_id": "0", "span": "[aromati~",
         "form": "aromatizzata", "type": "linguistic",
         "transcription_feats": "Interrupted=Yes|PauseAfter=Yes",
         "prolongations": "_", "pace": "_", "guesses": "_", "overlaps": "0-8(5)"},
        {"token_id": "0-1", "speaker": "A", "tu_id": "0", "span": "(.)",
         "form": "(.)", "type": "shortpause",
         "transcription_feats": "_",
         "prolongations": "_", "pace": "_", "guesses": "_", "overlaps": "X(5)"},
        {"token_id": "0-2", "speaker": "A", "tu_id": "0", "span": "~zzata]",
         "form": "_", "type": "linguistic",
         "transcription_feats": "Continues=0-0",
         "prolongations": "_", "pace": "_", "guesses": "_", "overlaps": "0-6(5)"},
    ]
    values, problems = rp.recompute(rows, rows, config.load_config("KIP"))
    assert not problems
    assert values[0]["overlaps"] == "0-8(5)"
    assert values[1]["overlaps"] == "X(5)"
    assert values[2]["overlaps"] == "0-6(5)"


def test_make_patch_suppresses_interrupted_when_continues_present():
    res = make_patch.update_jefferson_feats(
        tsv_value="Continues=0-0",
        csv_value="_",
        span_changed=True,
        old_span="~na",
        new_span="[~na]",
    )
    assert res == "Continues=0-0"

    res_cc = make_patch.update_jefferson_feats(
        tsv_value="CoCompletes=834-4",
        csv_value="_",
        span_changed=True,
        old_span="~mata",
        new_span="[~mata]",
    )
    assert res_cc == "CoCompletes=834-4"


    res_cc_interrupted = make_patch.update_jefferson_feats(
        tsv_value="Interrupted=Yes|CoCompletes=1927-0",
        csv_value="_",
        span_changed=True,
        old_span="~ta:set~",
        new_span="[~ta:set~]",
        new_form="ottantaset~",
    )
    assert res_cc_interrupted == "CoCompletes=1927-0|Interrupted=Yes"


def test_reconcile_preserves_cocompletes_and_full_form():
    old = [
        _v2_tok(834, 0, "rotta[mata]", form="rottamata", speaker="A", begin=1.0, end=2.0),
        _v2_tok(835, 0, "~mata", form="rottamata", speaker="B", begin=1.8, end=2.2,
                transcription_feats="CoCompletes=834-0", lemma="rottamare", upos="VERB"),
        _v2_tok(836, 0, "~ta:set~", form="ottantaset~", speaker="B", begin=2.3, end=2.8,
                transcription_feats="Interrupted=Yes|CoCompletes=834-0"),
    ]
    new = [
        _v2_tok(0, 0, "rotta[mata]", form="rottamata", speaker="A", begin=1.0, end=2.0),
        _v2_tok(1, 0, "[~mata]", form="~mata", speaker="B", begin=1.8, end=2.2,
                transcription_feats="Interrupted=Yes"),
        _v2_tok(2, 0, "[~ta:set~]", form="~taset~", speaker="B", begin=2.3, end=2.8,
                transcription_feats="Interrupted=Yes"),
    ]
    rows, _, _ = reconcile.reconcile_rows(old, new)
    assert rows[1]["token_id"] == "835-0"
    assert rows[1]["form"] == "rottamata"
    assert rows[1]["lemma"] == "rottamare"
    assert rows[1]["transcription_feats"] == "CoCompletes=834-0"
    assert rows[2]["form"] == "ottantaset~"
    assert rows[2]["transcription_feats"] == "Interrupted=Yes|CoCompletes=834-0"


def test_realign_rewrites_cocompletes_references(tmp_path):
    csv_path = tmp_path / "wip.csv"
    csv_path.write_text(
        "token_id,speaker,tu_id,span,form,transcription_feats\n"
        "1-0,A,1,uno,uno,_\n"
        "1-2,A,1,rotta[mata],rottamata,_\n"
        "1-1,A,1,due,due,_\n"
        "2-0,B,2,[~mata],rottamata,CoCompletes=1-2\n",
        encoding="utf-8",
    )
    rows = realign_token_ids.read_table(csv_path)
    tsv = [
        {"token_id": "1-0", "tu_id": "1", "span": "uno", "form": "uno", "type": "linguistic"},
        {"token_id": "1-1", "tu_id": "1", "span": "rotta[mata]", "form": "rottamata", "type": "linguistic"},
        {"token_id": "1-2", "tu_id": "1", "span": "due", "form": "due", "type": "linguistic"},
        {"token_id": "2-0", "tu_id": "2", "span": "[~mata]", "form": "rottamata", "type": "linguistic"},
    ]
    new_ids, _ = realign_token_ids.realign(rows, tsv)
    id_map = {r["token_id"]: n for r, n in zip(rows, new_ids)}
    realign_token_ids.rewrite_ids(csv_path, new_ids, id_map=id_map)
    updated = realign_token_ids.read_table(csv_path)
    assert updated[3]["transcription_feats"] == "CoCompletes=1-1"


def test_refresh_positions_handles_cocompletes_full_form():
    rows = [
        {"token_id": "241-0", "speaker": "B", "tu_id": "241", "span": "[~stesa].",
         "form": "estesa", "type": "linguistic",
         "transcription_feats": "Intonation=Falling|CoCompletes=240-6",
         "prolongations": "_", "pace": "_", "guesses": "_", "overlaps": "0-6(120)"},
    ]
    values, problems = rp.recompute(rows, rows, config.load_config("KIP"))
    assert not problems
    assert values[0]["overlaps"] == "0-6(120)"


def test_downstream_tsv2formats_and_tsv2vert_skip_continuation_form(tmp_path):
    tsv_path = tmp_path / "CONV.vert.tsv"
    tsv_path.write_text(
        "\t".join(V2_FIELDS) + "\n"
        + "\t".join(_v2_tok(0, 0, "#abi~", form="abituato", begin=0.0,
                            code_variation="ContainsVariation=Yes|Code=Other|Language=NO_ISO_CODE",
                            transcription_feats="Interrupted=Yes|PauseAfter=Yes").values()) + "\n"
        + "\t".join(_v2_tok(0, 1, "(.)", form="(.)", type="shortpause",
                            code_variation="ContainsVariation=Yes").values()) + "\n"
        + "\t".join(_v2_tok(0, 2, "#~tuato", form="_", end=1.0,
                            code_variation="ContainsVariation=Yes|Code=Other|Language=NO_ISO_CODE",
                            transcription_feats="Continues=0-0").values()) + "\n",
        encoding="utf-8",
    )
    out_jeff = tmp_path / "jeff"
    out_orth = tmp_path / "orth"
    out_jeff.mkdir()
    out_orth.mkdir()
    tsv2formats.tsv2linear([tsv_path], out_jeff, out_orth)

    assert (out_jeff / "CONV.txt").read_text(encoding="utf-8").strip() == "A\t#abi~ (.) #~tuato"
    # Continuation token has form="_", so no stray "#" or duplicate word leaks
    assert (out_orth / "CONV.txt").read_text(encoding="utf-8").strip() == "A\t#abituato"

    buf = io.StringIO()
    tsv2vert.convert_file(
        tsv_path,
        conversations={"CONV": {"code": "CONV"}},
        participants={},
        participant_attr_keys=[],
        out=buf,
        base_url="",
        artifacts_base_url="",
        artifacts_module="KIP",
        issues_base_url="",
        translations_dir=None,
    )
    vert_out = buf.getvalue()
    assert "#abituato\t0-0\t#abi~" in vert_out
    assert "0-2" not in vert_out
