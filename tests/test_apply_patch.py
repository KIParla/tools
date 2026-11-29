from conftest import load_tool_module

apply_patch = load_tool_module("apply_patch")


V2_HEADER = (
    "token_id\tspeaker\ttu_id\tsent_id\tiu_id\tid\tspan\tform\t"
    "lemma\tupos\tfeats\thead\tdeprel\ttype\tcode_variation\t"
    "transcription_feats\tspace_after\talign\tprolongations\tpace\tguesses\toverlaps"
)

CSV_HEADER = (
    "token_id,speaker,tu_id,span,form,lemma,upos,"
    "meta_label,code_variation,jefferson_feats,space_after"
)


def _write_tsv(path, header, rows):
    path.write_text("\n".join([header] + rows) + "\n", encoding="utf-8")


def _write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([header] + rows) + "\n", encoding="utf-8")


def test_apply_both_updates_v2_refreshes_positions_and_is_idempotent(tmp_path):
    tsv_path = tmp_path / "KIP" / "tsv" / "CONV001.vert.tsv"
    tsv_path.parent.mkdir(parents=True)
    csv_path = tmp_path / "wip" / "KIP" / "CONV001.csv"

    _write_tsv(tsv_path, V2_HEADER, [
        "0-0\tSPK1\t0\ts0\tiu0\t0\tdella\tdella\t_\t_\t_\t1\tcase\tlinguistic\t_\t_\t_\tBegin=0.0\t_\t_\t_\t_",
        "0-1\tSPK1\t0\ts0\tiu0\t1\tcasa\tcasa\t_\t_\t_\t0\tobl\tlinguistic\t_\t_\t_\t_\t_\t_\t_\t_",
        "0-2\tSPK1\t0\ts0\tiu0\t2\tsvo.\tsvo\t_\t_\t_\t_\t_\tlinguistic\t_\tIntonation=Falling\t_\tEnd=2.0\t_\t_\t_\t_",
    ])
    _write_csv(csv_path, CSV_HEADER, [
        "0-0,SPK1,0,della,della,di+il,ADP+DET,_,_,_,_",
        "0-0a,_,_,_,di,di,ADP,_,_,_,_",
        "0-0b,_,_,_,la,il,DET,_,_,_,_",
        "0-1,SPK1,0,ca:sa,casa,casa,NOUN,_,_,_,_",
        "0-2,SPK1,0,essevio.,essevio,SVO,NOUN,NormForm=svo,_,Intonation=falling,_",
    ])

    res = apply_patch.apply_csv(csv_path, tsv_path, module="KIP")
    assert res.changed and res.wrote
    assert res.pos_refreshed >= 1

    lines = tsv_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 6  # header + 3 surface + 2 syntactic
    col = {name: i for i, name in enumerate(lines[0].split("\t"))}
    rows = {line.split("\t")[0]: line.split("\t") for line in lines[1:]}

    assert rows["0-0"][col["lemma"]] == "di+il"
    assert rows["0-0"][col["upos"]] == "ADP+DET"
    assert rows["0-0"][col["sent_id"]] == "s0"
    assert rows["0-0"][col["iu_id"]] == "iu0"
    assert rows["0-0"][col["head"]] == "1"
    assert rows["0-0"][col["deprel"]] == "case"
    assert rows["0-0a"][col["type"]] == "syntactic"
    assert rows["0-0a"][col["lemma"]] == "di"
    assert rows["0-1"][col["prolongations"]] == "1x1"
    assert "NormForm=svo" in rows["0-2"][col["transcription_feats"]]
    assert "Intonation=Falling" in rows["0-2"][col["transcription_feats"]]

    # Running a second time is a no-op
    res2 = apply_patch.apply_csv(csv_path, tsv_path, module="KIP")
    assert not res2.changed and not res2.wrote


def test_apply_two_step_modes_and_dry_run(tmp_path):
    tsv_path = tmp_path / "CONV001.vert.tsv"
    csv_path = tmp_path / "CONV001.csv"
    _write_tsv(tsv_path, V2_HEADER, [
        "0-0\tSPK1\t0\t_\t_\t0\tco\tco\t_\t_\t_\t_\t_\tlinguistic\t_\t_\t_\tBegin=0.0|End=1.0\t_\t_\t_\t_",
    ])
    _write_csv(csv_path, CSV_HEADER, [
        "0-0,SPK1,0,cioè,cioè,cioè,CCONJ,_,_,_,_",
    ])

    before = tsv_path.read_text(encoding="utf-8")
    dry = apply_patch.apply_csv(csv_path, tsv_path, dry_run=True)
    assert dry.changed and not dry.wrote
    assert tsv_path.read_text(encoding="utf-8") == before

    step1 = apply_patch.apply_csv(csv_path, tsv_path, mode="transcription")
    assert step1.changed and step1.wrote
    row1 = tsv_path.read_text(encoding="utf-8").splitlines()[1].split("\t")
    col = {name: i for i, name in enumerate(V2_HEADER.split("\t"))}
    assert row1[col["form"]] == "cioè"
    assert row1[col["lemma"]] == "_"

    step2 = apply_patch.apply_csv(csv_path, tsv_path, mode="pos")
    assert step2.changed and step2.wrote
    row2 = tsv_path.read_text(encoding="utf-8").splitlines()[1].split("\t")
    assert row2[col["lemma"]] == "cioè"
    assert row2[col["upos"]] == "CCONJ"


def test_unit_mismatch_aborts_without_modifying_tsv(tmp_path):
    tsv_path = tmp_path / "CONV001.vert.tsv"
    csv_path = tmp_path / "CONV001.csv"
    _write_tsv(tsv_path, V2_HEADER, [
        "0-0\tSPK1\t0\t_\t_\t0\tciao\tciao\t_\t_\t_\t_\t_\tlinguistic\t_\t_\t_\t_\t_\t_\t_\t_",
    ])
    _write_csv(csv_path, CSV_HEADER, [
        "0-0,SPK2,0,ciao,ciao,ciao,INTJ,_,_,_,_",
    ])
    before = tsv_path.read_text(encoding="utf-8")
    try:
        apply_patch.apply_csv(csv_path, tsv_path)
    except ValueError as exc:
        assert "unit" in str(exc).lower()
    else:
        raise AssertionError("Expected ValueError on speaker mismatch")
    assert tsv_path.read_text(encoding="utf-8") == before


def test_added_elision_does_not_get_truncated_and_is_idempotent(tmp_path):
    tsv_path = tmp_path / "CONV001.vert.tsv"
    csv_path = tmp_path / "CONV001.csv"
    _write_tsv(tsv_path, V2_HEADER, [
        "0-0\tSPK1\t0\t_\t_\t0\tè\tè\t_\t_\t_\t_\t_\tlinguistic\t_\t_\t_\tBegin=1.0|End=2.0\t_\t_\t_\t_",
    ])
    _write_csv(csv_path, CSV_HEADER, [
        "0-99,SPK1,0,c',c',ci,PRON,_,_,_,SpaceAfter=No",
        "0-0,SPK1,0,è,è,essere,AUX,_,_,_,_",
    ])
    res1 = apply_patch.apply_csv(csv_path, tsv_path, module="KIP")
    assert res1.changed and res1.wrote and res1.adds == 1

    col = {name: i for i, name in enumerate(V2_HEADER.split("\t"))}
    added_row = tsv_path.read_text(encoding="utf-8").splitlines()[1].split("\t")
    assert added_row[col["form"]] == "c'"
    assert added_row[col["space_after"]] == "SpaceAfter=No"
    assert "Truncated" not in added_row[col["transcription_feats"]]

    res2 = apply_patch.apply_csv(csv_path, tsv_path, module="KIP", dry_run=True)
    assert not res2.changed
