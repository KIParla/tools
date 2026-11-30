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


def test_triage_report_filters_anonymizations_and_groups_warnings(tmp_path):
    tsv_path = tmp_path / "CONV002.vert.tsv"
    csv_path = tmp_path / "CONV002.csv"
    _write_tsv(tsv_path, V2_HEADER, [
        "0-0\tSPK1\t0\t_\t_\t0\t@nomepaese\t@nomepaese\t_\t_\t_\t_\t_\tlinguistic\t_\t_\t_\tBegin=1.0\t_\t_\t_\t_",
        "0-1\tSPK1\t0\t_\t_\t1\tdalle\tdalle\t_\t_\t_\t_\t_\tlinguistic\t_\t_\t_\tEnd=2.0\t_\t_\t_\t_",
        "1-0\tSPK1\t1\t_\t_\t0\t>veloce\tveloce\t_\t_\t_\t_\t_\tlinguistic\t_\t_\t_\tBegin=2.5\t_\t_\t_\t_",
        "1-1\tSPK1\t1\t_\t_\t1\tuno\tuno\t_\t_\t_\t_\t_\tlinguistic\t_\t_\t_\t_\t_\t_\t_\t0-3(1)",
        "1-2\tSPK1\t1\t_\t_\t2\tdue\tdue\t_\t_\t_\t_\t_\tlinguistic\t_\t_\t_\tEnd=3.5\t_\t_\t_\t0-3(1)",
    ])
    _write_csv(csv_path, CSV_HEADER, [
        "0-0,SPK1,0,@nomepaese,[TOWN_NAME],TOWN_NAME,PROPN,_,_,_,_",
        "0-1,SPK1,0,dalle,delle,di+il,ADP+DET,_,_,_,_",
        "1-0,SPK1,1,>veloce,veloce,veloce,ADJ,_,_,_,_",
    ])

    res = apply_patch.apply_csv(csv_path, tsv_path, module="KIP", dry_run=True)
    assert res.ignored_anon_count == 1
    cats = [c.category for c in res.check_items]
    assert "pos_warning" in cats  # unbalanced <> on unit 1
    assert cats.count("form_mismatch") == 1  # dalle -> delle only, @nomepaese suppressed
    # contiguous deleted tokens 1-1 & 1-2 had overlaps on a unit without overlap warning -> auto-recomputed (or grouped if no refresh)

    # With refresh_pos=False, contiguous deleted tokens collapse into 1 grouped check item
    res_no_rp = apply_patch.apply_csv(csv_path, tsv_path, module="KIP", refresh_pos=False, dry_run=True)
    del_items = [c for c in res_no_rp.check_items if c.category == "del_feature"]
    assert len(del_items) == 1
    assert "1-1..1-2 (2 tok)" in del_items[0].token_id

    md_out = tmp_path / "check-recap.md"
    applied_out = tmp_path / "applied-recap.md"
    tsv_out = tmp_path / "check-items.tsv"
    per_file = apply_patch.write_per_file_reports([res], tmp_path)
    apply_patch.write_applied_report_md([res], applied_out, title="Applied Test")
    apply_patch.write_report_md(
        [res], md_out, title="Test Report", applied_report_path=applied_out, per_file_paths=per_file,
    )
    apply_patch.write_report_tsv([res], tsv_out)

    md_text = md_out.read_text(encoding="utf-8")
    triage_head, spot_tail = md_text.split("## Spot-check sample of auto-applied edits")
    assert "(+1 anon)" in triage_head
    assert "`dalle`" in triage_head and "`delle`" in triage_head
    assert "[TOWN_NAME]" not in triage_head
    assert "unbalanced <>" in triage_head
    assert "CONV002.csv#L" in triage_head
    assert "[CONV002](CONV002.md)" in triage_head
    assert "file://" not in md_text
    assert "file://" not in applied_out.read_text(encoding="utf-8")
    per_text = (tmp_path / "CONV002.md").read_text(encoding="utf-8")
    assert "## Checks needed" in per_text and "## Auto-applied edits" in per_text
    assert "file://" not in per_text
    assert "applied-recap.md" in spot_tail
    assert "<details>" in applied_out.read_text(encoding="utf-8")

    tsv_lines = tsv_out.read_text(encoding="utf-8").splitlines()
    assert len(tsv_lines) == 1 + len(res.check_items)
    assert tsv_lines[0].startswith("status\tseverity\tcategory\tedit_in\tmodule\tconv\t")


def test_cross_repo_tsv_link_uses_github_permalink(tmp_path, monkeypatch):
    lem_root = tmp_path / "lemmatization-project"
    mod_root = tmp_path / "moduli" / "KIP"
    report_dir = lem_root / "patches" / "KIP"
    report_dir.mkdir(parents=True)
    tsv_file = mod_root / "tsv" / "BOA1001.vert.tsv"
    tsv_file.parent.mkdir(parents=True)
    tsv_file.write_text("token_id\n", encoding="utf-8")
    csv_file = lem_root / "wip" / "KIP" / "BOA1001.csv"
    csv_file.parent.mkdir(parents=True)
    csv_file.write_text("token_id\n", encoding="utf-8")

    apply_patch._git_repo_info.cache_clear()

    def fake_git_info(dir_path):
        p = dir_path.resolve()
        if str(p).startswith(str(mod_root.resolve())):
            return mod_root.resolve(), "https://github.com/KIParla/KIP", "abc1234"
        if str(p).startswith(str(lem_root.resolve())):
            return lem_root.resolve(), "https://github.com/KIParla/lemmatization-project", "def5678"
        return None

    monkeypatch.setattr(apply_patch, "_git_repo_info", fake_git_info)
    assert apply_patch._github_base_from_remote("git@github.com:KIParla/KIP.git") == "https://github.com/KIParla/KIP"
    assert apply_patch._target_href(csv_file, report_dir, prefer_github=True) == "../../wip/KIP/BOA1001.csv"
    assert (
        apply_patch._target_href(tsv_file, report_dir, prefer_github=True)
        == "https://github.com/KIParla/KIP/blob/abc1234/tsv/BOA1001.vert.tsv"
    )
