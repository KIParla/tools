from conftest import load_tool_module


translate_metadata = load_tool_module("translate_metadata")

L1 = {"italian": "italiano", "other": "altro", "arabic": "arabo"}


def test_l1_splits_on_both_separators():
    assert translate_metadata.translate_value("italian;other:arabic", L1, "L1") == "italiano;altro:arabo"


def test_unmapped_parts_pass_through():
    assert translate_metadata.translate_value("other:klingon", L1, "L1") == "altro:klingon"


def test_columns_without_separators_are_translated_whole():
    mapping = {"a;b:c": "x"}
    assert translate_metadata.translate_value("a;b:c", mapping, "community") == "x"


def test_untranslated_parts_are_reported(tmp_path, capsys):
    source = tmp_path / "participants.tsv"
    source.write_text("code\tL1\nP1\titalian;other:klingon\n")

    translate_metadata.translate_file(str(source), str(tmp_path / "out.tsv"), "participants",
                                      {"participants": {"L1": L1}})

    assert (tmp_path / "out.tsv").read_text().splitlines()[1] == "P1\titaliano;altro:klingon"
    assert "no translation for 'klingon'" in capsys.readouterr().err
