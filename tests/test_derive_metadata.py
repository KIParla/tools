from pathlib import Path

import derive_metadata


def _module(tmp_path: Path) -> Path:
    (tmp_path / "metadata").mkdir()
    (tmp_path / "tsv").mkdir()
    (tmp_path / "metadata" / "conversations.tsv").write_text(
        "code\tduration\tparticipants-number\tparticipants\tunknown-participant\n"
        "C1\t00:01:00\t9\tP2;P1;P2\tno\n")
    (tmp_path / "metadata" / "participants.tsv").write_text(
        "code\tconversations\nP1\tC1\nP2\tN/A\n??\tC1\n")
    (tmp_path / "tsv" / "C1.vert.tsv").write_text(
        "token_id\tspeaker\n0-0\tP1\n1-0\t??\n2-0\tenvironment\n3-0\tP2\n")
    return tmp_path


def test_check_only_leaves_files_untouched(tmp_path):
    module = _module(tmp_path)
    before = (module / "metadata" / "conversations.tsv").read_text()
    assert derive_metadata.main([str(module)]) == 1
    assert (module / "metadata" / "conversations.tsv").read_text() == before


def test_write_computes_derived_columns(tmp_path):
    module = _module(tmp_path)
    assert derive_metadata.main([str(module), "--write"]) == 0
    assert (module / "metadata" / "conversations.tsv").read_text().splitlines()[1] == \
        "C1\t00:01:00\t2\tP1;P2\tyes"
    assert (module / "metadata" / "participants.tsv").read_text() == \
        "code\tconversations\nP1\tC1\nP2\tC1\n??\tC1\n"
    assert derive_metadata.main([str(module)]) == 0


def test_correct_list_keeps_its_order():
    assert derive_metadata.merge_list("P2;P1", ["P1", "P2"]) == "P2;P1"


def test_format_duration():
    assert derive_metadata.format_duration(3661.4) == "01:01:01"
