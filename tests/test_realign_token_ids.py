import realign_token_ids as r
from unit_check import check_units


def row(token_id, word, tu="1"):
    return {"token_id": token_id, "tu_id": tu, "span": word, "form": word, "speaker": "A"}


def test_shifted_unit_takes_the_tsv_ids():
    tsv = [row("1-0", "uno"), row("1-1", "due"), row("1-2", "tre")]
    csv_rows = [row("1-0", "uno"), row("1-2", "due"), row("1-1", "tre")]
    assert r.realign(csv_rows, tsv)[0] == ["1-0", "1-1", "1-2"]
    assert any("token_ids do not match" in p for p in check_units(csv_rows, tsv))


def test_merged_word_keeps_the_id_chosen_in_the_csv():
    tsv = [row("1-0", "c'"), row("1-1", "è"), row("1-2", "qui")]
    csv_rows = [row("1-0", "cioè"), row("1-2", "qui")]
    assert r.realign(csv_rows, tsv)[0] == ["1-0", "1-2"]
    assert check_units(csv_rows, tsv) == []


def test_added_word_in_a_shifted_unit_gets_a_new_id():
    tsv = [row("1-0", "uno"), row("1-1", "tre")]
    csv_rows = [row("1-0", "uno"), row("1-1", "nuovo"), row("1-2", "tre")]
    assert r.realign(csv_rows, tsv)[0] == ["1-0", "1-2", "1-1"]


def test_syntactic_rows_follow_their_parent():
    tsv = [row("1-0", "uno"), row("1-1", "della")]
    csv_rows = [row("1-5", "uno"), row("1-6", "della"), row("1-6a", "_")]
    assert r.realign(csv_rows, tsv)[0] == ["1-0", "1-1", "1-1a"]
