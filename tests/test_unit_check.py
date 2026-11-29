from unit_check import check_units


def row(token_id, speaker, form, **extra):
    return {"token_id": token_id, "tu_id": token_id.split("-")[0],
            "speaker": speaker, "form": form, **extra}


TSV = [row("1-0", "A", "mh"), row("2-0", "B", "vabbè"), row("2-1", "B", "cioè")]


def test_matching_units_pass():
    assert check_units(TSV, TSV) == []


def test_swapped_units_of_different_speakers_are_reported():
    swapped = [row("1-0", "B", "vabbè"), row("1-1", "B", "cioè"), row("2-0", "A", "mh")]
    problems = check_units(swapped, TSV)
    assert any(p.startswith("unit 1:") for p in problems)
    assert any(p.startswith("unit 2:") for p in problems)


def test_swapped_units_of_the_same_speaker_are_reported():
    tsv = [row("1-0", "A", "domani"), row("1-1", "A", "arrivo"),
           row("2-0", "A", "perché"), row("2-1", "A", "no")]
    swapped = [row("1-0", "A", "perché"), row("1-1", "A", "no"),
               row("2-0", "A", "domani"), row("2-1", "A", "arrivo")]
    assert len(check_units(swapped, tsv)) == 2


def test_two_speakers_in_a_unit_are_reported():
    mixed = [row("2-0", "B", "vabbè"), row("2-1", "A", "cioè")]
    assert "more than one speaker" in check_units(mixed, TSV)[0]


def test_unknown_speakers_and_syntactic_rows_are_ignored():
    tsv = [row("1-0", "??", "della"), row("1-0a", "_", "di", type="syntactic")]
    wip = [row("1-0", "???", "della"),
           {"token_id": "1-0a", "tu_id": "_", "speaker": "_", "form": "di"}]
    assert check_units(wip, tsv) == []


def test_missing_tu_id_comes_from_the_token_id():
    wip = [{"token_id": "2-0", "tu_id": "_", "speaker": "A", "form": "vabbè"}]
    assert check_units(wip, TSV) == ["unit 2: speaker A in the csv, B in the tsv"]


def test_transcription_correction_is_not_a_swap():
    tsv = [row("1-0", "A", "stream"), row("1-1", "A", "conscoiusnes")]
    wip = [row("1-0", "A", "stream"), row("1-1", "A", "consciousness")]
    assert check_units(wip, tsv) == []
