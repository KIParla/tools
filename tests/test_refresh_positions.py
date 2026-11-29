import config
import refresh_positions as rp


def row(token_id, span, form, **cols):
    base = {"token_id": token_id, "speaker": "A", "tu_id": "0", "span": span, "form": form, "type": "linguistic",
            "jefferson_feats": "_", "prolongations": "_", "pace": "_", "guesses": "_", "overlaps": "_"}
    return {**base, **cols}


def test_prolongations_follow_the_span():
    rows = [row("0-0", "inverno::", "inverno"), row("0-1", "magari", "magari", prolongations="6x2")]
    values, problems = rp.recompute(rows, rows, config.load_config("KIP"))
    assert [values[i]["prolongations"] for i in (0, 1)] == ["6x2", "_"] and not problems


def test_unbalanced_pace_is_left_untouched():
    rows = [row("0-0", "<uno", "uno", pace="Slow=0-3(0)")]
    values, problems = rp.recompute(rows, rows, config.load_config("KIP"))
    assert "pace" not in values[0] and any("pace" in p for p in problems)


def test_a_form_corrected_by_hand_keeps_whole_word_annotations_on_the_whole_word():
    rows = [row("0-0", "<siam", "siamo"), row("0-1", "sti>", "questi")]
    values, problems = rp.recompute(rows, rows, config.load_config("KIP"))
    assert [values[i]["pace"] for i in (0, 1)] == ["Slow=0-5", "Slow=0-6"] and not problems


def test_two_fast_spans_do_not_mark_words_between_them_as_slow():
    rows = [row("0-0", ">uno<", "uno"), row("0-1", "due", "due"), row("0-2", ">tre<", "tre")]
    values, problems = rp.recompute(rows, rows, config.load_config("KIP"))
    assert [values[i]["pace"] for i in range(3)] == ["Fast=0-3", "_", "Fast=0-3"] and not problems


def test_positions_never_exceed_a_shorter_form():
    rows = [row("0-0", "[xxxx]", "x")]
    reference = [row("0-0", "[xxxx]", "x", overlaps="0-1(7)")]
    values, _ = rp.recompute(rows, reference, config.load_config("KIP"))
    assert values[0]["overlaps"] == "0-1(7)"


def test_overlap_numbers_follow_their_bracket_when_one_is_removed():
    reference = [row("0-0", "[uno]", "uno", overlaps="0-3(4)"), row("0-1", "due", "due"),
                 row("0-2", "[tre]", "tre", overlaps="0-3(9)")]
    rows = [row("0-0", "uno", "uno"), row("0-1", "due", "due"), row("0-2", "[tre]", "tre")]
    values, problems = rp.recompute(rows, reference, config.load_config("KIP"))
    assert [values[i]["overlaps"] for i in range(3)] == ["_", "_", "0-3(9)"] and problems


def test_placeholder_brackets_are_not_overlaps():
    rows = [row("0-0", "[PLACE_NAME]", "[PLACE_NAME]")]
    values, problems = rp.recompute(rows, rows, config.load_config("KIP"))
    assert values[0]["overlaps"] == "_" and not problems


def test_a_prolongation_stays_on_its_sound_when_the_form_is_completed():
    rows = [row("0-0", "ques:::", "questi")]
    values, _ = rp.recompute(rows, rows, config.load_config("KIP"))
    assert values[0]["prolongations"] == "3x3"


def test_v2_space_after_column_respected():
    rows = [
        {"token_id": "0-0", "speaker": "A", "tu_id": "0", "span": "<l'", "form": "l'", "type": "linguistic",
         "transcription_feats": "_", "space_after": "SpaceAfter=No", "prolongations": "_", "pace": "_", "guesses": "_", "overlaps": "_"},
        {"token_id": "0-1", "speaker": "A", "tu_id": "0", "span": "anno>", "form": "anno", "type": "linguistic",
         "transcription_feats": "_", "space_after": "_", "prolongations": "_", "pace": "_", "guesses": "_", "overlaps": "_"},
    ]
    values, problems = rp.recompute(rows, rows, config.load_config("KIP"))
    assert [values[i]["pace"] for i in (0, 1)] == ["Slow=0-2", "Slow=0-4"] and not problems
