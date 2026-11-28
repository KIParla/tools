import pytest

import collection_filter as cf


@pytest.mark.parametrize("before, after", [
    ("#los", "los"), ("#*de", "de"), ("$mello", "mello"), ("# si", "si"),
    ("#_ call", "call"), ("[#ciao]", "[ciao]"), ("eh #_ je ne", "eh je ne"),
    ("niente:,", "niente:,"),
])
def test_strip_markers(before, after):
    assert cf.strip_markers(before) == after


def test_filter_vert_changes_only_variation_cells():
    text = ("token_id\tspan\tform\tcode_variation\tjefferson_feats\n"
            "0-0\t#_ hello:\thello\tContainsVariation=Yes|Code=Other\tIntonation=Rising\n"
            "0-1\t((ride))\t((ride))\tContainsVariation=Yes\t_\n")
    assert cf.filter_vert(text) == (
        "token_id\tspan\tform\tcode_variation\tjefferson_feats\n"
        "0-0\thello:\thello\t_\tIntonation=Rising\n"
        "0-1\t((ride))\t((ride))\t_\t_\n")


def test_filter_eaf_drops_translation_tiers_only():
    tier = ('    <TIER TIER_ID="{0}">\n        <ANNOTATION><ANNOTATION_VALUE>{1}</ANNOTATION_VALUE>'
            '</ANNOTATION>\n    </TIER>\n')
    text = ("<DOC>\n" + tier.format("tx@A", "# ciao #mondo") + tier.format("ft@A", "hello")
            + '    <TIER TIER_ID="ft@B"/>\n' + tier.format("A_trad", "hi")
            + '    <TIER TIER_ID="ft@C" PARENT_REF="ref@C" />\n' + tier.format("tx@B", "$nuovo") + "</DOC>\n")
    assert cf.filter_eaf(text) == "<DOC>\n" + tier.format("tx@A", "ciao mondo") + tier.format("tx@B", "nuovo") + "</DOC>\n"


def test_main_refuses_other_directories(tmp_path):
    with pytest.raises(SystemExit):
        cf.main([str(tmp_path)])
