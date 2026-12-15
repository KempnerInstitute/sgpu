from sgpu.report import colours


def test_a_code_from_the_cube_or_the_gray_ramp_has_its_own_rgb():
    assert colours.cube_colour(16) == "#000000"
    assert colours.cube_colour(231) == "#ffffff"
    assert colours.cube_colour(196) == "#ff0000"
    assert colours.cube_colour(232) == "#080808"


def test_a_basic_code_is_not_a_cube_colour():
    assert colours.cube_colour(9) == ""
    assert colours.cube_colour(256) == ""


def test_the_sixteen_basic_codes_map_to_their_sgr_classes():
    assert colours.named_class(1) == "a31"
    assert colours.named_class(9) == "a91"
    assert colours.named_class(15) == "a97"
    assert colours.named_class(16) == ""


def test_a_plot_colour_is_an_rgb_for_every_code_and_one_fallback_for_the_rest():
    assert colours.plot_colour(196) == "#ff0000"
    basic = [colours.plot_colour(code) for code in range(16)]
    assert all(len(one) == 7 and one.startswith("#") for one in basic), basic
    assert len(set(basic)) == 16, "two basic codes share a color"
    assert colours.plot_colour(-1) == colours.plot_colour(300)
