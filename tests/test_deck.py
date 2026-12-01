import re

import pytest

from laser_fusion.deck import MAX_LINE, SCORING, Zoning, tables_of, write_deck
from laser_fusion.design import Design, Layer, Pulse

# Every variable of MULTI-IFE m150304's namelists, which it leaves undefined when an input omits them.
PARAMETERS = set("""igeo xmin texit nfuel iright ileft alphal alphar betal betar itype tau trad iradia ihydro model
fheat fei flaser zmin flf inegpre nsplit dtmin dtmax dtinit dtrvar dttevar dttivar dtbreak dtfactor nexit iwctrl
iheation nreduce dt_bout ns_bout dt_aout ns_aout irad_left irad_right""".split())
LAYER = {"nc", "thick", "r0", "te0", "ti0", "zonpar", "material"}
PULSE_3D = {"pimax", "pitime", "wl", "itype", "nr", "rmax", "fwhm", "bexp"}


def _design(points: int = 4) -> Design:
    times = tuple(14.0 * i / (points - 1) for i in range(points))
    powers = (0.0,) + (200.0,) * (points - 2) + (0.0,)
    return Design("527nm", 0.12, (Layer("Al", 2e-4, 2.7), Layer("Be", 30.01e-4, 1.85)),
                  Pulse(times, powers).scaled_to(1.5))


def _blocks(deck: str) -> dict[str, list[dict[str, str]]]:
    blocks: dict[str, list[dict[str, str]]] = {}
    for name, body in re.findall(r"&(\w+)\n(.*?)\n/", deck, re.S):
        fields = dict(re.findall(r"^\s*(\w+) = ([^=]*?),?\s*$", body, re.M))
        blocks.setdefault(name, []).append(fields)
    return blocks


def test_every_line_fits_multi_ife_even_with_a_full_pulse_table():
    deck = write_deck(_design(points=100))
    assert max(len(line) for line in deck.splitlines()) <= MAX_LINE


def test_every_namelist_variable_is_written():
    deck = write_deck(_design())
    blocks = _blocks(deck)
    assert set(blocks["parameters"][0]) == PARAMETERS
    assert all(set(layer) == LAYER for layer in blocks["layer"])
    assert set(blocks["pulse_3d"][0]) == PULSE_3D
    assert set(re.findall(r"(\w+) =", deck.split("&pulse_shape")[1])) == {"ntab", "mtab", "expo", "ttab", "ptab"}


def test_the_brief_fixed_settings_and_scoring_zoning():
    design = _design()
    blocks = _blocks(write_deck(design, SCORING))
    parameters = blocks["parameters"][0]
    assert {key: parameters[key] for key in ("igeo", "model", "iradia", "ileft", "iright", "nfuel", "nreduce")} == \
        {"igeo": "3", "model": "0", "iradia": "1", "ileft": "1", "iright": "0", "nfuel": "400", "nreduce": "1"}
    assert float(parameters["flf"]) == 0.06 and float(parameters["zmin"]) == 0.1
    assert float(parameters["texit"]) == pytest.approx(100e-9)
    assert [layer["nc"] for layer in blocks["layer"]] == ["400", "14", "201"]  # 2 µm and 30.01 µm at ≤ 0.15 µm
    assert blocks["layer"][0]["material"] == "'DT'"
    beam = blocks["pulse_3d"][0]
    assert float(beam["fwhm"]) == pytest.approx(1.78 * design.outer_radius_cm)
    assert float(beam["rmax"]) == pytest.approx(3.55 * design.outer_radius_cm)
    assert float(beam["wl"]) == pytest.approx(0.527e-4)
    assert (beam["nr"], float(beam["bexp"]), beam["itype"]) == ("100", 8.0, "4")


def test_a_search_zoning_changes_only_the_cells():
    blocks = _blocks(write_deck(_design(), Zoning(100, 1e-4)))
    assert [layer["nc"] for layer in blocks["layer"]] == ["100", "2", "31"]


def test_materials_and_tables_are_those_the_layers_use():
    design = _design()
    names = [block["name"] for block in _blocks(write_deck(design))["material"]]
    assert names == ["'DT'", "'Al'", "'Be'"]
    assert tables_of(design) == {"DT", "DT20keV.PLANCK", "DT20keV.ROSS", "Al", "BE_eos_e", "BE_eos_i",
                                 "Be20keV.PLANCK", "Be20keV.ROSS"}
