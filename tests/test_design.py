import dataclasses

import pytest

from laser_fusion.design import Design, Layer, Pulse, violations


def _design(**changes) -> Design:
    # A foot, a ramp, and a main drive: 1.37 MJ as written, so scaled to 1.0 MJ it peaks near 219 TW.
    pulse = Pulse((0.0, 2.0, 9.0, 10.0, 13.0, 13.5), (0.0, 10.0, 50.0, 300.0, 300.0, 0.0)).scaled_to(1.0)
    design = Design("351nm", 0.1, (Layer("Be", 30e-4, 1.85),), pulse)
    return dataclasses.replace(design, **changes)


def test_a_design_inside_the_brief_passes():
    assert violations(_design()) == []


def test_energy_is_the_integral_of_the_linear_power():
    assert Pulse((0.0, 1.0, 2.0), (0.0, 100.0, 0.0)).energy_mj() == pytest.approx(0.1)


@pytest.mark.parametrize("pulse, expected", [
    (Pulse((0.0, 1.0, 2.0), (0.0, 1000.0, 0.0)), "power"),
    (Pulse((0.0, 0.05, 5.0, 6.0), (0.0, 10.0, 330.0, 0.0)), "closer"),
    (Pulse((0.0, 3.0, 6.0, 6.1), (10.0, 330.0, 330.0, 0.0)), "starts and ends"),
    (Pulse((0.0, 14.0, 16.0), (0.0, 140.0, 0.0)), "outside"),
    (Pulse((0.0, 1.0, 2.0), (0.0, 300.0, 0.0)), "MJ"),
    (Pulse(tuple(0.2 * i for i in range(101)), (0.0,) + (100.0,) * 99 + (0.0,)), "points"),
])
def test_pulses_outside_the_brief_are_refused(pulse, expected):
    assert any(expected in violation for violation in violations(_design(pulse=pulse)))


@pytest.mark.parametrize("material", ["CH", "HDC", "DT", "Unobtainium"])
def test_forbidden_or_unknown_ablators_are_refused(material):
    assert violations(_design(ablators=(Layer(material, 10e-4, 1.0),)))


def test_unknown_case_is_refused():
    assert any("case" in violation for violation in violations(_design(case="248nm")))
