import gzip
from pathlib import Path

import numpy as np
import pytest

from laser_fusion.multi import BUILDS, HistoryFollower, Installation, install, read_energies, read_records


def test_each_build_has_an_executable_of_its_own_and_standard_keeps_the_plain_name():
    names = {Installation(Path("multi"), build).executable.stem for build in BUILDS}
    assert len(names) == len(BUILDS)
    assert Installation(Path("multi")).executable.stem == "multi-ife"
    assert BUILDS["standard"] == ()


def test_an_unknown_build_is_refused_before_anything_is_fetched(tmp_path):
    with pytest.raises(ValueError, match="build"):
        install(tmp_path, build="o9")
    assert not any(tmp_path.iterdir())


def _section(entries: list[tuple[str, list[float]]]) -> list[str]:
    """Write a section as MULTI-IFE's write_output_record does: count, labels, indices, values, one per line."""
    labels = [label.ljust(8) for label, values in entries for _ in values]
    indices = [f"{0 if len(values) == 1 else i + 1:6d}" for _, values in entries for i in range(len(values))]
    return [f"{len(labels):6d}", *labels, *indices, *(_e12(value) for _, values in entries for value in values)]


def _e12(value: float) -> str:
    mantissa, exponent = f"{value:.4e}".split("e")
    exponent = int(exponent) + 1
    digits = mantissa.replace(".", "").replace("-", "")
    sign = "-" if value < 0 else " "
    return f"{sign}0.{digits}" + (f"E{exponent:+03d}" if abs(exponent) < 100 else f"{exponent:+04d}")


def test_records_are_read_from_both_sections_and_the_repeats(tmp_path):
    header = [("CMC     ", [1.0, 2.0]), ("CMI     ", [0.0, 1.5, 3.0])]
    first = [("TIME    ", [0.0]), ("LASER   ", [0.0]), ("R       ", [0.25, 0.25]), ("X       ", [0.0, 0.05, 0.1])]
    lines = _section(header) + _section(first)
    lines += [_e12(v) for v in (1e-9, 3.5e12, 1.0, 2.0, 0.0, 0.04, 0.08)]
    lines += [_e12(v) for v in (2e-9, 7.0e12, 3.0, 1e-120, 0.0, 0.03, 0.06)]
    path = tmp_path / "fort.10"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    records = list(read_records(path))

    assert len(records) == 3
    assert set(records[0]) == {"TIME", "LASER", "R", "X"}
    np.testing.assert_allclose(records[1]["X"], [0.0, 0.04, 0.08])
    np.testing.assert_allclose(records[2]["R"], [3.0, 1e-120])
    assert records[2]["TIME"][0] == 2e-9


def _history(tmp_path):
    header = [("CMC     ", [1.0, 2.0]), ("CMI     ", [0.0, 1.5, 3.0])]
    first = [("TIME    ", [0.0]), ("LASER   ", [0.0]), ("R       ", [0.25, 0.25]), ("X       ", [0.0, 0.05, 0.1])]
    lines = _section(header) + _section(first)
    for k in range(1, 6):
        lines += [_e12(v) for v in (k * 1e-9, k * 3.5e12, 1.0 + k, 1e-120 if k == 3 else 2.0, 0.0, 0.04, 0.08)]
    path = tmp_path / "fort.10"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_a_follower_polled_while_the_file_grows_reads_what_the_whole_file_holds(tmp_path):
    path = _history(tmp_path)
    data = path.read_bytes()
    growing = tmp_path / "growing" / "fort.10"
    follower = HistoryFollower(growing)
    assert follower.poll() == []
    growing.parent.mkdir()
    followed = []
    for end in [5, 40, 41, 130, 200, 333, len(data) - 3, len(data)]:
        growing.write_bytes(data[:end])
        followed += follower.poll()
    whole = list(read_records(path))
    assert len(followed) == len(whole) == 6
    for mine, theirs in zip(followed, whole):
        assert mine.keys() == theirs.keys()
        for label in mine:
            np.testing.assert_array_equal(mine[label], theirs[label])
    np.testing.assert_allclose(follower.coordinates["CMI"], [0.0, 1.5, 3.0])
    assert followed[3]["R"][1] == 1e-120


def test_a_compressed_history_reads_as_the_plain_one(tmp_path):
    path = _history(tmp_path)
    packed = tmp_path / "fort.10.gz"
    packed.write_bytes(gzip.compress(path.read_bytes()))
    for plain, compressed in zip(read_records(path), read_records(packed), strict=True):
        np.testing.assert_array_equal(plain["X"], compressed["X"])


def test_the_printed_energy_balance_is_read_by_name():
    text = "\n".join([
        " " + "=" * 78, " ", " subroutine print_energies", " ", " integration steps", " ",
        " itry        =             153 (total)",
        " enie0       =         108948. (electron energy)",
        " delas       =    0.899304E+12 (laser)",
        " derad       =   -0.444649E+12 (thermal radiation)",
        " laser       =    0.900000E+12 (laser energy)",
        " error       =    0.103107E-11 (relative error in energy)", " ", " " + "=" * 78, " ",
        " memory      =               0 (allocations - deallocations)"])
    energies = read_energies(text)
    assert energies == {"itry": 153.0, "enie0": 108948.0, "delas": 0.899304e12, "derad": -0.444649e12,
                        "laser": 0.9e12, "error": 0.103107e-11}
    assert read_energies("no balance") == {}
