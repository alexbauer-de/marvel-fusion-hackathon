"""MULTI-IFE m150304: fetched from the CPC Program Library with the material library's tungsten and silicon tables,
built, run on a design, and its time history read.

The code and tables are fetched into the ignored `.local/` rather than committed: the CPC release's licence forbids
redistribution, and the tables come from MULTI-3D.2026.2 on Zenodo, whose MIT-licensed archive carries the same
MULTI-IFE source byte for byte (M-laser-fusion/pages/multi-ife).
"""

import gzip
import hashlib
import os
import re
import shutil
import subprocess
import tarfile
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

ARCHIVE_URL = ("https://data.mendeley.com/public-files/datasets/cnrvy8czt7/files/"
               "7394ae6d-5207-41e4-8642-542ac24304e8/file_downloaded")
ARCHIVE_SHA256 = "46e49b0f6f7901a36dd7cec24667da050e3a2945de3e3f4fbe3fc7d1c38606df"
STANDALONE_MEMBER = "Multi-IFE/multi_base/archive/MULTI-IFE-2015"
LIBRARY_URL = "https://zenodo.org/api/records/21514501/files/MULTI-3D.2026.2.tar.gz/content"
LIBRARY_SHA256 = "884b6b199acba5ea0258e2ce64e7baaca7344b1d3b2cdb2fc95f898fe3a44e4f"
LIBRARY_TABLES = {
    "MULTI-3D.2026.2/archive/mat_W-1.0": ("Tungsten2015.i304", "Tungsten2015.i305", "Tungsten2015.ZKEV",
                                          "Tungsten2015.PLANCK", "Tungsten2015.ROSS", "Tungsten2015.EPS"),
    "MULTI-3D.2026.2/archive/mat_Si-1.0": ("SI.INVE", "SI.INVI", "SI.Z_KEV.OPA", "SI.P.OPA", "SI.R.OPA"),
}
"""The material library's tables MULTI-IFE reads, by the module of MULTI-3D.2026.2 that holds them."""
HOME_VARIABLE = "LASER_FUSION_MULTI_HOME"
"""Names a directory where MULTI-IFE is fetched and built instead of the project's `.local/multi-ife`, such as one
`~/multi-ife` that every run directory of a cluster shares (`laser_fusion.cluster`)."""
DEFAULT_HOME = (Path(os.environ[HOME_VARIABLE]).expanduser() if os.environ.get(HOME_VARIABLE)
                else Path(__file__).resolve().parents[2] / ".local" / "multi-ife")

BUILDS = {
    "standard": (),
    "o2": ("-O2",),
    "o3": ("-O3",),
    "o3-exact": ("-O3", "-ffp-contract=off"),
}
"""The builds of the unmodified source by their compiler flags. `standard` is the brief's `gfortran m150304.f95`, which
compiles at gfortran's default -O0 and is the only build a claimed result comes from; `o3-exact` forbids fusing a
multiply and an add, which -O2 and -O3 may do, so that its arithmetic stays closer to the standard build's. None tunes
for the building machine's processor, as a cluster's nodes may differ from the one that built it."""
SEARCH_BUILD = "o3-exact"
"""The build searches run, as P-marvel-fusion-hackathon/T-scoring-pipeline/E-optimised-build picked it on a cluster
node (pick `cluster-build`): on Google Cloud's x86-64 nodes, where it is the same executable as `o3`, it runs about twice
as fast as `standard` and computes every tested design's best ρR exactly; on the arm64 laptop it reproduces the
standard build's examples to the last printed digit. A claimed result still comes from `standard` alone."""


@dataclass(frozen=True)
class Installation:
    """A built MULTI-IFE: its directory with the source, the release's tables, and the executable of one build."""

    directory: Path
    build: str = "standard"

    @property
    def flags(self) -> tuple[str, ...]:
        return BUILDS[self.build]

    @property
    def executable(self) -> Path:
        name = "multi-ife" if self.build == "standard" else f"multi-ife-{self.build}"
        return self.directory / (f"{name}.exe" if os.name == "nt" else name)

    @property
    def tables(self) -> Path:
        return self.directory / "tables"


def install(home: Path = DEFAULT_HOME, compiler: str = "gfortran", build: str = "standard") -> Installation:
    """Fetch, verify, unpack, and build MULTI-IFE, doing only the steps not done before.
    Args:
        home: Where the archive and the builds go.
        compiler: The Fortran compiler.
        build: Which build of `BUILDS`; the standard one by default.
    Returns:
        The installation of that build.
    """
    if build not in BUILDS:
        raise ValueError(f"build {build!r} is none of {', '.join(BUILDS)}")
    installation = Installation(home / "MULTI-IFE-2015", build)
    if not (installation.directory / "m150304.f95").exists():
        archive = _fetch(ARCHIVE_URL, ARCHIVE_SHA256, home / "aezr_v1_0.tar.gz")
        with tarfile.open(archive) as outer, tarfile.open(fileobj=outer.extractfile(STANDALONE_MEMBER)) as inner:
            inner.extractall(installation.directory, filter="data")
    if not all((installation.tables / name).exists() for names in LIBRARY_TABLES.values() for name in names):
        library = _fetch(LIBRARY_URL, LIBRARY_SHA256, home / "MULTI-3D.2026.2.tar.gz")
        with tarfile.open(library) as outer:
            for member, names in LIBRARY_TABLES.items():
                with tarfile.open(fileobj=outer.extractfile(member)) as module:
                    for name in names:
                        # Written under a name of this process's own and moved in place at once, as the build is.
                        partial = installation.tables / f"{name}.{os.getpid()}.{threading.get_ident()}.partial"
                        partial.write_bytes(module.extractfile(name).read())
                        os.replace(partial, installation.tables / name)
    if not installation.executable.exists():
        # Build under a name of this process's own and move it in place at once, so that runs starting together
        # never execute a half-written file.
        partial = installation.executable.with_name(f"{installation.executable.name}.{os.getpid()}.{threading.get_ident()}.partial")
        subprocess.run([compiler, *installation.flags, "m150304.f95", "-o", partial.name],
                       cwd=installation.directory, check=True)
        os.replace(partial, installation.executable)
    return installation


def _fetch(url: str, sha256: str, path: Path) -> Path:
    """Download a file once and check it against its known SHA-256.
    Args:
        url: Where it is published.
        sha256: Its digest as published.
        path: Where it is kept.
    Returns:
        The path, holding the verified file.
    """
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # Mendeley refuses urllib's own User-Agent with 403.
        request = urllib.request.Request(url, headers={"User-Agent": "laser-fusion/0.1"})
        with urllib.request.urlopen(request) as response:
            partial = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.partial")
            partial.write_bytes(response.read())
            os.replace(partial, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != sha256:
        raise ValueError(f"{path} has SHA-256 {digest}, not the published {sha256}")
    return path


def run(installation: Installation, deck: str, tables: Iterable[str], directory: Path,
        timeout_s: float | None = None) -> Path:
    """Run MULTI-IFE on an input file in a directory of its own.
    Args:
        installation: The built code.
        deck: The contents of `fort.12`, naming its tables below `tables/`.
        tables: The table files it reads, copied into the run's `tables/`.
        directory: The run's directory, created if missing; it receives `stdout.txt`, `fort.10`, and `fort.11`.
        timeout_s: How long the run may take before it is stopped.
    Returns:
        The path of `fort.10`, the run's time history.
    """
    process = start(installation, deck, tables, directory)
    try:
        process.wait(timeout=timeout_s)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, process.args)
    return directory / "fort.10"


def start(installation: Installation, deck: str, tables: Iterable[str], directory: Path) -> subprocess.Popen:
    """Start MULTI-IFE on an input file in a directory of its own, without waiting for it.
    Args:
        installation: The built code.
        deck: The contents of `fort.12`, naming its tables below `tables/`.
        tables: The table files it reads, copied into the run's `tables/`.
        directory: The run's directory, created if missing; it receives `stdout.txt`, `fort.10`, and `fort.11`.
    Returns:
        The running process, its standard output and error going to `stdout.txt`.
    """
    (directory / "tables").mkdir(parents=True, exist_ok=True)
    for name in tables:
        shutil.copyfile(installation.tables / name, directory / "tables" / name)
    (directory / "fort.12").write_text(deck, encoding="utf-8")
    with open(directory / "stdout.txt", "w", encoding="utf-8") as stdout:
        return subprocess.Popen([str(installation.executable)], cwd=directory, stdout=stdout,
                                stderr=subprocess.STDOUT)


def read_records(path: Path, chunk_bytes: int = 1 << 26) -> Iterator[dict[str, np.ndarray]]:
    """Read `fort.10` record by record, or a copy compressed with gzip, named `*.gz`.

    The file holds two sections, each a count, a label per value, an index per value, and the values: first the mass
    coordinates, then the first record; every later record repeats only the values.
    Args:
        path: The run's `fort.10`, or `fort.10.gz`.
        chunk_bytes: How much of the file is read at a time.
    Returns:
        Each record's quantities by label, such as `TIME`, `LASER`, `X`, and `R`, as float64 arrays.
    """
    follower = HistoryFollower(path)
    with (gzip.open if Path(path).suffix == ".gz" else open)(path, "rb") as file:
        while chunk := file.read(chunk_bytes):
            yield from follower.feed(chunk)


class HistoryFollower:
    """Read a `fort.10` while MULTI-IFE writes it: each poll returns the records completed since the one before.

    Every value is written as `e12.5`, one per line, so after the header each record is a block of fixed size, read
    at once; a value Fortran could not write in E format falls back to `_fortran_float`.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.coordinates: dict[str, np.ndarray] | None = None
        """The first section, the cells' and interfaces' mass coordinates and the groups' frequencies, once read."""
        self._offset = 0
        self._pending = b""
        self._slices: dict[str, slice] | None = None
        self._count = 0
        self._width = 0

    def poll(self) -> list[dict[str, np.ndarray]]:
        """Read what was written since the last poll.
        Returns:
            The records completed since, in order; an incomplete record waits for the next poll.
        """
        if not self.path.exists():
            return []
        with open(self.path, "rb") as file:
            file.seek(self._offset)
            data = file.read()
        self._offset += len(data)
        return self.feed(data)

    def feed(self, data: bytes) -> list[dict[str, np.ndarray]]:
        """Take the file's next bytes.
        Args:
            data: The bytes following those fed before.
        Returns:
            The records they complete, each quantity a float64 array by label.
        """
        self._pending += data
        if self._slices is None and not self._read_header():
            return []
        size = self._count * self._width
        whole = len(self._pending) // size
        if whole == 0:
            return []
        block, self._pending = self._pending[:whole * size], self._pending[whole * size:]
        rows = _parse_values(block, self._width).reshape(whole, self._count)
        return [{label: row[part] for label, part in self._slices.items()} for row in rows]

    def _read_header(self) -> bool:
        """Read both sections' counts, labels, and indices and the first section's values, once all are written.
        Returns:
            Whether the header was complete; its bytes are then dropped, so that the first record comes next.
        """
        position = 0

        def line() -> bytes:
            nonlocal position
            end = self._pending.find(b"\n", position)
            if end < 0:
                raise EOFError
            text, position = self._pending[position:end].strip(), end + 1
            return text

        try:
            count = int(line())
            labels = [line().decode() for _ in range(count)]
            for _ in range(count):
                line()
            values = np.array([_fortran_float(line().decode()) for _ in range(count)])
            coordinates = _group(labels, values)
            count = int(line())
            labels = [line().decode() for _ in range(count)]
            for _ in range(count):
                line()
            end = self._pending.find(b"\n", position)
            if end < 0:
                raise EOFError
        except EOFError:
            return False
        self.coordinates = coordinates
        self._slices = _slices(labels)
        self._count, self._width = count, end + 1 - position
        self._pending = self._pending[position:]
        return True


def _slices(labels: list[str]) -> dict[str, slice]:
    """Locate each label's values in a section, the labels repeated once per value and grouped."""
    slices, start = {}, 0
    for label in dict.fromkeys(labels):
        count = labels.count(label)
        slices[label] = slice(start, start + count)
        start += count
    return slices


def _group(labels: list[str], values: np.ndarray) -> dict[str, np.ndarray]:
    """Group a section's values by label."""
    return {label: values[part] for label, part in _slices(labels).items()}


def _parse_values(block: bytes, width: int) -> np.ndarray:
    """Read fixed-width values, one per line of `width` bytes, the line's end included."""
    fields = np.frombuffer(block, dtype=f"S{width}")
    try:
        return fields.astype(np.float64)
    except ValueError:
        return np.array([_fortran_float(field.decode().strip()) for field in fields], dtype=np.float64)


def _fortran_float(text: str) -> float:
    """Read a value Fortran wrote in E format, which drops the E before an exponent of three digits: 0.12345-100;
    a field Fortran filled with asterisks, as it does for a value it cannot write, reads as NaN."""
    try:
        return float(text)
    except ValueError:
        try:
            return float(re.sub(r"(\d)([+-]\d+)$", r"\1e\2", text))
        except ValueError:
            return float("nan")


ENERGY_LINE = re.compile(r"^\s*([a-z0-9]+)\s*=\s*(\S+)\s*\(([^)]*)\)\s*$")


def read_energies(text: str) -> dict[str, float]:
    """Read the energy balance MULTI-IFE prints as its standard output ends.
    Args:
        text: The run's standard output, or a release's published `.output`.
    Returns:
        Each printed value by its name, such as `laser`, `delas`, and `error`: energies in erg, `itry` and `istep` as
        counts, `error` relative; empty when the run never printed its balance.
    """
    start = text.rfind("subroutine print_energies")
    if start < 0:
        return {}
    found = {}
    for line in text[start:].splitlines()[1:]:
        if line.strip().startswith("="):
            break
        matched = ENERGY_LINE.match(line)
        if matched:
            found[matched[1]] = _fortran_float(matched[2])
    return found
