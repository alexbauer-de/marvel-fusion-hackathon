"""The materials MULTI-IFE has tables for, as `&material` namelists name them: DT, beryllium and aluminium from its
CPC release, and tungsten and silicon from the material library in MULTI-3D.2026.2.

The release's `Carbon` file holds only polystyrene (CH) and diamond-like carbon (HDC) equations of state, which the
brief forbids, so carbon is not offered here.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Material:
    """A material's `&material` namelist: its mean charge and mass, and each table's file and ID (0 takes the file's
    only table, -1 for `z_id` uses `zi`, -1 for `eps_id` LTE emissivity)."""

    name: str
    zi: float
    ai: float
    solid_density: float
    """Its density at room temperature, or for DT as cryogenic ice, in g/cm³."""
    tables: tuple[tuple[str, str | int], ...]
    """The namelist's table fields in order, such as ("eeos_file", "DT"), ("eeos_id", 52711); files are named
    relative to the tables directory."""

    @property
    def files(self) -> frozenset[str]:
        """The table files it reads."""
        return frozenset(value for key, value in self.tables if key.endswith("_file"))


DT_ICE_DENSITY = 0.25
"""Solid DT near its triple point; MULTI's direct-drive example uses 0.224, an open point of the brief."""

# DT's equation of state with the 30-group opacities to 20 keV, and beryllium likewise, as the release's 2015IND
# example pairs them; aluminium as its 2015PRE example uses it.
MATERIALS = {material.name: material for material in (
    Material("DT", zi=1.0, ai=2.5, solid_density=DT_ICE_DENSITY, tables=(
        ("eeos_file", "DT"), ("eeos_id", 52711), ("ieos_file", "DT"), ("ieos_id", 52712), ("z_id", -1),
        ("planck_file", "DT20keV.PLANCK"), ("ross_file", "DT20keV.ROSS"), ("eps_id", -1))),
    Material("Be", zi=4.0, ai=9.012, solid_density=1.85, tables=(
        ("eeos_file", "BE_eos_e"), ("ieos_file", "BE_eos_i"), ("z_id", -1),
        ("planck_file", "Be20keV.PLANCK"), ("ross_file", "Be20keV.ROSS"), ("eps_id", -1))),
    Material("Al", zi=13.0, ai=26.98, solid_density=2.70, tables=(
        ("eeos_file", "Al"), ("eeos_id", 10000304), ("ieos_file", "Al"), ("ieos_id", 10000305),
        ("z_file", "Al"), ("z_id", 10002000), ("planck_file", "Al"), ("planck_id", 10003000),
        ("ross_file", "Al"), ("ross_id", 10004000), ("eps_id", -1))),
    # The brief's W/Tungsten2015 (Ramis and Wu, 2016): non-LTE opacities in the 30 groups to 20 keV of DT20keV and
    # Be20keV, with the emissivity that goes with them, and its ionization in MULTI-fs's format.
    Material("W", zi=74.0, ai=183.84, solid_density=19.25, tables=(
        ("eeos_file", "Tungsten2015.i304"), ("eeos_id", 20150304), ("ieos_file", "Tungsten2015.i305"),
        ("ieos_id", 20150305), ("z_file", "Tungsten2015.ZKEV"), ("z_id", 20152000),
        ("planck_file", "Tungsten2015.PLANCK"), ("planck_id", 20153000), ("ross_file", "Tungsten2015.ROSS"),
        ("ross_id", 20154000), ("eps_file", "Tungsten2015.EPS"), ("eps_id", 20155000))),
    # Silicon's LTE opacities have 20 groups to 5 keV only, which MULTI-IFE merges with the others' 30 to 20 keV; its
    # README gives the ionization table 14005000, while the file itself, which MULTI-IFE reads, says 14002000.
    Material("Si", zi=14.0, ai=28.0855, solid_density=2.33, tables=(
        ("eeos_file", "SI.INVE"), ("eeos_id", 14000304), ("ieos_file", "SI.INVI"), ("ieos_id", 14000305),
        ("z_file", "SI.Z_KEV.OPA"), ("z_id", 14002000), ("planck_file", "SI.P.OPA"), ("planck_id", 14003000),
        ("ross_file", "SI.R.OPA"), ("ross_id", 14004000), ("eps_id", -1))),
)}
