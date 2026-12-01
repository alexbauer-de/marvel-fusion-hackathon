import pytest

from laser_fusion.materials import MATERIALS
from laser_fusion.multi import DEFAULT_HOME, LIBRARY_TABLES

LIBRARY_FILES = {name for names in LIBRARY_TABLES.values() for name in names}
LIBRARY_MATERIALS = ("W", "Si")


def _ids(material):
    """Each table file a material names with the ID it asks for in it."""
    fields = dict(material.tables)
    return {value: fields[key.replace("_file", "_id")] for key, value in material.tables if key.endswith("_file")}


@pytest.mark.parametrize("name", LIBRARY_MATERIALS)
def test_the_library_materials_read_only_tables_the_install_fetches(name):
    assert MATERIALS[name].files <= LIBRARY_FILES


@pytest.mark.parametrize("name", LIBRARY_MATERIALS)
def test_each_library_table_id_is_the_one_its_file_holds(name):
    # Each of these files holds one table, whose ID MULTI-IFE matches against the input's; the first number says it.
    tables = DEFAULT_HOME / "MULTI-IFE-2015" / "tables"
    if not all((tables / file).exists() for file in MATERIALS[name].files):
        pytest.skip("the library's tables are not installed; multi.install() fetches them")
    for file, table_id in _ids(MATERIALS[name]).items():
        first = (tables / file).read_text(encoding="utf-8").split(maxsplit=1)[0]
        assert round(float(first)) == table_id, file
