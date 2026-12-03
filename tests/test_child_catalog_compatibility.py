"""Historical catalog compatibility must include lazy transactional ID state."""
from __future__ import annotations

import sqlite3
from contextlib import closing

import pytest

from text_analysis_lab.core.catalog import ProjectCatalog
from text_analysis_lab.core.child_compatibility import (
    ChildCompatibilityError,
    _catalog_shape,
    _verify_catalog_persistence,
)
from text_analysis_lab.core.ids import next_id


@pytest.fixture
def catalog(tmp_path):
    instance = ProjectCatalog(tmp_path / "catalog")
    try:
        yield instance
    finally:
        instance.close()


def _snapshot(catalog):
    with closing(sqlite3.connect(catalog.db_path.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        return tuple(con.iterdump())


def test_fresh_and_allocated_catalogs_have_compatible_contract(catalog, tmp_path):
    fresh = _catalog_shape(catalog.con)
    assert "id_counters" not in fresh["tables"]
    before = _snapshot(catalog)
    _verify_catalog_persistence(catalog.db_path)
    assert _snapshot(catalog) == before

    manifest = tmp_path / "manifest.json"
    for kind in ("artifact", "operator", "operation"):
        next_id(manifest, kind)
    allocated = _catalog_shape(catalog.con)
    assert set(allocated["tables"]) - set(fresh["tables"]) == {"id_counters"}
    assert {k: v for k, v in allocated["tables"].items() if k != "id_counters"} == fresh["tables"]
    assert allocated["triggers"] == fresh["triggers"]
    before = _snapshot(catalog)
    _verify_catalog_persistence(catalog.db_path)
    assert _snapshot(catalog) == before
    assert next_id(manifest, "artifact") == "art_000002"


@pytest.mark.parametrize(("ddl", "diagnostic"), [
    ("CREATE TABLE id_counters(kind TEXT PRIMARY KEY, value TEXT NOT NULL)", "id_counters"),
    ("CREATE TABLE unknown_state(value TEXT)", "unexpected tables"),
    ("DROP INDEX idx_operation_single_running_attempt", "operation_execution_attempts"),
    ("CREATE TRIGGER extra AFTER INSERT ON operations BEGIN SELECT 1; END", "triggers differ=True"),
])
def test_incompatible_catalog_is_rejected_without_mutation(catalog, ddl, diagnostic):
    with catalog.con as con:
        con.execute(ddl)
    before = _snapshot(catalog)
    with pytest.raises(ChildCompatibilityError, match=diagnostic):
        _verify_catalog_persistence(catalog.db_path)
    assert _snapshot(catalog) == before
