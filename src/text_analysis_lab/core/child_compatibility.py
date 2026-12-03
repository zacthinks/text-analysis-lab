"""Versioned execution contracts, distinct from installed-software identity.

The old releases implement protocol 3 but do not advertise persistence or
operation capabilities. Only the audited historical implementation is adapted;
a matching protocol number or package version alone is insufficient.
"""
from __future__ import annotations

import json
import re
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from typing import Any, Mapping

from text_analysis_lab.core.errors import OperatorError


class ChildCompatibilityError(OperatorError):
    """The selected installation cannot safely execute this project operation."""


# Independent compatibility versions: increment when a persisted or wire
# contract changes incompatibly, not whenever the package version changes.
EXECUTION_CONTRACT = {
    "catalog": 1,
    "text_length": 1,
    "checkpoint": 1,
    "geco_launch": 1,
    "observed_attribution": 1,
}
_LEGACY_PILOT = "693018b19b7279f7520b16ed093b8ddf93f22b254042b4b170c2167c629d4d6f"
LEGACY_RELEASES = {
    "0.13.0": (
        "8a2fcc7e0e22708cce36e58a2d21e6ff801ac59c",
        "4fff284d224be2e33786417db5f659ba32d67bda20d135e9d433f138b0937290",
    ),
    "0.14.0": (
        "f532afd2d11c6cce91c2c8ebe4a67b55172f4186",
        "2ff0fd085561f011bafb5f23b7b8dce1f019fce7aa2e6edfccfe4fe72b55ad86",
    ),
}


def source_digest_valid(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def check_contract(payload: Mapping[str, Any], actual: Mapping[str, Any]) -> bool:
    """Return True for a known historical child, False for a modern contract.

    Legacy compatibility uses the child's released implementation evidence,
    not the parent's source or installed version. The same audited pilot
    digest is shared by 0.13 and 0.14.
    """
    digest = payload.get("pilot_code_sha256")
    if not source_digest_valid(digest):
        raise ChildCompatibilityError("Invalid secondary protocol implementation/source digest.")
    if "execution_contract" in payload:
        contract = payload["execution_contract"]
        if (not isinstance(contract, dict)
                or set(contract) != set(EXECUTION_CONTRACT)
                or any(type(contract[key]) is not int or contract[key] != value
                       for key, value in EXECUTION_CONTRACT.items())):
            raise ChildCompatibilityError("Incompatible secondary execution capability/persistence contract.")
        return False
    version = actual["teal"]["version"]
    release = LEGACY_RELEASES.get(version)
    origins = [row for row in actual["distributions"] if row["name"] == "text-analysis-lab"]
    if (release is not None and digest == _LEGACY_PILOT
            and origins and all(row.get("vcs_commit") in {None, release[0]} for row in origins)):
        return True
    raise ChildCompatibilityError(
        "Selected TeAL has no supported execution capability contract "
        "or audited historical protocol implementation/source."
    )


def _catalog_shape(connection: sqlite3.Connection) -> dict[str, Any]:
    # Compare column definitions, primary keys, foreign keys, indexes and
    # triggers without opening the project's writable ProjectCatalog.
    tables = [row[0] for row in connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    )]
    shape = {}
    for name in tables:
        quoted = '"' + name.replace('"', '""') + '"'
        columns = sorted(tuple(row)[1:] for row in connection.execute(f"PRAGMA table_info({quoted})"))
        foreign = sorted(tuple(row)[2:] for row in connection.execute(f"PRAGMA foreign_key_list({quoted})"))
        indexes = []
        for row in connection.execute(f"PRAGMA index_list({quoted})"):
            index = '"' + row[1].replace('"', '""') + '"'
            indexes.append((row[2], row[3], row[4], tuple(
                tuple(item)[1:] for item in connection.execute(f"PRAGMA index_xinfo({index})")
            )))
        shape[name] = (columns, foreign, sorted(indexes, key=repr))
    return {"tables": shape, "triggers": list(connection.execute(
        "SELECT name, sql FROM sqlite_master WHERE type='trigger' ORDER BY name"
    ))}


def verify_persistence(project: Any, selected: str, *, legacy: bool, resume: bool = False) -> None:
    """Read-only preflight before a child can open authoritative project state."""
    if not legacy:
        # Modern builds explicitly implement the same versioned persistence
        # and observed-attribution contract, including their normal migrations.
        return
    # Released children can automatically adopt a portable recipe on opening.
    # Even a historical association that may not match today is not permission
    # to let an old writer decide provenance. Never delete the association.
    if project.catalog.portable_realizations_for(selected):
        raise ChildCompatibilityError(
            "Historical TeAL may adopt a portable identity for this installation; "
            "select a child implementing observed-only attribution before writing."
        )
    if resume:
        # Historical implementations predate the nullable-attempt safety
        # contract. Do not authorize legacy checkpoint continuation merely
        # because the old wire protocol and catalog happen to match.
        raise ChildCompatibilityError(
            "Historical child checkpoint compatibility is not established; "
            "resume with a verified child supporting the current checkpoint contract."
        )
    manifest = json.loads(project.storage.manifest_path.read_text(encoding="utf-8"))
    if manifest.get("storage_version") != "0.1":
        raise ChildCompatibilityError("Incompatible TeAL project storage schema for historical child.")
    # The released catalog and integrated catalog have the same required SQL
    # shape. Compare against a fresh catalog, never run DDL on the project.
    from text_analysis_lab.core.catalog import ProjectCatalog
    with tempfile.TemporaryDirectory(prefix="teal-catalog-contract-") as directory:
        reference = ProjectCatalog(Path(directory))
        try:
            expected = _catalog_shape(reference.con)
        finally:
            reference.close()
    uri = project.storage.catalog_db_path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        actual = _catalog_shape(connection)
    # SQLite Row instances from ProjectCatalog are converted consistently.
    if actual != expected:
        raise ChildCompatibilityError(
            "Incompatible TeAL catalog persistence schema for historical child; "
            "no child was started and no migration was attempted."
        )
