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
# Git installations may use LF or CRLF checkout bytes.
_LEGACY_PILOTS = {
    "693018b19b7279f7520b16ed093b8ddf93f22b254042b4b170c2167c629d4d6f",
    "afc8fafd7e62ceb758fc3c45c388a3cfd9bb93d0be8b375e7ff34873a13d0f2b",
}
LEGACY_RELEASES = {
    "0.13.0": (
        "8a2fcc7e0e22708cce36e58a2d21e6ff801ac59c",
        "4fff284d224be2e33786417db5f659ba32d67bda20d135e9d433f138b0937290",
        "740334b2b7c4de0dd654810399b1beb27002a0c44474b4fa9d9e29d87dc58881",
    ),
    "0.14.0": (
        "f532afd2d11c6cce91c2c8ebe4a67b55172f4186",
        "2ff0fd085561f011bafb5f23b7b8dce1f019fce7aa2e6edfccfe4fe72b55ad86",
        "9629e95e1ff27820e7d5fcdcdf3f07f566d6d6004a24f863cba1b313e60e20bf",
    ),
}


def source_digest_valid(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def check_contract(
    payload: Mapping[str, Any], actual: Mapping[str, Any], *, operation: str = "translate",
) -> bool:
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
        required = {"catalog", "observed_attribution"}
        if operation == "geco":
            required.add("geco_launch")
        elif operation in {"translate", "resume"}:
            required.add("text_length")
            if operation == "resume":
                required.add("checkpoint")
        else:
            raise ChildCompatibilityError("Unsupported secondary operation capability.")
        if (not isinstance(contract, dict)
                or not required.issubset(contract)
                or any(type(contract[key]) is not int or contract[key] != EXECUTION_CONTRACT[key]
                       for key in required)):
            raise ChildCompatibilityError("Incompatible secondary execution capability/persistence contract.")
        return False
    version = actual["teal"]["version"]
    release = LEGACY_RELEASES.get(version)
    origins = [row for row in actual["distributions"] if row["name"] == "text-analysis-lab"]
    if (release is not None and digest in _LEGACY_PILOTS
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
    return {"tables": shape, "triggers": [tuple(row) for row in connection.execute(
        "SELECT name, sql FROM sqlite_master WHERE type='trigger' ORDER BY name"
    )]}


def verify_persistence(
    project: Any, selected: str, *, legacy: bool, resume: bool = False,
    operation_id: str | None = None,
) -> None:
    """Read-only preflight before a child can open authoritative project state."""
    manifest = json.loads(project.storage.manifest_path.read_text(encoding="utf-8"))
    if manifest.get("storage_version") != "0.1":
        raise ChildCompatibilityError("Incompatible TeAL project storage schema for selected child.")
    if not legacy:
        # The modern capability contract covers this storage format and catalog.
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
        # Only a checkpoint created under this exact observed historical
        # executor is eligible. Never ask an old child to interpret the newer
        # NULL-provenance or portable-equivalence safety semantics.
        if operation_id is None:
            raise ChildCompatibilityError("Missing historical checkpoint operation ID.")
        row = project.catalog.get_operation(operation_id)
        attempts = project.catalog.list_execution_attempts(operation_id)
        descriptor = json.loads(project.storage.operation_descriptor_path(operation_id).read_text(
            encoding="utf-8"
        ))
        if (
            row["environment_id"] != selected
            or row["platform_id"] is None
            or row["operation_type"] != "translate"
            or not attempts
            or any(a["environment_id"] != selected or a["platform_id"] is None for a in attempts)
            or descriptor.get("environment_id") != selected
            or descriptor.get("platform_id") != row["platform_id"]
            or descriptor.get("coordinator_request_id") != row["coordinator_request_id"]
            or descriptor.get("translator_class") != {
                "module": "text_analysis_lab.translators.text_length", "qualname": "TextLength",
            }
        ):
            raise ChildCompatibilityError(
                "Historical child checkpoint requires known, matching observed executor "
                "and attempt provenance; use a verified modern child for other recovery."
            )
        # The released child still owns all normal frozen-operator, checkpoint,
        # writer and exclusive-operation validation and the parent's completed
        # attempt/request correlation checks remain mandatory.
    _verify_catalog_persistence(project.storage.catalog_db_path)


def _verify_catalog_persistence(database: Path) -> None:
    """Check the audited catalog contract, including lazily created ID state.

    The released and integrated catalog initializer and transactional ID
    allocator have identical DDL. The allocator creates id_counters only on
    the first allocation; an empty ProjectCatalog alone is not the contract
    for an already-used project. Exercise the real allocator in scratch
    storage, never against the authoritative database.
    """
    from text_analysis_lab.core.catalog import ProjectCatalog
    from text_analysis_lab.core.ids import next_id

    with tempfile.TemporaryDirectory(prefix="teal-catalog-contract-") as directory:
        root = Path(directory)
        reference = ProjectCatalog(root / "catalog")
        try:
            required = _catalog_shape(reference.con)
            next_id(root / "manifest.json", "artifact")
            allocated = _catalog_shape(reference.con)
        finally:
            reference.close()
    uri = database.resolve().as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            actual = _catalog_shape(connection)
    except sqlite3.Error as exc:
        raise ChildCompatibilityError("Cannot inspect historical TeAL catalog schema.") from exc

    # The allocator can safely initialize an absent table using the recorded
    # manifest counts and maximum persisted IDs. If present, its structure
    # must match the actual shared allocator contract; never ignore it.
    expected = required["tables"].copy()
    if "id_counters" in actual["tables"]:
        expected["id_counters"] = allocated["tables"]["id_counters"]

    missing = sorted(set(expected) - set(actual["tables"]))
    unexpected = sorted(set(actual["tables"]) - set(expected))
    incompatible = sorted(
        table for table in set(expected) & set(actual["tables"])
        if actual["tables"][table] != expected[table]
    )
    trigger_mismatch = actual["triggers"] != required["triggers"]
    if missing or unexpected or incompatible or trigger_mismatch:
        raise ChildCompatibilityError(
            "Incompatible TeAL catalog persistence schema for historical child "
            f"(missing tables={missing}, unexpected tables={unexpected}, "
            f"incompatible tables={incompatible}, triggers differ={trigger_mismatch}); "
            "no child was started and no migration was attempted."
        )
