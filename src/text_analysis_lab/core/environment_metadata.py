"""Standard-library installed metadata probe, shared by all interpreters.

This file may be executed directly with an external Python that has neither
TeAL nor packaging installed. The calling TeAL validates PEP 440 versions
and the full canonical observation before registration.
"""
from __future__ import annotations

import json
import platform
import re
import sys
from importlib import metadata
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

_NAME_SEPARATOR = re.compile(r"[-_.]+")
_SAFE_COMMIT = re.compile(r"^[a-fA-F0-9]{7,64}$")


class MetadataObservationError(ValueError):
    """Incomplete or invalid installed metadata."""


def _distribution_label(dist: metadata.Distribution) -> str:
    """Local diagnostic label, without the host-specific directory path."""
    basename = getattr(getattr(dist, "_path", None), "name", None)
    return repr(basename) if isinstance(basename, str) else "<unknown distribution>"


def distribution_record(dist: metadata.Distribution) -> dict[str, Any]:
    location = getattr(dist, "_path", None)
    if isinstance(location, Path) and location.name.endswith(".dist-info"):
        try:
            (location / "METADATA").read_text(encoding="utf-8")
        except FileNotFoundError:
            raise MetadataObservationError("missing METADATA") from None
        except (OSError, UnicodeError):
            raise MetadataObservationError("unreadable METADATA") from None
    try:
        name = str(dist.metadata.get("Name") or "").strip()
        try:
            version = str(dist.version or "").strip()
        except KeyError:
            # The importlib_metadata backport raises for an absent Version;
            # the stdlib implementation may return None. Diagnose both alike
            # without retaining the exception's potentially host-specific path.
            version = ""
    except (OSError, UnicodeError, TypeError, AttributeError):
        raise MetadataObservationError("unreadable distribution metadata") from None
    if not name or not version:
        missing = " and ".join(
            field for field, value in (("Name", name), ("Version", version)) if not value
        )
        raise MetadataObservationError(f"missing {missing}")
    if not re.fullmatch(r"[a-zA-Z0-9](?:[a-zA-Z0-9._-]*[a-zA-Z0-9])?", name):
        raise MetadataObservationError("invalid distribution Name")
    record: dict[str, Any] = {
        "name": _NAME_SEPARATOR.sub("-", name).lower(),
        "version": version,
    }
    try:
        if isinstance(location, Path) and location.is_dir():
            try:
                direct_text = (location / "direct_url.json").read_text(encoding="utf-8")
            except FileNotFoundError:
                direct_text = None
        else:
            direct_text = dist.read_text("direct_url.json")
    except (OSError, UnicodeError):
        raise MetadataObservationError("unreadable direct_url.json") from None
    if direct_text is None:
        return record
    try:
        direct = json.loads(direct_text)
        if not isinstance(direct, dict):
            raise ValueError("expected object")
    except (ValueError, TypeError):
        raise MetadataObservationError("malformed direct_url.json (expected JSON object)") from None
    origin = direct.get("url")
    if not isinstance(origin, str) or not origin:
        raise MetadataObservationError("direct_url.json has missing or invalid url")
    try:
        scheme = urlsplit(origin).scheme
    except ValueError:
        raise MetadataObservationError("direct_url.json has malformed url") from None
    if not scheme or any(ord(char) < 32 for char in origin):
        raise MetadataObservationError("direct_url.json has malformed url")
    if scheme in {"http", "https", "ssh", "git"} and not urlsplit(origin).hostname:
        raise MetadataObservationError("direct_url.json has missing URL host")
    origin_fields = ("dir_info", "vcs_info", "archive_info")
    present = [field for field in origin_fields if field in direct]
    if len(present) != 1:
        raise MetadataObservationError(
            "direct_url.json requires exactly one of dir_info, vcs_info or archive_info"
        )
    field = present[0]
    if not isinstance(direct[field], dict):
        raise MetadataObservationError(f"direct_url.json has invalid {field}")
    if "subdirectory" in direct and (
        not isinstance(direct["subdirectory"], str) or not direct["subdirectory"]
    ):
        raise MetadataObservationError("direct_url.json has invalid subdirectory")

    # Never copy direct_url.url: it can contain tokens, credentials, or host paths.
    record["direct_install"] = True
    dir_info = direct.get("dir_info")
    if isinstance(dir_info, dict):
        if scheme != "file":
            raise MetadataObservationError("direct_url.json directory origin requires a file URL")
        editable = dir_info.get("editable", False)
        if type(editable) is not bool:
            raise MetadataObservationError("direct_url.json has invalid editable flag")
        record["editable"] = editable
    vcs_info = direct.get("vcs_info")
    if isinstance(vcs_info, dict):
        vcs_type = vcs_info.get("vcs")
        commit = vcs_info.get("commit_id")
        if not isinstance(vcs_type, str) or vcs_type not in {"git", "hg", "svn", "bzr"}:
            raise MetadataObservationError("direct_url.json has missing or unsupported VCS")
        if not isinstance(commit, str) or not commit.strip():
            raise MetadataObservationError("direct_url.json has missing or invalid commit ID")
        if "requested_revision" in vcs_info and (
            not isinstance(vcs_info["requested_revision"], str)
            or not vcs_info["requested_revision"]
        ):
            raise MetadataObservationError("direct_url.json has invalid requested revision")
        record["vcs"] = vcs_type
        if vcs_type in {"git", "hg"} and not _SAFE_COMMIT.fullmatch(commit):
            raise MetadataObservationError("direct_url.json has malformed VCS commit ID")
        if _SAFE_COMMIT.fullmatch(commit):
            record["vcs_commit"] = commit.lower()
    archive_info = direct.get("archive_info")
    if isinstance(archive_info, dict):
        if "hash" in archive_info:
            legacy_hash = archive_info["hash"]
            if not isinstance(legacy_hash, str) or not re.fullmatch(
                r"[a-zA-Z0-9_-]+=[a-fA-F0-9]+", legacy_hash
            ):
                raise MetadataObservationError("direct_url.json has malformed archive hash")
            if legacy_hash.startswith("sha256=") and len(legacy_hash.split("=", 1)[1]) != 64:
                raise MetadataObservationError("direct_url.json has malformed SHA-256")
        hashes = archive_info.get("hashes")
        if "hashes" in archive_info and not isinstance(hashes, dict):
            raise MetadataObservationError("direct_url.json has invalid archive hashes")
        if isinstance(hashes, dict):
            if any(not isinstance(key, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", key)
                   or not isinstance(value, str) or not re.fullmatch(r"[a-fA-F0-9]+", value)
                   for key, value in hashes.items()):
                raise MetadataObservationError("direct_url.json has invalid archive hash")
            if "hash" in archive_info:
                algorithm, digest = archive_info["hash"].split("=", 1)
                if algorithm in hashes and digest.lower() != hashes[algorithm].lower():
                    raise MetadataObservationError("direct_url.json has contradictory archive hashes")
            if "sha256" in hashes:
                if not re.fullmatch(r"[a-fA-F0-9]{64}", hashes["sha256"]):
                    raise MetadataObservationError("direct_url.json has malformed SHA-256")
                record["archive_sha256"] = hashes["sha256"].lower()

    # A file:// origin indicates a local installation; do not store or inspect
    # the host-specific path, which is not portable project identity.
    if scheme == "file":
        record["local_install"] = True
    return record


def main() -> None:
    records = []
    problems = []
    for dist in metadata.distributions():
        try:
            records.append(distribution_record(dist))
        except MetadataObservationError as exc:
            problems.append(f"{_distribution_label(dist)}: {exc}")
    if problems:
        # Never emit partial inventories or raw source URLs.
        raise SystemExit("Invalid installed metadata: " + "; ".join(sorted(set(problems))))
    teal_versions = {row["version"] for row in records if row["name"] == "text-analysis-lab"}
    if len(teal_versions) > 1:
        raise SystemExit("Conflicting installed TeAL versions; repair the installation.")
    print(json.dumps({
        "schema_version": 2, "kind": "observed_unlocked",
        "python": {"implementation": sys.implementation.name, "version": platform.python_version()},
        "teal": {"version": next(iter(teal_versions), "0+unknown")},
        "distributions": records,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
