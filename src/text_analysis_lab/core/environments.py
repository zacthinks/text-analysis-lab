"""Actual software observations and session-local defaults for Project Python environments.

Registry membership is historical; it does not imply a runnable interpreter.
No machine-local executable path or installer state is stored in project data.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import platform
import re
import sys
import warnings
from importlib import metadata
from pathlib import Path
from threading import RLock
from urllib.parse import urlsplit
from typing import TYPE_CHECKING, Any

from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion, Version

from text_analysis_lab.core.errors import TeALError

if TYPE_CHECKING:
    from text_analysis_lab.core.catalog import ProjectCatalog

OBSERVATION_SCHEMA_VERSION = 2
_NAME_SEPARATOR = re.compile(r"[-_.]+")
_SAFE_COMMIT = re.compile(r"^[a-fA-F0-9]{7,64}$")


class EnvironmentRegistryError(TeALError):
    """An interpreter observation or persisted registry record is invalid."""


class InvalidEnvironmentError(EnvironmentRegistryError):
    """Installed metadata cannot establish a complete software observation."""


class EnvironmentNotFoundError(EnvironmentRegistryError, LookupError):
    """A selected environment is not registered with this project."""


_ENVIRONMENT_ID = re.compile(r"^env_[a-f0-9]{64}$")
_RESERVED_ENVIRONMENT_NAME = re.compile(r"^env[_-]", re.IGNORECASE)


def _environment_name(
    value: str, *, allow_generated: bool = False,
) -> tuple[str, str]:
    """Validate an alias; only existing names may use the generated namespace."""
    if not isinstance(value, str):
        raise EnvironmentRegistryError("Environment name must be a string.")
    if not value or value != value.strip() or len(value) > 100:
        raise EnvironmentRegistryError(
            "Environment name must be 1-100 characters with no outer whitespace."
        )
    if _RESERVED_ENVIRONMENT_NAME.match(value) and not (
        allow_generated and value.casefold().startswith("env-")
    ):
        raise EnvironmentRegistryError(
            "Environment names beginning with 'env_' or 'env-' are reserved."
        )
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise EnvironmentRegistryError("Environment name contains a control character.")
    return value, value.casefold()


def _canonical_json(value: dict[str, Any]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _distribution_label(dist: metadata.Distribution) -> str:
    """Local diagnostic label, without the host-specific directory path."""
    basename = getattr(getattr(dist, "_path", None), "name", None)
    return repr(basename) if isinstance(basename, str) else "<unknown distribution>"


def _distribution_record(dist: metadata.Distribution) -> dict[str, Any]:
    location = getattr(dist, "_path", None)
    if isinstance(location, Path) and location.name.endswith(".dist-info"):
        try:
            (location / "METADATA").read_text(encoding="utf-8")
        except FileNotFoundError:
            raise InvalidEnvironmentError("missing METADATA") from None
        except (OSError, UnicodeError):
            raise InvalidEnvironmentError("unreadable METADATA") from None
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
        raise InvalidEnvironmentError("unreadable distribution metadata") from None
    if not name or not version:
        missing = " and ".join(
            field for field, value in (("Name", name), ("Version", version)) if not value
        )
        raise InvalidEnvironmentError(f"missing {missing}")
    if not re.fullmatch(r"[a-zA-Z0-9](?:[a-zA-Z0-9._-]*[a-zA-Z0-9])?", name):
        raise InvalidEnvironmentError("invalid distribution Name")
    try:
        Version(version)
    except InvalidVersion:
        raise InvalidEnvironmentError("invalid distribution Version") from None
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
        raise InvalidEnvironmentError("unreadable direct_url.json") from None
    if direct_text is None:
        return record
    try:
        direct = json.loads(direct_text)
        if not isinstance(direct, dict):
            raise ValueError("expected object")
    except (ValueError, TypeError):
        raise InvalidEnvironmentError("malformed direct_url.json (expected JSON object)") from None
    origin = direct.get("url")
    if not isinstance(origin, str) or not origin:
        raise InvalidEnvironmentError("direct_url.json has missing or invalid url")
    try:
        scheme = urlsplit(origin).scheme
    except ValueError:
        raise InvalidEnvironmentError("direct_url.json has malformed url") from None
    if not scheme or any(ord(char) < 32 for char in origin):
        raise InvalidEnvironmentError("direct_url.json has malformed url")
    if scheme in {"http", "https", "ssh", "git"} and not urlsplit(origin).hostname:
        raise InvalidEnvironmentError("direct_url.json has missing URL host")
    origin_fields = ("dir_info", "vcs_info", "archive_info")
    present = [field for field in origin_fields if field in direct]
    if len(present) != 1:
        raise InvalidEnvironmentError(
            "direct_url.json requires exactly one of dir_info, vcs_info or archive_info"
        )
    field = present[0]
    if not isinstance(direct[field], dict):
        raise InvalidEnvironmentError(f"direct_url.json has invalid {field}")
    if "subdirectory" in direct and (
        not isinstance(direct["subdirectory"], str) or not direct["subdirectory"]
    ):
        raise InvalidEnvironmentError("direct_url.json has invalid subdirectory")

    # Never copy direct_url.url: it can contain tokens, credentials, or host paths.
    record["direct_install"] = True
    dir_info = direct.get("dir_info")
    if isinstance(dir_info, dict):
        if scheme != "file":
            raise InvalidEnvironmentError("direct_url.json directory origin requires a file URL")
        editable = dir_info.get("editable", False)
        if type(editable) is not bool:
            raise InvalidEnvironmentError("direct_url.json has invalid editable flag")
        record["editable"] = editable
    vcs_info = direct.get("vcs_info")
    if isinstance(vcs_info, dict):
        vcs_type = vcs_info.get("vcs")
        commit = vcs_info.get("commit_id")
        if not isinstance(vcs_type, str) or vcs_type not in {"git", "hg", "svn", "bzr"}:
            raise InvalidEnvironmentError("direct_url.json has missing or unsupported VCS")
        if not isinstance(commit, str) or not commit.strip():
            raise InvalidEnvironmentError("direct_url.json has missing or invalid commit ID")
        if "requested_revision" in vcs_info and (
            not isinstance(vcs_info["requested_revision"], str)
            or not vcs_info["requested_revision"]
        ):
            raise InvalidEnvironmentError("direct_url.json has invalid requested revision")
        record["vcs"] = vcs_type
        if vcs_type in {"git", "hg"} and not _SAFE_COMMIT.fullmatch(commit):
            raise InvalidEnvironmentError("direct_url.json has malformed VCS commit ID")
        if _SAFE_COMMIT.fullmatch(commit):
            record["vcs_commit"] = commit.lower()
    archive_info = direct.get("archive_info")
    if isinstance(archive_info, dict):
        if "hash" in archive_info:
            legacy_hash = archive_info["hash"]
            if not isinstance(legacy_hash, str) or not re.fullmatch(
                r"[a-zA-Z0-9_-]+=[a-fA-F0-9]+", legacy_hash
            ):
                raise InvalidEnvironmentError("direct_url.json has malformed archive hash")
            if legacy_hash.startswith("sha256=") and len(legacy_hash.split("=", 1)[1]) != 64:
                raise InvalidEnvironmentError("direct_url.json has malformed SHA-256")
        hashes = archive_info.get("hashes")
        if "hashes" in archive_info and not isinstance(hashes, dict):
            raise InvalidEnvironmentError("direct_url.json has invalid archive hashes")
        if isinstance(hashes, dict):
            if any(not isinstance(value, str) or not value for value in hashes.values()):
                raise InvalidEnvironmentError("direct_url.json has invalid archive hash")
            if "sha256" in hashes:
                if not re.fullmatch(r"[a-fA-F0-9]{64}", hashes["sha256"]):
                    raise InvalidEnvironmentError("direct_url.json has malformed SHA-256")
                record["archive_sha256"] = hashes["sha256"].lower()

    # A file:// origin indicates a local installation; do not store or inspect
    # the host-specific path, which is not portable project identity.
    if scheme == "file":
        record["local_install"] = True
    return record


# Installation metadata is much cheaper to stat than to reparse on every
# Project.open(). This cache never contains package source or model contents.
_DISTRIBUTION_LOCK = RLock()
_DISTRIBUTION_CACHE: tuple[tuple[Any, ...], list[dict[str, Any]]] | None = None


def _distribution_metadata_signature() -> tuple[Any, ...]:
    """Notice installed package changes, metadata edits and sys.path drift.

    Resolve empty sys.path entries to the *current* working directory. Watch
    the metadata files themselves: updating an existing METADATA/direct_url.json
    need not change its containing directory's timestamp.
    """
    roots: list[tuple[Any, ...]] = []
    for entry in sys.path:
        base = Path(entry or os.getcwd()).absolute()
        try:
            st = base.stat()
        except FileNotFoundError:
            roots.append((str(base), "missing"))
            continue

        if not base.is_dir():
            roots.append((str(base), st.st_mtime_ns, st.st_ctime_ns, st.st_size))
            continue

        distributions = []
        with os.scandir(base) as scan:
            for child in scan:
                if not child.name.endswith((".dist-info", ".egg-info")):
                    continue
                directory = Path(child.path)
                try:
                    info = directory.stat()
                except OSError:
                    raise InvalidEnvironmentError(
                        f"{child.name!r}: installed metadata location is unreadable. "
                        "Inspect or repair the affected installation; no environment "
                        "fingerprint can be recorded."
                    ) from None
                files = []
                if child.is_dir():
                    for name in ("METADATA", "PKG-INFO", "direct_url.json"):
                        try:
                            part = (directory / name).stat()
                            files.append((name, part.st_mtime_ns, part.st_ctime_ns, part.st_size))
                        except FileNotFoundError:
                            files.append((name, None))
                        except OSError:
                            raise InvalidEnvironmentError(
                                f"{child.name!r}: cannot inspect {name}. "
                                "Inspect or repair the affected installation; no "
                                "environment fingerprint can be recorded."
                            ) from None
                distributions.append(
                    (child.name, info.st_mtime_ns, info.st_ctime_ns,
                     info.st_size, tuple(files))
                )
        roots.append(
            (str(base), st.st_mtime_ns, st.st_ctime_ns,
             tuple(sorted(distributions)))
        )
    return tuple(roots)


def _installed_distributions() -> list[dict[str, Any]]:
    """Reuse parsed inventory only while installation metadata is unchanged."""
    global _DISTRIBUTION_CACHE
    with _DISTRIBUTION_LOCK:
        signature = _distribution_metadata_signature()
        if _DISTRIBUTION_CACHE is None or _DISTRIBUTION_CACHE[0] != signature:
            records = []
            problems = []
            for dist in metadata.distributions():
                try:
                    records.append(_distribution_record(dist))
                except InvalidEnvironmentError as exc:
                    problems.append(f"{_distribution_label(dist)}: {exc}")
            if problems:
                # Never cache or register a partial inventory.
                raise InvalidEnvironmentError(
                    "Cannot establish a complete software environment observation:\n"
                    + "\n".join(sorted(set(problems)))
                    + "\nInspect these installed metadata entries using the current "
                    "interpreter and package manager; repair/reinstall the affected "
                    "packages or recreate/select a valid Python environment. "
                    "No software environment fingerprint can be recorded until "
                    "the installed metadata is valid."
                )
            _DISTRIBUTION_CACHE = (signature, sorted(records, key=_canonical_json))
        return [record.copy() for record in _DISTRIBUTION_CACHE[1]]


def observe_environment() -> dict[str, Any]:
    """Observe the current interpreter without reading unrelated environment vars.

    Captures the whole installed distribution inventory so that changing any
    installed package version produces a new historical identity. Version 1
    fingerprints are software observations, not a portable lockfile.
    """
    try:
        distributions = _installed_distributions()
        teal_versions = {row["version"] for row in distributions
                         if row["name"] == "text-analysis-lab"}
        if len(teal_versions) > 1:
            raise InvalidEnvironmentError("Conflicting installed TeAL versions; repair the installation.")
        teal_version = next(iter(teal_versions), "0+unknown")
        if not isinstance(teal_version, str) or not teal_version.strip():
            raise InvalidEnvironmentError(
                "Installed text-analysis-lab metadata has no Version; "
                "repair the installation before recording software provenance."
            )
        return normalize_observed({
            "schema_version": OBSERVATION_SCHEMA_VERSION,
            # Retain the released schema-2 wire token for stable hashes.
            "kind": "observed_unlocked",
            "python": {
                "implementation": sys.implementation.name,
                "version": platform.python_version(),
            },
            "teal": {
                "version": teal_version,
            },
            "distributions": distributions,
        })
    except EnvironmentRegistryError:
        raise
    except (OSError, ValueError, TypeError):
        raise InvalidEnvironmentError(
            "Unable to observe the Python environment: installed metadata could not "
            "be read or parsed. Inspect the active interpreter and package installation; "
            "repair the metadata or select a valid environment. No software "
            "environment fingerprint can be recorded."
        ) from None


def _normalize_lock_manifest(value: Any, *, field: str | None = None) -> Any:
    """Sort only dependency-set arrays; preserve potentially meaningful index order.

    A lock specification may have ordered indexes/priorities. Sorting every
    array would incorrectly identify distinct resolutions as equivalent.
    """
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise EnvironmentRegistryError("Invalid portable lock field name.")
        return {
            key: _normalize_lock_manifest(item, field=key)
            for key, item in sorted(value.items())
        }
    if isinstance(value, list):
        items = [_normalize_lock_manifest(item) for item in value]
        if field in {"packages", "package", "wheels", "requires-dist",
                     "distributions", "realizations", "dependencies", "extras"}:
            return sorted(
                items, key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":")),
            )
        return items
    if value is None or type(value) in {bool, str, int, float}:
        return value
    raise EnvironmentRegistryError("Invalid portable lock manifest value.")


_PORTABLE_PACKAGE_FIELDS = frozenset({
    "name", "version", "direct_install", "editable", "local_install",
    "vcs", "vcs_commit", "archive_sha256",
})
_PORTABLE_MANIFEST_FIELDS = frozenset({
    "requirements", "realizations", "packages", "index_priority", "extras",
})
_PACKAGE_NAME = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")
_PINNED_VERSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.!+_-]*$")
_SAFE_INDEX_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _portable_name(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not _PACKAGE_NAME.fullmatch(value):
        raise EnvironmentRegistryError(f"Invalid portable {label}; local paths are not allowed.")
    return _NAME_SEPARATOR.sub("-", value).lower()


def _portable_version(value: Any) -> str:
    if not isinstance(value, str) or not _PINNED_VERSION.fullmatch(value):
        raise EnvironmentRegistryError("Portable versions must be pinned package versions, not URLs or paths.")
    try:
        Version(value)
    except InvalidVersion as exc:
        raise EnvironmentRegistryError("Invalid pinned package version.") from exc
    return value


def _exact_python_version(value: Any) -> str:
    """Require Python's explicit major.minor.micro, not a minor-only request."""
    if not isinstance(value, str) or not re.fullmatch(
        r"[0-9]+\.[0-9]+\.[0-9]+(?:a[0-9]+|b[0-9]+|rc[0-9]+)?", value
    ):
        raise EnvironmentRegistryError("Portable Python version must include major.minor.micro.")
    return value


def _requirement_satisfied(pin: str, installed_version: str) -> bool:
    """PEP 440 == pins accept local build variants when pin has no local tag."""
    return SpecifierSet(f"=={pin}").contains(installed_version)



def _normalize_distribution_records(
    records: list[dict[str, Any]], *, portable: bool = False,
) -> list[dict[str, Any]]:
    """Canonicalize observed inventory or strictly validated locked realizations."""
    if not isinstance(records, list):
        raise EnvironmentRegistryError("Distributions must be a list.")
    distributions = []
    for record in records:
        if not isinstance(record, dict):
            raise EnvironmentRegistryError("Invalid package record.")
        if set(record) - _PORTABLE_PACKAGE_FIELDS:
            raise EnvironmentRegistryError("Unexpected distribution metadata field.")
        name, version = record.get("name"), record.get("version")
        if (not isinstance(name, str) or not name.strip()
                or not isinstance(version, str) or not version):
            raise EnvironmentRegistryError("A package needs a name and version.")
        normalized = dict(record)
        normalized["name"] = (
            _portable_name(name, label="package name") if portable
            else _NAME_SEPARATOR.sub("-", name.strip()).lower()
        )
        if portable:
            normalized["version"] = _portable_version(version)
        for flag in ("direct_install", "editable", "local_install"):
            if flag in record and type(record[flag]) is not bool:
                raise EnvironmentRegistryError(f"Invalid {flag} package flag.")
        if portable and (record.get("editable") or record.get("local_install")):
            raise EnvironmentRegistryError("Portable locks cannot reference editable/local installations.")
        if "vcs" in record and record["vcs"] not in {"git", "hg", "svn", "bzr"}:
            raise EnvironmentRegistryError("Invalid package VCS.")
        if "vcs_commit" in record:
            commit = record["vcs_commit"]
            if not isinstance(commit, str) or not _SAFE_COMMIT.fullmatch(commit):
                raise EnvironmentRegistryError("Invalid package VCS commit.")
            normalized["vcs_commit"] = commit.lower()
        if "archive_sha256" in record:
            digest = record["archive_sha256"]
            if not isinstance(digest, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", digest):
                raise EnvironmentRegistryError("Invalid package archive digest.")
            normalized["archive_sha256"] = digest.lower()
        distributions.append(normalized)
    return sorted(distributions, key=_canonical_json)


def _portable_index_reference(value: Any) -> str:
    """Permit public HTTPS indexes or symbolic labels; never persist credentials."""
    if not isinstance(value, str) or not value:
        raise EnvironmentRegistryError("Invalid portable index reference.")
    if _SAFE_INDEX_LABEL.fullmatch(value):
        if value.lower() in {"localhost", "home", "users"} or value.lower().endswith(".local"):
            raise EnvironmentRegistryError("A local host is not a portable index.")
        return value
    try:
        parsed = urlsplit(value)
        host = parsed.hostname
    except ValueError as exc:
        raise EnvironmentRegistryError("Malformed portable index URL.") from exc
    if (parsed.scheme != "https" or not host or parsed.username is not None
            or parsed.password is not None or parsed.query or parsed.fragment
            or host.lower() == "localhost"
            or host.lower().endswith((".local", ".localhost", ".internal", ".lan"))):
        raise EnvironmentRegistryError("Portable index must be a public HTTPS URL without credentials.")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        pass  # Public DNS names remain permitted; no network resolution in R0.
    else:
        if not address.is_global:
            raise EnvironmentRegistryError("Private/local IP addresses are not portable indexes.")
    if "\\" in value or any(part in {"..", "~"} for part in parsed.path.split("/")):
        raise EnvironmentRegistryError("Portable index URL contains a local path.")
    return value


def _normalize_portable_manifest(manifest: Any, *, python: str | None = None,
                                 teal_commit: str | None = None,
                                 teal_version: str | None = None,
                                 extras: list[str] | None = None) -> dict[str, Any]:
    """Validate legacy explicit realizations or a resolver-backed uv project lock."""
    if isinstance(manifest, dict) and "uv_lock" in manifest:
        from text_analysis_lab.core.portable_locks import validate_manifest
        if not (python and teal_commit and teal_version and extras is not None):
            raise EnvironmentRegistryError("Incomplete uv lock validation context.")
        return validate_manifest(manifest, python=python,
                                 commit=teal_commit, extras=extras,
                                 teal_version=teal_version)
    if (not isinstance(manifest, dict) or not manifest
            or set(manifest) - _PORTABLE_MANIFEST_FIELDS):
        raise EnvironmentRegistryError("Unsupported portable lock manifest field.")
    if not set(manifest) & {"requirements", "realizations", "packages"}:
        raise EnvironmentRegistryError("Portable lock needs pinned requirements or realizations.")
    result: dict[str, Any] = {}
    if "requirements" in manifest:
        reqs = manifest["requirements"]
        if not isinstance(reqs, dict):
            raise EnvironmentRegistryError("Portable requirements must be a name/version mapping.")
        normalized_reqs: dict[str, str] = {}
        for name, version in reqs.items():
            canonical = _portable_name(name, label="requirement name")
            if canonical in normalized_reqs:
                raise EnvironmentRegistryError("Duplicate normalized portable requirement.")
            normalized_reqs[canonical] = _portable_version(version)
        result["requirements"] = dict(sorted(normalized_reqs.items()))
    if "packages" in manifest:
        result["packages"] = _normalize_distribution_records(manifest["packages"], portable=True)
    if "realizations" in manifest:
        realizations = manifest["realizations"]
        if not isinstance(realizations, list):
            raise EnvironmentRegistryError("Portable realizations must be a list.")
        result["realizations"] = []
        for realization in realizations:
            if not isinstance(realization, dict) or set(realization) != {"distributions"}:
                raise EnvironmentRegistryError("Unsupported portable realization field.")
            result["realizations"].append({
                "distributions": _normalize_distribution_records(
                    realization["distributions"], portable=True,
                ),
            })
        result["realizations"].sort(key=_canonical_json)
    if "requirements" in result and "realizations" in result:
        pins = result["requirements"]
        for realization in result["realizations"]:
            inventory = {}
            for distribution in realization["distributions"]:
                name = distribution["name"]
                if name in inventory:
                    raise EnvironmentRegistryError(
                        f"Duplicate package {name!r} in portable realization."
                    )
                inventory[name] = distribution["version"]
            for name, pin in pins.items():
                if name not in inventory or not _requirement_satisfied(pin, inventory[name]):
                    raise EnvironmentRegistryError(
                        f"Portable realization contradicts exact requirement {name}=={pin}."
                    )
    if "index_priority" in manifest:
        entries = manifest["index_priority"]
        if not isinstance(entries, list):
            raise EnvironmentRegistryError("Portable index priority must be a list.")
        # Priority is meaningful and must not be sorted.
        result["index_priority"] = [_portable_index_reference(x) for x in entries]
    if "extras" in manifest:
        extras = manifest["extras"]
        if not isinstance(extras, list):
            raise EnvironmentRegistryError("Portable extras must be a list.")
        result["extras"] = sorted({_portable_name(x, label="extra") for x in extras})
    return result


def normalize_environment(observation: dict[str, Any]) -> dict[str, Any]:
    """Canonicalize a software observation or a platform-independent lock."""
    version = observation.get("schema_version") if isinstance(observation, dict) else None
    if type(version) is not int or version < 2 or version > OBSERVATION_SCHEMA_VERSION:
        raise EnvironmentRegistryError("Unsupported software observation schema.")
    kind = observation.get("kind")
    if kind not in {"observed_unlocked", "portable_locked"}:
        raise EnvironmentRegistryError("Unknown software environment kind.")
    expected = {"schema_version", "kind", "python", "teal"}
    if kind == "observed_unlocked":
        expected.add("distributions")
    else:
        expected.update({"extras", "lock"})
    if set(observation) != expected:
        raise EnvironmentRegistryError("Unexpected software environment fields.")
    python_info, teal = observation["python"], observation["teal"]
    if (not isinstance(python_info, dict)
        or set(python_info) != {"implementation", "version"}
        or any(not isinstance(v, str) or not v for v in python_info.values())
        or not isinstance(teal, dict)
        or set(teal) != ({"version"} if kind == "observed_unlocked" else {"version", "source"})
        or not isinstance(teal.get("version"), str)
        or not teal["version"]):
        raise EnvironmentRegistryError("Invalid Python or TeAL identity.")
    result = {
        "schema_version": version,
        "kind": kind,
        "python": dict(python_info),
        "teal": dict(teal),
    }
    if kind == "observed_unlocked":
        result["distributions"] = _normalize_distribution_records(observation["distributions"])
        return result

    # A portable lock hashes only its canonical software specification, never
    # a redundant top-level inventory from one particular platform.
    _exact_python_version(python_info["version"])
    _portable_name(python_info["implementation"], label="Python implementation")
    _portable_version(teal["version"])
    source = teal["source"]
    if (not isinstance(source, dict)
            or set(source) - {"vcs", "commit", "sha256"}
            or not any(
                isinstance(source.get(field), str)
                and re.fullmatch(r"[a-fA-F0-9]{40,64}", source[field])
                for field in ("commit", "sha256")
            )):
        raise EnvironmentRegistryError("Portable TeAL requires an immutable commit/hash.")
    normalized_source: dict[str, str] = {}
    if "vcs" in source:
        if source["vcs"] != "git":
            raise EnvironmentRegistryError("Portable TeAL VCS must be git.")
        normalized_source["vcs"] = "git"
    for field in ("commit", "sha256"):
        if field in source:
            value = source[field]
            expected_length = 64 if field == "sha256" else 40
            if (not isinstance(value, str) or len(value) != expected_length
                    or not re.fullmatch(r"[a-fA-F0-9]+", value)):
                raise EnvironmentRegistryError("Invalid immutable TeAL source hash.")
            normalized_source[field] = value.lower()
    result["teal"] = {"version": teal["version"], "source": normalized_source}
    extras, lock = observation.get("extras"), observation.get("lock")
    if (not isinstance(extras, list)
            or not isinstance(lock, dict)
            or set(lock) != {"kind", "manifest", "sha256"}):
        raise EnvironmentRegistryError("Portable specification requires extras and lock metadata.")
    result["extras"] = sorted({_portable_name(x, label="extra") for x in extras})
    if not isinstance(lock["kind"], str) or not _SAFE_INDEX_LABEL.fullmatch(lock["kind"]):
        raise EnvironmentRegistryError("Invalid portable lock kind.")
    manifest = _normalize_portable_manifest(
        lock["manifest"], python=python_info["version"],
        teal_commit=normalized_source.get("commit"),
        teal_version=teal["version"], extras=result["extras"],
    )
    expected_digest = hashlib.sha256(_canonical_json(manifest).encode("utf-8")).hexdigest()
    digest = lock["sha256"]
    if not isinstance(digest, str) or digest.lower() != expected_digest:
        raise EnvironmentRegistryError("Portable lock content hash does not match manifest.")
    result["lock"] = {
        "kind": lock["kind"],
        "manifest": manifest,
        "sha256": expected_digest,
    }
    return result


def fingerprint_observation(
    observation: dict[str, Any], *, require_current_schema: bool = True
) -> str:
    """Hash canonical, versioned software identity, never an OS/platform."""
    try:
        normalized = normalize_environment(observation)
        if require_current_schema and normalized["schema_version"] != OBSERVATION_SCHEMA_VERSION:
            raise EnvironmentRegistryError("Unsupported current software schema.")
        return hashlib.sha256(
            _canonical_json(normalized).encode("utf-8")
        ).hexdigest()
    except (TypeError, ValueError) as exc:
        raise EnvironmentRegistryError("Software observation is not serializable.") from exc


def normalize_observed(observation: dict[str, Any]) -> dict[str, Any]:
    """Validate actual installed metadata, not a recipe.

    Keep the released schema-2 hash encoding. Repeated identical distribution
    records retain their historical multiplicity; conflicting records for a
    normalized name cannot establish an unambiguous installed inventory.
    Historical decoding uses normalize_environment instead.
    """
    try:
        result = normalize_environment(observation)
        if result["kind"] != "observed_unlocked":
            raise EnvironmentRegistryError("A recipe is not an installed software observation.")
        _portable_name(result["python"]["implementation"], label="Python implementation")
        _exact_python_version(result["python"]["version"])
        by_name: dict[str, dict[str, Any]] = {}
        for record in result["distributions"]:
            name = _portable_name(record["name"], label="distribution name")
            _portable_version(record["version"])
            previous = by_name.get(name)
            if previous is not None and previous != record:
                raise EnvironmentRegistryError(
                    f"Conflicting installed metadata for {name!r}; repair the installation."
                )
            by_name[name] = record
        teal = by_name.get("text-analysis-lab")
        if result["teal"]["version"] != (teal["version"] if teal else "0+unknown"):
            raise EnvironmentRegistryError("TeAL version disagrees with installed distribution inventory.")
        return result
    except EnvironmentRegistryError as exc:
        raise InvalidEnvironmentError(
            f"Cannot establish a complete software environment observation: {exc} "
            "Inspect or repair the installed metadata; no software fingerprint can be recorded."
        ) from None


def register_observed(catalog: ProjectCatalog, observation: dict[str, Any]) -> str:
    """Register/reuse a validated installed inventory; never register a recipe."""
    observed = normalize_observed(observation)
    return catalog.register_environment(
        fingerprint=fingerprint_observation(observed),
        schema_version=observed["schema_version"],
        observation_json=_canonical_json(observed),
    )


class EnvironmentRegistry:
    """Environment history and active default for one open Project instance.

    Public API:
      list()              -> registered historical observations, oldest first
      get(environment_id) -> a registered observation or EnvironmentNotFoundError
      default             -> the current instance's selected observation
      set_default(id)     -> select a registered observation for this instance only

    An entry with readiness='unverified' is *not* known to be executable.
    Switching the default never switches the running Python interpreter.
    """

    def __init__(
        self, catalog: ProjectCatalog, *, require_valid_environment: bool = True,
    ) -> None:
        if type(require_valid_environment) is not bool:
            raise TypeError("require_valid_environment must be a bool.")
        self._catalog = catalog
        self._observed_id: str | None = None
        self._opening_id: str | None = None
        self._default_id: str | None = None
        self._explicit_default = False
        self._invalid_observation: InvalidEnvironmentError | None = None
        self._interpreter_bindings: dict[str, Path] = {}
        self.refresh_local()
        self.check_local_validity(require_valid_environment=require_valid_environment)

    def refresh_local(self) -> None:
        """Re-observe local metadata; never register an incomplete inventory."""
        try:
            observed = normalize_observed(observe_environment())
        except InvalidEnvironmentError as exc:
            self._invalid_observation = exc
            self._observed_id = self._opening_id = None
            if not self._explicit_default:
                self._default_id = None
            self._sync_local_context()
            return
        self._invalid_observation = None
        fingerprint = fingerprint_observation(observed)
        if self._observed_id == "env_" + fingerprint:
            return
        self._observed_id = self.register_observed(observed)
        self._opening_id = self._observed_id
        if not self._explicit_default:
            self._default_id = self._opening_id
        self._sync_local_context()

    def register_observed(self, observation: dict[str, Any]) -> str:
        return register_observed(self._catalog, observation)

    def verify_observed_executor(
        self, selected_id: str, observed_payload: dict[str, Any], claimed_id: str,
    ) -> dict[str, Any]:
        """Verify the actual child independently of parent identity or recipe."""
        selected = self._select_observed(selected_id)
        actual = normalize_observed(observed_payload)
        actual_id = "env_" + fingerprint_observation(actual)
        if actual_id != claimed_id:
            raise EnvironmentRegistryError("Child's claimed environment identity disagrees with its software inventory.")
        if actual_id != selected["environment_id"] or actual != selected["observation"]:
            raise EnvironmentRegistryError("Installed packages or Python changed in bound secondary interpreter.")
        return actual

    def _select_observed(self, environment_id: str) -> dict[str, Any]:
        row = self.get(environment_id)
        if row["observation"]["kind"] != "observed_unlocked":
            raise EnvironmentRegistryError(
                "Historical portable recipe is not an observed executor. "
                "Install the recipe explicitly and select the resulting observed environment."
            )
        normalize_observed(row["observation"])
        return row

    def _sync_local_context(self) -> None:
        platform_id = getattr(self._catalog, "_execution_platform_id", None)
        if platform_id is not None:
            self._catalog.set_execution_context(self._opening_id, platform_id)

    def check_local_validity(self, *, require_valid_environment: bool = True) -> str | None:
        if type(require_valid_environment) is not bool:
            raise TypeError("require_valid_environment must be a bool.")
        if require_valid_environment and self._invalid_observation is not None:
            raise InvalidEnvironmentError(
                f"{self._invalid_observation}\n"
                "To proceed explicitly without software environment provenance, "
                "pass require_valid_environment=False to this invocation. "
                "Opening and operation permissions are independent."
            ) from None
        return self._opening_id

    def plan(
        self, *, python: str | None = None, teal: str | None = None,
        teal_extras: list[str] | tuple[str, ...] | None = None,
        gpu: str | bool = "auto",
    ) -> dict[str, Any]:
        """Preview a managed interpreter install without modifying anything."""
        from text_analysis_lab.core.managed_environments import plan
        return plan(
            python=python, teal=teal, teal_extras=teal_extras, gpu=gpu,
        )

    def create(
        self, *, name: str | None = None,
        python: str | None = None, teal: str | None = None,
        teal_extras: list[str] | tuple[str, ...] | None = None,
        gpu: str | bool = "auto",
    ) -> dict[str, Any]:
        """Install/reuse a managed interpreter; optionally assign a project alias."""
        if name is not None:
            existing = self._existing_named_environment(name)
            if existing is not None:
                return existing
        from text_analysis_lab.core.managed_environments import create
        result = create(
            self, python=python, teal=teal, teal_extras=teal_extras, gpu=gpu,
        )
        if name is not None:
            self._assign_name(result["environment_id"], name)
        result["name"] = name if name is not None else self.get(result["environment_id"])["name"]
        return result

    def plan_from_file(
        self, source: str | Path, *, python: str | None = None,
    ) -> dict[str, Any]:
        """Read-only validation and preview of a dependency-file installation."""
        from text_analysis_lab.core.external_environments import plan_from_file
        return plan_from_file(source, python=python)

    def create_from_file(
        self, source: str | Path, *,
        name: str | None = None, python: str | None = None,
    ) -> dict[str, Any]:
        """Provision an external dependency specification without adding TeAL."""
        if name is not None:
            existing = self._existing_named_environment(name)
            if existing is not None:
                return existing
        from text_analysis_lab.core.external_environments import create_from_file
        result = create_from_file(self, source, python=python)
        if name is not None:
            self._assign_name(result["environment_id"], name)
        result["name"] = name if name is not None else self.get(result["environment_id"])["name"]
        return result

    def _existing_named_environment(self, name: str) -> dict[str, Any] | None:
        """Return a registered name before attempting any provisioning."""
        normalized, key = _environment_name(name)
        row = self._catalog.get_environment_by_name(key)
        if row is None:
            return None
        self._select_observed(row["environment_id"])
        warnings.warn(
            f"Environment name {normalized!r} already exists; returning its registered "
            "environment without creating another. Choose a new name to create a "
            "different environment, or use rename() to rename the existing one.",
            UserWarning,
            stacklevel=3,
        )
        return self._public_row(row)

    def _assign_name(self, environment_id: str, name: str) -> None:
        normalized, key = _environment_name(name)
        try:
            self._catalog.register_environment_name(environment_id, normalized, key)
        except ValueError as exc:
            raise EnvironmentRegistryError(str(exc)) from exc

    def rename(self, old_name: str, new_name: str) -> dict[str, Any]:
        """Rename a project alias without changing its environment or provenance."""
        _, old_key = _environment_name(old_name, allow_generated=True)
        normalized, new_key = _environment_name(new_name)
        try:
            environment_id = self._catalog.rename_environment_name(
                old_key, normalized, new_key,
            )
        except KeyError as exc:
            raise EnvironmentNotFoundError(
                f"Environment name {old_name!r} is not registered."
            ) from exc
        except ValueError as exc:
            raise EnvironmentRegistryError(str(exc)) from exc
        return self.get(environment_id)

    def create_specification(
        self, *, python: str | None = None, teal: str | None = None,
        teal_extras: list[str] | tuple[str, ...] | None = None,
        gpu: str | bool = False,
    ) -> dict[str, Any]:
        """Resolve a portable installation recipe without registering an environment."""
        from text_analysis_lab.core.portable_locks import create_specification
        return create_specification(self, python=python, teal=teal,
                                    teal_extras=teal_extras, gpu=gpu)

    def export_specification(self, recipe: dict[str, Any] | str, destination: str | Path) -> Path:
        """Export a registered frozen specification without local cache paths."""
        from text_analysis_lab.core.portable_locks import export_specification
        return export_specification(self, recipe, destination)

    def import_specification(self, source: str | Path) -> dict[str, Any]:
        """Validate and return a recipe without installing or registering it."""
        from text_analysis_lab.core.portable_locks import import_specification
        return import_specification(self, source)

    def create_from_specification(self, recipe: dict[str, Any] | str) -> dict[str, Any]:
        """Explicitly reconstruct and bind a verified realization of a portable lock."""
        from text_analysis_lab.core.portable_locks import create_from_specification
        return create_from_specification(self, recipe)

    @property
    def opening_id(self) -> str | None:
        """Registered identity of the interpreter running this Project instance."""
        return self._opening_id

    def equivalent_executor_identities(self, expected: str | None, actual: str | None) -> bool:
        """Only the same known, valid observed identity is equal."""
        if expected is None or actual is None:
            return False
        first, second = self.get(expected), self.get(actual)
        if first["observation"]["kind"] != "observed_unlocked" or second["observation"]["kind"] != "observed_unlocked":
            return False
        normalize_observed(first["observation"])
        normalize_observed(second["observation"])
        return first["environment_id"] == second["environment_id"]

    def is_current_interpreter(self, environment_id: str | None) -> bool:
        """Whether a selector is the verified running interpreter."""
        if environment_id is None:
            return False
        selected = self._select_observed(environment_id)
        return selected["environment_id"] == self._opening_id

    def require_local_execution(
        self, environment_id: str | None = None, *, require_valid_environment: bool = True,
    ) -> str | None:
        """Resolve the selector; fail before scientific work when it is not local.

        Setting a default or supplying an override never starts another
        interpreter. That execution route is not yet implemented.
        """
        self.refresh_local()
        selected = self.resolve(environment_id)
        if selected is not None and not self.is_current_interpreter(selected):
            raise EnvironmentRegistryError(
                f"Selected environment {selected!r} is registered but is not "
                "the current Python interpreter. Cross-interpreter execution "
                "is not yet available; reopen the project under that environment "
                "or select the current interpreter."
            )
        self.check_local_validity(require_valid_environment=require_valid_environment)
        return selected

    def resolve(self, environment_id: str | None = None) -> str | None:
        """Resolve an explicit registered ID or this instance's active default."""
        if environment_id is None:
            return self._default_id
        return self._select_observed(environment_id)["environment_id"]

    def bind_interpreter(
        self, environment_id: str, executable: str | Path
    ) -> None:
        """Bind a registered observation to a local Python executable for this session.

        Binding is not proof of readiness: each remote execution probes the
        executable's actual observation before any scientific work.
        """
        environment_id = self._select_observed(environment_id)["environment_id"]
        path = Path(executable).expanduser().absolute()
        if not path.is_file() or not os.access(path, os.X_OK):
            raise EnvironmentRegistryError(
                f"Interpreter {str(path)!r} does not exist or is not executable."
            )
        self._interpreter_bindings[environment_id] = path

    def bound_interpreter(self, environment_id: str) -> Path:
        """Return this session's executable, or reject an unbound/missing one."""
        environment_id = self._select_observed(environment_id)["environment_id"]
        path = self._interpreter_bindings.get(environment_id)
        if path is None:
            # A Project records software identities, never machine-local paths.
            # On reopen, discover a previously published uv interpreter by its
            # *registered observed identity* and fully reverify the installation
            # before installing a new session-only binding. Unmanaged and
            # unverified environments still require an explicit binding.
            from text_analysis_lab.core.managed_environments import find_cached_interpreter

            path = find_cached_interpreter(environment_id)
            if path is None:
                from text_analysis_lab.core.external_environments import find_cached_external_interpreter
                path = find_cached_external_interpreter(environment_id)
            if path is None:
                from text_analysis_lab.core.portable_locks import find_cached_portable_interpreter
                path = find_cached_portable_interpreter(self, environment_id)
            if path is not None:
                self.bind_interpreter(environment_id, path)
        if path is None:
            raise EnvironmentRegistryError(
                f"Environment {environment_id!r} has no bound Python interpreter. "
                "Call project.environments.bind_interpreter(...) or create a "
                "verified managed installation."
            )
        if not path.is_file() or not os.access(path, os.X_OK):
            raise EnvironmentRegistryError(
                f"Bound interpreter {str(path)!r} is missing or not executable."
            )
        return path

    def register_portable_specification(self, specification: dict[str, Any]) -> str:
        """Removed: uninstalled recipes are not registry entries."""
        raise EnvironmentRegistryError(
            "Cannot register a portable recipe as an environment. Install it explicitly."
        )

    def verify_current_portable(self, environment_id: str) -> dict[str, Any]:
        """Removed: no portable recipe can be adopted as an execution identity."""
        raise EnvironmentRegistryError(
            "Historical portable recipe is not an observed executor; select the actual installation."
        )

    def _public_row(self, row: dict[str, Any]) -> dict[str, Any]:
        try:
            observation = normalize_environment(json.loads(row["observation_json"]))
            if fingerprint_observation(observation, require_current_schema=False) != row["fingerprint"]:
                raise EnvironmentRegistryError("Fingerprint mismatch in environment registry.")
            if row["environment_id"] != "env_" + row["fingerprint"]:
                raise EnvironmentRegistryError("Environment identity mismatch in registry.")
            if int(row["schema_version"]) != observation["schema_version"]:
                raise EnvironmentRegistryError("Environment schema mismatch in registry.")
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise EnvironmentRegistryError("Corrupt environment registry record.") from exc
        names = self._catalog.environment_names_for(row["environment_id"])
        return {
            "environment_id": row["environment_id"],
            "name": names[0] if names else None,
            "names": names,
            "sources": self._catalog.environment_sources_for(row["environment_id"]),
            "fingerprint": row["fingerprint"],
            "registered_at": row["registered_at"],
            "observation": observation,
            "kind": observation["kind"],
            "historical_recipe": observation["kind"] == "portable_locked",
            "verification_level": (
                "observed_inventory" if row["environment_id"] == self._opening_id
                else "not_verified"
            ),
            "readiness": (
                "historical_recipe_only" if observation["kind"] == "portable_locked"
                else "current_interpreter" if row["environment_id"] == self._opening_id
                else "unverified"
            ),
        }

    def list(self) -> list[dict[str, Any]]:
        """Return all historical entries in registration order."""
        return [self._public_row(row) for row in self._catalog.list_environments()]

    def get(self, environment_id: str) -> dict[str, Any]:
        """Resolve an immutable ID or a case-insensitive project-local name."""
        if not isinstance(environment_id, str):
            raise EnvironmentNotFoundError("Environment selector must be a string.")
        if _ENVIRONMENT_ID.fullmatch(environment_id):
            row = self._catalog.get_environment(environment_id)
        elif environment_id.lower().startswith("env_"):
            # Non-ID env_ values cannot be human-readable aliases.
            row = None
        else:
            row = self._catalog.get_environment_by_name(environment_id.casefold())
        if row is None:
            raise EnvironmentNotFoundError(
                f"Environment {environment_id!r} is not registered."
            )
        return self._public_row(row)

    @property
    def default(self) -> dict[str, Any] | None:
        """The active default for this Project instance, not a durable setting."""
        return self.get(self._default_id) if self._default_id is not None else None

    def set_default(self, environment_id: str) -> dict[str, Any]:
        """Select a registered observed inventory; no execution is implied."""
        environment = self._select_observed(environment_id)
        self._default_id = environment["environment_id"]
        self._explicit_default = True
        return environment
