"""Reconstruction recipes from installed software observations.

Independent of the registry and interpreter cache. A recipe is not proof of
an installation's identity; even a successful resolution may use different
wheels or add platform-conditional dependencies.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
from pathlib import Path
import re
import shutil
import tempfile
import tomllib
from typing import Any, Mapping
from urllib.parse import parse_qs, unquote, urlsplit

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

from text_analysis_lab.core import managed_environments as managed


class EnvironmentExportError(managed.ManagedEnvironmentError):
    """An observation cannot be faithfully expressed as a dependency recipe."""


def _safe_https(url: str) -> str:
    # Do not include rejected URL contents in the diagnostic. Explicitly
    # supplied public references are recipes, not captured interpreter paths.
    try:
        parsed = urlsplit(url)
        host = parsed.hostname
        if (parsed.scheme != "https" or not host or parsed.username is not None
                or parsed.password is not None or parsed.query or parsed.fragment
                or parsed.port is not None or "." not in host
                or host.endswith((".local", ".internal", ".localhost", ".lan"))
                or not re.fullmatch(r"https://[A-Za-z0-9.\-]+/[A-Za-z0-9._/+~%\-]*", url)
                or "\\" in unquote(parsed.path)
                or any(part in {".", ".."} for part in unquote(parsed.path).split("/"))):
            raise ValueError
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            pass
        else:
            if not address.is_global:
                raise ValueError
    except (ValueError, TypeError, AttributeError) as exc:
        raise EnvironmentExportError(
            "Source references must be explicit public HTTPS URLs without "
            "credentials, query strings, fragments, or local paths."
        ) from exc
    return url


def _name(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(
        r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?", value
    ):
        raise EnvironmentExportError("Invalid observed package name.")
    return canonicalize_name(value)


def _version(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.!+_-]*", value):
        raise EnvironmentExportError("Invalid observed package version.")
    try:
        Version(value)
    except InvalidVersion as exc:
        raise EnvironmentExportError("Invalid observed package version.") from exc
    return value


def observation_recipe(
    observation: Mapping[str, Any], *, sources: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build pins without requiring the original interpreter.

    Direct installs need explicit URLs when the observation does not retain
    them. Never infer an origin from the package name or replace a direct
    install with an index package. The caller attests to supplied URLs;
    retained commit/hash evidence constrains the recipe.
    """
    python = observation.get("python")
    rows = observation.get("distributions")
    if not isinstance(python, dict) or not isinstance(rows, list):
        raise EnvironmentExportError(
            "Export requires an actual installed observation, not a legacy lock identity."
        )
    patch = python.get("version")
    implementation = python.get("implementation")
    if (not isinstance(patch, str) or not re.fullmatch(r"\d+\.\d+\.\d+", patch)
            or implementation not in {"cpython", "pypy"}):
        raise EnvironmentExportError("Export requires a supported exact Python patch and implementation.")
    supplied: dict[str, str] = {}
    for key, url in (sources or {}).items():
        name = _name(key)
        if name in supplied:
            raise EnvironmentExportError(f"Duplicate source reference for {name}.")
        supplied[name] = url
    packages: dict[str, dict[str, str]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise EnvironmentExportError("Invalid observed distribution record.")
        name, version = _name(row.get("name")), _version(row.get("version"))
        if name in packages:
            raise EnvironmentExportError(f"Duplicate installed distribution: {name}.")
        if row.get("local_install") or row.get("editable"):
            raise EnvironmentExportError(
                f"{name}: local/editable installation cannot be exported faithfully. "
                "Install from a published immutable source and observe it again."
            )
        requirement = f"{name}=={version}"
        if row.get("direct_install") or any(
            key in row for key in ("vcs", "vcs_commit", "archive_sha256")
        ):
            if name not in supplied:
                raise EnvironmentExportError(
                    f"{name}: original direct source URL is unavailable. "
                    "Supply an explicit public HTTPS source reference."
                )
            url = _safe_https(supplied.pop(name))
            commit, digest = row.get("vcs_commit"), row.get("archive_sha256")
            if row.get("vcs") == "git" and isinstance(commit, str) and re.fullmatch(
                r"[a-fA-F0-9]{40}", commit
            ) and digest is None:
                requirement = f"{name} @ git+{url}@{commit.lower()}"
            elif row.get("vcs") is None and isinstance(digest, str) and re.fullmatch(
                r"[a-fA-F0-9]{64}", digest
            ) and commit is None:
                requirement = f"{name} @ {url}#sha256={digest.lower()}"
            else:
                raise EnvironmentExportError(
                    f"{name}: direct install has no supported immutable Git commit or archive SHA256."
                )
        packages[name] = {"name": name, "version": version, "requirement": requirement}
    if supplied:
        raise EnvironmentExportError(
            "Source overrides are only supported for observed immutable direct installs."
        )
    return {
        "python": {"implementation": implementation, "version": patch},
        "packages": [packages[name] for name in sorted(packages)],
    }


def requirements_text(recipe: Mapping[str, Any]) -> str:
    """Pip/uv-compatible recipe; companion metadata carries Python and pins."""
    return "".join(row["requirement"] + "\n" for row in recipe["packages"])


def _project_text(recipe: Mapping[str, Any]) -> str:
    names = {row["name"] for row in recipe["packages"]}
    root = "teal-environment-export"
    while root in names:
        root += "-recipe"
    dependencies = ",\n".join(
        "    " + json.dumps(row["requirement"]) for row in recipe["packages"]
    )
    return (
        "[project]\n"
        f"name = {json.dumps(root)}\n"
        'version = "0.0.0"\n'
        f'requires-python = "=={recipe["python"]["version"]}"\n'
        f"dependencies = [\n{dependencies}\n]\n"
        "\n[tool.uv]\npackage = false\n"
    )


def _verify_generated_lock(raw: bytes, recipe: Mapping[str, Any]) -> None:
    """Reject silent version/source substitutions by the universal resolver."""
    try:
        lock = tomllib.loads(raw.decode("utf-8"))
        rows = lock["package"]
        if not isinstance(rows, list):
            raise ValueError
    except (ValueError, KeyError, UnicodeError) as exc:
        raise EnvironmentExportError("uv did not produce a usable lock.") from exc
    expected = {row["name"]: row for row in recipe["packages"]}
    seen: set[str] = set()
    for row in rows:
        name = _name(row.get("name"))
        if name not in expected:
            continue  # May include platform-conditional dependencies.
        pin = expected[name]
        if _version(row.get("version")) != pin["version"]:
            raise EnvironmentExportError(f"Resolved version for {name} differs from observed pin.")
        source = row.get("source", {})
        requirement = pin["requirement"]
        if " @ git+" in requirement:
            commit = requirement.rsplit("@", 1)[1]
            git = source.get("git", "")
            if (not isinstance(git, str) or not git.endswith("#" + commit)
                    or urlsplit(git)._replace(query="", fragment="").geturl()
                    != requirement.split("git+", 1)[1].rsplit("@", 1)[0]):
                raise EnvironmentExportError(f"Resolved Git commit for {name} differs from observed pin.")
        elif " @ " in requirement:
            url, digest = requirement.split(" @ ", 1)[1].split("#sha256=", 1)
            if source.get("url") not in {url, url + "#sha256=" + digest} or not any(
                item.get("hash") == "sha256:" + digest
                for item in [row.get("sdist", {}), *row.get("wheels", [])]
            ):
                raise EnvironmentExportError(f"Resolved archive for {name} differs from observed pin.")
        elif "registry" not in source:
            raise EnvironmentExportError(f"Resolved source for {name} is not an index package.")
        seen.add(name)
    if missing := expected.keys() - seen:
        raise EnvironmentExportError("Resolved lock omitted observed packages: " + ", ".join(sorted(missing)))


def export_observation(
    observation: Mapping[str, Any], destination: str | Path, *,
    format: str = "uv.lock", sources: Mapping[str, str] | None = None,
) -> Path:
    """Write a new recipe directory and return its dependency file.

    The companion metadata supplies reconstruction constraints; import verifies
    actual installed distributions. A generated universal lock is not the original lock, and
    not a guarantee of equivalent installations on every platform.
    """
    if format not in {"uv.lock", "requirements", "pip-freeze"}:
        raise EnvironmentExportError("format must be uv.lock, requirements, or pip-freeze.")
    recipe = observation_recipe(observation, sources=sources)
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise EnvironmentExportError("Export destination must be a new directory.")
    # Resolve into a temporary sibling, then publish only successful exports.
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staging = Path(temporary)
        filename = "uv.lock" if format == "uv.lock" else "requirements.txt"
        file = staging / filename
        if format == "uv.lock":
            (staging / "pyproject.toml").write_text(_project_text(recipe), encoding="utf-8")
            python = recipe["python"]
            python_request = python["version"]
            if python["implementation"] == "pypy":
                python_request = "pypy@" + python_request
            try:
                managed._run_command([
                    managed._uv(), "lock", "--directory", str(staging),
                    "--python", python_request, "--no-config",
                ])
            except managed.ManagedEnvironmentError as exc:
                raise EnvironmentExportError(
                    "Cannot generate a lock with these exact pins. Check Python, "
                    "package availability, indexes, and platform/backend compatibility. "
                    "No pins were relaxed."
                ) from exc
            validate_lock_sources(file.read_bytes())
            _verify_generated_lock(file.read_bytes(), recipe)
        else:
            file.write_bytes(requirements_text(recipe).encode("utf-8"))
        companion = {
            "schema": 1,
            "relationship": "generated_from_observation",
            "format": format,
            "python": recipe["python"],
            "packages": recipe["packages"],
            "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
            "limitations": [
                "Index pins do not identify wheel bytes or original index.",
                "Universal resolution may add platform-conditional dependencies.",
                "Supplied source references are caller attestations.",
            ],
        }
        (staging / "environment.json").write_text(
            json.dumps(companion, indent=2, sort_keys=True) + "\n", encoding="utf-8",
        )
        # Exclusive creation prevents overwriting a concurrent export.
        destination.mkdir()
        try:
            for name in (filename, "environment.json", "pyproject.toml"):
                if (staging / name).is_file():
                    shutil.copyfile(staging / name, destination / name)
        except BaseException:
            shutil.rmtree(destination, ignore_errors=True)
            raise
    return destination / filename


def validate_lock_sources(raw: bytes) -> dict[str, Any]:
    """Reject lock references that cannot safely travel with a single file.

    This is a conservative export/import boundary, not a general uv parser.
    Public HTTPS references may still need authorization on the recipient host.
    """
    try:
        lock = tomllib.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeError) as exc:
        raise EnvironmentExportError("Invalid uv.lock TOML.") from exc
    packages = lock.get("package")
    if not isinstance(packages, list):
        raise EnvironmentExportError("uv.lock has no package table.")
    for row in packages:
        if (not isinstance(row, dict) or not isinstance(row.get("source"), dict)
                or not isinstance(row.get("name"), str) or not isinstance(row.get("version"), str)):
            raise EnvironmentExportError("uv.lock has an invalid package source.")
        source = row["source"]
        if source in ({"virtual": "."}, {"editable": "."}):
            continue  # The installer intentionally skips this project.
        if len(source) != 1 or next(iter(source)) not in {"registry", "git", "url"}:
            raise EnvironmentExportError(
                "uv.lock references a local or unsupported source; provide a self-contained lock."
            )
        if not isinstance(next(iter(source.values())), str):
            raise EnvironmentExportError("uv.lock has an invalid source reference.")
        for field in ("sdist", "wheels"):
            if field not in row:
                continue
            entries = [row[field]] if field == "sdist" else row[field]
            if not isinstance(entries, list) or any(not isinstance(item, dict) for item in entries):
                raise EnvironmentExportError("uv.lock has an invalid artifact record.")
        if "git" in source:
            git = source["git"]
            if not isinstance(git, str):
                raise EnvironmentExportError("Invalid Git lock source.")
            try:
                parsed = urlsplit(git)
            except ValueError as exc:
                raise EnvironmentExportError("Invalid Git lock source.") from exc
            if not re.fullmatch(r"[a-fA-F0-9]{40}", parsed.fragment):
                raise EnvironmentExportError("Git lock sources require a full immutable commit.")
    # Check URLs anywhere in the document, including wheel/sdist links and
    # requires-dist metadata. Never copy credentials or signed URLs.
    def visit(value: Any) -> None:
        if isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, str):
            if value.startswith(("file:", "git+file:", "/", "\\")) or re.match(r"^[A-Za-z]:[\\\\/]", value):
                raise EnvironmentExportError("uv.lock contains a local path.")
            if "://" in value:
                url = value.removeprefix("git+")
                try:
                    parsed = urlsplit(url)
                except ValueError as exc:
                    raise EnvironmentExportError("Invalid lock source URL.") from exc
                _safe_https(parsed._replace(query="", fragment="").geturl())
                if parsed.query:
                    query = parse_qs(parsed.query, keep_blank_values=True)
                    if (set(query) != {"rev"} or len(query["rev"]) != 1
                            or not re.fullmatch(r"[a-fA-F0-9]{40}", query["rev"][0])):
                        raise EnvironmentExportError("uv.lock contains an unsupported URL query.")
                if parsed.fragment and not re.fullmatch(
                    r"(?:[a-fA-F0-9]{40}|sha256=[a-fA-F0-9]{64})", parsed.fragment
                ):
                    raise EnvironmentExportError("uv.lock contains an unsupported URL fragment.")
    visit(lock)
    return lock


def _validated_python(value: Any) -> dict[str, str]:
    if (not isinstance(value, dict) or set(value) != {"implementation", "version"}
            or value["implementation"] not in {"cpython", "pypy"}
            or not isinstance(value["version"], str)
            or not re.fullmatch(r"\d+\.\d+\.\d+", value["version"])):
        raise EnvironmentExportError("Companion metadata requires exact Python patch and implementation.")
    return value


def parse_companion(raw: bytes, dependency_bytes: bytes, *, is_lock: bool) -> dict[str, Any]:
    """Validate the recipe checksum and all executable reconstruction constraints."""
    try:
        companion = json.loads(raw)
    except (ValueError, UnicodeError) as exc:
        raise EnvironmentExportError("Invalid environment.json companion metadata.") from exc
    if (not isinstance(companion, dict) or companion.get("schema") != 1
            or companion.get("relationship") not in {"generated_from_observation", "retained_original_lock",
                                                  "retained_historical_lock", "retained_normalized_lock"}
            or companion.get("format") not in ({"uv.lock"} if is_lock else {"requirements", "pip-freeze"})
            or companion.get("sha256") != hashlib.sha256(dependency_bytes).hexdigest()):
        raise EnvironmentExportError("Companion metadata does not match the dependency file (format or checksum).")
    _validated_python(companion.get("python"))
    packages = companion.get("packages")
    if not isinstance(packages, list):
        raise EnvironmentExportError("Companion metadata has no package records.")
    if companion["relationship"].startswith("retained_"):
        if not is_lock or packages:
            raise EnvironmentExportError("Retained lock companions cannot impose observation-wide pins.")
        validate_lock_sources(dependency_bytes)
        return companion
    seen = set()
    for row in packages:
        if not isinstance(row, dict) or set(row) != {"name", "version", "requirement"}:
            raise EnvironmentExportError("Invalid companion package record.")
        name, version = _name(row["name"]), _version(row["version"])
        if name != row["name"] or name in seen:
            raise EnvironmentExportError("Duplicate or noncanonical companion package name.")
        seen.add(name)
        requirement = row["requirement"]
        if not isinstance(requirement, str):
            raise EnvironmentExportError("Invalid companion requirement.")
        if requirement == f"{name}=={version}":
            continue
        git = re.fullmatch(rf"{re.escape(name)} @ git\+(.+)@([a-f0-9]{{40}})", requirement)
        archive = re.fullmatch(rf"{re.escape(name)} @ (.+)#sha256=([a-f0-9]{{64}})", requirement)
        if not git and not archive:
            raise EnvironmentExportError(f"Invalid immutable companion source for {name}.")
        _safe_https((git or archive).group(1))
    if is_lock:
        validate_lock_sources(dependency_bytes)
        _verify_generated_lock(dependency_bytes, companion)
    elif requirements_text(companion).encode("utf-8") != dependency_bytes.replace(b"\r\n", b"\n"):
        raise EnvironmentExportError("Companion pins do not match requirements file contents.")
    return companion


def verify_installed_companion(observed: Mapping[str, Any], companion: Mapping[str, Any]) -> None:
    """Require exact Python and pins, never assign identity from the recipe."""
    if observed["python"] != companion["python"]:
        raise EnvironmentExportError("Installed Python implementation or patch differs from companion metadata.")
    inventory = _inventory(observed)
    for pin in companion["packages"]:
        name = pin["name"]
        rows = inventory.get(name, [])
        if not rows or any(row["version"] != pin["version"] for row in rows):
            raise EnvironmentExportError(f"Installed package {name} does not match the exact exported version {pin['version']}.")
        requirement = pin["requirement"]
        for row in rows:
            if " @ git+" in requirement:
                if row.get("vcs") != "git" or row.get("vcs_commit") != requirement.rsplit("@", 1)[1]:
                    raise EnvironmentExportError(f"Installed Git commit differs for {name}.")
            elif " @ " in requirement:
                if row.get("archive_sha256") != requirement.rsplit("#sha256=", 1)[1]:
                    raise EnvironmentExportError(f"Installed archive SHA256 differs for {name}.")
            elif row.get("direct_install") or row.get("local_install") or row.get("editable"):
                raise EnvironmentExportError(f"Installed source differs from index pin for {name}.")
    if (companion["relationship"] == "generated_from_observation"
            and companion["format"] in {"requirements", "pip-freeze"}):
        expected = {pin["name"] for pin in companion["packages"]}
        if extra := inventory.keys() - expected:
            raise EnvironmentExportError(
                "Installed inventory includes packages outside the exported snapshot: "
                + ", ".join(sorted(extra))
                + ". Use an applicable conditional uv.lock or explicitly create a new recipe."
            )


def _inventory(observed: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    # Shared observed identity retains same-version metadata multiplicity.
    # Verify all relevant records, but never collapse them for registration.
    result: dict[str, list[dict[str, Any]]] = {}
    for row in observed["distributions"]:
        name = _name(row["name"])
        result.setdefault(name, []).append(row)
    return result


def verify_requirements_pins(
    observed: Mapping[str, Any], raw: bytes, *, strict_lock: bool = False,
) -> None:
    """Check active pins; a frozen uv export must match the active name set.

    uv remains authoritative for general requirements syntax, hashes, indexes
    and resolution. In particular PEP 440 == can otherwise accept local
    builds with different versions from the requested exact pin.
    """
    inventory = _inventory(observed)
    python = observed["python"]
    markers = {
        "python_full_version": python["version"],
        "python_version": ".".join(python["version"].split(".")[:2]),
        "implementation_name": python["implementation"],
        "platform_python_implementation": {"cpython": "CPython", "pypy": "PyPy"}.get(python["implementation"], python["implementation"]),
    }
    if python["implementation"] == "cpython":
        markers["implementation_version"] = python["version"]
    expected: set[str] = set()
    for line in raw.decode("utf-8-sig").replace("\r\n", "\n").replace("\\\n", " ").splitlines():
        line = re.split(r"\s+(?:#|--hash(?:=|\s))", line, maxsplit=1)[0].strip()
        if not line or line.startswith(("#", "-")):
            continue
        try:
            req = Requirement(line)
        except InvalidRequirement as exc:
            if strict_lock:
                raise EnvironmentExportError("uv exported an unsupported frozen requirement.") from exc
            continue  # uv parsed the actual input and completed installation.
        if req.marker:
            if python["implementation"] == "pypy" and "implementation_version" in str(req.marker):
                raise EnvironmentExportError("Cannot verify a PyPy implementation-version marker from this observation.")
            if not req.marker.evaluate(environment=markers):
                continue
        name = canonicalize_name(req.name)
        expected.add(name)
        rows = inventory.get(name, [])
        if not rows:
            raise EnvironmentExportError(f"Installed inventory omitted required package {req.name}.")
        for row in rows:
            for spec in req.specifier:
                if spec.operator in {"==", "==="} and "*" not in spec.version:
                    if row["version"] != spec.version:
                        raise EnvironmentExportError(f"Installed package {req.name} differs from exact pin {spec.version}.")
            if req.url and req.url.startswith("git+") and re.search(r"@[a-fA-F0-9]{40}$", req.url):
                if row.get("vcs") != "git" or row.get("vcs_commit") != req.url.rsplit("@", 1)[1].lower():
                    raise EnvironmentExportError(f"Installed Git commit differs for {req.name}.")
            if req.url and not req.url.startswith("git+"):
                digest = re.search(r"#sha256=([a-fA-F0-9]{64})$", req.url)
                if digest and row.get("archive_sha256") != digest.group(1).lower():
                    raise EnvironmentExportError(f"Installed archive SHA256 differs for {req.name}.")
    if strict_lock and (extra := inventory.keys() - expected):
        raise EnvironmentExportError("Installed inventory includes packages outside the active frozen graph: " + ", ".join(sorted(extra)))


def export_retained_lock(
    observation: Mapping[str, Any], raw: bytes, destination: str | Path,
    *, relationship: str = "retained_original_lock",
) -> Path:
    """Export a retained lock already verified against its local realization.

    The caller must establish applicability (e.g. verified cache marker and
    exact observed fingerprint). The old lock is kept byte-for-byte, not
    re-resolved. Its conditional package selection may differ on another OS.
    """
    if relationship not in {"retained_original_lock", "retained_historical_lock", "retained_normalized_lock"}:
        raise EnvironmentExportError("Invalid retained lock relationship.")
    validate_lock_sources(raw)
    python = _validated_python(observation.get("python"))
    _inventory(observation)
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise EnvironmentExportError("Export destination must be a new directory.")
    companion = {
        "schema": 1, "format": "uv.lock", "relationship": relationship,
        "python": python, "packages": [],
        "sha256": hashlib.sha256(raw).hexdigest(),
        "limitations": [
            "Retained lock recipe, not an identity; conditional installs may differ.",
            ("Historical recipe association only; no current interpreter verification."
             if relationship != "retained_original_lock" else
             "Original bytes from a re-verified installation."),
            ("Normalized lock reserialized from retained structured data."
             if relationship == "retained_normalized_lock" else "Original lock bytes."),
        ],
    }
    destination.mkdir()
    try:
        (destination / "uv.lock").write_bytes(raw)
        (destination / "environment.json").write_text(
            json.dumps(companion, indent=2, sort_keys=True) + "\n", encoding="utf-8",
        )
    except BaseException:
        shutil.rmtree(destination, ignore_errors=True)
        raise
    return destination / "uv.lock"


def verify_lock_inventory(observed: Mapping[str, Any], raw: bytes) -> None:
    """Check each installed package against frozen lock candidates.

    uv frozen sync selects the applicable dependency graph and wheel hashes.
    We independently reject installed versions and immutable sources absent
    from the lock, without requiring packages for other platforms.
    """
    lock = validate_lock_sources(raw)
    candidates: dict[str, list[dict[str, Any]]] = {}
    for row in lock["package"]:
        if row["source"] in ({"virtual": "."}, {"editable": "."}):
            continue
        candidates.setdefault(_name(row["name"]), []).append(row)
    for installed in observed["distributions"]:
        name = _name(installed["name"])
        def matches(row: dict[str, Any]) -> bool:
            if row["version"] != installed["version"]:
                return False
            source = row["source"]
            if "registry" in source:
                return not any(installed.get(key) for key in ("direct_install", "editable", "local_install"))
            if "git" in source:
                return (installed.get("vcs") == "git"
                        and installed.get("vcs_commit") == urlsplit(source["git"]).fragment.lower())
            if "url" in source:
                digest = installed.get("archive_sha256")
                return bool(digest and any(
                    artifact.get("hash") == "sha256:" + digest
                    for artifact in [row.get("sdist", {}), *row.get("wheels", [])]
                ))
            return False
        if not any(matches(row) for row in candidates.get(name, [])):
            raise EnvironmentExportError(
                f"Installed package {name} has a version or source absent from uv.lock."
            )
