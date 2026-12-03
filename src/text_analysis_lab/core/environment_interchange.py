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
from urllib.parse import urlsplit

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
                or not re.fullmatch(r"https://[A-Za-z0-9.\-]+/[A-Za-z0-9._/\-]+", url)
                or any(part in {".", ".."} for part in parsed.path.split("/"))):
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
        if row.get("version") != pin["version"]:
            raise EnvironmentExportError(f"Resolved version for {name} differs from observed pin.")
        source = row.get("source", {})
        requirement = pin["requirement"]
        if " @ git+" in requirement:
            commit = requirement.rsplit("@", 1)[1]
            git = source.get("git", "")
            if not isinstance(git, str) or not git.endswith("#" + commit):
                raise EnvironmentExportError(f"Resolved Git commit for {name} differs from observed pin.")
        elif " @ " in requirement:
            url, digest = requirement.split(" @ ", 1)[1].split("#sha256=", 1)
            if source.get("url") != url or not any(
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

    The companion metadata is advisory until import verifies actual installed
    distributions. A generated universal lock is not the original lock, and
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
                    "--python", python_request,
                ])
            except managed.ManagedEnvironmentError as exc:
                raise EnvironmentExportError(
                    "Cannot generate a lock with these exact pins. Check Python, "
                    "package availability, indexes, and platform/backend compatibility. "
                    "No pins were relaxed."
                ) from exc
            _verify_generated_lock(file.read_bytes(), recipe)
        else:
            file.write_text(requirements_text(recipe), encoding="utf-8")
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
