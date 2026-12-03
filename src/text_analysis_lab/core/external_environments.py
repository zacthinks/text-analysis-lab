"""Install ordinary dependency files without assuming TeAL is present.

External requirements inventories and standalone third-party uv.lock files are NOT TeAL's
verified portable specifications. All physical installations and source snapshots
live in the user-level cache, never inside the research Project.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sys
import tomllib
from typing import Any

from packaging.specifiers import InvalidSpecifier, SpecifierSet

from text_analysis_lab.core import managed_environments as managed
from text_analysis_lab.core import environment_interchange as interchange
from text_analysis_lab.core.environments import (
    InvalidEnvironmentError,
    normalize_observed,
    fingerprint_observation,
    _canonical_json,
)

_MAX_SPEC_BYTES = 8_000_000
_PYTHON = re.compile(r"^\d+\.\d+\.\d+$")
# Execute the shared stdlib metadata reader directly, without importing or
# injecting TeAL or packaging into the selected external interpreter.
_OBSERVATION_PROBE = Path(__file__).with_name("environment_metadata.py")


def _bytes(path: Path) -> bytes:
    if not path.is_file() or path.is_symlink():
        raise managed.ManagedEnvironmentError(f"Dependency file {path.name!r} is missing or unsafe.")
    if path.stat().st_size > _MAX_SPEC_BYTES:
        raise managed.ManagedEnvironmentError("Dependency specification exceeds the size limit.")
    return path.read_bytes()


def _standalone_lock_project(lock: dict[str, Any]) -> bytes:
    """Synthesize only the metadata uv needs to sync an independent lock.

    The original project specification is not available and must not be
    recreated or used to re-resolve. The lock's root package is authoritative.
    """
    packages = lock.get("package")
    if not isinstance(lock.get("version"), int) or not isinstance(packages, list):
        raise managed.ManagedEnvironmentError("uv.lock has no recognized resolution/package table.")
    roots = [
        package for package in packages
        if isinstance(package, dict)
        and isinstance(package.get("source"), dict)
        and any(package["source"].get(key) == "." for key in ("virtual", "editable"))
    ]
    if len(roots) != 1:
        raise managed.ManagedEnvironmentError(
            "Standalone uv.lock must identify one root project; "
            "workspace or local project metadata may be required."
        )
    root = roots[0]
    name, version = root.get("name"), root.get("version")
    python_range = lock.get("requires-python")
    if (not isinstance(name, str) or not name
            or not isinstance(version, str) or not version
            or not isinstance(python_range, str) or not python_range):
        raise managed.ManagedEnvironmentError(
            "uv.lock is missing a root project name, version, or Python constraint."
        )
    return (
        "[project]\n"
        + "name = " + json.dumps(name) + "\n"
        + "version = " + json.dumps(version) + "\n"
        + "requires-python = " + json.dumps(python_range) + "\n"
    ).encode("utf-8")


def _request(
    source: str | Path, *, python: str | None,
) -> tuple[dict[str, Any], bytes, bytes | None, bytes | None]:
    source_path = Path(source).expanduser().absolute()
    raw = _bytes(source_path)
    if python is not None and (
        not isinstance(python, str) or _PYTHON.fullmatch(python) is None
    ):
        raise managed.ManagedEnvironmentError("python must be an exact major.minor.patch version.")
    if source_path.name == "uv.lock" or source_path.suffix.lower() == ".lock":
        kind = "external_uv_lock"
        try:
            lock = tomllib.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeError) as exc:
            raise managed.ManagedEnvironmentError("Invalid uv.lock TOML.") from exc
        metadata_bytes = _standalone_lock_project(lock)
        interchange.validate_lock_sources(raw)
        python_range = lock["requires-python"]
        try:
            constraint = SpecifierSet(python_range)
        except InvalidSpecifier as exc:
            raise managed.ManagedEnvironmentError(
                "uv.lock has an invalid Python compatibility constraint."
            ) from exc
        if python is not None and not constraint.contains(python):
            raise managed.ManagedEnvironmentError(
                f"Python {python} conflicts with uv.lock's requires-python {python_range!r}."
            )
    else:
        kind = "requirements"
        metadata_bytes = None
        python_range = None
        try:
            lines = raw.decode("utf-8-sig").splitlines()
        except UnicodeError as exc:
            raise managed.ManagedEnvironmentError("Requirements file must be UTF-8.") from exc
        # Nested includes/local relative references would require capturing more
        # files than the supplied specification: reject rather than misstate its
        # provenance. Normal package pins, hashes, markers and indexes are kept.
        for line in lines:
            stripped = line.strip()
            if (not stripped or stripped.startswith("#")
                    or stripped == "\\"):
                continue
            if re.match(r"^(?:-r|-c|--requirement|--constraint)(?:\s|=|$)", stripped):
                raise managed.ManagedEnvironmentError(
                    "Recursive requirements/constraints need a self-contained input file."
                )
            if (stripped.startswith(("./", "../", "/", "-e ", "--editable "))
                    or re.search(r"(?i)(?:^|\s|\+)file:", stripped)
                    or re.match(r"^[A-Za-z]:[\\/]", stripped)):
                raise managed.ManagedEnvironmentError(
                    "Relative or editable local installs cannot be reproduced from one file."
                )
    companion_path = source_path.parent / "environment.json"
    companion_bytes = None
    companion = None
    if companion_path.exists() or companion_path.is_symlink():
        companion_bytes = _bytes(companion_path)
        companion = interchange.parse_companion(
            companion_bytes, raw, is_lock=kind == "external_uv_lock",
        )
        expected_python = companion["python"]["version"]
        if python is not None and python != expected_python:
            raise managed.ManagedEnvironmentError(
                f"Python {python} conflicts with companion Python {expected_python}."
            )
        python = expected_python
        if python_range is not None and not constraint.contains(python):
            raise managed.ManagedEnvironmentError(
                f"Companion Python {python} conflicts with uv.lock requires-python."
            )
    request = {
        "schema": 2,
        "kind": kind,
        "python": python,
        "requires_python": python_range,
        "specification_sha256": hashlib.sha256(raw).hexdigest(),
        # Generated project metadata is not an independently supplied source.
        "metadata_sha256": (hashlib.sha256(companion_bytes).hexdigest()
                            if companion_bytes is not None else None),
        "host_system": sys.platform,
        "host_architecture": platform.machine().lower(),
    }
    if companion is not None:
        request["python_implementation"] = companion["python"]["implementation"]
    return request, raw, metadata_bytes, companion_bytes


def plan_from_file(
    source: str | Path, *, python: str | None = None,
) -> dict[str, Any]:
    """Validate inputs without writing to the Project or installing packages."""
    request, _, _, _ = _request(source, python=python)
    return {
        **request,
        "actions": ["create user-cache uv venv", "install supplied dependencies",
                    "verify installed inventory and uv pip check",
                    "register observed software identity"],
        "portability": "observed_unlocked; external file is not a verified TeAL portable lock",
        "requires_explicit_create": True,
    }


def _probe(executable: Path, python: str | None) -> dict[str, Any]:
    output = managed._run_command(
        [str(executable), "-I", str(_OBSERVATION_PROBE)], timeout=120,
    )
    try:
        observed = normalize_observed(json.loads(output.splitlines()[-1]))
    except InvalidEnvironmentError as exc:
        raise managed.ManagedEnvironmentError(f"Cannot verify installed dependency inventory: {exc}") from exc
    except (ValueError, IndexError, KeyError, TypeError) as exc:
        raise managed.ManagedEnvironmentError("Cannot verify installed dependency inventory.") from exc
    if observed["kind"] != "observed_unlocked" or (python is not None and observed["python"]["version"] != python):
        raise managed.ManagedEnvironmentError("Managed Python does not match requested patch version.")
    return observed


def _verify(
    target: Path, request: dict[str, Any], uv: str,
) -> dict[str, Any]:
    marker_path = target / "external.json"
    if target.is_symlink() or not target.is_dir() or marker_path.is_symlink() or not marker_path.is_file():
        raise managed.ManagedEnvironmentError("Unverified external environment cache.")
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise managed.ManagedEnvironmentError("Malformed external cache marker.") from exc
    if (not isinstance(marker, dict)
            or set(marker) != {"request", "observed_fingerprint"}
            or marker["request"] != request
            or not isinstance(marker["observed_fingerprint"], str)):
        raise managed.ManagedEnvironmentError("External environment cache request changed.")
    spec_root = target / "source"
    if spec_root.is_symlink() or not spec_root.is_dir():
        raise managed.ManagedEnvironmentError("Unsafe cached dependency recipe directory.")
    source_name = "uv.lock" if request["kind"] == "external_uv_lock" else "requirements.txt"
    if hashlib.sha256(_bytes(spec_root / source_name)).hexdigest() != request["specification_sha256"]:
        raise managed.ManagedEnvironmentError("Cached external dependency specification changed.")
    if request["kind"] == "external_uv_lock":
        try:
            lock = tomllib.loads(_bytes(spec_root / "uv.lock").decode("utf-8"))
        except (ValueError, UnicodeError) as exc:
            raise managed.ManagedEnvironmentError("Cached uv.lock is invalid.") from exc
        if _bytes(spec_root / "pyproject.toml") != _standalone_lock_project(lock):
            raise managed.ManagedEnvironmentError("Generated uv project metadata changed.")
    executable = managed._interpreter(target)
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise managed.ManagedEnvironmentError("External interpreter is missing or not executable.")
    managed._run_command([uv, "pip", "check", "--python", str(executable)], timeout=120)
    observed = _probe(executable, request["python"])
    _verify_recipe(spec_root, request, observed, uv=uv)
    if fingerprint_observation(observed) != marker["observed_fingerprint"]:
        raise managed.ManagedEnvironmentError("External environment installed inventory drifted.")
    return observed


def create_from_file(
    registry: Any, source: str | Path, *, python: str | None = None,
) -> dict[str, Any]:
    """Install exactly the supplied requirements or uv project dependencies.

    No TeAL version/source check, TeAL injection, or R1 import probe occurs.
    Installed distributions are registered as observed_unlocked, not locked.
    """
    request, raw, metadata_bytes, companion_bytes = _request(source, python=python)
    uv = managed._uv()
    root = managed._cache_root()
    key = managed._request_key(request)
    target = root / key
    with managed._request_lock(root / "locks" / (key + ".lock")):
        reused = False
        if (target / "external.json").is_file():
            observed = _verify(target, request, uv)
            reused = True
        else:
            if target.exists():
                if target.is_symlink() or not target.is_dir():
                    raise managed.ManagedEnvironmentError("Invalid external cache target.")
                shutil.rmtree(target)
            target.mkdir(parents=True)
            try:
                stage = "Python provisioning"
                python_request = request["python"] or request["requires_python"]
                if request.get("python_implementation") == "pypy":
                    python_request = "pypy@" + python_request
                venv_args = [uv, "venv", str(target)]
                if python_request is not None:
                    venv_args.extend(["--python", python_request])
                managed._run_command(venv_args)
                executable = managed._interpreter(target)
                src_root = target / "source"
                src_root.mkdir()
                filename = "uv.lock" if request["kind"] == "external_uv_lock" else "requirements.txt"
                (src_root / filename).write_bytes(raw)
                if metadata_bytes is not None:
                    (src_root / "pyproject.toml").write_bytes(metadata_bytes)
                if companion_bytes is not None:
                    (src_root / "environment.json").write_bytes(companion_bytes)
                stage = "dependency installation"
                if request["kind"] == "external_uv_lock":
                    managed._run_command([
                        uv, "sync", "--frozen", "--no-dev", "--no-default-groups",
                        "--no-install-project", "--directory", str(src_root),
                    ], timeout=1800, env_overrides={"UV_PROJECT_ENVIRONMENT": str(target)})
                else:
                    managed._run_command([
                        uv, "pip", "install", "--python", str(executable),
                        "-r", str(src_root / filename),
                    ], timeout=1800)
                stage = "installed dependency verification"
                managed._run_command(
                    [uv, "pip", "check", "--python", str(executable)], timeout=120,
                )
                observed = _probe(executable, request["python"])
                _verify_recipe(src_root, request, observed, uv=uv)
                marker = {
                    "request": request,
                    "observed_fingerprint": fingerprint_observation(observed),
                }
                pending = target / "external.json.pending"
                pending.write_text(_canonical_json(marker), encoding="utf-8")
                pending.replace(target / "external.json")
            except managed.ManagedEnvironmentError as exc:
                shutil.rmtree(target, ignore_errors=True)
                raise managed.ManagedEnvironmentError(
                    f"External environment {stage} failed. Check exact Python, "
                    "package pins, index access and platform-compatible wheels/backend. "
                    "No substitutions or relaxed retry were attempted. "
                    f"Details: {exc}"
                ) from exc
            except BaseException:
                shutil.rmtree(target, ignore_errors=True)
                raise
        environment_id = registry.register_observed(observed)
        registry._catalog.register_environment_source(
            environment_id, request["kind"], request["specification_sha256"],
            request["metadata_sha256"],
        )
        registry.bind_interpreter(environment_id, managed._interpreter(target))
        return {
            "environment_id": environment_id,
            "python": observed["python"]["version"],
            "readiness": "verified_local",
            "verification_level": "installed_inventory_and_uv_pip_check",
            "source": {
                "kind": request["kind"],
                "sha256": request["specification_sha256"],
                "metadata_sha256": request["metadata_sha256"],
            },
            "reused": reused,
            "portability": "observed_unlocked; no cross-platform lock guarantee",
        }


def find_cached_external_interpreter(environment_id: str) -> Path | None:
    """Rediscover only an exact-inventory cache, without installing packages."""
    if re.fullmatch(r"env_[a-f0-9]{64}", environment_id) is None:
        return None
    root = managed._cache_root()
    if not root.is_dir():
        return None
    first_failure: Exception | None = None
    for target in sorted(root.iterdir()):
        if target.is_symlink() or not target.is_dir() or not re.fullmatch(r"[a-f0-9]{64}", target.name):
            continue
        marker_path = target / "external.json"
        if not marker_path.is_file():
            continue
        # An unreadable or unrelated marker cannot identify a candidate
        # for this selected inventory. Only report failures of matching caches.
        try:
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(marker, dict) or marker.get("observed_fingerprint") != environment_id[4:]:
            continue
        try:
            request = marker["request"]
            if not isinstance(request, dict) or managed._request_key(request) != target.name:
                raise managed.ManagedEnvironmentError("External cache request key differs.")
            with managed._request_lock(root / "locks" / (target.name + ".lock")):
                observed = _verify(target, request, managed._uv())
                if fingerprint_observation(observed) != environment_id[4:]:
                    raise managed.ManagedEnvironmentError("External environment installed inventory differs from selected identity.")
                executable = managed._interpreter(target)
                if not executable.is_file() or not os.access(executable, os.X_OK):
                    raise managed.ManagedEnvironmentError("External interpreter is missing or not executable.")
                return executable
        except (OSError, ValueError, TypeError, KeyError, managed.ManagedEnvironmentError) as exc:
            if first_failure is None:
                first_failure = exc
    if first_failure is not None:
        raise managed.ManagedEnvironmentError(
            "External managed installation failed cache re-verification."
        ) from first_failure
    return None


def _verify_recipe(
    source_root: Path, request: dict[str, Any], observed: dict[str, Any], *, uv: str,
) -> None:
    """Verify recipe-specific constraints before publishing or reusing a cache."""
    is_lock = request["kind"] == "external_uv_lock"
    raw = _bytes(source_root / ("uv.lock" if is_lock else "requirements.txt"))
    expected = request.get("metadata_sha256")
    if expected is not None:
        companion_raw = _bytes(source_root / "environment.json")
        if hashlib.sha256(companion_raw).hexdigest() != expected:
            raise managed.ManagedEnvironmentError("Cached companion metadata changed.")
        companion = interchange.parse_companion(companion_raw, raw, is_lock=is_lock)
        interchange.verify_installed_companion(observed, companion)
    elif not is_lock:
        interchange.verify_requirements_pins(observed, raw)
    if is_lock:
        interchange.verify_lock_inventory(observed, raw)
        # Export the frozen resolution (no re-resolution or installation) to
        # check active lock dependencies, including packages missing entirely.
        requirements = managed._run_command([
            uv, "export", "--frozen", "--no-dev", "--no-default-groups",
            "--no-emit-project", "--no-hashes", "--format", "requirements-txt",
            "--directory", str(source_root),
        ], timeout=120)
        interchange.verify_requirements_pins(observed, requirements.encode("utf-8"), strict_lock=True)


def export_cached_lock(
    observed: dict[str, Any], destination: str | Path,
) -> Path | None:
    """Reuse a verified external lock, searching candidates deterministically.

    Never install, rewrite, or substitute another inventory. Matching but
    unverified locks are failures; continue searching exact-ID candidates
    before surfacing a diagnostic. An absent lock permits generated export.
    """
    observed = normalize_observed(observed)
    fingerprint = fingerprint_observation(observed)
    root = managed._cache_root()
    if not root.is_dir():
        return None
    first_failure: Exception | None = None
    for target in sorted(root.iterdir()):
        if target.is_symlink() or not target.is_dir() or not re.fullmatch(r"[a-f0-9]{64}", target.name):
            continue
        marker_path = target / "external.json"
        if not marker_path.is_file() or marker_path.is_symlink():
            continue
        try:
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        if not isinstance(marker, dict) or marker.get("observed_fingerprint") != fingerprint:
            continue
        request = marker.get("request")
        if not isinstance(request, dict) or request.get("kind") != "external_uv_lock":
            continue
        try:
            if managed._request_key(request) != target.name:
                raise managed.ManagedEnvironmentError("Retained lock cache request changed.")
            with managed._request_lock(root / "locks" / (target.name + ".lock")):
                actual = _verify(target, request, managed._uv())
                if actual != observed:
                    raise managed.ManagedEnvironmentError("Retained lock inventory differs from selected observation.")
                raw = _bytes(target / "source" / "uv.lock")
        except (OSError, ValueError, TypeError, KeyError, managed.ManagedEnvironmentError) as exc:
            if first_failure is None:
                first_failure = exc
            continue
        return interchange.export_retained_lock(actual, raw, destination)
    if first_failure is not None:
        raise managed.ManagedEnvironmentError(
            "No retained external lock could be re-verified. Inspect the cache or export explicit requirements."
        ) from first_failure
    return None


def export_recorded_lock(registry: Any, row: dict[str, Any], destination: str | Path) -> Path | None:
    """Export retained recipe evidence for a historical observed inventory.

    Source hashes recorded at successful installation identify the recipe,
    not the interpreter. The original installation need not be available.
    Legacy structured uv recipes can be reserialized losslessly, but must
    not be described as the original lockfile bytes.
    """
    from text_analysis_lab.core import portable_locks
    from text_analysis_lab.core.environments import EnvironmentRegistryError, normalize_environment

    observed = normalize_observed(row["observation"])
    sources = row["sources"]
    external_hashes = {
        source["specification_sha256"] for source in sources
        if source["specification_kind"] == "external_uv_lock"
    }
    portable_hashes = {
        source["specification_sha256"] for source in sources
        if source["specification_kind"] == portable_locks.LOCK_KIND
    }
    root = managed._cache_root()
    targets = sorted(root.iterdir()) if root.is_dir() else []
    failures = []
    for target in targets:
        if target.is_symlink() or not target.is_dir() or not re.fullmatch(r"[a-f0-9]{64}", target.name):
            continue
        source_root = target / "source"
        lock_path = source_root / "uv.lock"
        if external_hashes and not source_root.is_symlink() and lock_path.is_file():
            # Unrelated malformed caches are not evidence against this row.
            claimed = False
            try:
                marker = json.loads((target / "external.json").read_text(encoding="utf-8"))
                request = marker.get("request") if isinstance(marker, dict) else None
                claimed = (isinstance(request, dict)
                           and request.get("specification_sha256") in external_hashes
                           and marker.get("observed_fingerprint") == row["fingerprint"])
            except (OSError, ValueError, TypeError):
                pass
            try:
                raw = _bytes(lock_path)
            except (OSError, managed.ManagedEnvironmentError) as exc:
                if claimed:
                    failures.append(exc)
                continue
            if hashlib.sha256(raw).hexdigest() not in external_hashes:
                if claimed:
                    failures.append(managed.ManagedEnvironmentError("Retained lock source hash changed."))
                continue
            try:
                lock = interchange.validate_lock_sources(raw)
                _standalone_lock_project(lock)
                if not SpecifierSet(lock["requires-python"]).contains(observed["python"]["version"]):
                    raise managed.ManagedEnvironmentError("Retained lock Python conflicts with historical observation.")
                interchange.verify_lock_inventory(observed, raw)
            except (OSError, ValueError, KeyError, TypeError, managed.ManagedEnvironmentError) as exc:
                failures.append(exc)
                continue
            return interchange.export_retained_lock(
                observed, raw, destination, relationship="retained_historical_lock",
            )
    # The old portable cache keeps canonical structured data, not original bytes.
    # Read only; never require D's parent/child compatibility changes or install.
    for digest in sorted(portable_hashes):
        try:
            target = portable_locks._cache_target("env_" + digest)
            recipe_path = target / "recipe.json"
            if not target.is_symlink() and recipe_path.is_file():
                spec = normalize_environment(json.loads(_bytes(recipe_path)))
            else:
                try:
                    spec = registry.get("env_" + digest)["observation"]
                except EnvironmentRegistryError:
                    continue
            if spec["kind"] != "portable_locked" or fingerprint_observation(spec) != digest:
                raise managed.ManagedEnvironmentError("Retained structured lock digest differs.")
            if spec["python"] != observed["python"]:
                raise managed.ManagedEnvironmentError("Retained structured lock Python differs.")
            raw = portable_locks._lock_toml(spec["lock"]["manifest"]["uv_lock"]).encode("utf-8")
            interchange.verify_lock_inventory(observed, raw)
            _standalone_lock_project(interchange.validate_lock_sources(raw))
        except (OSError, ValueError, TypeError, KeyError, EnvironmentRegistryError, managed.ManagedEnvironmentError) as exc:
            failures.append(exc)
            continue
        return interchange.export_retained_lock(
            observed, raw, destination, relationship="retained_normalized_lock",
        )
    if failures:
        raise managed.ManagedEnvironmentError(
            "Retained historical recipe evidence could not be verified; inspect the source cache."
        ) from failures[0]
    return None
