"""Opt-in uv managed child interpreters for the TextLength R1 pilot.

Installed virtual environments are host-local caches, never portable Project
artifacts. A successful local install is recorded as observed/unlocked unless
a separately defensible portable lock has been resolved and verified.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from importlib import metadata
from typing import Any, Iterator

from text_analysis_lab.core.environments import (
    EnvironmentRegistryError,
    InvalidEnvironmentError,
    fingerprint_observation,
    normalize_observed,
    register_observed,
)
from text_analysis_lab.core.child_compatibility import ChildCompatibilityError, check_contract
from text_analysis_lab.core.secondary_coordinator import (
    PROTOCOL_VERSION,
    SecondaryCoordinatorError,
    _run,
)

_SOURCE = "https://github.com/zacthinks/text-analysis-lab.git"
_COMMIT = re.compile(r"^[a-f0-9]{40}$")
_PYTHON = re.compile(r"^\d+\.\d+\.\d+$")
_EXTRA = re.compile(r"^[a-z][a-z0-9-]*$")
_TORCH_EXTRAS = {"transformers", "linguistics", "geco", "all"}
_CACHE_SCHEMA = 1


class ManagedEnvironmentError(EnvironmentRegistryError):
    """Unable to create or verify a managed local Python environment."""


class ManagedAcceleratorError(ManagedEnvironmentError):
    """Torch import/tensor/backend failed after software and source verification."""


def _cache_root() -> Path:
    override = os.environ.get("TEAL_MANAGED_ENVIRONMENTS_HOME")
    if override:
        return Path(override).expanduser().absolute()
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "TextAnalysisLab" / "environments"
    base = os.environ.get("XDG_CACHE_HOME")
    return (Path(base) if base else Path.home() / ".cache") / "text-analysis-lab" / "environments"


def _run_command(args: list[str], *, timeout: int = 1800,
                 env_overrides: dict[str, str] | None = None) -> str:
    try:
        completed = subprocess.run(
            args, capture_output=True, text=True, timeout=timeout, check=False,
            # Installation builds must not import the parent's notebook paths.
            env={**{k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
                 **(env_overrides or {})},
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ManagedEnvironmentError(f"Managed environment command could not finish: {args[0]}") from exc
    if completed.returncode:
        message = (completed.stderr or completed.stdout).strip()
        # Never expose credential-bearing source URLs from resolver output.
        message = re.sub(r"(?i)(https?://)[^/@\s]+@", r"\1[redacted]@", message)
        message = re.sub(r"(?i)(https?://[^?\s]+)\?[^\s]+", r"\1?[redacted]", message)
        raise ManagedEnvironmentError(
            f"Managed environment command failed (exit {completed.returncode}): "
            + message[-1800:]
        )
    return completed.stdout.strip()


def _uv() -> str:
    executable = shutil.which("uv")
    if executable is None:
        raise ManagedEnvironmentError("uv is not installed or is not on PATH.")
    return executable


def _local_source_commit() -> str:
    """Resolve a verifiable parent source from Git or trusted install metadata."""
    source_root = Path(__file__).resolve().parents[3]
    try:
        root = _run_command(
            ["git", "-C", str(source_root), "rev-parse", "--show-toplevel"],
            timeout=15,
        )
        if Path(root).resolve() == source_root:
            changes = _run_command(
                ["git", "-C", str(source_root), "status", "--porcelain", "--",
                 "src/text_analysis_lab", "pyproject.toml"], timeout=15,
            )
            if changes:
                raise ManagedEnvironmentError(
                    "Managed TeAL installation requires committed parent source files."
                )
            commit = _run_command(
                ["git", "-C", str(source_root), "rev-parse", "HEAD"], timeout=15,
            )
            if _COMMIT.fullmatch(commit):
                return commit
    except ManagedEnvironmentError as exc:
        # A missing Git CLI or non-checkout installation may still have a
        # recorded immutable Git origin; dirty source files are never accepted.
        if "requires committed parent source files" in str(exc):
            raise

    try:
        installed = metadata.distribution("text-analysis-lab")
        raw = installed.read_text("direct_url.json")
        direct = json.loads(raw) if raw else {}
        origin = direct.get("url")
        vcs = direct.get("vcs_info", {})
        commit = vcs.get("commit_id") if isinstance(vcs, dict) else None
        if (isinstance(origin, str)
                and re.fullmatch(
                    r"https://github\.com/zacthinks/text-analysis-lab(?:\.git)?/?",
                    origin,
                )
                and isinstance(vcs, dict)
                and vcs.get("vcs") == "git"
                and isinstance(commit, str)
                and _COMMIT.fullmatch(commit)):
            return commit
    except (metadata.PackageNotFoundError, ValueError, TypeError, OSError):
        pass
    raise ManagedEnvironmentError(
        "Cannot identify an immutable TeAL source. Run from a clean committed "
        "TeAL checkout or install TeAL from its pinned Git commit."
    )


def _normalized_request(
    *, python: str | None, teal: str | None,
    teal_extras: list[str] | tuple[str, ...] | None, gpu: str | bool,
) -> dict[str, Any]:
    if python is None:
        python = ".".join(map(str, sys.version_info[:3]))
    if not isinstance(python, str) or not _PYTHON.fullmatch(python):
        raise ManagedEnvironmentError("python must specify exact major.minor.patch.")
    if tuple(map(int, python.split("."))) < (3, 11, 0):
        raise ManagedEnvironmentError("This TeAL source requires Python 3.11 or newer.")
    if type(gpu) is not bool and gpu != "auto":
        raise ManagedEnvironmentError("gpu must be 'auto', True, or False.")
    if teal_extras is None:
        teal_extras = []
    if not isinstance(teal_extras, (tuple, list)):
        raise ManagedEnvironmentError("teal_extras must be a sequence of extra names.")
    extras: list[str] = []
    for raw in teal_extras:
        if not isinstance(raw, str):
            raise ManagedEnvironmentError("TeAL extra names must be strings.")
        name = re.sub(r"[-_.]+", "-", raw.strip().lower())
        if not _EXTRA.fullmatch(name):
            raise ManagedEnvironmentError(f"Invalid TeAL extra name {raw!r}.")
        extras.append(name)
    extras = sorted(set(extras))
    # Explicit immutable source selection is independent of the parent's
    # install (which may itself be degenerate). Resolve the installed version
    # and available extras from the selected source, not the requesting build.
    version = None
    if teal is None:
        teal = _local_source_commit()
        version = metadata.version("text-analysis-lab")
    elif isinstance(teal, str) and _COMMIT.fullmatch(teal):
        try:
            if teal == _local_source_commit():
                version = metadata.version("text-analysis-lab")
        except (ManagedEnvironmentError, metadata.PackageNotFoundError):
            pass
    if not isinstance(teal, str) or not _COMMIT.fullmatch(teal):
        raise ManagedEnvironmentError(
            "teal must be a 40-character Git commit; version-only references "
            "and moving branches are not reproducible."
        )
    if version is not None:
        available = {
            re.sub(r"[-_.]+", "-", name.lower())
            for name in (metadata.metadata("text-analysis-lab").get_all("Provides-Extra") or [])
        }
        unknown = sorted(set(extras) - available)
        if unknown:
            raise ManagedEnvironmentError(f"Unknown TeAL extras: {', '.join(unknown)}.")
    return {
        "python": python,
        "teal_commit": teal,
        "teal_version": version,
        "teal_extras": extras,
        "gpu": gpu,
    }


def plan(
    *, python: str | None = None, teal: str | None = None,
    teal_extras: list[str] | tuple[str, ...] | None = None,
    gpu: str | bool = "auto",
) -> dict[str, Any]:
    """Describe the managed installation without changing a cache or project."""
    request = _normalized_request(
        python=python, teal=teal, teal_extras=teal_extras, gpu=gpu,
    )
    torch_requested = bool(_TORCH_EXTRAS.intersection(request["teal_extras"])) or gpu is True
    return {
        **request,
        "source": f"git+{_SOURCE}@{request['teal_commit']}",
        "gpu_policy": (
            "strict_accelerator" if gpu is True
            else "cpu_only" if gpu is False else "prefer_accelerator"
        ),
        "torch_expected": torch_requested,
        "actions": ["create isolated uv virtual environment", "resolve and install TeAL",
                    "verify exact interpreter, TeAL, dependencies and R1 source",
                    "verify Torch device if installed", "publish user-local cache"],
        "portability": "observed_unlocked; universal cross-platform lock not established",
        "requires_explicit_create": True,
    }


@contextlib.contextmanager
def _request_lock(path: Path) -> Iterator[None]:
    """Cross-process advisory exclusion; the OS releases the lock on crash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            # Only seed an empty lock file. Writing the locked byte on
            # every contender would fail before waiting on Windows.
            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b"\0")
                stream.flush()
            stream.seek(0)
            deadline = time.monotonic() + 1800
            while True:
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if time.monotonic() >= deadline:
                        raise ManagedEnvironmentError(
                            "Timed out waiting for another managed installation."
                        ) from exc
                    time.sleep(0.2)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _interpreter(directory: Path) -> Path:
    return directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _probe(executable: Path, request: dict[str, Any]) -> dict[str, Any]:
    if not executable.is_file():
        raise ManagedEnvironmentError("Managed interpreter is missing.")
    try:
        exit_code, payload, stderr = _run(executable, "--probe", timeout=120, isolated=True)
    except SecondaryCoordinatorError as exc:
        raise ManagedEnvironmentError("Managed TeAL child probe could not complete.") from exc
    if exit_code or payload is None:
        raise ManagedEnvironmentError(f"Managed TeAL child probe failed: {stderr[-500:]}")
    if payload.get("protocol_version") != PROTOCOL_VERSION:
        raise ManagedEnvironmentError("Managed TeAL has an incompatible R1 protocol.")
    try:
        observed = normalize_observed(payload["observation"])
    except InvalidEnvironmentError as exc:
        raise ManagedEnvironmentError(f"Cannot verify managed installed inventory: {exc}") from exc
    if observed["kind"] != "observed_unlocked":
        raise ManagedEnvironmentError("Managed TeAL did not report installed software.")
    if payload.get("environment_id") != "env_" + fingerprint_observation(observed):
        raise ManagedEnvironmentError("Managed TeAL claimed identity differs from observed inventory.")
    if observed["python"]["version"] != request["python"]:
        raise ManagedEnvironmentError("Managed Python patch differs from the requested version.")
    if (payload.get("teal_version") != observed["teal"]["version"]
            or request["teal_version"] is not None
            and observed["teal"]["version"] != request["teal_version"]):
        raise ManagedEnvironmentError("Managed TeAL distribution version disagrees with the selected source/request.")
    try:
        check_contract(payload, observed)
    except ChildCompatibilityError as exc:
        raise ManagedEnvironmentError(str(exc)) from exc
    teal_dist = next(
        (row for row in observed["distributions"] if row["name"] == "text-analysis-lab"),
        None,
    )
    if teal_dist is None or teal_dist.get("vcs_commit") != request["teal_commit"]:
        raise ManagedEnvironmentError("Managed TeAL immutable Git revision was not verified.")
    if request["teal_extras"]:
        raw = _run_command([
            str(executable), "-I", "-c",
            "import json; from importlib.metadata import metadata; "
            "print(json.dumps(metadata('text-analysis-lab').get_all('Provides-Extra') or []))",
        ], timeout=60)
        try:
            available = {re.sub(r"[-_.]+", "-", item.lower()) for item in json.loads(raw)}
        except (ValueError, TypeError, AttributeError) as exc:
            raise ManagedEnvironmentError("Cannot verify selected TeAL extras.") from exc
        unknown = set(request["teal_extras"]) - available
        if unknown:
            raise ManagedEnvironmentError(f"Selected TeAL source has no extras: {sorted(unknown)!r}.")
    return observed


def _gpu_probe(executable: Path, policy: str | bool) -> dict[str, Any]:
    allowed_accelerators = policy is not False
    script = (
        "import json,importlib.util\n"
        "if importlib.util.find_spec('torch') is None:\n"
        " print(json.dumps({'status':'not_applicable','backend':None,'reason':None}))\n"
        "else:\n"
        " import torch\n"
        " device='cpu'\n"
        " x=torch.tensor([2.,3.],device='cpu'); assert float(x.sum().item()) == 5.\n"
        " if " + str(allowed_accelerators) + " and torch.cuda.is_available(): device='cuda'\n"
        " elif " + str(allowed_accelerators) + " and hasattr(torch.backends,'mps') and torch.backends.mps.is_available(): device='mps'\n"
        " elif " + str(allowed_accelerators) + " and hasattr(torch,'xpu') and torch.xpu.is_available(): device='xpu'\n"
        " if device != 'cpu':\n"
        # If an advertised accelerator cannot perform real computation,
        # abort verification: gpu='auto' must rebuild with CPU Torch.
        "  x=torch.tensor([2.,3.],device=device); assert float(x.sum().item()) == 5.\n"
        " print(json.dumps({'status':'available' if device!='cpu' else 'cpu',"
        "'backend':('rocm' if device=='cuda' and torch.version.hip else device),"
        "'reason':None if device!='cpu' else 'No verified accelerator'}))\n"
    )
    try:
        output = _run_command([str(executable), "-I", "-c", script], timeout=120)
    except ManagedEnvironmentError as exc:
        # This child command does ONLY Torch import and tensor/backend checks.
        # TeAL source and protocol verification and uv pip check occur outside
        # this boundary and must never trigger an automatic CPU fallback.
        raise ManagedAcceleratorError("Torch runtime verification failed.") from exc
    try:
        state = json.loads(output.splitlines()[-1])
    except (ValueError, IndexError) as exc:
        raise ManagedAcceleratorError("Invalid Torch runtime verification result.") from exc
    if (not isinstance(state, dict)
            or state.get("status") not in {"not_applicable", "available", "cpu"}
            or state.get("backend") not in {None, "cpu", "cuda", "mps", "xpu", "rocm"}
            or state.get("reason") is not None
            and not isinstance(state["reason"], str)):
        raise ManagedAcceleratorError("Malformed Torch runtime verification result.")
    if policy is False and state["status"] == "cpu":
        state["reason"] = "CPU-only policy selected"
    if policy is True and state["status"] != "available":
        raise ManagedEnvironmentError(
            "Strict GPU environment requested but no working accelerator was verified."
        )
    return state


def _verify(directory: Path, request: dict[str, Any], uv: str) -> tuple[dict[str, Any], dict[str, Any]]:
    executable = _interpreter(directory)
    observed = _probe(executable, request)
    _run_command([uv, "pip", "check", "--python", str(executable)], timeout=120)
    gpu_state = _gpu_probe(executable, request["gpu"])
    return observed, gpu_state


def _source_requirement(request: dict[str, Any]) -> str:
    extras = request["teal_extras"]
    suffix = "[" + ",".join(extras) + "]" if extras else ""
    return f"text-analysis-lab{suffix} @ git+{_SOURCE}@{request['teal_commit']}"


_FALLBACK_REASONS = {
    "GPU-preferred installation failed; CPU-only retry succeeded",
    "GPU-preferred Torch runtime verification failed; CPU-only retry succeeded",
}
_ACCELERATOR_INSTALL_ERROR = re.compile(
    r"(?i)\b(torch|pytorch|cuda|cudnn|rocm|hip|nvidia|mps|xpu|triton|gpu)\b"
)


def _request_key(request: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(request, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _read_cache_manifest(target: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate a local ready marker without trusting paths or its request."""
    if target.is_symlink() or not re.fullmatch(r"[a-f0-9]{64}", target.name):
        raise ManagedEnvironmentError("Invalid managed installation directory.")
    marker = json.loads((target / "managed.json").read_text(encoding="utf-8"))
    required = {"schema_version", "request", "observed_fingerprint"}
    # Existing R2 cache entries predate fallback_reason. They remain usable
    # after full re-verification; only newly published entries retain a reason.
    if (not isinstance(marker, dict)
            or not required.issubset(marker)
            or set(marker) - required - {"fallback_reason"}):
        raise ManagedEnvironmentError("Invalid managed cache metadata.")
    request = marker["request"]
    if (marker["schema_version"] != _CACHE_SCHEMA
            or not isinstance(request, dict)
            or set(request) != {"python", "teal_commit", "teal_version", "teal_extras", "gpu"}
            or not isinstance(request["python"], str)
            or _PYTHON.fullmatch(request["python"]) is None
            or not isinstance(request["teal_commit"], str)
            or _COMMIT.fullmatch(request["teal_commit"]) is None
            or (request["teal_version"] is not None
                and (not isinstance(request["teal_version"], str) or not request["teal_version"]))
            or not isinstance(request["teal_extras"], list)
            or any(not isinstance(x, str) or _EXTRA.fullmatch(x) is None
                   for x in request["teal_extras"])
            or request["teal_extras"] != sorted(set(request["teal_extras"]))
            or not (type(request["gpu"]) is bool or request["gpu"] == "auto")
            or _request_key(request) != target.name
            or not isinstance(marker["observed_fingerprint"], str)
            or re.fullmatch(r"[a-f0-9]{64}", marker["observed_fingerprint"]) is None
            or marker.get("fallback_reason") is not None
            and (request["gpu"] != "auto"
                 or not isinstance(marker["fallback_reason"], str)
                 or marker["fallback_reason"] not in _FALLBACK_REASONS)):
        raise ManagedEnvironmentError("Invalid managed cache metadata.")
    return request, marker


def _verified_cache(target: Path, request: dict[str, Any], uv: str) -> tuple[dict[str, Any], dict[str, Any]]:
    stored_request, marker = _read_cache_manifest(target)
    if stored_request != request:
        raise ManagedEnvironmentError("Managed cache request does not match.")
    # Preserve CPU-only execution for an already-published CPU fallback.
    effective_request = {**request, "gpu": False} if marker.get("fallback_reason") else request
    observation, gpu_state = _verify(target, effective_request, uv)
    if fingerprint_observation(observation) != marker["observed_fingerprint"]:
        raise ManagedEnvironmentError("Managed environment software inventory drifted.")
    fallback = marker.get("fallback_reason")
    if fallback is not None:
        if gpu_state["status"] != "cpu":
            raise ManagedEnvironmentError("Managed CPU fallback metadata disagrees with runtime.")
        gpu_state = {**gpu_state, "reason": fallback}
    return observation, gpu_state


def find_cached_interpreter(environment_id: str) -> Path | None:
    """Rediscover a previously published installation by its verified E1 ID.

    Never trust the cache marker alone, install packages, or persist local
    executable paths in project history. All R1 source/protocol, uv dependency
    and actual inventory checks are repeated under the request lock.
    """
    if not isinstance(environment_id, str) or re.fullmatch(
        r"env_[a-f0-9]{64}", environment_id,
    ) is None:
        return None
    root = _cache_root()
    if not root.is_dir():
        return None
    first_valid: Path | None = None
    first_failure: Exception | None = None
    failures = 0
    # The request key describes installation preferences. Different keys
    # can legitimately produce the exact same observed software identity.
    # Use lexical request-key order, never filesystem enumeration order.
    for target in sorted(root.iterdir(), key=lambda entry: entry.name):
        if target.is_symlink() or not target.is_dir() or re.fullmatch(
            r"[a-f0-9]{64}", target.name,
        ) is None:
            continue
        marker_path = target / "managed.json"
        try:
            marker = json.loads(marker_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(marker, dict) or (
            marker.get("observed_fingerprint") != environment_id[4:]
        ):
            continue
        try:
            with _request_lock(root / "locks" / (target.name + ".lock")):
                request, _ = _read_cache_manifest(target)
                observed, _ = _verified_cache(target, request, _uv())
                if fingerprint_observation(observed) != environment_id[4:]:
                    raise ManagedEnvironmentError("Managed installed inventory differs from selected identity.")
                executable = _interpreter(target)
                if not executable.is_file() or not os.access(executable, os.X_OK):
                    raise ManagedEnvironmentError("Managed interpreter is missing or not executable.")
                if first_valid is None:
                    first_valid = executable
        except (OSError, ValueError, KeyError, ManagedEnvironmentError) as exc:
            # A separate candidate, even of the same class, may still verify.
            failures += 1
            if first_failure is None:
                first_failure = exc
            continue
    # Choose the first verified cache by deterministic request-key order.
    if first_valid is not None:
        return first_valid
    if failures:
        raise ManagedEnvironmentError(
            "Previously published managed interpreters failed re-verification "
            f"({failures} matching installation(s)); all were left untouched."
        ) from first_failure
    return None


def create(
    registry: Any, *, python: str | None = None, teal: str | None = None,
    teal_extras: list[str] | tuple[str, ...] | None = None,
    gpu: str | bool = "auto",
) -> dict[str, Any]:
    """Build or verify a cached environment and bind it for R1 delegation."""
    request = _normalized_request(
        python=python, teal=teal, teal_extras=teal_extras, gpu=gpu,
    )
    uv = _uv()
    root = _cache_root()
    # Request hashes select a local candidate, never a portable environment ID.
    request_key = _request_key(request)
    target = root / request_key
    with _request_lock(root / "locks" / (request_key + ".lock")):
        reused = False
        verified: tuple[dict[str, Any], dict[str, Any]] | None = None
        if target.is_dir() and (target / "managed.json").exists():
            try:
                verified = _verified_cache(target, request, uv)
                reused = True
            except (ManagedEnvironmentError, OSError, ValueError, KeyError) as exc:
                # A published environment might still have running children.
                # Never remove or rebuild it in place on a cache mismatch.
                raise ManagedEnvironmentError(
                    "The existing managed interpreter is no longer verified; "
                    "it was left untouched to protect running operations. "
                    "Use a different request or repair this cache when idle."
                ) from exc
        if verified is None:
            # Virtual environments are not relocatable: installed console-script
            # shebangs may embed the interpreter's absolute path. Construct at
            # the final cache path, but do not publish the ready marker until
            # every verification passes. The lock prevents a concurrent reader.
            if target.exists():
                # No readiness marker: interrupted installation under a
                # previously released request lock is safe to clean up.
                if target.is_symlink() or not target.is_dir():
                    raise ManagedEnvironmentError("Managed cache target is not a directory.")
                shutil.rmtree(target)
            target.mkdir(parents=True)
            try:
                _run_command([uv, "venv", str(target), "--python", request["python"]])
                executable = _interpreter(target)
                args = [uv, "pip", "install", "--python", str(executable)]
                args += ["--torch-backend", "cpu" if gpu is False else "auto"]
                args.append(_source_requirement(request))
                if gpu is True and not _TORCH_EXTRAS.intersection(request["teal_extras"]):
                    args.append("torch")
                fallback_reason = None
                stage = "install"
                try:
                    _run_command(args)
                    stage = "verify"
                    verified = _verify(target, request, uv)
                except ManagedEnvironmentError as primary_error:
                    # Only recognizable accelerator-related uv install errors
                    # may be retried. AFTER installation only an actual Torch
                    # import/device/tensor failure can trigger CPU rebuilding:
                    # missing TeAL source, mismatched R1 protocol, uv pip check
                    # and other general verification problems remain fatal.
                    if (gpu != "auto"
                            or not _TORCH_EXTRAS.intersection(request["teal_extras"])
                            or not (
                                (stage == "install"
                                 and _ACCELERATOR_INSTALL_ERROR.search(str(primary_error)))
                                or isinstance(primary_error, ManagedAcceleratorError)
                            )):
                        raise
                    shutil.rmtree(target)
                    target.mkdir()
                    _run_command([uv, "venv", str(target), "--python", request["python"]])
                    executable = _interpreter(target)
                    cpu_args = [uv, "pip", "install", "--python", str(executable),
                                "--torch-backend", "cpu", _source_requirement(request)]
                    try:
                        _run_command(cpu_args)
                        # Keep gpu="auto" in the request identity while
                        # enforcing CPU-only runtime verification.
                        verified = _verify(target, {**request, "gpu": False}, uv)
                    except ManagedEnvironmentError as cpu_error:
                        raise ManagedEnvironmentError(
                            "GPU-preferred setup and CPU fallback both failed; "
                            f"CPU error: {cpu_error}"
                        ) from primary_error
                    fallback_reason = (
                        "GPU-preferred Torch runtime verification failed; CPU-only retry succeeded"
                        if stage == "verify" else
                        "GPU-preferred installation failed; CPU-only retry succeeded"
                    )
                if fallback_reason is not None:
                    observed, gpu_state = verified
                    if gpu_state["status"] != "cpu":
                        raise ManagedEnvironmentError(
                            "CPU fallback did not verify a working CPU Torch runtime."
                        )
                    verified = (observed, {**gpu_state, "reason": fallback_reason})
                temp_marker = target / "managed.json.pending"
                temp_marker.write_text(
                    json.dumps({
                        "schema_version": _CACHE_SCHEMA, "request": request,
                        "observed_fingerprint": fingerprint_observation(verified[0]),
                        "fallback_reason": fallback_reason,
                    }, sort_keys=True), encoding="utf-8",
                )
                temp_marker.replace(target / "managed.json")
            except BaseException:
                shutil.rmtree(target, ignore_errors=True)
                raise
        assert verified is not None
        observed, gpu_state = verified
        environment_id = register_observed(registry._catalog, observed)
        registry.bind_interpreter(environment_id, _interpreter(target))
        return {
            "environment_id": environment_id,
            "python": observed["python"]["version"],
            "teal_version": observed["teal"]["version"],
            "teal_source": {"vcs": "git", "commit": request["teal_commit"]},
            "teal_extras": request["teal_extras"],
            "verification_level": "observed_inventory_and_selected_source",
            "readiness": "verified_local",
            "gpu": gpu_state,
            "reused": reused,
            "portability": "observed_unlocked; universal lock not verified",
        }
