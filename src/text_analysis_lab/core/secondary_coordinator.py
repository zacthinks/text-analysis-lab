"""R1 single-operation, data-only secondary Python coordinator.

This is deliberately not a general RPC endpoint. Only the official TextLength
translator, its JSON scientific state, and narrow execution settings cross the
interpreter boundary. Never import a callable named by a request.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
import os
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping
from uuid import uuid4

from text_analysis_lab.core.environments import (
    EnvironmentRegistryError,
    fingerprint_observation,
    normalize_environment,
    normalize_observed,
    observe_environment,
)
from text_analysis_lab.core.errors import OperatorError
from text_analysis_lab.core.child_compatibility import (
    EXECUTION_CONTRACT, ChildCompatibilityError, check_contract, verify_persistence,
)

if TYPE_CHECKING:
    from text_analysis_lab.core.project import Project

PROTOCOL_VERSION = 3
TRANSLATOR_TYPE = "TextLength"
TRANSLATOR_MODULE = "text_analysis_lab.translators.text_length"


class SecondaryCoordinatorError(OperatorError):
    """Pilot coordinator rejected a request or could not verify the child."""


class SecondaryOperationError(SecondaryCoordinatorError):
    """The child failed, or exited with an uncertain persisted operation outcome."""

    def __init__(
        self, message: str, *, request_id: str, operation_id: str | None = None
    ) -> None:
        self.request_id = request_id
        self.operation_id = operation_id
        super().__init__(message)


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _read_json(raw: str) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise SecondaryCoordinatorError("Invalid secondary coordinator JSON.") from exc
    if not isinstance(value, dict):
        raise SecondaryCoordinatorError("Secondary coordinator message must be a JSON object.")
    return value


def _keys(message: Mapping[str, Any], expected: set[str]) -> None:
    if set(message) != expected:
        raise SecondaryCoordinatorError(
            f"Unexpected secondary protocol keys: {sorted(set(message) ^ expected)}."
        )


def _version(message: Mapping[str, Any]) -> None:
    if type(message.get("protocol_version")) is not int or message["protocol_version"] != PROTOCOL_VERSION:
        raise SecondaryCoordinatorError(
            f"Incompatible secondary protocol version {message.get('protocol_version')!r}; "
            f"expected {PROTOCOL_VERSION}."
        )


def _pilot_code_digest() -> str:
    """Report implementation evidence for diagnostics and historical adapters."""
    digest = hashlib.sha256()
    for name in (
        "text_analysis_lab.core.secondary_coordinator",
        "text_analysis_lab.core.catalog",
        "text_analysis_lab.core.environments",
        "text_analysis_lab.core.environment_metadata",
        "text_analysis_lab.core.project",
        "text_analysis_lab.core.translate",
        "text_analysis_lab.translators.text_length",
    ):
        module = importlib.import_module(name)
        source = getattr(module, "__file__", None)
        if not source or not str(source).endswith(".py"):
            raise SecondaryCoordinatorError(
                f"Cannot verify source of secondary protocol module {name}."
            )
        digest.update(name.encode("utf-8"))
        digest.update(hashlib.sha256(Path(source).read_bytes()).digest())
    return digest.hexdigest()


def _probe_payload() -> dict[str, Any]:
    observation = normalize_environment(observe_environment())
    return {
        "protocol_version": PROTOCOL_VERSION,
        "kind": "probe",
        "environment_id": "env_" + fingerprint_observation(observation),
        "observation": observation,
        "pilot_code_sha256": _pilot_code_digest(),
        "execution_contract": dict(EXECUTION_CONTRACT),
        "teal_version": metadata.version("text-analysis-lab"),
        "observation_schema_version": observation["schema_version"],
        "python_version": list(sys.version_info[:3]),
    }


def _check_probe(
    project: Project, selected: str, payload: dict[str, Any], *, operation: str = "translate",
) -> bool:
    expected = {
            "protocol_version", "kind", "environment_id", "observation",
            "pilot_code_sha256", "teal_version",
            "observation_schema_version", "python_version",
    }
    if "execution_contract" in payload:
        expected.add("execution_contract")
    _keys(payload, expected)
    _version(payload)
    if payload["kind"] != "probe":
        raise SecondaryCoordinatorError("Child returned an unexpected probe response.")

    actual = project.environments.verify_observed_executor(
        selected, payload["observation"], payload["environment_id"],
    )
    target = project.environments.get(selected)["observation"]

    if (payload["teal_version"] != actual["teal"]["version"]
            or payload["teal_version"] != target["teal"]["version"]):
        raise SecondaryCoordinatorError(
            "TeAL distribution version disagrees with the selected installed inventory."
        )
    if (payload["observation_schema_version"] != actual["schema_version"]
            or target["schema_version"] != actual["schema_version"]):
        raise SecondaryCoordinatorError("Incompatible environment observation schema.")
    py = payload["python_version"]
    if (
        not isinstance(py, list) or len(py) != 3
        or any(type(v) is not int for v in py)
        or (py[0], py[1]) < (3, 11)
        or ".".join(map(str, py)) != actual["python"]["version"]
    ):
        raise SecondaryCoordinatorError("Secondary interpreter has incompatible Python version.")
    try:
        return check_contract(payload, actual, operation=operation)
    except ChildCompatibilityError as exc:
        raise SecondaryCoordinatorError(str(exc)) from exc



def _interpreter_context(executable: Path, isolated: bool) -> tuple[list[str], dict[str, str] | None]:
    # Use the same isolation and import context for protocol, independent
    # metadata observation and actual execution. Explicit manual bindings
    # retain their existing non-isolated execution behavior unless requested.
    cache_root = executable.parent.parent
    isolated = isolated or any(
        (cache_root / marker).is_file()
        for marker in ("managed.json", "external.json", "portable.json")
    )
    args = [str(executable)]
    if isolated:
        args.append("-I")
    env = (
        {k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}}
        if isolated else None
    )
    return args, env


def _run(
    executable: Path,
    action: str,
    data: Mapping[str, Any] | None = None,
    *,
    timeout: float | None = None,
    isolated: bool = False,
) -> tuple[int, dict[str, Any] | None, str]:
    args, env = _interpreter_context(executable, isolated)
    args.extend(["-m", "text_analysis_lab.core.secondary_coordinator", action])
    try:
        result = subprocess.run(
            args, input=None if data is None else _json(data), text=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout,
            env=env,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SecondaryCoordinatorError(
            f"Unable to launch or complete secondary coordinator {action}: {exc}"
        ) from exc
    if not result.stdout.strip():
        return result.returncode, None, result.stderr[-2000:]
    try:
        return result.returncode, _read_json(result.stdout.strip()), result.stderr[-2000:]
    except SecondaryCoordinatorError:
        return result.returncode, None, result.stderr[-2000:]


def _verify_legacy_installed_metadata(
    project: Project, selected: str, executable: Path,
    payload: dict[str, Any], *, isolated: bool,
) -> None:
    """Independently check raw metadata with the parent's strict observer.

    The legacy protocol projection can omit malformed direct-origin evidence.
    Do not authorize a legacy writer from its self-reported observation alone.
    Execute the shared stdlib script, not an import of the child's old parser.
    The -c wrapper preserves the non-isolated cwd/PYTHONPATH context of -m
    rather than adding the parent's source directory to the child's sys.path.
    """
    args, env = _interpreter_context(executable, isolated)
    args.extend([
        "-c", "import runpy, sys; runpy.run_path(sys.argv[1], run_name='__main__')",
        str(Path(__file__).with_name("environment_metadata.py").resolve()),
    ])
    try:
        result = subprocess.run(
            args, capture_output=True, text=True, timeout=60, env=env, check=False,
        )
    except (OSError, subprocess.TimeoutExpired, UnicodeError) as exc:
        raise SecondaryCoordinatorError(
            "Unable to independently verify historical child installed metadata."
        ) from exc
    if result.returncode != 0:
        raise SecondaryCoordinatorError(
            "Historical child installed metadata verification failed "
            f"(exit={result.returncode}): {result.stderr[-2000:]}"
        )
    try:
        strict = project.environments.verify_observed_executor(
            selected, _read_json(result.stdout.strip()), payload["environment_id"],
        )
        legacy = normalize_observed(payload["observation"])
    except (EnvironmentRegistryError, SecondaryCoordinatorError) as exc:
        raise SecondaryCoordinatorError(
            f"Historical child installed metadata verification failed: {exc}"
        ) from exc
    if strict != legacy:
        raise SecondaryCoordinatorError(
            "Historical child strict installed metadata disagrees with its protocol observation."
        )


def _verified_executable(
    project: Project, selected: str, *, isolated: bool = False,
    resume: bool = False, probe_evidence: dict[str, Any] | None = None,
    operation: str = "translate", operation_id: str | None = None,
) -> Path:
    executable = project.environments.bound_interpreter(selected)
    exit_code, payload, stderr = _run(
        executable, "--probe", timeout=60, isolated=isolated,
    )
    if exit_code != 0 or payload is None:
        raise SecondaryCoordinatorError(
            f"Bound Python interpreter could not import or probe compatible TeAL "
            f"(exit={exit_code}): {stderr}"
        )
    legacy = _check_probe(project, selected, payload, operation="resume" if resume else operation)
    if legacy:
        _verify_legacy_installed_metadata(project, selected, executable, payload, isolated=isolated)
    try:
        verify_persistence(project, selected, legacy=legacy, resume=resume, operation_id=operation_id)
    except ChildCompatibilityError as exc:
        raise SecondaryCoordinatorError(str(exc)) from exc
    if probe_evidence is not None:
        probe_evidence.update(payload)
    return executable


def _execution_settings(
    *,
    workers: int, batch_size: int | None, max_outstanding_units: int | None,
    memo: str | None, alias: Any, overwrite: bool, batch_by: str | None,
    freeze_device: bool, params: Mapping[str, Any],
) -> dict[str, Any]:
    if type(workers) is not int or workers < 1:
        raise SecondaryCoordinatorError("Pilot requires workers >=1.")
    for name, value in (
        ("batch_size", batch_size),
        ("max_outstanding_units", max_outstanding_units),
    ):
        if value is not None and (type(value) is not int or value < 1):
            raise SecondaryCoordinatorError(f"Pilot requires positive {name}.")
    if batch_by is not None or freeze_device or params:
        raise SecondaryCoordinatorError(
            "Secondary TextLength pilot does not support batch_by, "
            "freeze_device, or translator execution parameters."
        )
    if memo is not None and not isinstance(memo, str):
        raise SecondaryCoordinatorError("Pilot memo must be a string or None.")
    if type(overwrite) is not bool:
        raise SecondaryCoordinatorError("Pilot overwrite must be a bool.")
    # TextLength has a single output. Preserve the existing public alias
    # contract rather than accepting mapping forms its local engine rejects.
    if alias is not None and (not isinstance(alias, str) or not alias):
        raise SecondaryCoordinatorError(
            "Secondary TextLength pilot requires a nonempty string alias."
        )
    return {
        "workers": workers, "batch_size": batch_size,
        "max_outstanding_units": max_outstanding_units, "memo": memo,
        "alias": alias, "overwrite": overwrite,
    }


def _source_id(project: Project, sources: Any) -> str:
    from text_analysis_lab.core.artifact_base import BaseArtifact

    if isinstance(sources, Mapping):
        if set(sources) != {"source"}:
            raise SecondaryCoordinatorError("Pilot requires one source labeled 'source'.")
        source = sources["source"]
    elif isinstance(sources, (list, tuple)):
        raise SecondaryCoordinatorError("Pilot requires a single artifact, not a sequence.")
    elif isinstance(sources, (BaseArtifact, str)):
        source = sources
    else:
        raise SecondaryCoordinatorError("Pilot requires one TeAL artifact or artifact ID.")
    return project.resolve_artifact_id(source)


def _validate_translator(translator: Any) -> dict[str, Any]:
    from text_analysis_lab.translators.text_length import TextLength

    if type(translator) is not TextLength or translator.operator_id is not None:
        raise SecondaryCoordinatorError(
            "Secondary pilot supports only a new built-in TextLength translator; "
            "custom, frozen, and other translators require local execution."
        )
    state = translator.to_json_state()
    if not isinstance(state, dict):
        raise SecondaryCoordinatorError("TextLength state must be a JSON object.")
    try:
        encoded = _json(state)
        rebuilt = TextLength.from_json_state(json.loads(encoded))
        if rebuilt.to_json_state() != state:
            raise SecondaryCoordinatorError("TextLength state did not round-trip.")
    except (ValueError, TypeError, KeyError) as exc:
        raise SecondaryCoordinatorError("Invalid TextLength scientific configuration.") from exc
    return state


def _validate_request(message: dict[str, Any]) -> None:
    _keys(message, {
        "protocol_version", "kind", "request_id", "project_path",
        "environment_id", "translator", "scientific_state", "source_ids",
        "settings", "operation_id",
    })
    _version(message)
    if message["kind"] not in ("translate", "resume"):
        raise SecondaryCoordinatorError("Unsupported secondary operation kind.")
    if message["translator"] != TRANSLATOR_TYPE:
        raise SecondaryCoordinatorError("Only built-in TextLength is supported.")
    if not isinstance(message["request_id"], str) or not message["request_id"]:
        raise SecondaryCoordinatorError("Missing secondary request identifier.")
    if not isinstance(message["project_path"], str) or not message["project_path"]:
        raise SecondaryCoordinatorError("Missing TeAL project path.")
    if not isinstance(message["environment_id"], str) or not message["environment_id"]:
        raise SecondaryCoordinatorError("Missing selected environment ID.")
    if message["kind"] == "translate":
        if message["operation_id"] is not None:
            raise SecondaryCoordinatorError("New translation cannot specify an operation ID.")
        if not isinstance(message["scientific_state"], dict):
            raise SecondaryCoordinatorError("Missing TextLength state.")
        if not isinstance(message["source_ids"], dict) or (
            set(message["source_ids"]) != {"source"}
            or not isinstance(message["source_ids"]["source"], str)
        ):
            raise SecondaryCoordinatorError("Pilot requires one source artifact ID.")
        if not isinstance(message["settings"], dict):
            raise SecondaryCoordinatorError("Missing translation settings.")
        _keys(message["settings"], {
            "workers", "batch_size", "max_outstanding_units",
            "memo", "alias", "overwrite",
        })
        _execution_settings(
            **message["settings"], batch_by=None, freeze_device=False, params={}
        )
    else:
        if (
            not isinstance(message["operation_id"], str)
            or not message["operation_id"]
            or message["settings"] is not None
            or message["scientific_state"] is not None
            or message["source_ids"] is not None
        ):
            raise SecondaryCoordinatorError("Invalid secondary resume request.")


def _refresh_parent(project: Project) -> None:
    # A separate Python process has committed new catalog rows and data files.
    # Reset connections/views before resolving any output artifact on this Project.
    project.query.clear_cache()
    project.catalog.close()


def _legacy_resume_provenance(
    project: Project, operation: Mapping[str, Any], selected: str,
) -> bool:
    """Recognize historical attribution, never equate NULL with a verified ID."""
    if (
        operation["environment_id"] is not None
        or operation["platform_id"] is not None
        or operation["coordinator_request_id"] is not None
    ):
        return False
    # A historical operation can have no attempts, or verified attempts from
    # an earlier recovery. Unknown modern attempts never qualify.
    return all(
        project.environments.equivalent_executor_identities(
            attempt["environment_id"], selected,
        )
        for attempt in project.catalog.list_execution_attempts(operation["operation_id"])
    )


def _verify_completed_attempt(
    project: Project, operation: Mapping[str, Any], selected: str,
    request_id: str, environment_id: str, platform_id: str,
    *, legacy_resume: bool = False,
) -> None:
    opid = operation["operation_id"]
    attempts = project.catalog.list_execution_attempts(opid)
    if not attempts or attempts[-1]["outcome"] != "complete":
        raise SecondaryCoordinatorError("Missing completed child execution attempt.")
    attempt = attempts[-1]
    correlated = project.catalog.operation_for_attempt_request(request_id)
    if (
        attempt["operation_id"] != opid
        or attempt["coordinator_request_id"] != request_id
        or correlated is None or correlated["operation_id"] != opid
    ):
        raise SecondaryCoordinatorError("Child execution attempt request correlation mismatch.")
    if (
        attempt["environment_id"] != environment_id
        or attempt["platform_id"] != platform_id
        or not project.environments.equivalent_executor_identities(selected, environment_id)
        or not isinstance(platform_id, str)
        or project.platforms.get(platform_id) is None
    ):
        raise SecondaryCoordinatorError("Child execution attempt provenance mismatch.")
    if legacy_resume:
        if not _legacy_resume_provenance(project, operation, selected):
            raise SecondaryCoordinatorError("Historical operation provenance changed during resume.")
    elif not project.environments.equivalent_executor_identities(
        selected, operation["environment_id"],
    ):
        raise SecondaryCoordinatorError(
            "Executed operation has incorrect environment provenance."
        )


def _return_artifacts(
    project: Project, selected: str, response: dict[str, Any],
    request_id: str, *, expected_operation_id: str | None = None,
    requested_alias: str | None = None, overwrite: bool = False,
    legacy_resume: bool = False,
) -> Mapping[str, Any]:
    _keys(response, {
        "protocol_version", "kind", "request_id", "status", "operation_id",
        "output_artifact_ids", "environment_id", "platform_id", "result_kind",
    })
    _version(response)
    if response["kind"] != "result" or response["request_id"] != request_id:
        raise SecondaryCoordinatorError("Mismatched secondary response.")
    if (
        response["status"] != "complete"
        or not isinstance(response["environment_id"], str)
        or not project.environments.equivalent_executor_identities(
            selected, response["environment_id"],
        )
    ):
        raise SecondaryCoordinatorError("Secondary returned incompatible status or environment.")
    result_kind = response["result_kind"]
    if result_kind not in {"executed", "reused"}:
        raise SecondaryCoordinatorError("Invalid secondary result kind.")
    opid = response["operation_id"]
    if not isinstance(opid, str) or not opid:
        raise SecondaryCoordinatorError("Secondary response omitted operation ID.")
    if expected_operation_id is not None and opid != expected_operation_id:
        raise SecondaryCoordinatorError("Secondary resumed the wrong operation.")

    operation = project.catalog.get_operation(opid)
    if operation["status"] != "complete":
        raise SecondaryCoordinatorError("Secondary result references an incomplete operation.")
    if result_kind == "executed":
        _verify_completed_attempt(
            project, operation, selected, request_id,
            response["environment_id"], response["platform_id"],
            legacy_resume=legacy_resume and expected_operation_id is not None,
        )
        if expected_operation_id is None and operation["coordinator_request_id"] != request_id:
            raise SecondaryCoordinatorError("Secondary operation request correlation mismatch.")
    else:
        if response["platform_id"] != operation["platform_id"]:
            raise SecondaryCoordinatorError("Reused alias lost its original platform provenance.")
        # Alias reuse legitimately returns an earlier artifact: there is *no*
        # operation belonging to this request, and its historical executor need
        # not be B. Check the actual alias and durable output edges instead.
        if (
            expected_operation_id is not None or not requested_alias or overwrite
            or project.catalog.operation_for_coordinator_request(request_id) is not None
        ):
            raise SecondaryCoordinatorError("Invalid secondary alias-reuse claim.")

    outputs = response["output_artifact_ids"]
    if not isinstance(outputs, dict) or not outputs or not all(
        isinstance(label, str) and label and isinstance(aid, str) and aid
        for label, aid in outputs.items()
    ):
        raise SecondaryCoordinatorError("Invalid secondary artifact IDs.")
    recorded = {
        row["output_label"]: row["artifact_id"]
        for row in project.catalog.operation_outputs(opid)
    }
    if result_kind == "executed":
        if outputs != recorded:
            raise SecondaryCoordinatorError("Returned output artifact IDs disagree with catalog.")
    else:
        # Idempotence can reuse any completed aliased artifact, including one
        # whose original producer labeled it differently from TextLength's
        # "output". Validate its durable producer edge and alias independently.
        if (
            set(outputs) != {"output"}
            or outputs["output"] not in recorded.values()
            or project.resolve_artifact_id(requested_alias) != outputs["output"]
        ):
            raise SecondaryCoordinatorError(
                "Secondary alias reuse does not match an existing aliased artifact."
            )
    return {label: project.get_artifact(aid) for label, aid in outputs.items()}

def _delegate(
    project: Project, selected: str, message: dict[str, Any],
    *, expected_operation_id: str | None = None, legacy_resume: bool = False,
) -> Mapping[str, Any]:
    _validate_request(message)
    executable = _verified_executable(
        project, selected, resume=message["kind"] == "resume",
        operation_id=expected_operation_id,
    )
    request_id = message["request_id"]
    try:
        exit_code, response, stderr = _run(executable, "--run", message)
    except SecondaryCoordinatorError as exc:
        _refresh_parent(project)
        operation = (
            project.catalog.operation_for_coordinator_request(request_id)
            or project.catalog.operation_for_attempt_request(request_id)
        )
        if operation is not None:
            project.catalog.mark_execution_attempt_uncertain(
                operation["operation_id"], request_id=request_id,
            )
        raise SecondaryOperationError(
            "Secondary coordinator outcome is uncertain; do not automatically retry. "
            f"Request {request_id}; operation "
            f"{None if operation is None else operation['operation_id']}. {exc}",
            request_id=request_id,
            operation_id=None if operation is None else operation["operation_id"],
        ) from exc
    _refresh_parent(project)
    tracked = (
        project.catalog.operation_for_coordinator_request(request_id)
        or project.catalog.operation_for_attempt_request(request_id)
    )
    if exit_code != 0 or response is None or response.get("status") != "complete":
        operation_id = (
            response.get("operation_id") if response is not None else None
        ) or (
            tracked["operation_id"] if tracked is not None else expected_operation_id
        )
        reason = response.get("error") if isinstance(response, dict) else None
        phase = response.get("phase") if isinstance(response, dict) else None
        if operation_id is not None:
            project.catalog.mark_execution_attempt_uncertain(
                operation_id, request_id=request_id,
            )
        raise SecondaryOperationError(
            f"Secondary {message['kind']} failed "
            f"({phase or 'uncertain'}, exit={exit_code}, request={request_id}, "
            f"operation={operation_id}): {reason or stderr or 'no response'}. "
            "Do not automatically retry an uncertain outcome.",
            request_id=request_id,
            operation_id=operation_id,
        )
    settings = message["settings"] if message["kind"] == "translate" else None
    return _return_artifacts(
        project, selected, response, request_id,
        expected_operation_id=expected_operation_id,
        legacy_resume=legacy_resume,
        requested_alias=None if settings is None else settings["alias"],
        overwrite=False if settings is None else settings["overwrite"],
    )


def delegate_translate(
    project: Project,
    selected: str,
    translator: Any,
    sources: Any,
    *,
    workers: int, batch_size: int | None, batch_by: str | None,
    max_outstanding_units: int | None, memo: str | None,
    alias: Any, overwrite: bool, freeze_device: bool,
    params: Mapping[str, Any],
) -> Mapping[str, Any]:
    # Reject unsupported translator/settings before probing a subprocess or
    # creating an operation. Resolve only existing source IDs in the parent.
    state = _validate_translator(translator)
    settings = _execution_settings(
        workers=workers, batch_size=batch_size, batch_by=batch_by,
        max_outstanding_units=max_outstanding_units, memo=memo,
        alias=alias, overwrite=overwrite, freeze_device=freeze_device,
        params=params,
    )
    source_id = _source_id(project, sources)
    message = {
        "protocol_version": PROTOCOL_VERSION,
        "kind": "translate", "request_id": uuid4().hex,
        "project_path": str(project.path.resolve()),
        "environment_id": selected, "translator": TRANSLATOR_TYPE,
        "scientific_state": state, "source_ids": {"source": source_id},
        "settings": settings, "operation_id": None,
    }
    return _delegate(project, selected, message)


def delegate_resume(
    project: Project, selected: str, operation_id: str,
) -> Mapping[str, Any]:
    row = project.catalog.get_operation(operation_id)
    if row["operation_type"] != "translate":
        raise SecondaryCoordinatorError("Pilot remote resume supports TextLength translation only.")
    path = project.storage.operation_descriptor_path(operation_id)
    if not path.is_file():
        raise SecondaryCoordinatorError("Remote resume requires an existing operation descriptor.")
    descriptor = _read_json(path.read_text(encoding="utf-8"))
    if descriptor.get("translator_class") != {
        "module": TRANSLATOR_MODULE, "qualname": TRANSLATOR_TYPE
    }:
        origin = (
            "its recorded execution environment"
            if row["environment_id"] is not None
            else "the Project's active default environment"
        )
        raise SecondaryCoordinatorError(
            f"Operation {operation_id!r} requires {origin} {selected!r}. "
            "Cross-interpreter resume is not yet supported for this translator; "
            "reopen the project under the selected environment."
        )
    message = {
        "protocol_version": PROTOCOL_VERSION,
        "kind": "resume", "request_id": uuid4().hex,
        "project_path": str(project.path.resolve()),
        "environment_id": selected, "translator": TRANSLATOR_TYPE,
        "scientific_state": None, "source_ids": None,
        "settings": None, "operation_id": operation_id,
    }
    legacy_resume = _legacy_resume_provenance(project, row, selected)
    if row["environment_id"] is None and not legacy_resume:
        raise SecondaryCoordinatorError(
            "Cannot resume a checkpoint with unknown execution environment identity."
        )
    return _delegate(
        project, selected, message, expected_operation_id=operation_id,
        legacy_resume=legacy_resume,
    )


def _child_run(message: dict[str, Any]) -> dict[str, Any]:
    _validate_request(message)
    from text_analysis_lab.core.project import Project
    from text_analysis_lab.translators.text_length import TextLength

    with Project.open(message["project_path"]) as project:
        selected = message["environment_id"]
        observed = normalize_environment(observe_environment())
        project.environments.verify_observed_executor(
            selected, observed, "env_" + fingerprint_observation(observed),
        )
        if not project.environments.is_current_interpreter(selected):
            raise EnvironmentRegistryError(
                "Child's verified opening environment does not match requested environment."
            )
        legacy_resume = False
        if message["kind"] == "resume":
            opid = message["operation_id"]
            op = project.catalog.get_operation(opid)
            descriptor = _read_json(
                project.storage.operation_descriptor_path(opid).read_text(encoding="utf-8")
            )
            if (op["environment_id"] is not None
                    and not project.environments.equivalent_executor_identities(
                        selected, op["environment_id"],
                    ) or op["operation_type"] != "translate"
                    or descriptor.get("translator_class") != {
                "module": TRANSLATOR_MODULE, "qualname": TRANSLATOR_TYPE
            }):
                raise SecondaryCoordinatorError(
                    "Only TextLength operations under the selected software environment can resume."
                )
            legacy_resume = _legacy_resume_provenance(project, op, selected)
            if op["environment_id"] is None and not legacy_resume:
                raise SecondaryCoordinatorError(
                    "Cannot resume a checkpoint with unknown execution environment identity."
                )
            outputs = project.resume_operation(
                opid, _coordinator_request_id=message["request_id"],
            )
        else:
            state = message["scientific_state"]
            translator = TextLength.from_json_state(state)
            if translator.to_json_state() != state:
                raise SecondaryCoordinatorError("TextLength scientific state round-trip mismatch.")
            # This is the only operation owner. The parent has not allocated IDs.
            outputs = project.translate(
                translator,
                project.get_artifact(message["source_ids"]["source"]),
                environment=project.environments.opening_id,
                **message["settings"],
                _coordinator_request_id=message["request_id"],
            )
            opid = next(iter(outputs.values())).descriptor["operation_id"]
        operation = project.catalog.get_operation(opid)
        result_kind = "executed"
        if message["kind"] == "translate" and (
            operation["coordinator_request_id"] != message["request_id"]
        ):
            # The normal TeAL engine can return an existing alias without
            # allocating a new operation. Accept that *only* when its durable
            # alias matches the returned artifact and overwrite was disabled.
            alias = message["settings"]["alias"]
            if (
                not isinstance(alias, str) or message["settings"]["overwrite"]
                or set(outputs) != {"output"}
                or project.resolve_artifact_id(alias) != outputs["output"].artifact_id
                or project.catalog.operation_for_coordinator_request(message["request_id"])
                is not None
            ):
                raise SecondaryCoordinatorError(
                    "Child returned an operation without matching request correlation."
                )
            result_kind = "reused"
        if operation["status"] != "complete":
            raise SecondaryCoordinatorError("Child operation did not complete.")
        output_ids = {k: v.artifact_id for k, v in outputs.items()}
        if result_kind == "executed":
            _verify_completed_attempt(
                project, operation, selected, message["request_id"],
                project.environments.opening_id, project.platforms.opening_id,
                legacy_resume=legacy_resume,
            )
            recorded = {
                row["output_label"]: row["artifact_id"]
                for row in project.catalog.operation_outputs(opid)
            }
            if not output_ids or output_ids != recorded:
                raise SecondaryCoordinatorError("Child output artifact IDs disagree with catalog.")
        return {
            "protocol_version": PROTOCOL_VERSION, "kind": "result",
            "request_id": message["request_id"], "status": "complete",
            "operation_id": opid, "environment_id": project.environments.opening_id,
            "platform_id": (
                project.platforms.opening_id if result_kind == "executed"
                else operation["platform_id"]
            ),
            "result_kind": result_kind,
            "output_artifact_ids": output_ids,
        }


def main() -> int:
    action = sys.argv[1] if len(sys.argv) == 2 else ""
    try:
        if action == "--probe":
            with contextlib.redirect_stdout(sys.stderr):
                payload = _probe_payload()
        elif action == "--run":
            message = _read_json(sys.stdin.read())
            try:
                with contextlib.redirect_stdout(sys.stderr):
                    payload = _child_run(message)
            except Exception as exc:
                with contextlib.redirect_stdout(sys.stderr):
                    request_id = message.get("request_id")
                    operation_id = None
                    if isinstance(message.get("project_path"), str):
                        # Reopen only to inspect correlated failure history.
                        try:
                            from text_analysis_lab.core.project import Project
                            with Project.open(message["project_path"]) as project:
                                if message.get("kind") == "resume":
                                    operation_id = message.get("operation_id")
                                elif isinstance(request_id, str):
                                    row = project.catalog.operation_for_coordinator_request(request_id)
                                    operation_id = None if row is None else row["operation_id"]
                        except Exception:
                            pass
                payload = {
                    "protocol_version": PROTOCOL_VERSION, "kind": "error",
                    "request_id": request_id, "status": "error",
                    "phase": "after_registration" if operation_id else "pre_execution",
                    "operation_id": operation_id,
                    "error": f"{type(exc).__name__}: {exc}",
                }
                print(_json(payload))
                return 1
        else:
            raise SecondaryCoordinatorError("Unsupported coordinator command.")
        print(_json(payload))
        return 0
    except Exception as exc:
        print(f"Secondary coordinator startup error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
