"""R2b portable software-lock identity, source safety, and local conformance tests.

Synthetic locks exercise resolver-format validation, not cross-OS installations.
The real uv integration still requires separate CI acceptance.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re

import pytest

from text_analysis_lab.core import portable_locks as locks
from text_analysis_lab.core.environments import (
    EnvironmentRegistryError, fingerprint_observation, normalize_environment,
)

COMMIT = "a" * 40
SOURCE = "https://github.com/zacthinks/text-analysis-lab.git"


def _lock(*, commit=COMMIT, extras=(), python="3.11.15"):
    return {
        "version": 1, "revision": 3, "requires-python": "==" + python,
        "package": [
            {
                "name": "teal-portable-contract", "version": "0.0.0",
                "source": {"virtual": "."},
                "dependencies": [{"name": "text-analysis-lab"}],
                "metadata": {"requires-dist": [{
                    "name": "text-analysis-lab", "extras": list(extras),
                    "git": SOURCE + "?rev=" + commit,
                }]},
            },
            {
                "name": "text-analysis-lab", "version": "0.12.2",
                "source": {"git": SOURCE + "?rev=" + commit + "#" + commit},
                "metadata": {"provides-extras": ["parallel"]},
            },
        ],
    }


def _spec(**kwargs):
    lock = _lock(**kwargs)
    manifest = locks.validate_manifest(
        {"schema": 1, "uv_lock": lock},
        python=kwargs.get("python", "3.11.15"),
        commit=kwargs.get("commit", COMMIT),
        extras=list(kwargs.get("extras", ())), teal_version="0.12.2",
    )
    spec = {
        "schema_version": 2, "kind": "portable_locked",
        "python": {"implementation": "cpython", "version": kwargs.get("python", "3.11.15")},
        "teal": {"version": "0.12.2", "source": {"vcs": "git", "commit": kwargs.get("commit", COMMIT)}},
        "extras": list(kwargs.get("extras", ())),
        "lock": {"kind": locks.LOCK_KIND, "manifest": manifest,
                 "sha256": hashlib.sha256(json.dumps(
                     manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()},
    }
    return normalize_environment(spec)


class _Registry:
    def __init__(self):
        self.data = {}

    def register_portable_specification(self, spec):
        spec = normalize_environment(spec)
        key = "env_" + fingerprint_observation(spec)
        self.data[key] = spec
        return key

    def get(self, key):
        return {"observation": self.data[key]}


def test_lock_identity_ignores_package_order_but_not_semantics():
    first = _spec()
    rearranged = copy.deepcopy(first)
    rearranged["lock"]["manifest"]["uv_lock"]["package"].reverse()
    assert fingerprint_observation(first) == fingerprint_observation(rearranged)
    assert fingerprint_observation(first) != fingerprint_observation(_spec(commit="b" * 40))
    assert fingerprint_observation(first) != fingerprint_observation(_spec(python="3.11.16"))
    assert fingerprint_observation(first) != fingerprint_observation(_spec(extras=("parallel",)))


def test_export_import_idempotent_and_rejects_tampering(tmp_path):
    left = _Registry()
    spec = _spec()
    location = locks.export_specification(left, spec, tmp_path / "lock.json")
    data = json.loads(location.read_text())
    assert "cache" not in location.read_text()
    right = _Registry()
    first = locks.import_specification(right, location)
    assert first["specification"] == normalize_environment(spec)
    assert locks.import_specification(right, location) == first
    assert not right.data and not left.data
    data["recipe_id"] = "recipe_" + "0" * 64
    location.write_text(json.dumps(data))
    with pytest.raises(EnvironmentRegistryError):
        locks.import_specification(right, location)


@pytest.mark.parametrize("mutation", [
    lambda lock: lock["package"][1].update(source={"git": "file:///tmp/evil#" + COMMIT}),
    lambda lock: lock["package"][1].update(source={"git": SOURCE + "?rev=main#" + COMMIT}),
    lambda lock: lock["package"][1].update(source={"git": SOURCE + "?rev=" + COMMIT + "#" + "b" * 40}),
    lambda lock: lock["package"][0]["metadata"]["requires-dist"][0].update(extras=["all"]),
    lambda lock: lock.update(**{"requires-python": ">=3.11"}),
])
def test_invalid_source_or_contract_is_rejected(mutation):
    lock = _lock()
    mutation(lock)
    with pytest.raises(EnvironmentRegistryError):
        locks.validate_manifest({"schema": 1, "uv_lock": lock}, python="3.11.15",
                                commit=COMMIT, extras=[], teal_version="0.12.2")


def test_artifact_hash_required():
    lock = _lock()
    lock["package"].append({"name": "sample", "version": "1.0",
                            "source": {"registry": "https://pypi.org/simple"},
                            "wheels": [{"url": "https://files.pythonhosted.org/sample.whl"}]})
    with pytest.raises(EnvironmentRegistryError, match="hash"):
        locks.validate_manifest({"schema": 1, "uv_lock": lock}, python="3.11.15",
                                commit=COMMIT, extras=[], teal_version="0.12.2")


def test_toml_roundtrip_preserves_nested_uv_lock():
    lock = _lock(extras=("parallel",))
    import tomllib
    assert tomllib.loads(locks._lock_toml(lock)) == lock


def test_profile_rejects_unsupported_gpu_and_extras(monkeypatch):
    with pytest.raises(Exception, match="CPU profiles only"):
        locks.create_specification(_Registry(), gpu="auto")
    with pytest.raises(EnvironmentRegistryError, match="not yet supported"):
        _spec(extras=("transformers",))


def test_matching_installed_exact_version_and_git_origin(monkeypatch):
    spec = _spec()
    from packaging.requirements import Requirement
    monkeypatch.setattr(locks, "_export_requirements", lambda s: [
        Requirement("text-analysis-lab @ git+" + SOURCE + "@" + COMMIT),
        Requirement("numpy==2.2.0"),
    ])
    obs = {"python": {"implementation": "cpython", "version": "3.11.15"},
           "teal": {"version": "0.12.2"}, "distributions": [
               {"name": "text-analysis-lab", "version": "0.12.2", "vcs": "git", "vcs_commit": COMMIT},
               {"name": "numpy", "version": "2.2.0"},
           ]}
    assert locks.matches_installed(spec, obs)
    obs["distributions"][1]["version"] = "2.3.0"
    assert not locks.matches_installed(spec, obs)
    obs["distributions"][1]["version"] = "2.2.0"
    obs["distributions"].append({"name": "extra", "version": "1.0"})
    assert not locks.matches_installed(spec, obs)
    obs["distributions"].pop()
    obs["distributions"][1]["direct_install"] = True
    assert not locks.matches_installed(spec, obs)


@pytest.mark.acceptance
def test_real_uv_portable_lock_reconstruct_and_delegate(tmp_path, monkeypatch):
    """Actual Git/uv resolution, frozen install, TextLength, and restart on host OS.

    CI runs this test independently on Ubuntu and Windows. It does not
    assert macOS or real GPU compatibility.
    """
    import os
    import shutil
    if os.environ.get("TEAL_REAL_MANAGED_ACCEPTANCE") != "1":
        pytest.skip("Requires TEAL_REAL_MANAGED_ACCEPTANCE=1")
    if shutil.which("uv") is None or shutil.which("git") is None:
        pytest.skip("Requires uv and git")
    import pandas as pd
    from text_analysis_lab import Project
    from text_analysis_lab.translators import TextLength

    monkeypatch.setenv("TEAL_MANAGED_ENVIRONMENTS_HOME", str(tmp_path / "portable-cache"))
    csv = tmp_path / "source.csv"
    pd.DataFrame({"text": ["hello world", "one two three"]}).to_csv(csv, index=False)
    with Project.create(tmp_path / "project", "portable-r2b") as project:
        source = project.read_csv(csv, text_fields="text", metadata_fields=None)
        # Cross-OS acceptance: Ubuntu exports one immutable specification,
        # and Windows reconstructs that exact exported specification.
        exported_input = os.environ.get("TEAL_PORTABLE_SPEC_INPUT")
        if exported_input:
            logical = project.environments.import_specification(exported_input)
        else:
            resolved = project.environments.create_specification(
                teal_extras=["parallel"], gpu=False,
            )
            logical = resolved
        assert not any(row["historical_recipe"] for row in project.environments.list())
        portable_file = project.environments.export_specification(
            logical, tmp_path / "portable.json",
        )
        assert logical == project.environments.import_specification(portable_file)
        exported_output = os.environ.get("TEAL_PORTABLE_SPEC_OUTPUT")
        if exported_output:
            project.environments.export_specification(logical, exported_output)
        first = project.environments.create_from_specification(logical)
        observed_id = first["environment_id"]
        assert observed_id.startswith("env_")
        assert first["recipe_id"] == logical["recipe_id"]
        assert first["reused"] is False
        second = project.environments.create_from_specification(logical)
        assert second["reused"] is True
        assert second["environment_id"] == observed_id
        project.environments.set_default(observed_id)
        result = project.translate(TextLength({"text": "words"}), source, workers=1, batch_size=2)["output"]
        observed = project.operation_for_artifact(result)
        assert observed["environment_id"] == observed_id
        assert observed["platform_id"] in {p["platform_id"] for p in project.platforms.list()}
        attempts = project.execution_attempts(observed["operation_id"])
        assert attempts[-1]["environment_id"] == observed_id
    with Project.open(tmp_path / "project") as reopened:
        assert observed_id not in reopened.environments._interpreter_bindings
        assert reopened.environments.bound_interpreter(observed_id).is_file()
        reopened.environments.set_default(observed_id)
        result = reopened.translate(
            TextLength({"text": "characters"}), source.artifact_id,
            workers=1, batch_size=2,
        )["output"]
        assert result.n_rows == 2
        attempt = reopened.execution_attempts(
            reopened.operation_for_artifact(result)["operation_id"]
        )
        assert attempt[-1]["environment_id"] == observed_id


def test_platform_marker_selects_only_applicable_locked_inventory(monkeypatch):
    """Synthetic platform-marker evaluation; not an actual Windows install."""
    from packaging.requirements import Requirement
    spec = _spec()
    monkeypatch.setattr(locks, "_export_requirements", lambda s: [
        Requirement("text-analysis-lab @ git+" + SOURCE + "@" + COMMIT),
        Requirement('numpy==1.26.4; sys_platform == "win32"'),
        Requirement('numpy==2.2.0; sys_platform == "linux"'),
    ])
    env = {"python_version": "3.11", "python_full_version": "3.11.15",
           "sys_platform": "win32", "extra": ""}
    monkeypatch.setattr(locks, "default_environment", lambda: dict(env))
    observation = {"python": {"implementation": "cpython", "version": "3.11.15"},
                   "teal": {"version": "0.12.2"}, "distributions": [
                       {"name": "text-analysis-lab", "version": "0.12.2", "vcs_commit": COMMIT},
                       {"name": "numpy", "version": "1.26.4"},
                   ]}
    assert locks.matches_installed(spec, observation)
    env["sys_platform"] = "linux"
    observation["distributions"][1]["version"] = "2.2.0"
    assert locks.matches_installed(spec, observation)
    observation["distributions"][1]["version"] = "1.26.4"
    assert not locks.matches_installed(spec, observation)


def test_changing_artifact_hash_changes_portable_id():
    base = _spec()
    def with_hash(hexchar):
        value = copy.deepcopy(base)
        value["lock"]["manifest"]["uv_lock"]["package"].append({
            "name": "sample", "version": "1.0",
            "source": {"registry": "https://pypi.org/simple"},
            "wheels": [{"url": "https://files.pythonhosted.org/sample.whl",
                        "hash": "sha256:" + hexchar * 64}],
        })
        from text_analysis_lab.core.environments import _canonical_json, _normalize_lock_manifest
        value["lock"]["manifest"]["uv_lock"] = _normalize_lock_manifest(
            value["lock"]["manifest"]["uv_lock"])
        value["lock"]["sha256"] = hashlib.sha256(
            _canonical_json(value["lock"]["manifest"]).encode()).hexdigest()
        return normalize_environment(value)
    assert fingerprint_observation(with_hash("a")) != fingerprint_observation(with_hash("b"))

def test_rediscovery_verifies_observed_cache_without_creating_recipe_row(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from text_analysis_lab import Project
    from text_analysis_lab.core import environments
    spec = normalize_environment(_spec())
    recipe_key = "env_" + fingerprint_observation(spec)
    root = tmp_path / "managed"
    target = root / "request"
    target.mkdir(parents=True)
    exe = target / "python"
    exe.write_text("stub")
    exe.chmod(0o755)
    observed = {
        "schema_version": 2, "kind": "observed_unlocked",
        "python": {"implementation": "cpython", "version": "3.11.15"},
        "teal": {"version": "0.12.2"},
        "distributions": [
            {"name": "text-analysis-lab", "version": "0.12.2",
             "vcs": "git", "vcs_commit": COMMIT},
        ],
    }
    observed_id = "env_" + fingerprint_observation(observed)
    (target / "portable.json").write_text(json.dumps({
        "schema_version": 1, "environment_id": recipe_key,
        "observed_fingerprint": fingerprint_observation(observed),
    }))
    (target / "recipe.json").write_text(json.dumps(spec))
    monkeypatch.setattr(environments, "observe_environment", lambda: observed)
    monkeypatch.setattr(locks.managed, "_cache_root", lambda: root)
    monkeypatch.setattr(locks, "_cache_target", lambda _: target)
    monkeypatch.setattr(locks, "_verify_cached", lambda *args: observed)
    monkeypatch.setattr(locks.managed, "_request_lock", lambda _: nullcontext())
    monkeypatch.setattr(locks.managed, "_interpreter", lambda _: exe)
    with Project.create(tmp_path / "project", "cache") as project:
        assert locks.find_cached_portable_interpreter(project.environments, observed_id) == exe
        assert len(project.environments.list()) == 1
        assert not project.catalog.portable_realizations_for(observed_id)


def test_portable_identity_is_independent_of_local_cache_architecture(monkeypatch):
    portable_id = "env_" + fingerprint_observation(_spec())
    initial = locks._cache_request(portable_id)
    monkeypatch.setattr(locks.platform, "machine", lambda: "other-architecture")
    changed = locks._cache_request(portable_id)
    assert initial["portable_environment_id"] == changed["portable_environment_id"]
    assert initial != changed
    assert fingerprint_observation(_spec()) == portable_id.removeprefix("env_")


@pytest.fixture
def discovery_caches(tmp_path, monkeypatch):
    """Actual registry and cache markers; fake only interpreter/probe commands."""
    from text_analysis_lab import Project
    from text_analysis_lab.core import environments, external_environments as external

    root = tmp_path / "cache"
    root.mkdir()
    monkeypatch.setattr(locks.managed, "_cache_root", lambda: root)
    monkeypatch.setattr(locks.managed, "_uv", lambda: "uv")
    monkeypatch.setattr(locks.managed, "_local_source_commit", lambda: COMMIT)
    observed = {
        "schema_version": 2, "kind": "observed_unlocked",
        "python": {"implementation": "cpython", "version": "3.11.15"},
        "teal": {"version": "0.12.2"},
        "distributions": [
            {"name": "text-analysis-lab", "version": "0.12.2",
             "vcs": "git", "vcs_commit": COMMIT},
        ],
    }
    fingerprint = fingerprint_observation(observed)
    env_id = "env_" + fingerprint
    changed = copy.deepcopy(observed)
    changed["distributions"].append({"name": "drift", "version": "1"})
    invalid = copy.deepcopy(observed)
    invalid["distributions"].append({"name": "text-analysis-lab", "version": "0.12.3"})
    monkeypatch.setattr(environments, "observe_environment", lambda: observed)
    seen = []
    responses = {}

    def executable(target):
        exe = locks.managed._interpreter(target)
        exe.parent.mkdir(parents=True)
        exe.write_bytes(b"stub")
        exe.chmod(0o755)
        return exe

    def write_marker(target, name, data):
        (target / name).write_text(json.dumps(data), encoding="utf-8")

    def managed_cache():
        request = {"python": "3.11.15", "teal_version": "0.12.2",
                   "teal_commit": COMMIT, "teal_extras": [], "gpu": False}
        target = root / locks.managed._request_key(request)
        exe = executable(target)
        write_marker(target, "managed.json", {
            "schema_version": 1, "request": request,
            "observed_fingerprint": fingerprint,
        })
        responses[exe] = changed
        return exe

    def external_cache(label):
        raw = ("# " + label + "\n").encode()
        source = tmp_path / (label + ".txt")
        source.write_bytes(raw)
        request, _, _, _ = external._request(source, python="3.11.15")
        target = root / locks.managed._request_key(request)
        exe = executable(target)
        (target / "source").mkdir()
        (target / "source" / "requirements.txt").write_bytes(raw)
        write_marker(target, "external.json", {
            "request": request, "observed_fingerprint": fingerprint,
        })
        responses[exe] = observed
        return exe

    def portable_cache():
        spec = _spec()
        recipe_key = "env_" + fingerprint_observation(spec)
        target = locks._cache_target(recipe_key)
        exe = executable(target)
        write_marker(target, "portable.json", {
            "schema_version": locks.PROFILE_SCHEMA, "environment_id": recipe_key,
            "observed_fingerprint": fingerprint,
        })
        write_marker(target, "recipe.json", spec)
        responses[exe] = observed
        return exe

    def verify(target, request, uv):
        exe = locks.managed._interpreter(target)
        seen.append(exe)
        return responses[exe], {"status": "not_applicable"}

    def command(args, **kwargs):
        if args[:3] == ["uv", "pip", "check"]:
            return ""
        if len(args) == 3 and args[1] == "-I" and args[2] == str(external._OBSERVATION_PROBE):
            exe = Path(args[0])
            seen.append(exe)
            return json.dumps(responses[exe])
        raise AssertionError(f"Unexpected command during discovery: {args!r}")

    monkeypatch.setattr(locks.managed, "_verify", verify)
    monkeypatch.setattr(locks.managed, "_run_command", command)
    monkeypatch.setattr(locks, "_export_requirements", lambda spec: [
        locks.Requirement("text-analysis-lab @ git+" + SOURCE + "@" + COMMIT),
    ])
    with Project.create(tmp_path / "project", "cache-discovery") as project:
        assert project.environments.opening_id == env_id
        yield project.environments, env_id, root, managed_cache, external_cache, portable_cache, responses, invalid, changed, seen


@pytest.mark.parametrize("all_fail", [False, True])
def test_registry_discovery_searches_all_matching_cache_classes(discovery_caches, all_fail):
    registry, env_id, root, make_managed, make_external, make_portable, responses, invalid, changed, seen = discovery_caches
    managed_exe = make_managed()
    external_exe = make_external("external")
    portable_exe = make_portable()
    responses[external_exe] = invalid  # parent-only strict observation failure
    if all_fail:
        responses[portable_exe] = changed

    # Unreadable and unrelated external markers cannot identify this inventory.
    for key, marker in (
        ("0" * 64, "{broken"),
        ("1" * 64, "[]"),
        ("2" * 64, json.dumps({"observed_fingerprint": "f" * 64})),
    ):
        target = root / key
        target.mkdir()
        (target / "external.json").write_text(marker, encoding="utf-8")
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    if all_fail:
        with pytest.raises(locks.managed.ManagedEnvironmentError, match="failed re-verification") as error:
            registry.bound_interpreter(env_id)
        message = str(error.value)
        assert all(kind + ":" in message for kind in ("managed", "external", "portable"))
        assert "No verified installation" in message
        assert env_id not in registry._interpreter_bindings
    else:
        assert registry.bound_interpreter(env_id) == portable_exe
        assert registry._interpreter_bindings[env_id] == portable_exe
    assert seen == [managed_exe, external_exe, portable_exe]
    assert {p: p.read_bytes() for p in before} == before
    assert [row["environment_id"] for row in registry.list()] == [env_id]


def test_registry_discovery_skips_invalid_external_probe_and_matching_marker(discovery_caches):
    registry, env_id, root, _, make_external, _, responses, invalid, _, seen = discovery_caches
    first, second = sorted([make_external("one"), make_external("two")], key=lambda p: p.parent.parent.name)
    responses[first] = invalid
    target = root / ("0" * 64)
    target.mkdir()
    # A matching malformed marker is a failed candidate, not an early abort.
    (target / "external.json").write_text(json.dumps({
        "observed_fingerprint": env_id[4:], "request": [],
    }), encoding="utf-8")
    assert registry.bound_interpreter(env_id) == second
    assert seen == [first, second]
    assert registry._interpreter_bindings[env_id] == second


def test_registry_discovery_ignores_unrelated_malformed_external_markers(discovery_caches):
    from text_analysis_lab.core import external_environments as external
    registry, env_id, root, _, _, make_portable, _, _, _, seen = discovery_caches
    for i, marker in enumerate(("{broken", "null", "[]", '{"observed_fingerprint":"other"}')):
        target = root / (str(i) * 64)
        target.mkdir()
        (target / "external.json").write_text(marker, encoding="utf-8")
    assert external.find_cached_external_interpreter(env_id) is None
    portable_exe = make_portable()
    assert registry.bound_interpreter(env_id) == portable_exe
    assert seen == [portable_exe]


def test_explicit_binding_never_rediscovered_after_probe_failure(discovery_caches, monkeypatch):
    from text_analysis_lab.core import secondary_coordinator as secondary
    registry, env_id, _, make_managed, _, make_portable, _, _, changed, seen = discovery_caches
    explicitly_bound = make_managed()
    alternative = make_portable()
    assert explicitly_bound != alternative
    registry.bind_interpreter(env_id, explicitly_bound)

    # Explicit bindings are verified by the execution gate, not by rediscovery.
    def probe(exe, *args, **kwargs):
        assert exe == explicitly_bound
        return 0, {
            "protocol_version": secondary.PROTOCOL_VERSION, "kind": "probe",
            "observation": changed,
            "environment_id": "env_" + fingerprint_observation(changed),
            "pilot_code_sha256": "unused", "teal_version": "0.12.2",
            "observation_schema_version": 2, "python_version": [3, 11, 15],
        }, ""

    monkeypatch.setattr(secondary, "_run", probe)
    from types import SimpleNamespace
    with pytest.raises(EnvironmentRegistryError, match="changed"):
        secondary._verified_executable(SimpleNamespace(environments=registry), env_id)
    assert registry._interpreter_bindings[env_id] == explicitly_bound
    explicitly_bound.unlink()
    with pytest.raises(EnvironmentRegistryError, match="missing or not executable"):
        registry.bound_interpreter(env_id)
    assert seen == []
    assert registry._interpreter_bindings[env_id] == explicitly_bound


def test_current_export_prefers_retained_normalized_lock_for_fresh_observation(tmp_path, monkeypatch):
    import tomllib
    from text_analysis_lab import Project
    from text_analysis_lab.core import environments, environment_interchange, external_environments

    spec = _spec()
    digest = fingerprint_observation(spec)
    root = tmp_path / "cache"
    monkeypatch.setattr(locks.managed, "_cache_root", lambda: root)
    actual = {
        "schema_version": 2, "kind": "observed_unlocked",
        "python": {"implementation": "cpython", "version": "3.11.15"},
        "teal": {"version": "0.12.2"},
        "distributions": [
            {"name": "text-analysis-lab", "version": "0.12.2",
             "vcs": "git", "vcs_commit": COMMIT},
        ],
    }
    other = copy.deepcopy(actual)
    other["distributions"].append({"name": "other", "version": "1"})
    monkeypatch.setattr(environments, "observe_environment", lambda: other)
    target = locks._cache_target("env_" + digest)
    target.mkdir(parents=True)
    (target / "recipe.json").write_text(json.dumps(spec), encoding="utf-8")

    def unexpected(*args, **kwargs):
        pytest.fail("Recorded retained-lock export must not execute or resolve an interpreter")

    with Project.create(tmp_path / "project", "retained-export") as project:
        registry = project.environments
        stale = registry.opening_id
        current = registry.register_observed(actual)
        assert current != stale
        registry.set_default(stale)
        project.catalog.register_environment_source(current, locks.LOCK_KIND, digest, None)
        monkeypatch.setattr(environments, "observe_environment", lambda: actual)
        monkeypatch.setattr(locks.managed, "_run_command", unexpected)
        monkeypatch.setattr(external_environments, "_probe", unexpected)
        monkeypatch.setattr(environment_interchange, "export_observation", unexpected)
        before = registry.list()
        implicit = registry.export(tmp_path / "current")
        explicit = registry.export(tmp_path / "historical", environment=current)
        for path in (implicit, explicit):
            assert tomllib.loads(path.read_text(encoding="utf-8")) == spec["lock"]["manifest"]["uv_lock"]
            metadata = environment_interchange.parse_companion(
                (path.parent / "environment.json").read_bytes(), path.read_bytes(), is_lock=True,
            )
            assert metadata["relationship"] == "retained_normalized_lock"
            assert metadata["python"] == actual["python"]
        assert implicit.read_bytes() == explicit.read_bytes()
        assert registry.list() == before
        assert registry.opening_id == stale
        assert registry.default["environment_id"] == stale


def test_current_export_without_recorded_identity_uses_fresh_recipe(tmp_path, monkeypatch):
    from text_analysis_lab import Project
    from text_analysis_lab.core import environments, environment_interchange

    original = {
        "schema_version": 2, "kind": "observed_unlocked",
        "python": {"implementation": "cpython", "version": "3.11.15"},
        "teal": {"version": "0+unknown"},
        "distributions": [{"name": "example", "version": "1"}],
    }
    fresh = copy.deepcopy(original)
    fresh["distributions"][0]["version"] = "2"
    monkeypatch.setattr(locks.managed, "_cache_root", lambda: tmp_path / "missing-cache")
    monkeypatch.setattr(environments, "observe_environment", lambda: original)
    with Project.create(tmp_path / "project", "fresh-export") as project:
        registry = project.environments
        before = registry.list()
        monkeypatch.setattr(environments, "observe_environment", lambda: fresh)
        sentinel = tmp_path / "fresh" / "uv.lock"
        def generate(observed, destination, *, format, sources):
            assert observed == environments.normalize_observed(fresh)
            assert destination == sentinel.parent and format == "uv.lock" and sources is None
            return sentinel
        monkeypatch.setattr(environment_interchange, "export_observation", generate)
        assert registry.export(sentinel.parent) == sentinel
        assert registry.list() == before
