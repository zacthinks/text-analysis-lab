"""Real released old managed child / newer parent regression.

Opt in with TEAL_REAL_CROSS_VERSION=1 and pytest --acceptance.
Requires uv, network access and a parent installed with GeCo 0.16.0.
No mock inventory, cache marker or child server.
"""
from __future__ import annotations

import importlib.metadata as metadata
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from urllib.request import ProxyHandler, Request, build_opener

import pytest

from text_analysis_lab import Project

OLD_TEAL = "8a2fcc7e0e22708cce36e58a2d21e6ff801ac59c"
OLD_GECO = "fc4f75cdc37603c07c8374b4055aa642c58edbee"
OLD_GECO_REQUIREMENT = f"geometric-coder @ git+https://github.com/zacthinks/GeCo.git@{OLD_GECO}"

pytestmark = [
    pytest.mark.acceptance,
    pytest.mark.skipif(
        os.environ.get("TEAL_REAL_CROSS_VERSION") != "1",
        reason="Set TEAL_REAL_CROSS_VERSION=1 for pinned historical installation.",
    ),
]


def _run(args, *, timeout=1800, env=None):
    result = subprocess.run(
        args, capture_output=True, text=True, timeout=timeout, env=env,
    )
    assert result.returncode == 0, (
        f"Command failed: {args!r}\n{result.stdout[-3000:]}\n{result.stderr[-5000:]}"
    )
    return result.stdout


@pytest.fixture(scope="module")
def historical(tmp_path_factory):
    root = tmp_path_factory.mktemp("cross-version")
    cache = root / "managed"
    constraints = root / "constraints.txt"
    constraints.write_text(OLD_GECO_REQUIREMENT + "\n", encoding="utf-8")
    env = {
        **{k: v for k, v in os.environ.items() if k not in {"PYTHONPATH", "PYTHONHOME"}},
        "TEAL_MANAGED_ENVIRONMENTS_HOME": str(cache),
        # Ignore the released TeAL project's moving tool.uv.sources entry.
        # Keep the explicit immutable GeCo constraint for the nested uv install.
        "UV_NO_SOURCES": "true",
        "UV_CONSTRAINT": str(constraints),
    }
    venv = root / "old-parent"
    _run(["uv", "venv", str(venv), "--python", sys.executable], env=env)
    python = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    _run([
        "uv", "pip", "install", "--python", str(python),
        "--torch-backend", "cpu",
        f"text-analysis-lab[geco] @ git+https://github.com/zacthinks/text-analysis-lab.git@{OLD_TEAL}",
        OLD_GECO_REQUIREMENT, "pytest==8.4.2",
    ], env=env)
    project_path = root / "project"
    script = """
import importlib.metadata as md
import json
from pathlib import Path
import sys
import pandas as pd
from text_analysis_lab import Project
from text_analysis_lab.translators import CountVectorizer

assert md.version("text-analysis-lab") == "0.13.0"
assert md.version("geometric-coder") == "0.15.0"
root = Path(sys.argv[1])
csv = root.parent / "docs.csv"
pd.DataFrame({"text": ["a cat runs", "a dog jumps", "birds swim", "fish fly"]}).to_csv(csv, index=False)
with Project.create(root, "historical") as p:
    docs = p.read_csv(csv, text_fields="text", metadata_fields=None)
    count = p.translate(CountVectorizer(text_field="text", min_df=1), docs)["output"]
    linked = p.geco.create("coding", documents=docs, text_field="text", geometry=count)
    geometry = linked.coder.geometries()[0]
    linked.coder.saved_semantic_searches.register("cat runs")
    linked.close()
    focus = p.geco.create_focus("audit", documents=docs, text_source=docs,
                               text_field="text", codes={"a": "A", "b": "B"},
                               allow_unsure=False)
    focus.close()
    managed = p.environments.create(name="historical-geco", teal_extras=["geco"], gpu=False)
    child_id = managed["environment_id"]
    assert child_id != p.environments.opening_id
    child = p.environments.bound_interpreter(child_id)
    # Establish that the historical managed installation really works before upgrade.
    server = p.geco.launch("coding", environment=child_id, device="cpu", warmup=False)
    try:
        assert server.execution_device == "cpu" and not server.closed
    finally:
        server.close()
    assert server.wait(timeout=10)
    print(json.dumps({"id": child_id, "child": str(child),
                      "geometry": int(geometry["geometry_id"]), "source": docs.artifact_id}))
"""
    result = json.loads(_run([str(python), "-I", "-c", script, str(project_path)],
                             env=env).strip().splitlines()[-1])
    child = Path(result["child"])
    versions = json.loads(_run([
        str(child), "-I", "-c",
        "import importlib.metadata as m,json; print(json.dumps([m.version('text-analysis-lab'),m.version('geometric-coder')]))",
    ], env=env).strip())
    assert versions == ["0.13.0", "0.15.0"]
    marker = child.parent.parent / "managed.json"
    return project_path, cache, result, marker


def test_reopen_and_launch_pinned_managed_child(historical, monkeypatch):
    root, cache, old, marker = historical
    assert metadata.version("text-analysis-lab") != "0.13.0"
    assert metadata.version("geometric-coder") == "0.16.0"
    monkeypatch.setenv("TEAL_MANAGED_ENVIRONMENTS_HOME", str(cache))
    original_marker = marker.read_bytes()
    assert _geco_schema(root) == 21
    with Project.open(root) as project:
        # No session binding: use the real historical managed cache.
        selected = project.environments.create(name="historical-geco")
        assert selected["environment_id"] == old["id"]
        server = project.geco.launch(
            "coding", environment=old["id"], device="cpu", warmup=False,
        )
        try:
            assert server.execution_device == "cpu"
            callback = {
                "output": "semantic-result-candidate.data",
                "outputs": {"id": "semantic-result-candidate", "property": "data"},
                "inputs": [
                    {"id": "semantic-active-query", "property": "data", "value": "cat runs"},
                    {"id": "geometry-dropdown", "property": "value", "value": old["geometry"]},
                ],
                "state": [],
                "changedPropIds": ["semantic-active-query.data"],
            }
            request = Request(
                server.url.rstrip("/") + "/_dash-update-component",
                data=json.dumps(callback).encode("utf-8"),
                headers={"Content-Type": "application/json"}, method="POST",
            )
            with build_opener(ProxyHandler({})).open(request, timeout=30) as response:
                assert response.status == 200
                candidate = json.loads(response.read())["response"]["semantic-result-candidate"]["data"]
            assert candidate["query"] == "cat runs"
            assert candidate["geometry_id"] == old["geometry"]
            assert candidate["status"] == ""
            assert candidate["token"]
            assert len(candidate["bounds"]) == 2
        finally:
            server.close()
        assert server.wait(timeout=10)
        focus = project.geco.launch_focus("audit", environment=old["id"])
        try:
            assert focus.port > 0 and not focus.closed
        finally:
            focus.close()
        assert focus.wait(timeout=10)
    assert marker.read_bytes() == original_marker
    assert _geco_schema(root) == 21


def _geco_schema(root: Path) -> int:
    database = root / ".teal" / "geco" / "workspaces" / "coding.geco" / "project.sqlite3"
    assert database.is_file()
    with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as connection:
        return connection.execute("SELECT schema_version FROM project WHERE project_id=1").fetchone()[0]


def test_wrong_explicit_binding_rejected(historical, monkeypatch):
    root, cache, old, marker = historical
    monkeypatch.setenv("TEAL_MANAGED_ENVIRONMENTS_HOME", str(cache))
    before = marker.read_bytes()
    with Project.open(root) as project:
        project.environments.bind_interpreter(old["id"], sys.executable)
        with pytest.raises(Exception, match=r"(?i)inventory|installed packages|identity|fingerprint|observation"):
            project.geco.launch("coding", environment=old["id"], device="cpu", warmup=False)
    assert marker.read_bytes() == before
    assert _geco_schema(root) == 21


def test_corrupt_historical_cache_marker_rejected(historical, monkeypatch):
    root, cache, old, marker = historical
    monkeypatch.setenv("TEAL_MANAGED_ENVIRONMENTS_HOME", str(cache))
    before = marker.read_bytes()
    corrupt = json.loads(before)
    corrupt["request"]["teal_commit"] = "0" * 40
    marker.write_text(json.dumps(corrupt), encoding="utf-8")
    tampered = marker.read_bytes()
    try:
        with Project.open(root) as project:
            with pytest.raises(Exception, match=r"(?i)cache|managed|verification|interpreter"):
                project.geco.launch("coding", environment=old["id"], device="cpu", warmup=False)
        assert marker.read_bytes() == tampered
        assert _geco_schema(root) == 21
    finally:
        marker.write_bytes(before)


def test_old_child_rejects_actually_migrated_workspace(historical, tmp_path, monkeypatch):
    root, cache, old, marker = historical
    monkeypatch.setenv("TEAL_MANAGED_ENVIRONMENTS_HOME", str(cache))
    copy = tmp_path / "upgraded"
    shutil.copytree(root, copy)
    assert _geco_schema(copy) == 21
    # Deliberately open the copy natively using GeCo 0.16.0, invoking its
    # real forward migration, rather than inventing a schema marker.
    with Project.open(copy) as project:
        project.geco.open("coding").close()
    assert _geco_schema(copy) == 22
    before = marker.read_bytes()
    with Project.open(copy) as project:
        with pytest.raises(Exception, match=r"(?i)schema"):
            project.geco.launch("coding", environment=old["id"], device="cpu", warmup=False)
    assert _geco_schema(copy) == 22
    assert _geco_schema(root) == 21
    assert marker.read_bytes() == before


def test_historical_child_executes_fresh_textlength_with_actual_provenance(historical, monkeypatch):
    from text_analysis_lab.translators import TextLength

    root, cache, old, marker = historical
    monkeypatch.setenv("TEAL_MANAGED_ENVIRONMENTS_HOME", str(cache))
    before = marker.read_bytes()
    with Project.open(root) as project:
        source = project.get_artifact(old["source"])
        parent_id = project.environments.opening_id
        assert parent_id != old["id"]
        result = project.translate(
            TextLength({"text": "words"}), source, environment=old["id"],
            alias="historical_child_length",
        )["output"]
        frame = result.query(data_columns=False, metadata_columns=["text_words"],
                             metadata_mode="local", form="table")
        assert frame["text_words"].tolist() == [3, 3, 2, 2]
        assert result.descriptor["lineage"]["basis_artifact_ids"] == [old["source"]]
        operation = project.catalog.get_operation(result.descriptor["operation_id"])
        assert operation["environment_id"] == old["id"]
        attempts = project.catalog.list_execution_attempts(operation["operation_id"])
        assert attempts[-1]["environment_id"] == old["id"]
        assert attempts[-1]["outcome"] == "complete"
        assert attempts[-1]["platform_id"] == operation["platform_id"]
        assert operation["coordinator_request_id"] == attempts[-1]["coordinator_request_id"]
        reused = project.translate(
            TextLength({"text": "words"}), source, environment=old["id"],
            alias="historical_child_length",
        )["output"]
        assert reused.artifact_id == result.artifact_id
    assert marker.read_bytes() == before


def test_historical_linked_handle_does_not_migrate_in_parent(historical, monkeypatch):
    root, cache, old, marker = historical
    monkeypatch.setenv("TEAL_MANAGED_ENVIRONMENTS_HOME", str(cache))
    with Project.open(root) as project:
        linked = project.geco.open("coding", defer_native=True)
        server = linked.launch(environment=old["id"], device="cpu", warmup=False)
        try:
            assert server.port > 0 and not server.closed
            assert _geco_schema(root) == 21
        finally:
            server.close()
        assert server.wait(timeout=10)
        linked.close()
    assert _geco_schema(root) == 21


def test_historical_managed_request_reuses_original_cache(historical, monkeypatch):
    root, cache, old, marker = historical
    monkeypatch.setenv("TEAL_MANAGED_ENVIRONMENTS_HOME", str(cache))
    before = marker.read_bytes()
    with Project.open(root) as project:
        reused = project.environments.create(teal=OLD_TEAL, teal_extras=["geco"], gpu=False)
        assert reused["reused"]
        assert reused["environment_id"] == old["id"]
        assert reused["teal_version"] == "0.13.0"
    assert marker.read_bytes() == before


def test_historical_geco_from_degenerate_parent(historical, tmp_path, monkeypatch):
    root, cache, old, marker = historical
    monkeypatch.setenv("TEAL_MANAGED_ENVIRONMENTS_HOME", str(cache))
    parent_only = tmp_path / "parent-only"
    parent_only.mkdir()
    (parent_only / "broken-parent-1.0.dist-info").mkdir()
    monkeypatch.syspath_prepend(str(parent_only))
    with Project.open(root, require_valid_environment=False) as project:
        assert project.environments.opening_id is None
        assert project.environments.default is None
        before = {row["environment_id"] for row in project.environments.list()}
        server = project.geco.launch("coding", environment=old["id"], device="cpu", warmup=False)
        try:
            assert not server.closed and server.execution_device == "cpu"
        finally:
            server.close()
        assert server.wait(timeout=10)
        assert project.environments.opening_id is None
        assert {row["environment_id"] for row in project.environments.list()} == before


def test_historical_child_portable_adoption_is_rejected_before_execution(historical, tmp_path, monkeypatch):
    from text_analysis_lab.translators import TextLength

    root, cache, old, marker = historical
    monkeypatch.setenv("TEAL_MANAGED_ENVIRONMENTS_HOME", str(cache))
    copy = tmp_path / "portable-history"
    shutil.copytree(root, copy)
    script = """
import hashlib
import sys
from text_analysis_lab import Project
from text_analysis_lab.core.environments import (
    _canonical_json, _normalize_portable_manifest, observe_environment,
    normalize_environment,
)
with Project.open(sys.argv[1]) as project:
    observed = normalize_environment(observe_environment())
    assert project.environments.opening_id == sys.argv[2]
    teal = next(row for row in observed["distributions"] if row["name"] == "text-analysis-lab")
    manifest = _normalize_portable_manifest({"realizations": [{"distributions": observed["distributions"]}]})
    spec = {
        "schema_version": 2, "kind": "portable_locked", "python": observed["python"],
        "teal": {"version": teal["version"], "source": {"vcs": "git", "commit": teal["vcs_commit"]}},
        "extras": [], "lock": {"kind": "uv", "manifest": manifest,
        "sha256": hashlib.sha256(_canonical_json(manifest).encode("utf-8")).hexdigest()},
    }
    portable = project.environments.register_portable_specification(spec)
    project.environments.verify_current_portable(portable)
    assert project.environments.opening_id == portable
with Project.open(sys.argv[1]) as reopened:
    assert reopened.environments.opening_id == portable
print(portable)
"""
    portable = _run([old["child"], "-I", "-c", script, str(copy), old["id"]]).strip().splitlines()[-1]
    with Project.open(copy) as project:
        assert portable in project.catalog.portable_realizations_for(old["id"])
        tables = ("operations", "operation_execution_attempts", "environment_realizations",
                  "project_environments", "environment_names")
        def snapshot():
            return {name: [tuple(row) for row in project.catalog.con.execute(f"SELECT * FROM {name}")]
                    for name in tables}
        before = snapshot()
        with pytest.raises(Exception, match="portable identity"):
            project.geco.launch("coding", environment=old["id"], device="cpu", warmup=False)
        with pytest.raises(Exception, match="portable identity"):
            project.translate(TextLength({"text": "words"}), old["source"], environment=old["id"])
        assert snapshot() == before
        assert _geco_schema(copy) == 21


def test_historical_child_resumes_its_own_known_checkpoint(historical, tmp_path, monkeypatch):
    root, cache, old, marker = historical
    monkeypatch.setenv("TEAL_MANAGED_ENVIRONMENTS_HOME", str(cache))
    copy = tmp_path / "historical-checkpoint"
    shutil.copytree(root, copy)
    script = """
import sys
from text_analysis_lab import Project
from text_analysis_lab.translators import TextLength
from text_analysis_lab.core import translate as execution
def fail_after_checkpoint(**kwargs):
    raise RuntimeError("historical checkpoint interruption")
with Project.open(sys.argv[1]) as project:
    assert project.environments.opening_id == sys.argv[2]
    execution._run_repeated_plan = fail_after_checkpoint
    try:
        project.translate(TextLength({"text": "words"}), sys.argv[3], workers=1, batch_size=2)
    except RuntimeError as exc:
        assert "historical checkpoint interruption" in str(exc)
    else:
        raise AssertionError("Expected interruption after checkpoint registration")
    operation = project.list_operations()[-1]
    assert operation["status"] == "failed"
    assert operation["environment_id"] == sys.argv[2]
    print(operation["operation_id"])
"""
    operation_id = _run([old["child"], "-I", "-c", script, str(copy), old["id"], old["source"]]).strip().splitlines()[-1]
    with Project.open(copy) as project:
        origin = project.catalog.get_operation(operation_id)
        previous = project.catalog.list_execution_attempts(operation_id)
        assert len(previous) == 1 and previous[0]["outcome"] == "failed"
        output_edges = project.catalog.operation_outputs(operation_id)
        result = project.resume_operation(operation_id)["output"]
        frame = result.query(data_columns=False, metadata_columns=["text_words"],
                             metadata_mode="local", form="table")
        assert frame["text_words"].tolist() == [3, 3, 2, 2]
        after = project.catalog.get_operation(operation_id)
        for key in ("environment_id", "platform_id", "coordinator_request_id"):
            assert after[key] == origin[key]
        attempts = project.catalog.list_execution_attempts(operation_id)
        assert attempts[0] == previous[0]
        assert [attempt["outcome"] for attempt in attempts] == ["failed", "complete"]
        assert all(attempt["environment_id"] == old["id"] for attempt in attempts)
        assert attempts[-1]["coordinator_request_id"]
        assert project.catalog.operation_for_attempt_request(
            attempts[-1]["coordinator_request_id"]
        )["operation_id"] == operation_id
        assert project.catalog.operation_outputs(operation_id) == output_edges


def test_explicit_historical_child_rejects_hidden_invalid_origin(historical, monkeypatch):
    """Legacy identity projection is unchanged, but strict raw metadata must fail."""
    from text_analysis_lab.core.secondary_coordinator import (
        SecondaryCoordinatorError, _verified_executable,
    )
    from text_analysis_lab.translators import TextLength

    root, cache, old, marker = historical
    monkeypatch.setenv("TEAL_MANAGED_ENVIRONMENTS_HOME", str(cache))
    child = Path(old["child"])
    direct_url = Path(_run([
        str(child), "-I", "-c",
        "from importlib.metadata import distribution; "
        "print(distribution('text-analysis-lab')._path / 'direct_url.json')",
    ]).strip())
    original = direct_url.read_bytes()
    healthy_origin = json.loads(original)
    assert healthy_origin["url"].startswith("https://")
    assert healthy_origin["vcs_info"]["commit_id"] == OLD_TEAL
    marker_before = marker.read_bytes()

    def legacy_probe():
        return json.loads(_run([
            str(child), "-I", "-m", "text_analysis_lab.core.secondary_coordinator", "--probe",
        ]).strip())

    healthy = legacy_probe()
    assert healthy["environment_id"] == old["id"]
    assert "execution_contract" not in healthy
    with Project.open(root) as project:
        project.environments.bind_interpreter(old["id"], child)
        assert _verified_executable(project, old["id"]) == child
        workspace = root / ".teal" / "geco" / "workspaces" / "coding.geco"

        def snapshot():
            return (
                tuple(project.catalog.con.iterdump()),
                {p.relative_to(workspace): p.read_bytes()
                 for p in workspace.rglob("*") if p.is_file()},
                tuple(project.list_operations()),
            )

        before = snapshot()
        try:
            malformed = dict(healthy_origin)
            del malformed["url"]
            direct_url.write_text(json.dumps(malformed), encoding="utf-8")
            # This is precisely the legacy blind spot, not an inventory change.
            assert legacy_probe() == healthy
            with pytest.raises(SecondaryCoordinatorError, match=r"installed metadata.*missing or invalid url"):
                project.translate(
                    TextLength({"text": "words"}), old["source"],
                    environment=old["id"], require_valid_environment=False,
                )
            assert snapshot() == before
            with pytest.raises(SecondaryCoordinatorError, match=r"installed metadata.*missing or invalid url"):
                project.geco.launch("coding", environment=old["id"], device="cpu", warmup=False)
            assert snapshot() == before
            assert project.environments.bound_interpreter(old["id"]) == child
            assert marker.read_bytes() == marker_before
        finally:
            direct_url.write_bytes(original)
        assert _verified_executable(project, old["id"]) == child
        assert legacy_probe() == healthy
        assert snapshot() == before
    assert direct_url.read_bytes() == original
    assert marker.read_bytes() == marker_before
    assert _geco_schema(root) == 21
