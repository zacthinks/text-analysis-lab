"""Strict installed-metadata validation and independent operation permissions."""

from __future__ import annotations

import json
import shutil
from types import SimpleNamespace

import pandas as pd
import pytest

from text_analysis_lab import Pipeline, Project
from text_analysis_lab.core import environments as env
from text_analysis_lab.core.environments import (
    EnvironmentNotFoundError,
    InvalidEnvironmentError,
)
from text_analysis_lab.core.errors import AliasBundleError, OperatorError
from text_analysis_lab.translators import FeatureMatrix, TextLength


def _metadata(root, name, version):
    directory = root / f"{name}-{version}.dist-info"
    directory.mkdir()
    (directory / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
        encoding="utf-8",
    )
    return directory


@pytest.fixture
def installed(tmp_path, monkeypatch):
    root = tmp_path / "installed"
    root.mkdir()
    monkeypatch.syspath_prepend(str(root))
    _metadata(root, "tornado", "6.6.2")
    return root


def _csv(tmp_path):
    path = tmp_path / "text.csv"
    path.write_text("text\nalpha beta\ngamma\n", encoding="utf-8")
    return path


def _assert_unknown(project, artifact):
    operation = project.operation_for_artifact(artifact)
    assert operation["environment_id"] is None
    assert operation["platform_id"] == project.platforms.opening_id
    descriptor = json.loads(
        project.storage.operation_descriptor_path(operation["operation_id"])
        .read_text(encoding="utf-8")
    )
    assert descriptor["environment_id"] is None
    assert descriptor["platform_id"] == project.platforms.opening_id
    return operation


def test_orphaned_tornado_strict_open_create_and_repair(tmp_path, installed):
    path = tmp_path / "project"
    with Project.create(path, "healthy") as project:
        original = project.environments.opening_id
        history = project.environments.list()
    orphan = installed / "tornado-6.6.1.dist-info"
    (orphan / "licenses").mkdir(parents=True)
    (orphan / "licenses" / "LICENSE").write_text("license", encoding="utf-8")
    with pytest.raises(InvalidEnvironmentError, match=r"tornado-6\.6\.1\.dist-info.*missing METADATA") as caught:
        Project.open(path)
    assert str(installed) not in str(caught.value)
    assert "require_valid_environment=False" in str(caught.value)
    manifest = path / ".teal" / "manifest.json"
    before = manifest.read_bytes()
    with pytest.raises(InvalidEnvironmentError):
        Project.create(path, "replacement", delete_existing=True)
    assert manifest.read_bytes() == before
    new_path = tmp_path / "new"
    with pytest.raises(InvalidEnvironmentError):
        Project.create(new_path, "new")
    assert not new_path.exists()
    with Project.open(path, require_valid_environment=False) as project:
        assert project.environments.opening_id is None
        assert project.environments.default is None
        assert project.environments.resolve() is None
        assert not project.environments.equivalent_executor_identities(None, None)
        assert [r["environment_id"] for r in project.environments.list()] == [
            r["environment_id"] for r in history
        ]
        shutil.rmtree(orphan)
        source = project.read_csv(_csv(tmp_path), text_fields="text", metadata_fields=None)
        assert project.environments.opening_id == original
        assert project.operation_for_artifact(source)["environment_id"] == original
        assert len(project.environments.list()) == len(history)


def test_multiple_real_metadata_failures_and_no_credential_disclosure(installed):
    bad = _metadata(installed, "bad-origin", "1.0")
    (bad / "direct_url.json").write_text(
        '{"url":"https://user:secret@example.invalid", "vcs_info": []}',
        encoding="utf-8",
    )
    missing = installed / "bad-name-1.0.dist-info"
    missing.mkdir()
    (missing / "METADATA").write_text(
        "Metadata-Version: 2.1\nVersion: 1.0\n", encoding="utf-8",
    )
    missing_version = installed / "bad-version-1.0.dist-info"
    missing_version.mkdir()
    (missing_version / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: bad-version\n", encoding="utf-8",
    )
    unreadable = installed / "bad-unreadable-1.0.dist-info"
    unreadable.mkdir()
    (unreadable / "METADATA").mkdir()
    with pytest.raises(InvalidEnvironmentError) as caught:
        env.observe_environment()
    message = str(caught.value)
    assert "bad-origin-1.0.dist-info" in message
    assert "bad-name-1.0.dist-info" in message
    assert "bad-version-1.0.dist-info" in message
    assert "bad-unreadable-1.0.dist-info" in message
    assert "secret" not in message
    assert str(installed) not in message


def test_degenerate_operations_separate_permissions_and_nullable_provenance(tmp_path, installed):
    orphan = installed / "tornado-6.6.1.dist-info"
    orphan.mkdir()
    csv = _csv(tmp_path)
    path = tmp_path / "degenerate"
    with Project.create(path, "degenerate", require_valid_environment=False) as project:
        assert project.environments.list() == []
        before = project.storage.manifest_path.read_bytes()
        with pytest.raises(InvalidEnvironmentError):
            project.read_csv(csv, text_fields="text", metadata_fields=None)
        assert project.storage.manifest_path.read_bytes() == before
        source = project.read_csv(
            csv, text_fields="text", metadata_fields=None, alias="source",
            require_valid_environment=False,
        )
        _assert_unknown(project, source)
        reused = project.read_csv(csv, text_fields="text", metadata_fields=None, alias="source")
        assert reused.artifact_id == source.artifact_id
        with pytest.raises(InvalidEnvironmentError):
            project.translate(TextLength({"text": "words"}), source)
        with pytest.raises(EnvironmentNotFoundError):
            project.translate(
                TextLength({"text": "words"}), source, environment="unregistered",
                require_valid_environment=False,
            )
        output = project.translate(
            TextLength({"text": "words"}), source, alias="length",
            require_valid_environment=False,
        )["output"]
        operation = _assert_unknown(project, output)
        attempts = project.execution_attempts(operation["operation_id"])
        assert attempts[-1]["environment_id"] is None
        assert attempts[-1]["platform_id"] == project.platforms.opening_id
        assert project.translate(
            TextLength({"text": "words"}), source, alias="length",
        )["output"].artifact_id == output.artifact_id
        with pytest.raises(InvalidEnvironmentError):
            project.sample(source, n=1)
        sample = project.sample(source, n=1, require_valid_environment=False)
        _assert_unknown(project, sample)
        with pytest.raises(InvalidEnvironmentError):
            project.translate(FeatureMatrix(), output)
        matrix = project.translate(
            FeatureMatrix(data_columns=False, metadata_columns=["text_words"]),
            output, require_valid_environment=False,
        )["output"]
        _assert_unknown(project, matrix)
        for artifact in project.split(
            source, proportions=(0.5, 0.5), random_state=1,
            require_valid_environment=False,
        ).values():
            _assert_unknown(project, artifact)
        keyed = project.from_keyed_frame(
            source, pd.DataFrame({"row_id": [0, 1], "score": [0.1, 0.2]}),
            data_fields="score", require_valid_environment=False,
        )
        _assert_unknown(project, keyed)
        assert project.environments.list() == []
    with Project.open(path, require_valid_environment=False) as reopened:
        assert reopened.environments.list() == []
        assert reopened.get_artifact("length").artifact_id == output.artifact_id


def test_pipeline_stages_require_independent_permission(tmp_path, installed):
    with Project.create(tmp_path / "pipeline", "pipeline") as project:
        source = project.read_csv(_csv(tmp_path), text_fields="text", metadata_fields=None)
        pipeline = Pipeline()
        stage = pipeline.add("lengths", TextLength({"text": "words"}), source=pipeline.input)
        pipeline.output("output", stage["output"])
        (installed / "tornado-6.6.1.dist-info").mkdir()
        with pytest.raises(InvalidEnvironmentError):
            project.run_pipeline(pipeline, source)
        output = project.run_pipeline(
            pipeline, source, require_valid_environment=False,
        )["output"]
        _assert_unknown(project, output)


def test_unknown_checkpoint_identity_never_authorizes_recovery(tmp_path, installed, monkeypatch):
    from text_analysis_lab.core import translate as translation

    (installed / "tornado-6.6.1.dist-info").mkdir()
    with Project.create(tmp_path / "resume", "resume", require_valid_environment=False) as project:
        source = project.read_csv(
            _csv(tmp_path), text_fields="text", metadata_fields=None,
            require_valid_environment=False,
        )

        def interrupt(**kwargs):
            raise KeyboardInterrupt()

        monkeypatch.setattr(translation, "_run_repeated_plan", interrupt)
        with pytest.raises(KeyboardInterrupt):
            project.translate(
                TextLength({"text": "words"}), source,
                require_valid_environment=False,
            )
        operation = project.list_operations()[-1]
        assert operation["environment_id"] is None
        assert project.execution_attempts(operation["operation_id"])
        with pytest.raises(OperatorError, match="unknown execution environment"):
            project.resume_operation(operation["operation_id"], require_valid_environment=False)


def test_every_structural_entrypoint_rejects_before_writes(tmp_path, installed):
    path = tmp_path / "all-entrypoints"
    with Project.create(path, "entrypoints") as project:
        csv = _csv(tmp_path)
        source = project.read_csv(csv, text_fields="text", metadata_fields=None)
        (installed / "tornado-6.6.1.dist-info").mkdir()
        frame = pd.DataFrame({"row_id": [0, 1], "score": [0.1, 0.2]})
        requests = [
            lambda: project.read_csv(csv, text_fields="text", metadata_fields=None),
            lambda: project.read_csv_folder(tmp_path, text_fields="text", metadata_fields=None),
            lambda: project.read_excel(csv, text_fields="text", metadata_fields=None),
            lambda: project.read_excel_folder(tmp_path, text_fields="text", metadata_fields=None),
            lambda: project.read_jsonl(csv, text_fields="text", metadata_fields=None),
            lambda: project.read_parquet(csv, text_fields="text", metadata_fields=None),
            lambda: project.folder_inventory(tmp_path),
            lambda: project.subset(source, lambda rows: [True] * len(rows)),
            lambda: project.feature_subset(source, lambda rows: [True] * len(rows)),
            lambda: project.set_primary_keys(source, levels={}, leaf_key="row_id"),
            lambda: project.collapse_runs(source, by="row_id"),
            lambda: project.select_keys(source, [0]),
            lambda: project.sample(source, n=1),
            lambda: project.restrict(source, to=source),
            lambda: project.aggregate(source, to_key="row_id"),
            lambda: project.split(source),
            lambda: project.probability_sample(source, n=1),
            lambda: project.probability_split(source, n=1),
            lambda: project.register_external(frame, primary_key="row_id", data_fields="score"),
            lambda: project.from_keyed_frame(source, frame, data_fields="score"),
            lambda: project.attach_metadata(source, frame, metadata_fields="score"),
            lambda: project.binary_code(
                source, text_source=source, text_field="text", instructions="Code text",
            ),
            lambda: project.merge([source]),
            lambda: project.join(source),
        ]
        baseline = project.storage.manifest_path.read_bytes()
        operations = project.list_operations()
        operators = project.list_operators()
        artifacts = project.list_artifacts()
        for request in requests:
            with pytest.raises(InvalidEnvironmentError):
                request()
            assert project.storage.manifest_path.read_bytes() == baseline
            assert project.list_operations() == operations
            assert project.list_operators() == operators
            assert project.list_artifacts() == artifacts


def test_linked_geco_label_exports_respect_independent_permission(tmp_path, installed, monkeypatch):
    from text_analysis_lab.integrations.geco import LinkedGeCoWorkspace

    with Project.create(tmp_path / "geco", "geco", require_valid_environment=False) as project:
        assert project.environments.opening_id is not None
        source = project.read_csv(_csv(tmp_path), text_fields="text", metadata_fields=None)
        current = {"frame": pd.DataFrame({"row_id": [0, 1], "label": [1, 0]})}
        calls = {"export": 0, "query": 0}

        def export(code):
            calls["export"] += 1
            return current["frame"].copy()

        original_query = type(source).query

        def query(self, *args, **kwargs):
            calls["query"] += 1
            return original_query(self, *args, **kwargs)

        monkeypatch.setattr(type(source), "query", query)
        workspace = LinkedGeCoWorkspace(
            SimpleNamespace(project=project),
            {"name": "audit", "documents_artifact_id": source.artifact_id,
             "mode": "focus_coder", "codes": [{"name": "quality", "code_id": 1}]},
            SimpleNamespace(export_codes=export), None,
        )
        (installed / "tornado-6.6.1.dist-info").mkdir()
        before = project.list_operations()
        with pytest.raises(InvalidEnvironmentError):
            workspace.export_codes(1, alias="labels")
        with pytest.raises(InvalidEnvironmentError):
            workspace.export_focus_labels(alias="focus")
        assert calls == {"export": 0, "query": 0}
        assert project.list_operations() == before

        labels = workspace.export_codes(
            1, alias="labels", require_valid_environment=False,
        )
        _assert_unknown(project, labels)
        focus = workspace.export_focus_labels(
            alias="focus", require_valid_environment=False,
        )
        _assert_unknown(project, focus)
        assert calls["export"] == 2
        assert calls["query"] > 0
        before = project.list_operations()
        baseline = calls.copy()
        # Current judgments are now empty. Reuse must not query or export them.
        current["frame"] = current["frame"].iloc[:0]
        assert workspace.export_codes(1, alias="labels").artifact_id == labels.artifact_id
        assert workspace.export_focus_labels(alias="focus").artifact_id == focus.artifact_id
        with pytest.raises(InvalidEnvironmentError):
            workspace.export_codes(1, alias="labels", overwrite=True)
        with pytest.raises(InvalidEnvironmentError):
            workspace.export_focus_labels(alias="focus", overwrite=True)
        assert calls == baseline
        assert project.list_operations() == before

        # Permitted overwrite still enforces the existing completeness rules.
        from text_analysis_lab.integrations.geco import GeCoIntegrationError

        with pytest.raises(GeCoIntegrationError, match="no current atomic"):
            workspace.export_codes(
                1, alias="labels", overwrite=True, require_valid_environment=False,
            )
        with pytest.raises(GeCoIntegrationError, match="unlabeled or Unsure"):
            workspace.export_focus_labels(
                alias="focus", overwrite=True, require_valid_environment=False,
            )
        assert project.list_operations() == before
        current["frame"] = pd.DataFrame({"row_id": [0, 1], "label": [0, 1]})
        new_labels = workspace.export_codes(
            1, alias="labels", overwrite=True, require_valid_environment=False,
        )
        new_focus = workspace.export_focus_labels(
            alias="focus", overwrite=True, require_valid_environment=False,
        )
        assert new_labels.artifact_id != labels.artifact_id
        assert new_focus.artifact_id != focus.artifact_id
        _assert_unknown(project, new_labels)
        _assert_unknown(project, new_focus)


def test_explicit_selected_local_drift_never_falls_back_to_unknown(tmp_path, installed, monkeypatch):
    from text_analysis_lab.core import project as project_module
    from text_analysis_lab.core.environments import EnvironmentRegistryError

    with Project.create(tmp_path / "drift", "drift") as project:
        source = project.read_csv(_csv(tmp_path), text_fields="text", metadata_fields=None)
        selected = project.environments.opening_id
        original = project_module._translate

        def change_installation(*args, **kwargs):
            (installed / "tornado-6.6.1.dist-info").mkdir()
            return original(*args, **kwargs)

        monkeypatch.setattr(project_module, "_translate", change_installation)
        before = project.list_operations()
        with pytest.raises(EnvironmentRegistryError, match="Selected environment"):
            project.translate(
                TextLength({"text": "words"}), source,
                environment=selected, require_valid_environment=False,
            )
        assert project.list_operations() == before
        assert project.environments.opening_id is None


@pytest.mark.parametrize("origin, reason", [
    ({}, "exactly one"),
    ({"archive_info": {}, "vcs_info": {"vcs": "git", "commit_id": "a" * 40}}, "exactly one"),
    ({"vcs_info": {"vcs": "unsupported", "commit_id": "a" * 40}}, "unsupported VCS"),
    ({"vcs_info": {"vcs": "git"}}, "commit ID"),
    ({"archive_info": {"hash": "not-a-hash"}}, "malformed archive hash"),
    ({"vcs_info": {"vcs": "git", "commit_id": "a" * 40, "requested_revision": 1}}, "requested revision"),
])
def test_invalid_direct_origin_refuses_registration_and_repair_preserves_identity(
    tmp_path, installed, origin, reason,
):
    directory = _metadata(installed, "origin-probe", "1.0")
    direct = directory / "direct_url.json"
    url = "https://user:private-token@example.invalid/demo.whl"
    healthy = json.dumps({"url": url, "archive_info": {}})
    direct.write_text(healthy, encoding="utf-8")
    path = tmp_path / "project"
    with Project.create(path, "healthy") as project:
        identity = project.environments.opening_id
        original = project.environments.get(identity)["observation"]
        assert {"name": "origin-probe", "version": "1.0", "direct_install": True} in original["distributions"]
    direct.write_text(json.dumps({"url": url, **origin}), encoding="utf-8")
    with pytest.raises(InvalidEnvironmentError, match=reason) as caught:
        Project.open(path)
    assert "origin-probe-1.0.dist-info" in str(caught.value)
    assert "private-token" not in str(caught.value)
    assert str(installed) not in str(caught.value)
    with pytest.raises(InvalidEnvironmentError, match=reason):
        Project.create(tmp_path / "new", "new")
    assert not (tmp_path / "new").exists()
    with Project.create(tmp_path / "opted-out", "opted-out", require_valid_environment=False) as project:
        assert project.environments.opening_id is None
        assert project.environments.list() == []
    with Project.open(path, require_valid_environment=False) as project:
        assert project.environments.opening_id is None
        assert len(project.environments.list()) == 1
        direct.write_text(healthy, encoding="utf-8")
        project.environments.refresh_local()
        assert project.environments.opening_id == identity
        assert project.environments.get(identity)["observation"] == original
        assert len(project.environments.list()) == 1


def test_fresh_strict_alias_rejects_before_translator_hooks(tmp_path, installed, monkeypatch):
    from text_analysis_lab.core.split import RandomSplitTranslator

    with Project.create(tmp_path / "translation", "translation") as project:
        source = project.read_csv(_csv(tmp_path), text_fields="text", metadata_fields=None)
        existing = project.translate(TextLength({"text": "words"}), source, alias="length")["output"]
        aliases = {"train": "train_docs", "test": "test_docs"}
        bundle = project.split(source, proportions=(0.5, 0.5), alias=aliases, random_state=7)
        (installed / "tornado-6.6.1.dist-info").mkdir()
        translator = TextLength({"text": "words"})
        assert translator.operator_id is None
        before = project.list_operations()
        baseline = project.storage.manifest_path.read_bytes()
        calls = []

        def forbidden(*args, **kwargs):
            calls.append("hook")
            raise AssertionError("strict fresh translation invoked a translator hook")

        with monkeypatch.context() as patch:
            for name in ("prepare_for_translation", "validate_operation_params",
                         "input_request", "translation_passes", "output_specs"):
                patch.setattr(TextLength, name, forbidden)
            with pytest.raises(InvalidEnvironmentError):
                project.translate(translator, source, alias="fresh")
            patch.setattr(RandomSplitTranslator, "input_request", forbidden)
            with pytest.raises(AliasBundleError, match="partially present"):
                project.split(source, alias={"train": "train_docs", "test": "missing"})
        assert calls == []
        assert translator.operator_id is None
        assert translator._input_labels == {}
        assert project.list_operations() == before
        assert project.storage.manifest_path.read_bytes() == baseline
        assert project.translate(translator, source, alias="length")["output"].artifact_id == existing.artifact_id
        reused = project.split(source, alias=aliases)
        assert {k: a.artifact_id for k, a in reused.items()} == {k: a.artifact_id for k, a in bundle.items()}
        with pytest.raises(AliasBundleError, match="complete output bundle"):
            project.split(source, alias={"train": "train_docs"})
        assert project.list_operations() == before
        fresh = project.translate(
            TextLength({"text": "words"}), source, alias="fresh",
            require_valid_environment=False,
        )["output"]
        _assert_unknown(project, fresh)
