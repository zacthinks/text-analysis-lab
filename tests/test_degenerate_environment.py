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
from text_analysis_lab.core.errors import OperatorError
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


def test_linked_geco_label_exports_respect_independent_permission(tmp_path, installed):
    from text_analysis_lab.integrations.geco import LinkedGeCoWorkspace

    with Project.create(tmp_path / "geco", "geco", require_valid_environment=False) as project:
        assert project.environments.opening_id is not None
        source = project.read_csv(_csv(tmp_path), text_fields="text", metadata_fields=None)
        coder = SimpleNamespace(
            export_codes=lambda code: pd.DataFrame({"row_id": [0, 1], "label": [1, 0]}),
        )
        manager = SimpleNamespace(project=project)
        workspace = LinkedGeCoWorkspace(
            manager,
            {"name": "audit", "documents_artifact_id": source.artifact_id,
             "mode": "focus_coder", "codes": [{"name": "quality", "code_id": 1}]},
            coder, None,
        )
        (installed / "tornado-6.6.1.dist-info").mkdir()
        before = project.list_operations()
        with pytest.raises(InvalidEnvironmentError):
            workspace.export_codes(1)
        with pytest.raises(InvalidEnvironmentError):
            workspace.export_focus_labels()
        assert project.list_operations() == before

        labels = workspace.export_codes(
            1, alias="labels", require_valid_environment=False,
        )
        _assert_unknown(project, labels)
        focus = workspace.export_focus_labels(
            alias="focus", require_valid_environment=False,
        )
        _assert_unknown(project, focus)
        assert workspace.export_codes(1, alias="labels").artifact_id == labels.artifact_id
        assert workspace.export_focus_labels(alias="focus").artifact_id == focus.artifact_id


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
