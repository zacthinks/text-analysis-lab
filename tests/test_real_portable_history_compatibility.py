"""Opt-in acceptance against genuine released v0.14.0 project history."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from text_analysis_lab import Project
from text_analysis_lab.core.environments import EnvironmentRegistryError
from text_analysis_lab.translators import TextLength

BASELINE = "f532afd2d11c6cce91c2c8ebe4a67b55172f4186"

pytestmark = [
    pytest.mark.acceptance,
    pytest.mark.skipif(
        os.environ.get("TEAL_REAL_PORTABLE_HISTORY") != "1",
        reason="Set TEAL_REAL_PORTABLE_HISTORY=1 to install the pinned historical release.",
    ),
]


def _run(args):
    result = subprocess.run(args, capture_output=True, text=True, timeout=1200)
    assert result.returncode == 0, (
        f"Failed {args!r}\n{result.stdout[-3000:]}\n{result.stderr[-3000:]}"
    )


def _assert_history(project, expected):
    for table, original in expected["rows"].items():
        current = [dict(row) for row in project.catalog.con.execute(
            f"SELECT * FROM {table}"
        )]
        for row in original:
            assert row in current, (table, row)
        if table == "environment_realizations":
            assert len(current) == len(original)
    for operation_id, descriptor in expected["descriptors"].items():
        assert project.storage.operation_descriptor_path(operation_id).read_text(
            encoding="utf-8"
        ) == descriptor
    assert project.environments.get("legacy_recipe")["environment_id"] == expected["portable_id"]
    assert project.environments.get("legacy_installation")["environment_id"] == expected["observed_id"]
    assert project.resolve_operator_id("legacy_words_operator") == expected["words_operator_id"]


def test_released_portable_history_survives_observed_registry_upgrade(tmp_path):
    venv = tmp_path / "legacy-env"
    _run(["uv", "venv", str(venv), "--python", sys.executable])
    old_python = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    _run(["uv", "pip", "install", "--python", str(old_python),
          "text-analysis-lab @ git+https://github.com/zacthinks/text-analysis-lab.git@" + BASELINE])
    root = tmp_path / "historical-project"
    fixture = Path(__file__).parent / "fixtures" / "legacy_portable_environment_fixture.py"
    _run([str(old_python), "-I", str(fixture), str(root)])
    expected = json.loads((tmp_path / "portable-history-expected.json").read_text(encoding="utf-8"))

    with Project.open(root) as project:
        _assert_history(project, expected)
        assert project.environments.opening_id is not None
        assert project.environments.opening_id != expected["portable_id"]
        assert project.environments.default["environment_id"] == project.environments.opening_id
        for selector in ("legacy_recipe", expected["portable_id"]):
            with pytest.raises(EnvironmentRegistryError):
                project.environments.set_default(selector)
            with pytest.raises(EnvironmentRegistryError):
                project.environments.bind_interpreter(selector, old_python)
            with pytest.raises(EnvironmentRegistryError):
                project.environments.resolve(selector)
        source = project.get_artifact("legacy_source")
        words = project.get_artifact("legacy_words")
        counts = project.get_artifact("legacy_counts")
        assert source.artifact_id == expected["source_id"]
        assert words.artifact_id == expected["words_id"]
        assert counts.artifact_id == expected["counts_id"]
        assert list(counts.get_data_columns()) == expected["counts_columns"]
        assert counts.get_matrix().toarray().tolist() == expected["counts_matrix"]
        restored = project.get_operator(expected["words_operator_id"])
        assert isinstance(restored, TextLength)

        before = {row["operation_id"] for row in project.list_operations()}
        output = project.translate(TextLength({"text": "characters"}), source)["output"]
        operation = project.operation_for_artifact(output)
        assert operation["operation_id"] not in before
        assert operation["environment_id"] == project.environments.opening_id
        assert operation["platform_id"] == project.platforms.opening_id
        attempts = project.execution_attempts(operation["operation_id"])
        assert attempts and attempts[-1]["environment_id"] == project.environments.opening_id
        assert attempts[-1]["platform_id"] == project.platforms.opening_id
        _assert_history(project, expected)
        recipes = [
            row["environment_id"] for row in project.environments.list()
            if row["observation"].get("kind") == "portable_locked"
        ]
        assert recipes == [expected["portable_id"]]

    with Project.open(root) as reopened:
        _assert_history(reopened, expected)
        assert reopened.environments.opening_id != expected["portable_id"]
