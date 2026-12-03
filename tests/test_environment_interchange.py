"""Independent recipe export regressions (no interpreter or registry required)."""
from __future__ import annotations

import hashlib
import json

import pytest

from text_analysis_lab.core import environment_interchange as interchange


def observation(*rows):
    return {
        "python": {"implementation": "cpython", "version": "3.11.15"},
        "distributions": list(rows),
    }


def test_historical_inventory_requirements(tmp_path):
    observed = observation(
        {"name": "Example_Pkg", "version": "1.0+cpu"},
        {"name": "aaa", "version": "2"},
    )
    file = interchange.export_observation(
        observed, tmp_path / "recipe", format="pip-freeze",
    )
    assert file.read_text() == "aaa==2\nexample-pkg==1.0+cpu\n"
    metadata = json.loads((file.parent / "environment.json").read_text())
    assert metadata["python"]["version"] == "3.11.15"
    assert metadata["sha256"] == hashlib.sha256(file.read_bytes()).hexdigest()
    assert metadata["relationship"] == "generated_from_observation"


@pytest.mark.parametrize("row", [
    {"name": "example", "version": "1", "editable": True},
    {"name": "example", "version": "1", "local_install": True},
    {"name": "example", "version": "1", "direct_install": True},
])
def test_unsupported_origin_does_not_write(tmp_path, row):
    destination = tmp_path / "recipe"
    with pytest.raises(interchange.EnvironmentExportError):
        interchange.export_observation(observation(row), destination, format="requirements")
    assert not destination.exists()


def test_git_reference_retains_commit():
    commit = "a" * 40
    observed = observation({
        "name": "example", "version": "1", "direct_install": True,
        "vcs": "git", "vcs_commit": commit,
    })
    recipe = interchange.observation_recipe(
        observed, sources={"example": "https://github.com/example/example.git"},
    )
    assert interchange.requirements_text(recipe) == (
        "example @ git+https://github.com/example/example.git@" + commit + "\n"
    )
    with pytest.raises(interchange.EnvironmentExportError, match="public HTTPS"):
        interchange.observation_recipe(
            observed, sources={"example": "https://secret@github.com/example/example.git"},
        )


def test_duplicate_inventory_not_collapsed():
    with pytest.raises(interchange.EnvironmentExportError, match="Duplicate"):
        interchange.observation_recipe(observation(
            {"name": "a_b", "version": "1"},
            {"name": "a-b", "version": "2"},
        ))


def test_generated_lock_rejects_substitution():
    recipe = interchange.observation_recipe(observation({"name": "example", "version": "1"}))
    lock = b'[[package]]\nname="example"\nversion="2"\nsource={registry="https://pypi.org/simple"}\n'
    with pytest.raises(interchange.EnvironmentExportError, match="differs"):
        interchange._verify_generated_lock(lock, recipe)


def test_generated_lock_retains_pins_and_conditional_additions():
    recipe = interchange.observation_recipe(observation({"name": "example", "version": "1"}))
    lock = (
        b'[[package]]\nname="example"\nversion="1"\nsource={registry="https://pypi.org/simple"}\n'
        b'[[package]]\nname="conditional"\nversion="2"\nsource={registry="https://pypi.org/simple"}\n'
    )
    interchange._verify_generated_lock(lock, recipe)


def test_legacy_recipe_is_not_observation():
    with pytest.raises(interchange.EnvironmentExportError, match="actual installed"):
        interchange.observation_recipe({"kind": "portable_locked", "lock": {}})
