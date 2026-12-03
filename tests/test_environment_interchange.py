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


def test_companion_checksum_and_source_verification(tmp_path):
    commit = "a" * 40
    observed = observation({
        "name": "example", "version": "1", "direct_install": True,
        "vcs": "git", "vcs_commit": commit,
    })
    file = interchange.export_observation(
        observed, tmp_path / "recipe", format="requirements",
        sources={"example": "https://github.com/example/example.git"},
    )
    raw = file.read_bytes()
    companion_raw = (file.parent / "environment.json").read_bytes()
    companion = interchange.parse_companion(companion_raw, raw, is_lock=False)
    interchange.verify_installed_companion(observed, companion)
    with pytest.raises(interchange.EnvironmentExportError, match="checksum"):
        interchange.parse_companion(companion_raw, raw + b"\n", is_lock=False)
    with pytest.raises(interchange.EnvironmentExportError, match="Git commit"):
        interchange.verify_installed_companion(
            observation({"name": "example", "version": "1", "vcs": "git", "vcs_commit": "b" * 40}),
            companion,
        )


def test_active_exact_pins_do_not_accept_local_build_substitution():
    with pytest.raises(interchange.EnvironmentExportError, match="exact pin"):
        interchange.verify_requirements_pins(
            observation({"name": "example", "version": "1+cpu"}), b"example==1\n",
        )
    interchange.verify_requirements_pins(observation(), b'example==1; python_version < "2"\n')


@pytest.mark.parametrize("source", [
    'directory = "../private"',
    'registry = "https://user:password@example.com/simple"',
    'registry = "https://example.com/simple?token=secret"',
    'url = "file:///home/private/package.whl"',
])
def test_unsafe_lock_sources_are_not_exported(tmp_path, source):
    raw = ('[[package]]\nname="example"\nversion="1"\nsource={' + source + '}\n').encode()
    with pytest.raises(interchange.EnvironmentExportError):
        interchange.export_retained_lock(observation(), raw, tmp_path / "recipe")
    assert not (tmp_path / "recipe").exists()


@pytest.mark.acceptance
def test_real_generated_and_retained_lock_roundtrip(tmp_path, monkeypatch):
    import os
    import platform
    import subprocess
    import sys

    from text_analysis_lab import Project
    from text_analysis_lab.core import external_environments

    if os.environ.get("TEAL_REAL_MANAGED_ACCEPTANCE") != "1":
        pytest.skip("Real managed environments acceptance is opt-in.")
    monkeypatch.setenv("TEAL_MANAGED_ENVIRONMENTS_HOME", str(tmp_path / "cache"))
    python = platform.python_version()
    source = tmp_path / "requirements.txt"
    source.write_text("packaging==25.0\n", encoding="utf-8")
    with Project.create(tmp_path / "research", "roundtrip") as project:
        original = project.environments.create_from_file(source, python=python)
        observed = project.environments.get(original["environment_id"])["observation"]
        generated = interchange.export_observation(observed, tmp_path / "generated")
        recreated = project.environments.create_from_file(generated)
        assert recreated["environment_id"] == original["environment_id"]
        retained = external_environments.export_cached_lock(observed, tmp_path / "retained")
        assert retained.read_bytes() == generated.read_bytes()
        assert project.environments.create_from_file(retained)["environment_id"] == original["environment_id"]

        # A real universal lock selects different packages on Linux and Windows.
        external = tmp_path / "conditional"
        external.mkdir()
        (external / "pyproject.toml").write_text(
            '[project]\nname = "conditional-example"\nversion = "0.1.0"\n'
            'requires-python = ">=3.11"\n'
            'dependencies = ["packaging==25.0", "colorama==0.4.6; sys_platform == \'win32\'"]\n',
            encoding="utf-8",
        )
        subprocess.run(["uv", "lock", "--directory", str(external)], check=True)
        conditional = project.environments.create_from_file(external / "uv.lock", python=python)
        conditional_observed = project.environments.get(conditional["environment_id"])["observation"]
        names = {row["name"] for row in conditional_observed["distributions"]}
        assert ("colorama" in names) == (sys.platform == "win32")
        assert (conditional["environment_id"] != original["environment_id"]) == (sys.platform == "win32")


def test_requirements_export_has_canonical_bytes_and_checks_crlf(tmp_path):
    observed = observation({"name": "example", "version": "1"})
    file = interchange.export_observation(
        observed, tmp_path / "recipe", format="requirements",
    )
    raw = file.read_bytes()
    assert raw == b"example==1\n"
    companion = json.loads((file.parent / "environment.json").read_bytes())
    crlf = raw.replace(b"\n", b"\r\n")
    with pytest.raises(interchange.EnvironmentExportError, match="checksum"):
        interchange.parse_companion(json.dumps(companion).encode(), crlf, is_lock=False)
    companion["sha256"] = hashlib.sha256(crlf).hexdigest()
    parsed = interchange.parse_companion(json.dumps(companion).encode(), crlf, is_lock=False)
    interchange.verify_installed_companion(observed, parsed)


def test_frozen_graph_requires_all_and_only_active_packages():
    raw = b'example==1\nconditional==2; python_version < "2"\n'
    interchange.verify_requirements_pins(
        observation({"name": "example", "version": "1"}), raw, strict_lock=True,
    )
    with pytest.raises(interchange.EnvironmentExportError, match="omitted"):
        interchange.verify_requirements_pins(observation(), raw, strict_lock=True)
    with pytest.raises(interchange.EnvironmentExportError, match="outside the active"):
        interchange.verify_requirements_pins(
            observation({"name": "example", "version": "1"},
                        {"name": "conditional", "version": "2"}), raw, strict_lock=True,
        )


@pytest.mark.acceptance
def test_real_git_source_recipe_roundtrip(tmp_path, monkeypatch):
    import os
    import platform
    from text_analysis_lab import Project

    if os.environ.get("TEAL_REAL_MANAGED_ACCEPTANCE") != "1":
        pytest.skip("Real managed environments acceptance is opt-in.")
    monkeypatch.setenv("TEAL_MANAGED_ENVIRONMENTS_HOME", str(tmp_path / "cache"))
    commit = "f58537628042c7f29780b9d33f31597e7fc9d664"  # packaging 25.0
    origin = "https://github.com/pypa/packaging.git"
    req = tmp_path / "requirements.txt"
    req.write_bytes(f"packaging @ git+{origin}@{commit}\n".encode())
    with Project.create(tmp_path / "research", "git") as project:
        first = project.environments.create_from_file(req, python=platform.python_version())
        row = project.environments.get(first["environment_id"])
        package = next(d for d in row["observation"]["distributions"] if d["name"] == "packaging")
        assert package["vcs_commit"] == commit
        assert package["version"] == "25.0"
        export = project.environments.export(
            tmp_path / "git-export", environment=first["environment_id"],
            sources={"packaging": origin},
        )
        second = project.environments.create_from_file(export)
        assert second["environment_id"] == first["environment_id"]


@pytest.mark.acceptance
def test_real_interchange_transfer(tmp_path, monkeypatch):
    import os
    import platform
    import subprocess
    import sys
    from pathlib import Path
    from text_analysis_lab import Project

    output = os.environ.get("TEAL_INTERCHANGE_TRANSFER_OUTPUT")
    delivered = os.environ.get("TEAL_INTERCHANGE_TRANSFER_INPUT")
    if not (output or delivered):
        pytest.skip("Cross-platform interchange transfer is opt-in.")
    monkeypatch.setenv("TEAL_MANAGED_ENVIRONMENTS_HOME", str(tmp_path / "cache"))
    with Project.create(tmp_path / "research", "transfer") as project:
        if output:
            assert sys.platform == "linux"
            external = tmp_path / "conditional"
            external.mkdir()
            (external / "pyproject.toml").write_text(
                '[project]\nname = "transfer-example"\nversion = "0.1.0"\n'
                'requires-python = ">=3.11"\n'
                'dependencies = ["packaging==25.0", "colorama==0.4.6; sys_platform == \'win32\'"]\n',
                encoding="utf-8",
            )
            subprocess.run(["uv", "lock", "--directory", str(external)], check=True)
            first = project.environments.create_from_file(external / "uv.lock", python=platform.python_version())
            row = project.environments.get(first["environment_id"])
            assert {d["name"] for d in row["observation"]["distributions"]} == {"packaging"}
            export = project.environments.export(output, environment=first["environment_id"])
            assert export.read_bytes() == (external / "uv.lock").read_bytes()
            (Path(output) / "origin.json").write_text(
                json.dumps({"environment_id": first["environment_id"], "python": first["python"]}),
                encoding="utf-8",
            )
        else:
            assert sys.platform == "win32"
            directory = Path(delivered)
            origin = json.loads((directory / "origin.json").read_bytes())
            imported = project.environments.create_from_file(directory / "uv.lock")
            row = project.environments.get(imported["environment_id"])
            assert imported["python"] == origin["python"]
            assert {d["name"] for d in row["observation"]["distributions"]} == {"packaging", "colorama"}
            assert imported["environment_id"] != origin["environment_id"]


@pytest.mark.parametrize("format", ["requirements", "pip-freeze"])
@pytest.mark.parametrize("empty", [False, True])
def test_generated_snapshot_rejects_unpinned_names(tmp_path, format, empty):
    original = observation(*([] if empty else [{"name": "example", "version": "1"}]))
    path = interchange.export_observation(original, tmp_path / "snapshot", format=format)
    companion = interchange.parse_companion(
        (path.parent / "environment.json").read_bytes(), path.read_bytes(), is_lock=False,
    )
    interchange.verify_installed_companion(original, companion)
    # Duplicate same-version metadata remains part of the observed inventory;
    # a name-set check must not change B's observation normalization.
    if not empty:
        duplicate = observation(*original["distributions"], {"name": "example", "version": "1"})
        interchange.verify_installed_companion(duplicate, companion)
    extra = observation(*original["distributions"], {"name": "transitive", "version": "2"})
    with pytest.raises(interchange.EnvironmentExportError, match="outside the exported snapshot: transitive"):
        interchange.verify_installed_companion(extra, companion)


def test_generated_uv_companion_allows_conditional_additions():
    original = observation({"name": "example", "version": "1"})
    companion = {
        **interchange.observation_recipe(original),
        "relationship": "generated_from_observation", "format": "uv.lock",
    }
    installed = observation(*original["distributions"], {"name": "conditional", "version": "2"})
    interchange.verify_installed_companion(installed, companion)
    # The existing strict frozen graph check, not the companion alone,
    # determines whether that extra package is actually applicable.
    interchange.verify_requirements_pins(
        installed, b"example==1\nconditional==2\n", strict_lock=True,
    )
