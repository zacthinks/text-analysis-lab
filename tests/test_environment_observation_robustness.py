"""Real malformed installed metadata must not prevent ordinary project use."""

from __future__ import annotations

import hashlib
import json
import sys
from importlib import metadata
from pathlib import Path

import pytest

from text_analysis_lab import Project
from text_analysis_lab.core import environments as env
from text_analysis_lab.core import managed_environments as managed
from text_analysis_lab.core import portable_locks
from text_analysis_lab.core import secondary_coordinator as secondary
from text_analysis_lab.translators import TextLength


def _metadata(directory: Path, name: str, version: str = "1.0") -> Path:
    dist = directory / (name.replace("-", "_") + "-" + version + ".dist-info")
    dist.mkdir()
    path = dist / "METADATA"
    path.write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("defect", ["name", "version", "origin-json", "origin-object", "origin-url"])
def test_project_open_with_incomplete_installed_metadata(tmp_path, monkeypatch, defect):
    site = tmp_path / "packages"
    site.mkdir()
    meta = _metadata(site, "teal-hotfix-test")
    original = meta.read_text(encoding="utf-8")
    origin = meta.parent / "direct_url.json"
    monkeypatch.syspath_prepend(str(site))
    healthy = env.observe_environment()
    assert "incomplete_distributions" not in healthy
    assert env.fingerprint_observation(healthy) == hashlib.sha256(
        env._canonical_json(healthy).encode("utf-8")
    ).hexdigest()
    path = tmp_path / "study"
    with Project.create(path, "study") as project:
        previous = project.environments.default
    if defect == "name":
        meta.write_text(original.replace("Name: teal-hotfix-test\n", ""), encoding="utf-8")
    elif defect == "version":
        meta.write_text(original.replace("Version: 1.0\n", ""), encoding="utf-8")
    elif defect == "origin-json":
        origin.write_text('{"url":"https://user:secret@example.test/private', encoding="utf-8")
    elif defect == "origin-object":
        origin.write_text('["/private/researcher/path"]', encoding="utf-8")
    else:
        origin.write_text('{"url":"https://[secret/private"}', encoding="utf-8")

    with Project.open(path) as project:
        row = project.environments.default
        observed = row["observation"]
        assert observed["incomplete_distributions"] == 1
        assert row["verification_level"] == "observed_incomplete_inventory"
        assert row["environment_id"] != previous["environment_id"]
        assert project.environments.get(previous["environment_id"])["observation"] == healthy
        assert env.normalize_environment(observed) == observed
        assert env.observe_environment() == observed
        assert env.fingerprint_observation(observed) != env.fingerprint_observation(
            {k: v for k, v in observed.items() if k != "incomplete_distributions"}
        )
        inventory = [r for r in observed["distributions"] if r["name"] == "teal-hotfix-test"]
        if defect in {"name", "version"}:
            assert inventory == []
        else:
            assert inventory == [{"name": "teal-hotfix-test", "version": "1.0", "direct_install": True}]
        serialized = json.dumps(observed)
        assert "secret" not in serialized and "/private/researcher/path" not in serialized
        assert str(site) not in serialized
        # Local scientific work still records the actual incomplete observation.
        csv = tmp_path / "source.csv"
        csv.write_text("text\nalpha beta\n", encoding="utf-8")
        source = project.read_csv(csv, text_fields="text", metadata_fields=None)
        output = project.translate(TextLength({"text": "words"}), source)["output"]
        assert project.operation_for_artifact(output)["environment_id"] == row["environment_id"]
        with pytest.raises(env.EnvironmentRegistryError, match="incomplete"):
            secondary._probe_payload()
    with Project.open(path) as project:
        assert project.environments.opening_id == row["environment_id"]
    with Project.create(tmp_path / "new-study", "new") as project:
        assert project.environments.opening_id == row["environment_id"]

    # Repair metadata in place. Do not flush the cache: its signature must detect repair.
    meta.write_text(original, encoding="utf-8")
    if origin.exists():
        origin.unlink()
    assert env.observe_environment() == healthy
    with Project.open(path) as project:
        assert project.environments.opening_id == previous["environment_id"]
        assert project.environments.get(row["environment_id"])["observation"] == observed
        assert len(project.environments.list()) == 2


def test_incomplete_observation_cannot_verify_exact_realization(tmp_path, monkeypatch):
    site = tmp_path / "packages"
    site.mkdir()
    teal = _metadata(site, "text-analysis-lab", "0.14.0")
    commit = "a" * 40
    (teal.parent / "direct_url.json").write_text(json.dumps({
        "url": "https://example.test/teal.git",
        "vcs_info": {"vcs": "git", "commit_id": commit},
    }), encoding="utf-8")
    bad = _metadata(site, "broken-hotfix-test")
    bad.write_text("Metadata-Version: 2.1\nName: broken-hotfix-test\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(site))
    # Restrict the real metadata discovery to the synthetic exact lock inventory.
    discover = metadata.distributions
    monkeypatch.setattr(metadata, "distributions", lambda: discover(path=[str(site)]))
    monkeypatch.setattr(env, "_DISTRIBUTION_CACHE", None)
    with Project.create(tmp_path / "study", "study") as project:
        observed = project.environments.default["observation"]
        assert observed["incomplete_distributions"] == 1
        manifest = {"realizations": [{"distributions": observed["distributions"]}]}
        spec = {
            "schema_version": 2, "kind": "portable_locked",
            "python": observed["python"],
            "teal": {"version": observed["teal"]["version"], "source": {"commit": commit}},
            "extras": [],
            "lock": {"kind": "uv", "manifest": manifest,
                     "sha256": hashlib.sha256(env._canonical_json(manifest).encode()).hexdigest()},
        }
        portable = project.environments.register_portable_specification(spec)
        complete = {k: v for k, v in observed.items() if k != "incomplete_distributions"}
        assert project.environments._matches_portable(portable, complete)
        assert not project.environments._matches_portable(portable, observed)
        assert not portable_locks.matches_installed(spec, observed)
        with pytest.raises(env.EnvironmentRegistryError, match="does not match"):
            project.environments.verify_current_portable(portable)
        assert project.environments.opening_id != portable

        # Even a self-consistent child claim cannot promote partial metadata to
        # verified executor identity; the receiver must reject it independently.
        payload = {
            "protocol_version": secondary.PROTOCOL_VERSION, "kind": "probe",
            "environment_id": project.environments.opening_id, "observation": observed,
            "pilot_code_sha256": "test", "teal_version": observed["teal"]["version"],
            "observation_schema_version": observed["schema_version"],
            "python_version": list(sys.version_info[:3]),
        }
        with pytest.raises(env.EnvironmentRegistryError, match="incomplete"):
            secondary._check_probe(project, project.environments.opening_id, payload)
        monkeypatch.setattr(managed, "_pilot_code_digest", lambda: "test")
        monkeypatch.setattr(managed, "_run", lambda *args, **kwargs: (0, payload, ""))
        with pytest.raises(managed.ManagedEnvironmentError, match="incomplete"):
            managed._probe(Path(sys.executable), {})


@pytest.mark.parametrize("value", [0, -1, True, "1", None])
def test_incomplete_marker_is_canonical_and_validated(value):
    observed = {
        "schema_version": 2, "kind": "observed_unlocked",
        "python": {"implementation": "cpython", "version": "3.11.0"},
        "teal": {"version": "0.14.0"}, "distributions": [],
        "incomplete_distributions": value,
    }
    with pytest.raises(env.EnvironmentRegistryError, match="incomplete"):
        env.normalize_environment(observed)
