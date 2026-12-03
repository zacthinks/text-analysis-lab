"""Generate genuine portable-identity history under released TeAL v0.14.0.

Run with a separate interpreter containing TeAL installed from the pinned
Git commit (not an editable checkout). No candidate TeAL code is imported.
The legacy public registry APIs, not handcrafted SQL, produce the history.
"""
from __future__ import annotations

import json
import sys
from importlib import metadata
from pathlib import Path

import pandas as pd

from text_analysis_lab import Project
from text_analysis_lab.core.environments import (
    _canonical_json,
    _normalize_portable_manifest,
    fingerprint_observation,
    normalize_environment,
    observe_environment,
)
from text_analysis_lab.translators import CountVectorizer, TextLength

import hashlib


BASELINE = "f532afd2d11c6cce91c2c8ebe4a67b55172f4186"


def _rows(project, table):
    # These constant table names belong to the released schema. Capture
    # original raw records, including serialized observation and timestamps.
    return [dict(row) for row in project.catalog.con.execute(f"SELECT * FROM {table}")]


def main(root: Path) -> None:
    if root.exists():
        raise RuntimeError("Refusing to overwrite the historical fixture")
    assert metadata.version("text-analysis-lab") == "0.14.0"
    observation = normalize_environment(observe_environment())
    teal = next(row for row in observation["distributions"]
                if row["name"] == "text-analysis-lab")
    assert teal.get("vcs_commit") == BASELINE, (
        "Install the pinned release via its Git URL, not an editable checkout."
    )
    assert not any(row.get("editable") or row.get("local_install")
                   for row in observation["distributions"])
    manifest = _normalize_portable_manifest({
        "realizations": [{"distributions": observation["distributions"]}],
    })
    specification = {
        "schema_version": 2,
        "kind": "portable_locked",
        "python": observation["python"],
        "teal": {"version": teal["version"],
                 "source": {"vcs": "git", "commit": BASELINE}},
        "extras": [],
        "lock": {
            "kind": "uv",
            "manifest": manifest,
            "sha256": hashlib.sha256(_canonical_json(manifest).encode("utf-8")).hexdigest(),
        },
    }
    source_file = root.parent / "portable-history-documents.csv"
    pd.DataFrame({"text": ["alpha beta", "beta gamma", "gamma gamma"]}).to_csv(
        source_file, index=False,
    )

    with Project.create(root, "legacy_portable_history") as project:
        observed_id = project.environments.opening_id
        assert observed_id == "env_" + fingerprint_observation(observation)
        portable_id = project.environments.register_portable_specification(specification)
        assert observed_id != portable_id
        project.environments.rename(
            project.environments.get(portable_id)["name"], "legacy_recipe",
        )
        project.environments.rename(
            project.environments.get(observed_id)["name"], "legacy_installation",
        )
        source = project.read_csv(source_file, text_fields="text", metadata_fields=None)
        project.add_artifact_alias(source, "legacy_source")

        project.environments.verify_current_portable(portable_id)
        assert project.environments.opening_id == portable_id
        counts_operator = CountVectorizer(text_field="text", min_df=1)
        counts = project.translate(counts_operator, source)["output"]
        project.add_artifact_alias(counts, "legacy_counts")
        words_operator = TextLength({"text": "words"})
        words = project.translate(words_operator, source)["output"]
        project.add_artifact_alias(words, "legacy_words")
        project.add_operator_alias(words_operator.operator_id, "legacy_words_operator")

        portable_operation = project.operation_for_artifact(words)
        assert portable_operation["environment_id"] == portable_id
        attempts = project.execution_attempts(portable_operation["operation_id"])
        assert attempts and attempts[-1]["environment_id"] == portable_id
        assert attempts[-1]["outcome"] == "complete"

    # Prove that the original released opening path adopts this recipe again.
    with Project.open(root) as project:
        assert project.environments.opening_id == portable_id
        tables = ("project_environments", "environment_names",
                  "environment_realizations", "project_platforms",
                  "operations", "operation_execution_attempts")
        snapshots = {table: _rows(project, table) for table in tables}
        descriptors = {
            row["operation_id"]: project.storage.operation_descriptor_path(
                row["operation_id"]
            ).read_text(encoding="utf-8")
            for row in snapshots["operations"]
        }
        counts = project.get_artifact("legacy_counts")
        payload = {
            "observed_id": observed_id,
            "portable_id": portable_id,
            "source_id": source.artifact_id,
            "counts_id": counts.artifact_id,
            "words_id": words.artifact_id,
            "words_operator_id": words_operator.operator_id,
            "counts_columns": list(counts.get_data_columns()),
            "counts_matrix": counts.get_matrix().toarray().tolist(),
            "rows": snapshots,
            "descriptors": descriptors,
        }
    (root.parent / "portable-history-expected.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8",
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: legacy_portable_environment_fixture.py PROJECT_PATH")
    main(Path(sys.argv[1]).resolve())
