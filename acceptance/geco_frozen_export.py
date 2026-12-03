"""Pinned, real GeCo -> TeAL acceptance (not synthetic estimator tests).

Run with installed candidate packages and TEAL_REAL_PREDICTOR_PHASE=c4a or c4b.
C4b can use forest members once both GeCo changes are present.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

PHASE = os.environ.get("TEAL_REAL_PREDICTOR_PHASE")
pytestmark = pytest.mark.skipif(PHASE not in {"c4a", "c4b"}, reason="Pinned real integration only")

KEYS = [81, 12, 55, 4, 92, 33, 78, 20, 61, 15, 44, 7]
TEXTS = [
    "excellent clear useful", "bad confusing weak", "excellent helpful strong",
    "terrible unclear weak", "helpful clear useful", "bad difficult confusing",
    "strong helpful excellent", "weak confusing difficult",
    "excellent clear strong", "bad weak", "clear confusing useful", "terrible helpful weak",
]
HOLDOUT = [44, 61, 7, 15]  # noncanonical order, all outside labelled observations


def _seed(project, name, keys, values):
    from text_analysis_lab.core.writer import create_artifact_writer

    if isinstance(values, pd.DataFrame):
        kind, data = "table", values
    else:
        kind = "sparse_matrix" if sparse.issparse(values) else "dense_matrix"
        data = {"values": values, "columns": [f"x{i}" for i in range(values.shape[1])]}
    writer = create_artifact_writer(
        artifact_type=kind, artifact_dir=project.storage.artifact_dir(name),
        artifact_id=name, label=name, lineage_mode="new_key", basis_artifact_ids=(),
    )
    writer.write({"keys": pd.DataFrame({"row_id": keys}), "data": data})
    writer.finalize()
    project.catalog.register_artifact(
        artifact_id=name, artifact_type=kind, label=name, lineage_mode="new_key",
        status="complete", basis_artifact_ids=(),
    )
    return project.get_artifact(name)


def _positive(estimator, values, positive_class):
    classes = np.asarray(estimator.classes_)
    index = np.flatnonzero(classes == positive_class)
    assert index.size == 1
    return estimator.predict_proba(values)[:, index[0]]


def _assert_output(artifact, expected, threshold):
    frame = artifact.query(
        key_columns=True, data_columns=True, metadata_columns=False,
        order_by="_position", include_position=True, form="table",
    )
    assert frame["row_id"].tolist() == HOLDOUT
    np.testing.assert_allclose(frame["probability"], expected, rtol=1e-8, atol=1e-10)
    np.testing.assert_array_equal(frame["prediction"], expected >= threshold)


@pytest.mark.parametrize("mode", ["forest_sparse", "forest_dense", "mean", "logistic_stack", "decision_tree_stack"])
def test_real_frozen_predictor(tmp_path, monkeypatch, mode):
    if (PHASE == "c4a" and mode == "decision_tree_stack") or (
        PHASE == "c4b" and os.environ.get("TEAL_TREE_FOREST_MEMBER") != "1"
        and mode != "decision_tree_stack"
    ):
        pytest.skip("Not the selected candidate acceptance phase")

    import text_analysis_lab as teal
    from text_analysis_lab.core.errors import ArtifactError
    from text_analysis_lab.translators import CountVectorizer, SVD
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier

    path = tmp_path / "project"
    project = teal.Project.create(path, name="actual_frozen_export")
    linked = None
    try:
        documents = _seed(project, "docs", KEYS, pd.DataFrame({"text": TEXTS}))
        counts = project.translate(CountVectorizer(text_field="text"), documents)["output"]
        dense = project.translate(SVD(n_components=2, random_state=7), counts)["output"]
        linked = project.geco.create(
            "coding", documents=documents, text_field="text",
            geometry=counts, geometry_name="lexical",
        )
        dense_id = linked.add_geometry("dense", dense)
        coder = linked.coder
        code = coder.create_code("quality")
        # GeCo's canonical order follows the linked document order; check it via
        # the actual provider with the held-out keys below, not key-as-position.
        observations = coder.database.list_observations()
        assert len(observations) == len(KEYS)
        for i, observation in enumerate(observations[:8]):
            coder.annotate(int(observation["observation_id"]), code,
                           "positive" if i % 2 == 0 else "negative")
        lexical_id = next(
            int(row["geometry_id"]) for row in coder.database.list_geometries(public_only=True)
            if row["name"] == "lexical"
        )
        use_forest = PHASE == "c4a" or os.environ.get("TEAL_TREE_FOREST_MEMBER") == "1"
        forest_algorithm = "random_forest" if use_forest else "decision_tree"
        params = {"threshold": 0.7, "n_estimators": 17} if use_forest else {"threshold": 0.7}
        first = coder.create_classifier_spec(
            code_id=code, name="lexical member", geometry_id=lexical_id,
            algorithm=forest_algorithm, hyperparameters=params,
        )
        second = coder.create_classifier_spec(
            code_id=code, name="dense member", geometry_id=dense_id,
            algorithm=forest_algorithm, hyperparameters=params,
        )
        fits = coder.train_classifiers(code_id=code, classifier_spec_ids=[first, second])
        if mode.startswith("forest_"):
            predictor_id = first if mode == "forest_sparse" else second
            kind, member_ids = "classifier", [predictor_id]
            expected_kind = "single"
        else:
            # Reverse geometry registration order to witness source/member routing.
            member_ids = [second, first]
            predictor_id = coder.create_classifier_committee(
                code_id=code, name=mode, classifier_spec_ids=member_ids, aggregation=mode,
            )
            kind = "committee"
            expected_kind = "arithmetic" if mode == "mean" else "estimator"
            if expected_kind == "estimator":
                stack_fit = coder.train_classifier_committee(code_id=code, committee_id=predictor_id)

        def no_fit(*args, **kwargs):
            raise AssertionError("Frozen export or replay attempted training")

        # Prohibit actual estimator fitting and GeCo training entrypoints after
        # development is complete; do not patch prediction or the bridge.
        for cls in (RandomForestClassifier, LogisticRegression, DecisionTreeClassifier):
            monkeypatch.setattr(cls, "fit", no_fit)
        monkeypatch.setattr(type(coder), "train_classifier", no_fit)
        monkeypatch.setattr(type(coder), "train_classifier_committee", no_fit)

        ref = next(r for r in coder.predictors() if r.kind == kind and r.id == predictor_id)
        exported = coder.export_predictor(ref)
        bridge_ref = next(r for r in linked.predictors() if r.kind == kind and r.id == predictor_id)
        predictor = linked.export_predictor(bridge_ref)
        named_predictor = linked.export_predictor(bridge_ref.name)
        assert named_predictor.to_json_state() == predictor.to_json_state()
        assert predictor.aggregation_kind == expected_kind
        assert [m.classifier_spec_id for m in exported.members] == member_ids
        assert [m.classifier_fit_id for m in exported.members] == [
            int(fits[i]["classifier_fit_id"]) for i in member_ids
        ]
        if expected_kind == "estimator":
            assert exported.stacker_fit_id == int(stack_fit["committee_fit_id"])
            assert list(stack_fit["member_fit_ids"]) == [m.classifier_fit_id for m in exported.members]
        if PHASE == "c4b":
            assert exported.aggregation_kind == expected_kind
            assert exported.manifest()["aggregation_kind"] == expected_kind
        assert predictor.provenance == dict(exported.provenance)
        assert predictor.threshold == exported.threshold
        assert [m["classifier_fit_id"] for m in predictor.member_specs] == [
            m.classifier_fit_id for m in exported.members
        ]
        assert [m["source_index"] for m in predictor.member_specs] == [
            m.source_index for m in exported.members
        ]

        keys = [{"row_id": k} for k in HOLDOUT]
        inputs = [linked.external_provider.geometry_matrix(s.external_ref, keys) for s in exported.sources]
        for source, values in zip(exported.sources, inputs, strict=True):
            assert sparse.issparse(values) == (source.geometry_name == "lexical")
        if kind == "committee":
            assert len(inputs) == 2 and [m.source_index for m in exported.members] == [0, 1]
        columns = [
            _positive(m.estimator, inputs[m.source_index], m.positive_class)
            for m in exported.members
        ]
        if use_forest:
            assert all(isinstance(m.estimator, RandomForestClassifier) for m in exported.members)
        if expected_kind == "single":
            expected = columns[0]
            assert exported.threshold == 0.7
        elif expected_kind == "arithmetic":
            expected = np.mean(np.column_stack(columns), axis=1)
        else:
            positive = getattr(exported, "stacker_positive_class", None)
            if positive is None:
                positive = exported.positive_class
            expected = _positive(exported.stacker, np.column_stack(columns), positive)
            if mode == "decision_tree_stack":
                assert isinstance(exported.stacker, DecisionTreeClassifier)
        native = exported.predict_batch(inputs)
        np.testing.assert_allclose(native.probability, expected, rtol=1e-8, atol=1e-10)
        np.testing.assert_array_equal(native.prediction, expected >= exported.threshold)
        standalone = predictor.translate(*inputs)
        named = named_predictor.translate(*inputs)
        np.testing.assert_array_equal(named["prediction"], standalone["prediction"])
        np.testing.assert_allclose(named["probability"], standalone["probability"], rtol=0, atol=0)
        np.testing.assert_allclose(standalone["probability"], expected, rtol=1e-8, atol=1e-10)
        np.testing.assert_array_equal(standalone["prediction"], native.prediction)

        sources = [_seed(project, f"heldout_{i}", HOLDOUT, x) for i, x in enumerate(inputs)]
        output = project.translate(predictor, sources, batch_size=2)["output"]
        _assert_output(output, expected, exported.threshold)
        assert output.descriptor["lineage"]["basis_artifact_ids"] == [sources[0].artifact_id]
        operator_id = predictor.operator_id
        state = predictor.to_json_state()
        source_ids = [s.artifact_id for s in sources]
        if len(sources) == 2:
            bad = _seed(project, "misaligned", HOLDOUT[::-1], inputs[1][::-1])
            with pytest.raises(ArtifactError, match="not row-aligned"):
                project.translate(predictor, [sources[0], bad], batch_size=2)
        linked.close()
        linked = None
    finally:
        if linked is not None:
            linked.close()
        project.close()

    reopened = teal.Project.open(path)
    try:
        frozen = reopened.get_operator(operator_id)
        assert frozen.to_json_state() == state
        output = reopened.translate(
            frozen, [reopened.get_artifact(i) for i in source_ids], batch_size=3
        )["output"]
        _assert_output(output, expected, exported.threshold)
        print(f"{mode}: GeCo/estimator/TeAL parity; keys={HOLDOUT}; threshold={exported.threshold}; "
              f"member_fits={[m.classifier_fit_id for m in exported.members]}")
    finally:
        reopened.close()
