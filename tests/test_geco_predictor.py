from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from text_analysis_lab.core.errors import ArtifactError, OperatorError
from text_analysis_lab.core.operator import BaseOperator, InputBatch, TranslationRequest
from text_analysis_lab.core.translate import _resolve_sources
from text_analysis_lab.core.types import ArtifactType
from text_analysis_lab.integrations.geco import (
    GeCoIntegrationError,
    GeCoPredictorRef,
    LinkedGeCoWorkspace,
)
from text_analysis_lab.translators import GeCoPredictor


class _ColumnProbability:
    def __init__(self, column: int):
        self.column = int(column)
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X):
        if sparse.issparse(X):
            values = np.asarray(X[:, self.column].toarray()).reshape(-1)
        else:
            values = np.asarray(X)[:, self.column]
        p = np.clip(np.asarray(values, dtype=float), 0.0, 1.0)
        return np.column_stack([1.0 - p, p])


class _FakeArtifact:
    def __init__(
        self,
        artifact_id: str,
        *,
        n_rows: int,
        kind=ArtifactType.DENSE_MATRIX,
        n_features: int = 1,
    ):
        self.artifact_id = artifact_id
        self.artifact_type = kind
        self.primary_key = ["row_id"]
        self.n_rows = n_rows
        self._n_features = int(n_features)

    def get_data_columns(self):
        return [str(index) for index in range(self._n_features)]


class _FakeProject:
    def __init__(self, artifacts):
        self.artifacts = {a.artifact_id: a for a in artifacts}

    def get_artifact(self, ref):
        if hasattr(ref, "artifact_id"):
            return ref
        return self.artifacts[str(ref)]


def _packet(label: str, values, keys, *, batch_index=0, batch_count=1):
    return InputBatch(
        source_label=label,
        artifact_id=f"art_{label}",
        primary_key=("row_id",),
        data={
            "info": pd.DataFrame({"row_id": list(keys)}),
            "matrix": values,
        },
        batch_index=batch_index,
        batch_count=batch_count,
        is_first=batch_index == 0,
        is_last=batch_index == batch_count - 1,
    )


def _predictor(*, aggregation="single", stacker=None):
    models = (
        [_ColumnProbability(0)]
        if aggregation == "single"
        else [
            _ColumnProbability(0),
            _ColumnProbability(0),
        ]
    )
    source_specs = [{"source_index": 0}]
    member_specs = [{"source_index": 0, "positive_class": 1}]
    if aggregation != "single":
        source_specs.append({"source_index": 1})
        member_specs.append({"source_index": 1, "positive_class": 1})
    return GeCoPredictor(
        models,
        source_specs=source_specs,
        member_specs=member_specs,
        aggregation=aggregation,
        stacker=stacker,
    )


def test_sequence_source_binding_normalizes_to_ordered_labels():
    a = _FakeArtifact("a", n_rows=3)
    b = _FakeArtifact("b", n_rows=3)
    project = _FakeProject([a, b])
    resolved = _resolve_sources(project, [a, "b"])
    assert list(resolved) == ["source_0", "source_1"]
    assert resolved["source_0"] is a
    assert resolved["source_1"] is b


def test_geco_predictor_one_source_lineage_and_request():
    predictor = _predictor()
    source = _FakeArtifact("a", n_rows=3)
    spec = predictor.output_specs(
        sources={"source_0": source}, request=TranslationRequest()
    )
    assert spec.lineage_mode == "preserved_key"
    assert spec.basis_labels == ("source_0",)
    request = predictor.input_request(
        sources={"source_0": source},
        mode="translate",
        request=TranslationRequest(batch_size=17),
    )
    assert list(request) == ["source_0"]
    assert request["source_0"].batch_size == 17
    assert request["source_0"].form == "native"


def test_geco_predictor_multi_source_preserves_first_source_key_lineage():
    predictor = _predictor(aggregation="mean")
    a = _FakeArtifact("a", n_rows=3, kind=ArtifactType.SPARSE_MATRIX)
    b = _FakeArtifact("b", n_rows=3, kind=ArtifactType.DENSE_MATRIX)
    spec = predictor.output_specs(
        sources={"source_0": a, "source_1": b}, request=TranslationRequest()
    )
    assert spec.lineage_mode == "preserved_key"
    assert spec.basis_labels == ("source_0",)


def test_fixed_committee_mixed_packets_reproduces_aggregation():
    predictor = _predictor(aggregation="mean")
    inputs = {
        "source_0": _packet(
            "source_0", sparse.csr_matrix([[0.2], [0.8], [0.4]]), [1, 2, 3]
        ),
        "source_1": _packet("source_1", np.array([[0.6], [0.1], [0.9]]), [1, 2, 3]),
    }
    result = predictor.translate_batch(
        inputs, mode="translate", request=TranslationRequest()
    )
    frame = result.outputs["output"]["data"]
    np.testing.assert_allclose(frame["probability"], [0.4, 0.45, 0.65])
    assert frame["prediction"].tolist() == [0, 0, 1]


def test_logistic_stack_uses_frozen_member_order():
    p0 = np.array([0.1, 0.8, 0.3, 0.9, 0.6])
    p1 = np.array([0.7, 0.2, 0.4, 0.9, 0.1])
    y = np.array([0, 1, 0, 1, 1])
    stacker = LogisticRegression(random_state=0).fit(np.column_stack([p0, p1]), y)
    predictor = _predictor(aggregation="logistic_stack", stacker=stacker)
    inputs = {
        "source_0": _packet("source_0", p0.reshape(-1, 1), range(5)),
        "source_1": _packet("source_1", p1.reshape(-1, 1), range(5)),
    }
    result = predictor.translate_batch(
        inputs, mode="translate", request=TranslationRequest()
    )
    observed = result.outputs["output"]["data"]["probability"].to_numpy()
    expected = stacker.predict_proba(np.column_stack([p0, p1]))[:, 1]
    np.testing.assert_allclose(observed, expected)


def test_geco_predictor_rejects_misaligned_keys():
    predictor = _predictor(aggregation="mean")
    inputs = {
        "source_0": _packet("source_0", np.array([[0.2], [0.8]]), [1, 2]),
        "source_1": _packet("source_1", np.array([[0.6], [0.1]]), [2, 1]),
    }
    with pytest.raises(ArtifactError, match="not row-aligned"):
        predictor.translate_batch(
            inputs, mode="translate", request=TranslationRequest()
        )


def test_geco_predictor_rejects_row_count_mismatch_before_batches():
    predictor = _predictor(aggregation="mean")
    a = _FakeArtifact("a", n_rows=3)
    b = _FakeArtifact("b", n_rows=2)
    with pytest.raises(OperatorError, match="same number of rows"):
        predictor.output_specs(
            sources={"source_0": a, "source_1": b}, request=TranslationRequest()
        )


def test_geco_predictor_rejects_feature_width_mismatch_before_batches():
    predictor = GeCoPredictor(
        [_ColumnProbability(0)],
        source_specs=[{"source_index": 0, "geometry_name": "g0", "n_features": 2}],
        member_specs=[{"source_index": 0, "positive_class": 1}],
        aggregation="single",
    )
    source = _FakeArtifact("a", n_rows=3, n_features=3)
    with pytest.raises(OperatorError, match="requires 2 features"):
        predictor.output_specs(
            sources={"source_0": source}, request=TranslationRequest()
        )


def test_geco_predictor_serialization_round_trip(tmp_path):
    predictor = _predictor(aggregation="mean")
    predictor.save_to_dir(tmp_path / "operator", operator_id="op_1")
    restored = BaseOperator.load_from_dir(tmp_path / "operator")
    assert isinstance(restored, GeCoPredictor)
    assert restored.aggregation == "mean"
    assert len(restored.member_models) == 2
    inputs = {
        "source_0": _packet("source_0", np.array([[0.2], [0.8]]), [1, 2]),
        "source_1": _packet("source_1", np.array([[0.6], [0.1]]), [1, 2]),
    }
    result = restored.translate_batch(
        inputs, mode="translate", request=TranslationRequest()
    )
    np.testing.assert_allclose(
        result.outputs["output"]["data"]["probability"], [0.4, 0.45]
    )


def test_bridge_consumes_neutral_frozen_export_without_geco_dependency():
    model = _ColumnProbability(0)

    class NativeRef:
        def __init__(self):
            self.kind = "classifier"
            self.id = 7
            self.code_id = 3
            self.name = "quality"

    native_ref = NativeRef()

    class Coder:
        def predictors(self):
            return [native_ref]

        def export_predictor(self, ref, *, allow_stale=False):
            # GeCo 0.8.14 requires the exact native ref object returned by predictors().
            assert ref is native_ref
            assert allow_stale is False
            return SimpleNamespace(
                format_version=1,
                ref=native_ref,
                code_name="quality",
                sources=[
                    SimpleNamespace(
                        source_index=0,
                        geometry_id=2,
                        geometry_name="tfidf",
                        n_features=1,
                        storage_kind="external",
                        external_ref={"artifact_id": "art_tfidf"},
                    )
                ],
                members=[
                    SimpleNamespace(
                        estimator=model,
                        classifier_spec_id=7,
                        classifier_fit_id=11,
                        classifier_name="quality",
                        fit_classifier_name="quality",
                        source_index=0,
                        algorithm="logistic_l2",
                        hyperparameters={"threshold": 0.5},
                        score_kind="probability",
                        positive_class=1,
                    )
                ],
                aggregation=None,
                stacker=None,
                stacker_fit_id=None,
                positive_class=1,
                threshold=0.5,
                output_fields=("prediction", "probability"),
                provenance={"geco_name": "quality"},
                stale_at_export=False,
            )

    manager = SimpleNamespace(project=object())
    linked = LinkedGeCoWorkspace(
        manager,
        {"name": "fake", "workspace_path": "fake.geco", "documents_artifact_id": "x"},
        Coder(),
        None,
    )
    refs = linked.predictors()
    assert refs == [
        GeCoPredictorRef(kind="classifier", id=7, code_id=3, name="quality")
    ]
    predictor = linked.export_predictor(refs[0])
    assert isinstance(predictor, GeCoPredictor)
    assert predictor.aggregation == "single"
    assert predictor.source_specs[0]["geometry_name"] == "tfidf"
    assert predictor.provenance["geco_name"] == "quality"


def _linked_predictor_stub(coder):
    return LinkedGeCoWorkspace(
        SimpleNamespace(project=object()),
        {"name": "fake", "workspace_path": "fake.geco", "documents_artifact_id": "x"},
        coder,
        None,
    )


@pytest.mark.parametrize("kind", ["classifier", "committee"])
def test_export_predictor_name_and_reference_have_identical_results(kind):
    native = SimpleNamespace(kind=kind, id=7, code_id=3, name="quality")
    model = _ColumnProbability(0)
    calls = []

    class Coder:
        def predictors(self):
            return [native]

        def export_predictor(self, ref, *, allow_stale=False):
            assert ref is native
            calls.append(allow_stale)
            if not allow_stale:
                raise ValueError("stale retained fit")
            return {
                "format_version": 1,
                "sources": [{"source_index": 0, "geometry_id": 2}],
                "members": [{"estimator": model, "source_index": 0, "positive_class": 1}],
                "aggregation": None if kind == "classifier" else "mean",
                "positive_class": 1,
                "threshold": 0.7,
                "output_fields": ["prediction", "probability"],
                "provenance": {"geco_name": native.name, "fit_id": 11},
                "stale_at_export": True,
            }

    linked = _linked_predictor_stub(Coder())
    ref = linked.predictors()[0]
    for selector in (ref, "quality"):
        with pytest.raises(ValueError, match="stale retained fit"):
            linked.export_predictor(selector)
    old = linked.export_predictor(ref=ref, allow_stale=True)
    for requested_kind in (None, kind):
        new = linked.export_predictor(
            "quality", kind=requested_kind, allow_stale=True
        )
        assert new.provenance == old.provenance
        assert new.source_specs == old.source_specs
        assert new.member_specs == old.member_specs
        assert new.threshold == old.threshold == 0.7
        assert new.aggregation == old.aggregation
        assert new.stale_at_export is True
        inputs = {
            "source_0": _packet("source_0", np.array([[0.2], [0.9]]), [10, 20])
        }
        # Compare full translated output, not just the raw retained estimator.
        old_result = old.translate_batch(
            inputs, mode="translate", request=TranslationRequest()
        )
        new_result = new.translate_batch(
            inputs, mode="translate", request=TranslationRequest()
        )
        pd.testing.assert_frame_equal(
            new_result.outputs["output"]["data"],
            old_result.outputs["output"]["data"],
        )
    assert calls == [False, False, True, True, True]


def test_export_predictor_lookup_rejects_missing_mismatched_and_ambiguous_names():
    classifier = SimpleNamespace(kind="classifier", id=7, code_id=3, name="quality")
    committee = SimpleNamespace(kind="committee", id=7, code_id=4, name="quality")
    other_classifier = SimpleNamespace(
        kind="classifier", id=8, code_id=5, name="quality"
    )
    scaler = SimpleNamespace(kind="scaler", id=9, code_id=4, name="future")
    registry = [classifier, committee, scaler]
    calls = []

    class Coder:
        def predictors(self):
            return registry

        def export_predictor(self, ref, *, allow_stale=False):
            calls.append(ref)
            raise RuntimeError("selected native predictor")

    linked = _linked_predictor_stub(Coder())
    with pytest.raises(GeCoIntegrationError, match="found 2"):
        linked.export_predictor("quality")
    for kind, native in (("classifier", classifier), ("committee", committee)):
        with pytest.raises(RuntimeError, match="selected native predictor"):
            linked.export_predictor("quality", kind=kind)
        assert calls[-1] is native
    calls.clear()
    for name in ("unknown", "future"):
        with pytest.raises(GeCoIntegrationError, match="found 0"):
            linked.export_predictor(name)
    with pytest.raises(GeCoIntegrationError, match="Predictor kind"):
        linked.export_predictor("quality", kind="scaler")
    with pytest.raises(GeCoIntegrationError, match="does not match"):
        linked.export_predictor(linked.predictors()[0], kind="committee")
    with pytest.raises(TypeError, match="GeCoPredictorRef"):
        linked.export_predictor(7)
    with pytest.raises(GeCoIntegrationError, match="Unsupported"):
        linked.export_predictor(linked.predictors()[-1])
    registry.append(other_classifier)
    with pytest.raises(GeCoIntegrationError, match="found 2"):
        linked.export_predictor("quality", kind="classifier")
    assert calls == []


@pytest.mark.parametrize("change", ["renamed", "deleted", "code_changed", "duplicate"])
def test_export_predictor_rejects_noncurrent_native_reference(change):
    native = SimpleNamespace(kind="classifier", id=7, code_id=3, name="quality")
    registry = [native]

    class Coder:
        def predictors(self):
            return registry

        def export_predictor(self, ref, *, allow_stale=False):
            pytest.fail("Noncurrent reference reached native export")

    linked = _linked_predictor_stub(Coder())
    ref = linked.predictors()[0]
    if change == "renamed":
        native.name = "renamed"
    elif change == "deleted":
        registry.clear()
    elif change == "code_changed":
        native.code_id = 4
    else:
        registry.append(SimpleNamespace(**vars(native)))
    with pytest.raises(GeCoIntegrationError, match="no longer uniquely current"):
        linked.export_predictor(ref)


def test_export_predictor_legacy_classifier_name_and_reference():
    spec = {
        "classifier_spec_id": 7, "code_id": 3, "name": "quality",
        "geometry_id": 2, "geometry_name": "tfidf",
    }
    specs = [spec]
    calls = []
    model = _ColumnProbability(0)

    class Coder:
        def classifier_specs(self):
            return specs

        def classifier_status(self, *, code_id, classifier_spec_ids):
            assert code_id == 3 and classifier_spec_ids == [7]
            return {"classifiers": [{"status": "stale"}]}

        def export_classifier(self, name):
            calls.append(name)
            return model

    linked = _linked_predictor_stub(Coder())
    ref = linked.predictors()[0]
    for selector in (ref, "quality"):
        with pytest.raises(GeCoIntegrationError, match="stale retained fit"):
            linked.export_predictor(selector)
    assert calls == []
    old = linked.export_predictor(ref, allow_stale=True)
    new = linked.export_predictor("quality", kind="classifier", allow_stale=True)
    assert new.provenance == old.provenance
    assert new.member_specs == old.member_specs
    assert new.source_specs == old.source_specs
    assert calls == ["quality", "quality"]
    with pytest.raises(GeCoIntegrationError, match="found 0"):
        linked.export_predictor("quality", kind="committee")

    # A name-only legacy API must never export another classifier's retained fit.
    calls.clear()
    specs.append({**spec, "classifier_spec_id": 8, "code_id": 4})
    with pytest.raises(GeCoIntegrationError, match="found 2"):
        linked.export_predictor("quality", allow_stale=True)
    with pytest.raises(GeCoIntegrationError, match="no longer uniquely current"):
        linked.export_predictor(ref, allow_stale=True)
    specs.pop()
    spec["name"] = "renamed"
    with pytest.raises(GeCoIntegrationError, match="no longer uniquely current"):
        linked.export_predictor(ref, allow_stale=True)
    spec["name"] = "quality"
    spec["code_id"] = 4
    with pytest.raises(GeCoIntegrationError, match="no longer uniquely current"):
        linked.export_predictor(ref, allow_stale=True)
    specs.clear()
    with pytest.raises(GeCoIntegrationError, match="no longer uniquely current"):
        linked.export_predictor(ref, allow_stale=True)
    assert calls == []


class _FutureStacker:
    """Fitted-interface fixture: class 1 is first, and member order matters."""

    classes_ = np.array([1, 0])
    n_features_in_ = 2

    def fit(self, *args, **kwargs):
        raise AssertionError("Frozen execution must never fit")

    def predict_proba(self, X):
        p = 0.8 * X[:, 0] + 0.2 * X[:, 1]
        return np.column_stack([p, 1 - p])


class _MalformedStacker(_FutureStacker):
    def __init__(self, problem):
        self.problem = problem

    def predict_proba(self, X):
        p = super().predict_proba(X)
        if self.problem == "columns":
            return np.column_stack([p, p[:, 0]])
        if self.problem == "rows":
            return p[:-1]
        if self.problem == "dimension":
            return p[:, 0]
        if self.problem == "nan":
            p[0, 1] = np.nan
        if self.problem == "range":
            p[0, 1] = 1.1
        return p


def _neutral_committee(**overrides):
    export = dict(
        format_version=1,
        sources=[
            {"source_index": 0, "n_features": 1},
            {"source_index": 1, "n_features": 1},
        ],
        members=[
            {"source_index": 1, "estimator": _ColumnProbability(0),
             "positive_class": 1, "classifier_fit_id": 21},
            {"source_index": 0, "estimator": _ColumnProbability(0),
             "positive_class": 1, "classifier_fit_id": 11},
        ],
        aggregation="future_weighted_model",
        aggregation_kind="estimator",
        stacker=_FutureStacker(),
        positive_class=1,
        threshold=0.65,
        provenance={"fit": 42},
    )
    export.update(overrides)
    return export


def _bridge(export):
    from text_analysis_lab.integrations.geco import _geco_predictor_from_export

    return _geco_predictor_from_export(export)


@pytest.mark.parametrize("as_object", [False, True])
def test_unknown_estimator_kind_routes_and_persists(tmp_path, as_object):
    raw = _neutral_committee()
    predictor = _bridge(SimpleNamespace(**raw) if as_object else raw)
    first = sparse.csr_matrix([[0.9], [0.1], [0.6]])
    second = np.array([[0.1], [0.9], [0.65]])
    expected = 0.8 * second[:, 0] + 0.2 * first.toarray()[:, 0]
    assert predictor.aggregation_kind == "estimator"
    assert predictor.aggregation == "future_weighted_model"
    assert predictor.provenance == {"fit": 42}
    assert [m["classifier_fit_id"] for m in predictor.member_specs] == [21, 11]

    predictor.save_to_dir(tmp_path / "operator", operator_id="op_1")
    restored = BaseOperator.load_from_dir(tmp_path / "operator")
    worker = restored.make_translate_worker(mode="translate", request=TranslationRequest())
    predictor.save_intermediate_state(
        tmp_path / "checkpoint", operator_id="op_1", mode="translate", route="sequential"
    )
    resumed = GeCoPredictor.load_intermediate_state(
        tmp_path / "checkpoint", operator_id="op_1", mode="translate", route="sequential"
    )
    for candidate in (predictor, restored, worker, resumed):
        assert candidate.to_json_state() == predictor.to_json_state()
        frame = candidate.translate(first, second)
        np.testing.assert_allclose(frame["probability"], expected)
        np.testing.assert_array_equal(frame["prediction"], expected >= 0.65)
    assert worker.stacker is not restored.stacker


@pytest.mark.parametrize("aggregation,kind", [
    (None, "single"), ("single", "single"), ("mean", "arithmetic"),
    ("median", "arithmetic"), ("minimum", "arithmetic"),
    ("maximum", "arithmetic"), ("harmonic_mean", "arithmetic"),
    ("geometric_mean", "arithmetic"), ("logistic_stack", "estimator"),
])
def test_legacy_v1_state_and_asset_manifest(tmp_path, aggregation, kind):
    name = aggregation or "single"
    stacker = _FutureStacker() if kind == "estimator" else None
    predictor = _predictor(aggregation=name, stacker=stacker)
    state = predictor.to_json_state()
    state.pop("aggregation_kind")
    state["aggregation"] = aggregation
    manifest = dict(predictor.save_assets(tmp_path))
    manifest.pop("aggregation_kind")
    restored = GeCoPredictor.from_json_state(state)
    assert restored.aggregation_kind == kind
    restored.load_assets(tmp_path, manifest)
    inputs = [np.array([[0.0], [0.8]])]
    if kind != "single":
        inputs.append(np.array([[0.6], [0.1]]))
    np.testing.assert_allclose(
        restored.translate(*inputs)["probability"],
        predictor.translate(*inputs)["probability"],
    )


def test_legacy_bridge_mapping_aggregation():
    raw = _neutral_committee(aggregation={"kind": "logistic_stack"})
    raw.pop("aggregation_kind")
    assert _bridge(raw).aggregation_kind == "estimator"
    raw.update(aggregation={"kind": "mean"}, stacker=None)
    assert _bridge(raw).aggregation_kind == "arithmetic"


@pytest.mark.parametrize("overrides", [
    {"aggregation_kind": None},
    {"aggregation_kind": "arithmetic"},
    {"aggregation_kind": "invalid"},
    {"aggregation": ""},
    {"aggregation": "mean"},
    {"aggregation": "single"},
    {"aggregation": None},
    {"stacker": None},
    {"aggregation": "mean", "aggregation_kind": "arithmetic"},
    {"aggregation": "single", "aggregation_kind": "single", "stacker": None},
])
def test_contradictory_aggregation_contract_rejected(overrides):
    with pytest.raises(ValueError):
        _bridge(_neutral_committee(**overrides))


@pytest.mark.parametrize("problem", ["columns", "rows", "dimension", "nan", "range"])
def test_invalid_stacker_probability_rejected(problem):
    predictor = _bridge(_neutral_committee(stacker=_MalformedStacker(problem)))
    with pytest.raises(ArtifactError):
        predictor.translate(np.array([[0.1]]), np.array([[0.9]]))


def test_missing_or_invalid_assets_rejected_at_load(tmp_path):
    from text_analysis_lab.translators._matrix_transform_utils import dump_estimator

    predictor = _bridge(_neutral_committee())
    state = predictor.to_json_state()
    manifest = dict(predictor.save_assets(tmp_path))
    unloaded = GeCoPredictor.from_json_state(state)
    with pytest.raises(OperatorError, match="unavailable"):
        unloaded.translate(np.array([[0.1]]), np.array([[0.2]]))
    missing = dict(manifest)
    missing.pop("stacker_file")
    with pytest.raises(OperatorError, match="missing its stacker"):
        unloaded.load_assets(tmp_path, missing)
    with pytest.raises(OperatorError, match="frozen order"):
        unloaded.load_assets(tmp_path, {
            **manifest, "member_files": manifest["member_files"][::-1]
        })
    with pytest.raises(OperatorError, match="contradicts"):
        unloaded.load_assets(tmp_path, {**manifest, "aggregation_kind": "arithmetic"})
    arithmetic = GeCoPredictor.from_json_state({
        **state, "aggregation_kind": "arithmetic", "aggregation": "mean"
    })
    with pytest.raises(OperatorError, match="has a stacker asset"):
        arithmetic.load_assets(tmp_path, {
            **manifest, "aggregation_kind": "arithmetic"
        })
    stacker_path = tmp_path / manifest["stacker_file"]
    stacker_path.unlink()
    with pytest.raises(OperatorError, match="Missing fitted estimator"):
        unloaded.load_assets(tmp_path, manifest)
    dump_estimator(stacker_path, object())
    with pytest.raises(OperatorError, match="predict_proba"):
        unloaded.load_assets(tmp_path, manifest)
    assert unloaded.stacker is None
    assert unloaded.member_models == [None, None]


def test_estimator_interface_classes_and_width_are_validated():
    bad_class = _FutureStacker()
    bad_class.classes_ = np.array([2, 0])
    with pytest.raises(OperatorError, match="positive_class"):
        _bridge(_neutral_committee(stacker=bad_class))
    bad_width = _FutureStacker()
    bad_width.n_features_in_ = 3
    with pytest.raises(OperatorError, match="requires 3 features"):
        _bridge(_neutral_committee(stacker=bad_width))
    bad_member = _neutral_committee()
    bad_member["members"][0]["score_kind"] = "margin"
    with pytest.raises(OperatorError, match="requires probability"):
        _bridge(bad_member)


@pytest.mark.parametrize("estimator,aggregation", [
    (DecisionTreeClassifier(random_state=0), "decision_tree_stack"),
    (RandomForestClassifier(n_estimators=5, random_state=0), "future_forest_stack"),
])
def test_sklearn_estimator_parity(estimator, aggregation):
    X = np.array([[0.1, 0.8], [0.8, 0.1], [0.3, 0.9], [0.9, 0.2]])
    estimator.fit(X, [0, 1, 0, 1])
    predictor = _bridge(_neutral_committee(
        stacker=estimator, aggregation=aggregation, stacker_positive_class=0
    ))
    expected = estimator.predict_proba(X)[:, 0]
    np.testing.assert_allclose(
        predictor.translate(sparse.csr_matrix(X[:, 1:]), X[:, :1])["probability"],
        expected,
    )


def test_random_forest_individual_frozen_probability():
    X = sparse.csr_matrix([[0.0, 1.0], [0.3, 0.7], [0.7, 0.3], [1.0, 0.0]])
    forest = RandomForestClassifier(n_estimators=7, random_state=0).fit(X, [0, 0, 1, 1])
    predictor = GeCoPredictor.single_classifier(forest, n_features=2, positive_class=0)
    np.testing.assert_allclose(predictor.translate(X)["probability"], forest.predict_proba(X)[:, 0])
    with pytest.raises(OperatorError, match="requires 2 features"):
        GeCoPredictor.single_classifier(forest, n_features=1)
    with pytest.raises(OperatorError, match="requires 2 features"):
        GeCoPredictor.single_classifier(forest).translate(X[:, :1])


@pytest.mark.parametrize("as_object", [False, True])
@pytest.mark.parametrize("stacker_class", ["absent", None, 0])
def test_bridge_stacker_positive_class_fallback(as_object, stacker_class):
    # The optional field defaults to None on newer neutral dataclasses.
    # Explicit class 0 must override the final positive class, not be treated as false.
    raw = _neutral_committee(positive_class=1)
    if stacker_class != "absent":
        raw["stacker_positive_class"] = stacker_class
    predictor = _bridge(SimpleNamespace(**raw) if as_object else raw)
    expected_class = 0 if stacker_class == 0 else 1
    assert predictor.stacker_positive_class == expected_class
    first = np.array([[0.1], [0.9]])
    second = np.array([[0.8], [0.2]])
    expected = 0.8 * second[:, 0] + 0.2 * first[:, 0]
    if expected_class == 0:
        expected = 1 - expected
    np.testing.assert_allclose(
        predictor.translate(first, second)["probability"], expected
    )


@pytest.mark.parametrize("aggregation,kind", [
    ("single", "single"),
    ("mean", "arithmetic"), ("median", "arithmetic"),
    ("minimum", "arithmetic"), ("maximum", "arithmetic"),
    ("harmonic_mean", "arithmetic"), ("geometric_mean", "arithmetic"),
    ("logistic_stack", "estimator"), ("decision_tree_stack", "estimator"),
])
@pytest.mark.parametrize("first_sparse", [False, True])
def test_frozen_predictor_accepts_valid_zero_rows(aggregation, kind, first_sparse, monkeypatch):
    X = np.array([[0.1, 0.2], [0.2, 0.3], [0.8, 0.9], [0.9, 0.8]])
    y = np.array([0, 0, 1, 1])
    forest = RandomForestClassifier(n_estimators=3, random_state=0).fit(X, y)
    tree = DecisionTreeClassifier(random_state=0).fit(X[:, :1], y)
    models = [forest] if kind == "single" else [forest, tree]
    widths = [2] if kind == "single" else [2, 1]
    stacker = None
    if kind == "estimator":
        meta = np.column_stack([forest.predict_proba(X)[:, 1],
                                tree.predict_proba(X[:, :1])[:, 1]])
        cls = LogisticRegression if aggregation == "logistic_stack" else DecisionTreeClassifier
        stacker = cls(random_state=0).fit(meta, y)
    predictor = GeCoPredictor(
        models, source_specs=[{"source_index": i, "n_features": w} for i, w in enumerate(widths)],
        member_specs=[{"source_index": i, "positive_class": 1} for i in range(len(models))],
        aggregation=aggregation, aggregation_kind=kind, stacker=stacker,
    )
    inputs = [sparse.csr_matrix((0, 2)) if first_sparse else np.empty((0, 2))]
    if kind != "single":
        inputs.append(np.empty((0, 1)) if first_sparse else sparse.csr_matrix((0, 1)))

    def forbid(*args, **kwargs):
        raise AssertionError("A zero-row prediction must not invoke an estimator")

    for model in models + ([stacker] if stacker is not None else []):
        monkeypatch.setattr(model, "predict_proba", forbid)
        monkeypatch.setattr(model, "fit", forbid)
    frame = predictor.translate(*inputs)
    assert frame.shape == (0, 2)
    assert list(frame.columns) == ["prediction", "probability"]
    assert frame["prediction"].dtype == np.dtype("int64")
    assert frame["probability"].dtype == np.dtype("float64")
    packets = {f"source_{i}": _packet(f"source_{i}", x, []) for i, x in enumerate(inputs)}
    output = predictor.translate_batch(
        packets, mode="translate", request=TranslationRequest()
    ).outputs["output"]
    assert list(output["keys"].columns) == ["row_id"]
    assert output["keys"].empty
    pd.testing.assert_frame_equal(output["data"], frame)

    with pytest.raises(ArtifactError, match="requires 2 features"):
        predictor.translate(np.empty((0, 3)), *inputs[1:])
    with pytest.raises(ArtifactError, match="two-dimensional"):
        predictor.translate(np.empty(0), *inputs[1:])
    if kind != "single":
        with pytest.raises(ArtifactError, match="same number of rows"):
            predictor.translate(inputs[0], np.ones((1, 1)))
    unloaded = GeCoPredictor.from_json_state(predictor.to_json_state())
    with pytest.raises(OperatorError, match="unavailable"):
        unloaded.translate(*inputs)


def test_zero_rows_still_validate_model_width_class_and_probability_vectors():
    X = np.array([[0.1, 0.2], [0.8, 0.9]])
    fitted = DecisionTreeClassifier(random_state=0).fit(X, [0, 1])
    predictor = GeCoPredictor.single_classifier(fitted)
    with pytest.raises(OperatorError, match="requires 2 features"):
        predictor.translate(sparse.csr_matrix((0, 1)))
    fitted.classes_ = np.array([2, 3])
    with pytest.raises(OperatorError, match="positive_class"):
        predictor.translate(np.empty((0, 2)))

    committee = _predictor(aggregation="mean")
    for invalid in ([np.empty(0)], [np.empty(0), np.empty(1)],
                    [np.empty((0, 1)), np.empty(0)]):
        with pytest.raises(ArtifactError, match="aligned probability vector"):
            committee._combine_probabilities(invalid)


@pytest.mark.parametrize("aggregation", ["single", "mean", "logistic_stack"])
def test_historical_single_class_predictors_replay_after_normalization(tmp_path, aggregation):
    # Old v1 operators accepted matching one-class members and stackers.
    # Do not infer a new validation policy from normalized aggregation_kind.
    X = np.array([[0.1], [0.9]])
    single_class = DecisionTreeClassifier(random_state=0).fit(X, [1, 1])
    models = [single_class] if aggregation == "single" else [single_class, _ColumnProbability(0)]
    stacker = None
    if aggregation == "logistic_stack":
        stacker = DecisionTreeClassifier(random_state=0).fit(
            np.array([[1.0, 0.1], [1.0, 0.9]]), [1, 1]
        )
    predictor = GeCoPredictor(
        models, source_specs=[{"source_index": 0, "n_features": 1}],
        member_specs=[{"source_index": 0, "positive_class": 1} for _ in models],
        aggregation=aggregation, stacker=stacker,
    )
    expected = np.array([0.55, 0.95]) if aggregation == "mean" else np.ones(2)
    old_state = predictor.to_json_state()
    old_state.pop("aggregation_kind")
    old_assets = dict(predictor.save_assets(tmp_path / "legacy"))
    old_assets.pop("aggregation_kind")
    legacy = GeCoPredictor.from_json_state(old_state)
    legacy.load_assets(tmp_path / "legacy", old_assets)
    legacy.save_to_dir(tmp_path / "normalized", operator_id="legacy")
    restored = BaseOperator.load_from_dir(tmp_path / "normalized")
    restored.save_intermediate_state(
        tmp_path / "checkpoint", operator_id="legacy", mode="translate", route="parallel"
    )
    resumed = GeCoPredictor.load_intermediate_state(
        tmp_path / "checkpoint", operator_id="legacy", mode="translate", route="parallel"
    )
    worker = resumed.make_translate_worker(mode="translate", request=TranslationRequest())
    for candidate in (legacy, restored, resumed, worker):
        assert candidate.to_json_state() == predictor.to_json_state()
        np.testing.assert_allclose(candidate.translate(X)["probability"], expected)
        assert candidate.translate(sparse.csr_matrix((0, 1))).shape == (0, 2)
