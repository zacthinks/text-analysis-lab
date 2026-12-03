"""Deterministic regressions for the v1 GeCo geometry export consumer."""
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import text_analysis_lab as teal
from text_analysis_lab.core.errors import ArtifactError, OperatorError
from text_analysis_lab.core.operator import BaseOperator, TranslationRequest
from text_analysis_lab.integrations.geco import LinkedGeCoWorkspace, GeCoIntegrationError
from text_analysis_lab.translators import CountVectorizer, GeCoFrozenGeometry, GeCoPredictor


@dataclass
class Export:
    name: str
    kind: str
    feature_width: int
    matrix_sparse: bool
    state: dict = field(default_factory=dict)
    configuration: dict = field(default_factory=dict)
    dependencies: tuple = ()
    geometry_id: int = 1
    format_version: int = 1
    supports_query: bool = True
    supports_text_transform: bool = True
    provenance: dict = field(default_factory=lambda: {"geco_version": "test"})
    external_ref: dict | None = None

    def transform_texts(self, texts, *, device=None):
        assert device == "cpu"
        if self.kind == "count":
            return self.state["vectorizer"].transform(texts)
        if self.kind == "svd":
            return self.state["reducer"].transform(
                self.dependencies[0].transform_texts(texts, device=device)
            ).astype(np.float32)
        if self.kind == "sentence_transformer":
            assert self.configuration["revision"] == "a" * 40
            return np.asarray([[len(t), t.count("a"), t.count("b")] for t in texts], dtype=np.float32)
        pytest.fail("External descriptor is not a local transformer")


TEXTS = ["red apple", "blue pear", "red pear", "blue apple", "green pear", "green apple"]


def _exports():
    vectorizer = TfidfVectorizer().fit(TEXTS)
    count = Export("count", "count", len(vectorizer.vocabulary_), True,
                   state={"vectorizer": vectorizer})
    reducer = TruncatedSVD(n_components=2, random_state=42).fit(vectorizer.transform(TEXTS))
    svd = Export("svd", "svd", 2, False, state={"reducer": reducer},
                 dependencies=(count,), geometry_id=2)
    embedding = Export("pinned", "sentence_transformer", 3, False,
                       state={"model_revision": "a" * 40},
                       configuration={"model": "example/model", "revision": "a" * 40},
                       geometry_id=3)
    return count, svd, embedding


def _translator(export):
    return GeCoFrozenGeometry(export, workspace_name="explore", project_id="geometry")


def test_version_revision_and_shape_guards():
    count, _, embedding = _exports()
    for bad in (replace(count, format_version=2), replace(count, supports_text_transform=False),
                replace(embedding, configuration={"model": "example/model"})):
        with pytest.raises(OperatorError):
            _translator(bad)
    with pytest.raises(OperatorError, match="CPU"):
        _translator(count).translate(TEXTS, device="cuda:0")
    with pytest.raises(ArtifactError, match="string text"):
        _translator(count).translate(["red", None])
    invalid = replace(embedding, feature_width=4)
    with pytest.raises(ArtifactError, match="feature width"):
        _translator(invalid).translate(TEXTS)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_local_snapshot_and_checkpoint(tmp_path, index):
    export = _exports()[index]
    op = _translator(export)
    expected = export.transform_texts(TEXTS, device="cpu")
    op.save_intermediate_state(tmp_path / "checkpoint", operator_id="op_test",
                               mode="translate", route="sequential")
    checkpoint = op.load_intermediate_state(tmp_path / "checkpoint", operator_id="op_test",
                                            mode="translate", route="sequential")
    op.save_to_dir(tmp_path / "snapshot", operator_id="op_test")
    loaded = BaseOperator.load_from_dir(tmp_path / "snapshot")
    for restored in (checkpoint, loaded):
        observed = restored.translate(TEXTS)["values"]
        assert sparse.issparse(observed) == export.matrix_sparse
        np.testing.assert_allclose(
            observed.toarray() if sparse.issparse(observed) else observed,
            expected.toarray() if sparse.issparse(expected) else expected,
        )
        assert restored.descriptor["geometry_id"] == export.geometry_id


def test_linked_export_and_ordered_committee_project_replay(tmp_path):
    count, svd, embedding = _exports()
    exports = {x.name: x for x in (count, svd, embedding)}
    coder = SimpleNamespace(export_geometry=lambda name: exports[name])
    root = tmp_path / "geometry"
    keys = [9, 2, 7, 3, 8, 1]
    with teal.Project.create(root, name="geometry") as project:
        linked = LinkedGeCoWorkspace(
            SimpleNamespace(project=project),
            {"name": "explore", "workspace_path": "fake.geco",
             "documents_artifact_id": "unused", "text_field": "text"},
            coder, None,
        )
        docs = project.register_external(pd.DataFrame({"id": keys, "text": TEXTS}),
                                         primary_key="id", data_fields="text")
        artifacts, operators = [], []
        for export in (count, embedding, svd):
            op = linked.export_geometry(export.name)
            artifact = project.translate(op, docs, batch_size=2, alias=export.name)["output"]
            assert project.translate(linked.export_geometry(export.name), docs,
                                     alias=export.name)["output"].artifact_id == artifact.artifact_id
            assert len(artifact.get_data_columns()) == export.feature_width
            assert artifact.artifact_type.value == ("sparse_matrix" if export.matrix_sparse else "dense_matrix")
            operators.append(op.operator_id)
            artifacts.append(artifact)
        # The predictor remains matrix-based; source order is explicit.
        native = [x.transform_texts(TEXTS, device="cpu") for x in (count, embedding)]
        y = [0, 1, 0, 1, 0, 1]
        models = [LogisticRegression(random_state=42).fit(x, y) for x in native]
        predictor = GeCoPredictor(models, aggregation="mean",
            source_specs=[{"source_index": i, "geometry_id": x.geometry_id,
                           "n_features": x.feature_width}
                          for i, x in enumerate((count, embedding))],
            member_specs=[{"source_index": i, "positive_class": 1} for i in range(2)])
        expected = predictor.translate(*native)["probability"].to_numpy()
        predicted = project.translate(predictor, artifacts[:2], batch_size=2)["output"]
        frame = predicted.query(key_columns=True, data_columns=True, metadata_columns=False,
                                metadata_mode="none", form="table")
        assert frame["id"].tolist() == keys
        np.testing.assert_allclose(frame["probability"], expected)
        with pytest.raises(OperatorError, match="requires"):
            project.translate(predictor, artifacts[:2][::-1])
        docs_id = docs.artifact_id
    with teal.Project.open(root) as reopened:
        for operator_id, export in zip(operators, (count, embedding, svd)):
            op = reopened.get_operator(operator_id)
            output = reopened.translate(op, reopened.get_artifact(docs_id), batch_size=3,
                                        alias=f"replayed_{export.name}")["output"]
            assert output.primary_key == ["id"]
            expected = export.transform_texts(TEXTS, device="cpu")
            observed = output.query(key_columns=False, data_columns=True,
                                    metadata_columns=False, metadata_mode="none", form="native")
            # Query native matrix packets use the standard matrix key.
            matrix = observed["matrix"] if isinstance(observed, dict) else observed
            np.testing.assert_allclose(matrix.toarray() if sparse.issparse(matrix) else matrix,
                                       expected.toarray() if sparse.issparse(expected) else expected)


def test_external_pipeline_reconstruction_and_rejection(tmp_path):
    with teal.Project.create(tmp_path / "geometry", name="geometry") as project:
        docs = project.register_external(pd.DataFrame({"id": range(len(TEXTS)), "text": TEXTS}),
                                         primary_key="id", data_fields="text")
        matrix = project.translate(CountVectorizer(text_field="text", min_df=1), docs)["output"]
        export = Export("external", "external", len(matrix.get_data_columns()), True,
                        external_ref={"artifact_id": matrix.artifact_id,
                                      "text_artifact_id": docs.artifact_id})
        linked = LinkedGeCoWorkspace(
            SimpleNamespace(project=project),
            {"name": "explore", "workspace_path": "fake.geco",
             "documents_artifact_id": docs.artifact_id, "text_field": "text"},
            SimpleNamespace(export_geometry=lambda name: export), object(),
        )
        adapter = linked.export_geometry("external")
        expected = project.pipeline(start=docs, end=matrix).translate(TEXTS, project=project)["output"]["values"]
        np.testing.assert_allclose(adapter.translate(TEXTS)["values"].toarray(), expected.toarray())
        output = project.translate(adapter, docs, alias="external_replay")["output"]
        assert output.get_data_columns() == matrix.get_data_columns()
        restored = GeCoFrozenGeometry.from_json_state(adapter.to_json_state())
        with pytest.raises(OperatorError, match="owning"):
            restored.translate(TEXTS)
        restored.prepare_for_translation(project=project, sources={})
        np.testing.assert_allclose(restored.translate(TEXTS)["values"].toarray(), expected.toarray())
        with pytest.raises(OperatorError, match="CPU"):
            restored.translate(TEXTS, device="cuda")
        unsupported = replace(export, supports_text_transform=False)
        with pytest.raises(OperatorError, match="supporting text replay"):
            _translator(unsupported)
        invalid = replace(export, external_ref={"artifact_id": matrix.artifact_id})
        with pytest.raises(OperatorError, match="reference"):
            _translator(invalid).prepare_for_translation(project=project, sources={})


def test_old_geco_has_actionable_error():
    linked = LinkedGeCoWorkspace(
        SimpleNamespace(project=object()), {"name": "fake", "workspace_path": "fake.geco"},
        object(), None)
    with pytest.raises(GeCoIntegrationError, match="Update GeCo"):
        linked.export_geometry("count")
