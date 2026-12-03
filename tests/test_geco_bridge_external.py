from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("duckdb")

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression

import text_analysis_lab as teal
from text_analysis_lab.core.writer import create_artifact_writer
from text_analysis_lab.integrations import (
    GeCoIntegrationError,
    GeCoPredictorRef,
    TeALGeCoProvider,
)
from text_analysis_lab.translators import (
    SVD,
    CountVectorizer,
    GeCoPredictor,
    TfidfTransformer,
)


class _FakeGeometricCoder:
    """Minimal current GeCo public seam used to test TeAL's bridge contract."""

    _registry: ClassVar[dict[str, _FakeGeometricCoder]] = {}

    def __init__(self, project_dir, data, keys, text, metadata, provider):
        self.project_dir = Path(project_dir)
        self.data = data.copy()
        self.keys = list(keys)
        self.text = text
        self.metadata = list(metadata)
        self.provider = provider
        self._geometries = {}
        self._views = {}
        self.launched = False
        self.launch_kwargs = None
        self.closed = False

    @classmethod
    def create_external(
        cls,
        *,
        project_dir,
        data,
        keys,
        text,
        metadata,
        external_provider,
        overwrite=False,
        **kwargs,
    ):
        assert overwrite is False
        path = Path(project_dir)
        path.mkdir(parents=True, exist_ok=False)
        (path / "project.sqlite3").touch()
        coder = cls(path, data, keys, text, metadata, external_provider)
        cls._registry[str(path.resolve())] = coder
        return coder

    @classmethod
    def open(cls, project_dir, external_provider=None, **kwargs):
        coder = cls._registry[str(Path(project_dir).resolve())]
        coder.provider = external_provider
        coder.closed = False
        return coder

    def _ordered_keys(self):
        return self.data.loc[:, self.keys].to_dict(orient="records")

    def register_external_geometry(
        self,
        *,
        name,
        external_ref,
        supports_query=False,
        supports_text_transform=False,
        public=True,
    ):
        existing = self._geometries.get(name)
        declaration = {
            "external_ref": external_ref,
            "supports_query": bool(supports_query),
            "supports_text_transform": bool(supports_text_transform),
            "public": bool(public),
        }
        if existing is not None:
            if all(existing[key] == value for key, value in declaration.items()):
                return existing["geometry_id"]
            raise ValueError(f"Conflicting geometry registration for {name!r}")
        matrix = self.provider.geometry_matrix(external_ref, self._ordered_keys())
        assert matrix.shape[0] == len(self.data)
        geometry_id = len(self._geometries) + 1
        self._geometries[name] = {
            "geometry_id": geometry_id,
            "name": name,
            "matrix": matrix,
            **declaration,
        }
        return geometry_id

    def register_external_view(self, *, geometry_id, name, external_ref):
        existing = self._views.get(name)
        declaration = {
            "geometry_id": int(geometry_id),
            "external_ref": external_ref,
        }
        if existing is not None:
            if all(existing[key] == value for key, value in declaration.items()):
                return existing["view_id"]
            raise ValueError(f"Conflicting view registration for {name!r}")
        coordinates = self.provider.view_coordinates(external_ref, self._ordered_keys())
        assert coordinates.shape == (len(self.data), 2)
        view_id = len(self._views) + 1
        self._views[name] = {
            "view_id": view_id,
            "name": name,
            "coordinates": coordinates,
            **declaration,
        }
        return view_id

    def register_topic_model(
        self, *, name, membership_artifact_id, dominant_artifact_id,
        description_artifact_id=None, topic_labels=None, if_exists="error",
    ):
        if not hasattr(self, "_topics"):
            self._topics = {}
        previous = self._topics.get(name)
        spec = {
            "membership_artifact_id": membership_artifact_id,
            "dominant_artifact_id": dominant_artifact_id,
            "description_artifact_id": description_artifact_id,
            "topic_labels": dict(topic_labels or {}),
        }
        if previous is not None:
            if if_exists == "reuse" and previous == spec:
                return list(self._topics).index(name) + 1
            raise ValueError("Conflicting Topic Model registration")
        self._topics[name] = spec
        return len(self._topics)

    def topic_models(self):
        return [
            {"topic_model_id": i + 1, "name": name, **spec}
            for i, (name, spec) in enumerate(getattr(self, "_topics", {}).items())
        ]

    def geometries(self, *, public_only=True):
        records = list(self._geometries.values())
        if public_only:
            records = [record for record in records if record["public"]]
        return [dict(record) for record in records]

    def views(self, geometry_id=None):
        records = list(self._views.values())
        if geometry_id is not None:
            records = [
                record
                for record in records
                if int(record["geometry_id"]) == int(geometry_id)
            ]
        return [dict(record) for record in records]

    def geometry_matrix(self, geometry):
        if isinstance(geometry, int):
            record = next(
                record
                for record in self._geometries.values()
                if int(record["geometry_id"]) == int(geometry)
            )
        else:
            record = self._geometries[str(geometry)]
        return self.provider.geometry_matrix(
            record["external_ref"], self._ordered_keys()
        )

    def view_coordinates(self, view_id):
        record = next(
            record
            for record in self._views.values()
            if int(record["view_id"]) == int(view_id)
        )
        return self.provider.view_coordinates(
            record["external_ref"], self._ordered_keys()
        )

    def export_codes(self, code):
        frame = self.data.loc[:3, self.keys].copy()
        frame["label"] = [1, 0, 1, 0]
        return frame

    def predictors(self):
        return [
            SimpleNamespace(
                kind="classifier",
                id=17,
                code_id=4,
                name="room_temp_logistic",
            )
        ]

    def export_predictor(self, ref, *, allow_stale=False):
        assert ref.kind == "classifier"
        assert int(ref.id) == 17
        assert int(ref.code_id) == 4
        assert ref.name == "room_temp_logistic"
        assert allow_stale is False
        geometry = self._geometries.get("tfidf") or next(
            iter(self._geometries.values())
        )
        X = np.array(
            [
                [0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [1.0, 0.0, 1.0],
                [0.0, 1.0, 1.0],
            ]
        )
        y = np.array([0, 0, 1, 1, 1, 0])
        model = LogisticRegression(random_state=0).fit(X, y)
        return {
            "format_version": 1,
            "sources": [
                {
                    "source_index": 0,
                    "geometry_id": int(geometry["geometry_id"]),
                    "geometry_name": str(geometry["name"]),
                    "n_features": 3,
                    "storage_kind": "external",
                    "external_ref": dict(geometry["external_ref"]),
                }
            ],
            "members": [
                {
                    "estimator": model,
                    "classifier_spec_id": 17,
                    "classifier_fit_id": 21,
                    "classifier_name": "room_temp_logistic",
                    "fit_classifier_name": "room_temp_logistic",
                    "source_index": 0,
                    "algorithm": "logistic_l2",
                    "hyperparameters": {"threshold": 0.5},
                    "score_kind": "probability",
                    "positive_class": 1,
                }
            ],
            "aggregation": None,
            "stacker": None,
            "positive_class": 1,
            "threshold": 0.5,
            "output_fields": ["prediction", "probability"],
            "provenance": {
                "geco_predictor_kind": "classifier",
                "geco_predictor_id": 17,
                "geco_code_id": 4,
                "geco_name": "room_temp_logistic",
            },
            "stale_at_export": False,
        }

    def export_classifier(self, name):
        ref = self.predictors()[0]
        return self.export_predictor(ref, allow_stale=False)["members"][0]["estimator"]

    def launch(self, *, host="127.0.0.1", port=8050, debug=False):
        self.launched = True
        self.launch_kwargs = {"host": host, "port": port, "debug": debug}
        return "launched"

    def close(self):
        self.closed = True


def _seed_table(project: teal.Project, *, texts=None):
    rows = pd.DataFrame(
        {
            "row_id": list(range(10)),
            "text": texts if texts is not None else [f"document {i}" for i in range(10)],
            "year": [2020 + (i % 3) for i in range(10)],
        }
    )
    writer = create_artifact_writer(
        artifact_type="table",
        artifact_dir=project.storage.artifact_dir("art_docs"),
        artifact_id="art_docs",
        label="documents",
        lineage_mode="new_key",
        basis_artifact_ids=(),
    )
    writer.write(
        {
            "keys": rows[["row_id"]],
            "data": rows[["text"]],
            "metadata": rows[["year"]],
        }
    )
    writer.finalize()
    project.catalog.register_artifact(
        artifact_id="art_docs",
        artifact_type="table",
        label="documents",
        lineage_mode="new_key",
        status="complete",
        basis_artifact_ids=(),
    )
    return project.get_artifact("art_docs")


def _seed_display_table(project: teal.Project, *, field: str = "text", count: int = 10):
    rows = pd.DataFrame(
        {
            "row_id": list(range(count)),
            field: [f"display document {i}" for i in range(count)],
        }
    )
    writer = create_artifact_writer(
        artifact_type="table",
        artifact_dir=project.storage.artifact_dir("art_display"),
        artifact_id="art_display",
        label="display_text",
        lineage_mode="new_key",
        basis_artifact_ids=(),
    )
    writer.write(
        {
            "keys": rows[["row_id"]],
            "data": rows[[field]],
        }
    )
    writer.finalize()
    project.catalog.register_artifact(
        artifact_id="art_display",
        artifact_type="table",
        label="display_text",
        lineage_mode="new_key",
        status="complete",
        basis_artifact_ids=(),
    )
    return project.get_artifact("art_display")


def _seed_matrix(
    project: teal.Project, artifact_id: str, label: str, values, *, columns
):
    is_sparse = sparse.issparse(values)
    writer = create_artifact_writer(
        artifact_type="sparse_matrix" if is_sparse else "dense_matrix",
        artifact_dir=project.storage.artifact_dir(artifact_id),
        artifact_id=artifact_id,
        label=label,
        lineage_mode="new_key",
        basis_artifact_ids=(),
    )
    writer.write(
        {
            "keys": pd.DataFrame({"row_id": list(range(values.shape[0]))}),
            "data": {"values": values, "columns": list(columns)},
        }
    )
    writer.finalize()
    project.catalog.register_artifact(
        artifact_id=artifact_id,
        artifact_type="sparse_matrix" if is_sparse else "dense_matrix",
        label=label,
        lineage_mode="new_key",
        status="complete",
        basis_artifact_ids=(),
    )
    return project.get_artifact(artifact_id)


def _frame(artifact, fields=False):
    return artifact.query(
        key_columns=True,
        data_columns=fields,
        metadata_columns=False,
        order_by="_position",
        include_position=True,
        form="table",
    )


def test_linked_geco_starts_without_geometry_and_keeps_distinct_display_text(
    tmp_path: Path, monkeypatch,
):
    import text_analysis_lab.integrations.geco as bridge

    _FakeGeometricCoder._registry.clear()
    monkeypatch.setattr(bridge, "_load_geometric_coder", lambda: _FakeGeometricCoder)
    monkeypatch.setattr(bridge, "_installed_geco_version", lambda: "0.next-test")
    with teal.Project.create(tmp_path / "geom_free", name="geom_free") as project:
        docs = _seed_table(project)
        displayed = _seed_display_table(project, field="visible")
        linked = project.geco.create(
            "initial", documents=docs, text=docs, display_text=displayed,
            text_field="text", display_text_field="visible",
            metadata_fields=["year"],
        )
        assert linked.name == "initial"
        assert linked.coder._geometries == {}
        assert linked.coder.data["text"].tolist() == [
            f"display document {i}" for i in range(10)
        ]
        assert linked.manifest["text_artifact_id"] == docs.artifact_id
        assert linked.manifest["display_text_artifact_id"] == displayed.artifact_id
        assert linked.manifest["display_text_field"] == "visible"
        linked.close()
        reopened = project.geco.open("initial")
        assert reopened.coder._geometries == {}
        assert reopened.launch() == "launched"
        reopened.close()


def test_linked_geco_rejects_projection_without_geometry(tmp_path: Path, monkeypatch):
    import text_analysis_lab.integrations.geco as bridge

    monkeypatch.setattr(bridge, "_load_geometric_coder", lambda: _FakeGeometricCoder)
    with teal.Project.create(tmp_path / "no_projection", name="no_projection") as project:
        docs = _seed_table(project)
        with pytest.raises(GeCoIntegrationError, match="requires a geometry"):
            project.geco.create(
                "initial", documents=docs, text_field="text",
                projections={"map": docs},
            )



@pytest.mark.parametrize(
    ("source_kind", "message"),
    [
        ("missing_field", "must contain data column"),
        ("partial_coverage", "does not cover all document keys"),
        ("matrix", "must be a TeAL table"),
    ],
)
def test_geometry_free_geco_validates_numerical_text_source(
    tmp_path: Path, source_kind: str, message: str,
):
    with teal.Project.create(tmp_path / source_kind, name=source_kind) as project:
        docs = _seed_table(project)
        if source_kind == "missing_field":
            source = _seed_display_table(project, field="visible")
        elif source_kind == "partial_coverage":
            source = _seed_display_table(project, field="text", count=8)
        else:
            source = _seed_matrix(
                project, "art_text_matrix", "text_matrix",
                np.ones((10, 1)), columns=["feature"],
            )
        with pytest.raises(GeCoIntegrationError, match=message):
            project.geco.create(
                "coding", documents=docs, text=source, display_text=docs,
                text_field="text",
            )
        assert project.geco.list() == []


@pytest.mark.acceptance
def test_real_geco_browser_can_initialize_before_first_geometry(tmp_path: Path):
    pytest.importorskip("geometric_coder")
    from geometric_coder.ui.app import create_app

    with teal.Project.create(tmp_path / "real_geometry_free", name="study") as project:
        docs = _seed_table(project)
        linked = project.geco.create(
            "coding", documents=docs, text_field="text",
            metadata_fields=["year"],
        )
        try:
            assert linked.coder.geometries(public_only=True) == []
            assert create_app(linked.coder).layout is not None
            geometry = project.translate(
                CountVectorizer(text_field="text", vocabulary={"document": 0}),
                docs,
            )["output"]
            geometry_id = linked.add_geometry("first_counts", geometry)
            assert len(linked.coder.geometries(public_only=True)) == 1
        finally:
            linked.close()

        reopened = project.geco.open("coding")
        try:
            assert len(reopened.coder.geometries(public_only=True)) == 1
            assert reopened.coder.geometry_matrix(geometry_id).shape == (10, 1)
            assert create_app(reopened.coder).layout is not None
        finally:
            reopened.close()


def test_linked_geco_create_export_reopen_and_apply(tmp_path: Path, monkeypatch):
    import text_analysis_lab.integrations.geco as bridge

    _FakeGeometricCoder._registry.clear()
    monkeypatch.setattr(bridge, "_load_geometric_coder", lambda: _FakeGeometricCoder)
    monkeypatch.setattr(bridge, "_installed_geco_version", lambda: "0.next-test")

    project_path = tmp_path / "project"
    project = teal.Project.create(project_path, name="geco_bridge")
    try:
        F = _seed_table(project)
        geometry = project.translate(
            CountVectorizer(
                text_field="text",
                vocabulary={"document": 0, "alpha": 1, "beta": 2},
            ),
            F,
        )["output"]
        geometry_values = geometry.get_matrix()
        view_values = np.array([[float(i), -float(i)] for i in range(10)])
        view = _seed_matrix(
            project,
            "art_view",
            "umap",
            view_values,
            columns=["x", "y"],
        )

        split = project.probability_split(
            F, n=3, sample_label="audit", remainder_label="train", random_state=7
        )
        T = split["train"]
        t_keys = _frame(T)["row_id"].astype(int).tolist()

        linked = project.geco.create(
            "roomtemp",
            documents=T,
            text_field="text",
            metadata_fields=["year"],
            geometry=geometry,
            text=F,
            display_text=F,
            geometry_name="tfidf",
            projections={"umap": view},
        )

        assert linked.name == "roomtemp"
        assert linked.coder.data["row_id"].astype(int).tolist() == t_keys
        assert linked.coder.data["text"].tolist() == [f"document {i}" for i in t_keys]
        assert linked.coder.data["year"].astype(int).tolist() == [
            2020 + (i % 3) for i in t_keys
        ]
        np.testing.assert_array_equal(
            linked.coder._geometries["tfidf"]["matrix"].toarray(),
            geometry_values[t_keys, :].toarray(),
        )
        np.testing.assert_array_equal(
            linked.coder._views["umap"]["coordinates"],
            view_values[t_keys, :],
        )
        assert project.geco.list()[0]["name"] == "roomtemp"
        assert linked.launch() == "launched"
        assert linked.coder.launch_kwargs == {
            "host": "127.0.0.1",
            "port": 8050,
            "debug": False,
        }
        assert linked.launch(host="127.0.0.1", port=8051, debug=True) == "launched"
        assert linked.coder.launch_kwargs == {
            "host": "127.0.0.1",
            "port": 8051,
            "debug": True,
        }
        diagnostics = linked.resource_diagnostics()
        assert diagnostics["name"].tolist() == ["tfidf", "umap"]
        assert diagnostics["rows"].tolist() == [T.n_rows, T.n_rows]
        assert diagnostics["columns"].tolist() == [3, 2]
        assert diagnostics["finite"].tolist() == [True, True]

        L_T = linked.export_codes("room temperature", output_label="human_labels")
        assert L_T.descriptor["lineage"]["basis_artifact_ids"] == [T.artifact_id]
        labels = _frame(L_T, ["label"])
        assert labels["row_id"].astype(int).tolist() == t_keys[:4]
        assert labels["label"].astype(int).tolist() == [1, 0, 1, 0]

        refs = linked.predictors()
        assert refs == [
            GeCoPredictorRef(
                kind="classifier", id=17, code_id=4, name="room_temp_logistic"
            )
        ]
        predictor = linked.export_predictor(refs[0])
        assert isinstance(predictor, GeCoPredictor)
        L_F = project.translate(predictor, [geometry])["output"]
        predicted = _frame(L_F, ["prediction", "probability"])
        assert len(predicted) == 10
        assert predicted["probability"].between(0.0, 1.0).all()

        descriptor = linked.manifest
        assert descriptor["schema_version"] == 3
        assert descriptor["documents_artifact_id"] == T.artifact_id
        assert descriptor["text_artifact_id"] == F.artifact_id
        assert descriptor["display_text_artifact_id"] == F.artifact_id
        assert descriptor["created_with_geco_version"] == "0.next-test"
        assert "geometries" not in descriptor
        assert "projections" not in descriptor
        assert "geco_geometry_id" not in descriptor
        assert "geco_view_id" not in descriptor

        listing = project.geco.list()[0]
        assert listing["name"] == "roomtemp"
        assert listing["documents_artifact_id"] == T.artifact_id
        assert listing["text_artifact_id"] == F.artifact_id
        assert listing["display_text_artifact_id"] == F.artifact_id
        assert "geometries" not in listing
        assert "projections" not in listing

    finally:
        project.close()


def test_linked_geco_display_text_does_not_become_metadata_source(
    tmp_path: Path, monkeypatch
):
    import text_analysis_lab.integrations.geco as bridge

    _FakeGeometricCoder._registry.clear()
    monkeypatch.setattr(bridge, "_load_geometric_coder", lambda: _FakeGeometricCoder)
    monkeypatch.setattr(bridge, "_installed_geco_version", lambda: "0.next-test")

    project = teal.Project.create(tmp_path / "project", name="geco_display_metadata")
    try:
        text = _seed_table(project)
        display_text = _seed_display_table(project)
        geometry = project.translate(
            CountVectorizer(
                text_field="text",
                vocabulary={"document": 0, "alpha": 1, "beta": 2},
            ),
            text,
        )["output"]
        split = project.probability_split(
            text,
            n=3,
            sample_label="audit",
            remainder_label="train",
            random_state=7,
        )
        documents = split["train"]
        document_keys = _frame(documents)["row_id"].astype(int).tolist()

        linked = project.geco.create(
            "separate_sources",
            documents=documents,
            text=text,
            display_text=display_text,
            text_field="text",
            metadata_fields=["year"],
            geometry=geometry,
            geometry_name="counts",
        )

        assert linked.coder.data["row_id"].astype(int).tolist() == document_keys
        assert linked.coder.data["text"].tolist() == [
            f"display document {key}" for key in document_keys
        ]
        assert linked.coder.data["year"].astype(int).tolist() == [
            2020 + (key % 3) for key in document_keys
        ]
        assert linked.manifest["documents_artifact_id"] == documents.artifact_id
        assert linked.manifest["text_artifact_id"] == text.artifact_id
        assert linked.manifest["display_text_artifact_id"] == display_text.artifact_id
    finally:
        project.close()


def test_three_record_linked_provider_is_thread_local_and_survives_project_close(
    tmp_path: Path, monkeypatch
) -> None:
    """Exercise the same cross-thread boundary used by GeCo Dash callbacks."""
    import text_analysis_lab.integrations.geco as bridge

    _FakeGeometricCoder._registry.clear()
    monkeypatch.setattr(bridge, "_load_geometric_coder", lambda: _FakeGeometricCoder)
    monkeypatch.setattr(bridge, "_installed_geco_version", lambda: "0.next-test")

    csv_path = tmp_path / "tiny.csv"
    pd.DataFrame(
        {
            "text": [
                "apple orchard fruit",
                "engine piston motor",
                "ocean coral reef",
            ],
            "kind": ["fruit", "machine", "sea"],
        }
    ).to_csv(csv_path, index=False)

    project_path = tmp_path / "tiny_project"
    project = teal.Project.create(project_path, name="tiny_geco")
    provider = None
    try:
        documents = project.read_csv(
            csv_path,
            text_fields="text",
            metadata_fields="kind",
            output_label="tiny_documents",
        )
        geometry = project.translate(
            CountVectorizer(text_field="text", min_df=1), documents
        )["output"]
        view = project.translate(SVD(n_components=2, random_state=7), geometry)[
            "output"
        ]

        linked = project.geco.create(
            "tiny",
            documents=documents,
            text_field="text",
            metadata_fields=["kind"],
            geometry=geometry,
            geometry_name="counts",
            projections={"svd2": view},
        )
        provider = linked.external_provider

        # Force both the original catalog and query engine to be used on the
        # notebook/main thread before worker-thread provider requests begin.
        project.list_artifacts()
        documents.query(data_columns=False, include_position=True, form="table")

        requested = [{"row_id": 2}, {"row_id": 0}, {"row_id": 1}]
        expected_geometry = geometry.get_matrix(positions=[2, 0, 1]).toarray()
        expected_view = np.asarray(view.get_matrix(positions=[2, 0, 1]), dtype=float)

        with ThreadPoolExecutor(max_workers=2) as pool:
            geometry_future = pool.submit(
                provider.geometry_matrix,
                {"artifact_id": geometry.artifact_id},
                requested,
            )
            view_future = pool.submit(
                provider.view_coordinates,
                {"artifact_id": view.artifact_id},
                requested,
            )
            threaded_geometry = geometry_future.result()
            threaded_view = view_future.result()

        assert sparse.issparse(threaded_geometry)
        np.testing.assert_array_equal(threaded_geometry.toarray(), expected_geometry)
        np.testing.assert_allclose(threaded_view, expected_view)
        assert threaded_view.dtype == np.float64
        assert threaded_view.flags.c_contiguous

        diagnostics = linked.resource_diagnostics()
        assert diagnostics[["name", "rows", "columns"]].to_dict("records") == [
            {"name": "counts", "rows": 3, "columns": expected_geometry.shape[1]},
            {"name": "svd2", "rows": 3, "columns": 2},
        ]
    finally:
        project.close()

    assert provider is not None
    # The provider stores the durable project path, so callbacks remain safe even
    # if the original notebook Project object has already been closed.
    with ThreadPoolExecutor(max_workers=1) as pool:
        after_close = pool.submit(
            provider.geometry_matrix,
            {"artifact_id": geometry.artifact_id},
            [{"row_id": 2}, {"row_id": 0}, {"row_id": 1}],
        ).result()
    np.testing.assert_array_equal(after_close.toarray(), expected_geometry)

    reopened = teal.Project.open(project_path)
    try:
        monkeypatch.setattr(
            bridge, "_load_geometric_coder", lambda: _FakeGeometricCoder
        )
        linked2 = reopened.geco.open("tiny")
        assert isinstance(linked2.external_provider, TeALGeCoProvider)
        diagnostics2 = linked2.resource_diagnostics()
        assert diagnostics2[["name", "rows", "columns"]].to_dict("records") == [
            {"name": "counts", "rows": 3, "columns": expected_geometry.shape[1]},
            {"name": "svd2", "rows": 3, "columns": 2},
        ]
        with ThreadPoolExecutor(max_workers=1) as pool:
            reopened_matrix = pool.submit(
                linked2.external_provider.geometry_matrix,
                {"artifact_id": geometry.artifact_id},
                [{"row_id": 2}, {"row_id": 0}, {"row_id": 1}],
            ).result()
        np.testing.assert_array_equal(reopened_matrix.toarray(), expected_geometry)
    finally:
        reopened.close()


def test_linked_geco_add_resources_use_geco_registry_without_mutating_descriptor(
    tmp_path: Path, monkeypatch
) -> None:
    import text_analysis_lab.integrations.geco as bridge

    _FakeGeometricCoder._registry.clear()
    monkeypatch.setattr(bridge, "_load_geometric_coder", lambda: _FakeGeometricCoder)
    monkeypatch.setattr(bridge, "_installed_geco_version", lambda: "0.next-test")
    project = teal.Project.create(tmp_path / "project", name="geco_registry")
    try:
        F = _seed_table(project)
        geometry1 = project.translate(CountVectorizer(text_field="text", min_df=1), F)[
            "output"
        ]
        geometry2 = project.translate(
            CountVectorizer(
                text_field="text",
                vocabulary={"document": 0, "other": 1},
            ),
            F,
        )["output"]
        view1 = _seed_matrix(
            project,
            "v1",
            "v1",
            np.column_stack([np.arange(10), np.arange(10)]),
            columns=["x", "y"],
        )
        view2 = _seed_matrix(
            project,
            "v2",
            "v2",
            np.column_stack([np.arange(10), -np.arange(10)]),
            columns=["x", "y"],
        )
        linked = project.geco.create(
            "registry",
            documents=F,
            text_field="text",
            geometry=geometry1,
            geometry_name="first",
            projections={"first_view": view1},
        )
        before = linked.manifest
        second_id = linked.add_geometry("second", geometry2)
        second_view_id = linked.add_projection("second_view", view2, geometry="second")
        assert second_id == 2
        assert second_view_id == 2
        assert linked.add_geometry("second", geometry2) == second_id
        assert (
            linked.add_projection("second_view", view2, geometry="second")
            == second_view_id
        )
        with pytest.raises(ValueError, match="Conflicting geometry registration"):
            linked.add_geometry("second", geometry1)
        with pytest.raises(ValueError, match="Conflicting view registration"):
            linked.add_projection("second_view", view1, geometry="second")
        assert linked.manifest == before
        geometry_records = linked.coder.geometries()
        assert [record["name"] for record in geometry_records] == ["first", "second"]
        assert [record["supports_text_transform"] for record in geometry_records] == [
            True,
            True,
        ]
        assert [record["name"] for record in linked.coder.views()] == [
            "first_view",
            "second_view",
        ]
        diagnostics = linked.resource_diagnostics()
        assert diagnostics["name"].tolist() == [
            "first",
            "second",
            "first_view",
            "second_view",
        ]
    finally:
        project.close()


def test_create_registration_failure_removes_new_workspace_and_link(
    tmp_path: Path, monkeypatch
) -> None:
    import text_analysis_lab.integrations.geco as bridge

    _FakeGeometricCoder._registry.clear()
    monkeypatch.setattr(bridge, "_load_geometric_coder", lambda: _FakeGeometricCoder)
    monkeypatch.setattr(bridge, "_installed_geco_version", lambda: "0.next-test")

    def fail_view_registration(self, *, geometry_id, name, external_ref):
        raise RuntimeError("injected view registration failure")

    monkeypatch.setattr(
        _FakeGeometricCoder, "register_external_view", fail_view_registration
    )
    project = teal.Project.create(tmp_path / "project", name="geco_transaction")
    try:
        F = _seed_table(project)
        geometry = project.translate(
            CountVectorizer(
                text_field="text",
                vocabulary={"document": 0, "alpha": 1, "beta": 2},
            ),
            F,
        )["output"]
        view = _seed_matrix(
            project,
            "v",
            "v",
            np.column_stack([np.arange(10), np.arange(10)]),
            columns=["x", "y"],
        )
        with pytest.raises(RuntimeError, match="injected view registration failure"):
            project.geco.create(
                "broken",
                documents=F,
                text_field="text",
                geometry=geometry,
                projections={"view": view},
            )
        assert not (
            project.storage.teal_dir / "geco" / "links" / "broken.json"
        ).exists()
        assert not (
            project.storage.teal_dir / "geco" / "workspaces" / "broken.geco"
        ).exists()
    finally:
        project.close()


def test_old_link_descriptor_is_rejected_without_migration(tmp_path: Path) -> None:
    project = teal.Project.create(tmp_path / "project", name="geco_old_link")
    try:
        link = project.storage.teal_dir / "geco" / "links" / "old.json"
        link.parent.mkdir(parents=True, exist_ok=True)
        link.write_text(
            '{"schema_version": 1, "name": "old", "workspace_path": "workspaces/old.geco", '
            '"documents_artifact_id": "art_docs"}',
            encoding="utf-8",
        )
        with pytest.raises(
            GeCoIntegrationError,
            match=r"Incompatible pre-1\.0 linked GeCo descriptor schema 1",
        ):
            project.geco.open("old")
    finally:
        project.close()


def test_linked_geco_rejects_nonreplayable_geometry(
    tmp_path: Path, monkeypatch
):
    import text_analysis_lab.integrations.geco as bridge

    _FakeGeometricCoder._registry.clear()
    monkeypatch.setattr(bridge, "_load_geometric_coder", lambda: _FakeGeometricCoder)
    project = teal.Project.create(tmp_path / "project", name="geco_no_query")
    try:
        F = _seed_table(project)
        geometry = _seed_matrix(
            project,
            "art_geometry",
            "tfidf",
            sparse.eye(10, 3, format="csr"),
            columns=["a", "b", "c"],
        )
        with pytest.raises(
            GeCoIntegrationError, match="not replayable from declared text"
        ):
            project.geco.create(
                "roomtemp",
                documents=F,
                text_field="text",
                geometry=geometry,
            )
    finally:
        project.close()


def test_linked_geco_replayable_geometry_supports_symmetric_query_and_text_transform(
    tmp_path: Path, monkeypatch
):
    import text_analysis_lab.integrations.geco as bridge

    _FakeGeometricCoder._registry.clear()
    monkeypatch.setattr(bridge, "_load_geometric_coder", lambda: _FakeGeometricCoder)
    monkeypatch.setattr(bridge, "_installed_geco_version", lambda: "0.next-test")
    project = teal.Project.create(tmp_path / "project", name="geco_query")
    try:
        F = _seed_table(project)
        counts = project.translate(CountVectorizer(text_field="text"), F)["output"]
        tfidf = project.translate(TfidfTransformer(), counts)["output"]
        linked = project.geco.create(
            "query_room",
            documents=F,
            text_field="text",
            geometry=tfidf,
            geometry_name="tfidf",
        )
        assert isinstance(linked.external_provider, TeALGeCoProvider)
        geometry_record = linked.coder.geometries()[0]
        assert geometry_record["supports_query"] is True
        assert geometry_record["supports_text_transform"] is True
        external_ref = geometry_record["external_ref"]
        query = linked.external_provider.transform_query(
            external_ref, "linked document"
        )
        query_as_text = linked.external_provider.transform_texts(
            external_ref, ["linked document"]
        )
        texts = linked.external_provider.transform_texts(
            external_ref, ["linked document 1", "unseen words"]
        )
        assert query.shape == (1, len(tfidf.get_data_columns()))
        assert texts.shape == (2, len(tfidf.get_data_columns()))
        np.testing.assert_allclose(
            query.toarray() if sparse.issparse(query) else query,
            query_as_text.toarray() if sparse.issparse(query_as_text) else query_as_text,
        )
    finally:
        project.close()


def test_topic_model_registration_at_create_and_after_open(tmp_path: Path, monkeypatch) -> None:
    from text_analysis_lab.translators.argmax import ArgMax
    import text_analysis_lab.integrations.geco as bridge

    _FakeGeometricCoder._registry.clear()
    monkeypatch.setattr(bridge, "_load_geometric_coder", lambda: _FakeGeometricCoder)
    monkeypatch.setattr(bridge, "_installed_geco_version", lambda: "0.next-test")
    project = teal.Project.create(tmp_path / "project", name="topic_link")
    try:
        docs = _seed_table(project)
        counts = project.translate(
            CountVectorizer(text_field="text", min_df=1), docs
        )["output"]
        dominant = project.translate(ArgMax(), counts)["output"]
        # These are ordinary TeAL artifacts, not a special topic-model class.
        linked = project.geco.create(
            "topics", documents=docs, text_field="text", geometry=counts,
            topic_models={
                "initial": {
                    "membership": counts,
                    "dominant": dominant,
                    "topic_labels": {"document": "Document"},
                },
            },
        )
        assert linked.coder.topic_models()[0]["name"] == "initial"
        assert linked.coder.topic_models()[0]["membership_artifact_id"] == counts.artifact_id
        assert "topic_models" not in linked.manifest
        assert linked.add_topic_model(
            "second", membership=counts.artifact_id,
            dominant=dominant.artifact_id,
        ) == 2
        linked.close()
        reopened = project.geco.open("topics")
        assert [r["name"] for r in reopened.coder.topic_models()] == [
            "initial", "second",
        ]
        assert reopened.add_topic_model(
            "second", membership=counts, dominant=dominant, if_exists="reuse"
        ) == 2
        with pytest.raises(ValueError, match="Conflicting"):
            reopened.add_topic_model(
                "second", membership=counts, dominant=dominant
            )

        keys = reopened.coder._ordered_keys()
        packet = reopened.external_provider.read_artifact(counts.artifact_id, keys[:3])
        assert packet.kind == "matrix"
        assert packet.positions == [0, 1, 2]
        np.testing.assert_array_equal(
            packet.values.toarray() if sparse.issparse(packet.values) else packet.values,
            counts.get_matrix(positions=[0, 1, 2]).toarray()
            if sparse.issparse(counts.get_matrix(positions=[0, 1, 2]))
            else counts.get_matrix(positions=[0, 1, 2]),
        )
        max_packet = reopened.external_provider.read_artifact(dominant.artifact_id, keys[:3])
        assert max_packet.kind == "table"
        assert max_packet.positions == [0, 1, 2]
        assert {"max_feature", "max_value"}.issubset(max_packet.values.columns)
    finally:
        project.close()


def test_bad_topic_registration_rolls_back_new_link(tmp_path: Path, monkeypatch) -> None:
    from text_analysis_lab.translators.argmax import ArgMax
    import text_analysis_lab.integrations.geco as bridge

    _FakeGeometricCoder._registry.clear()
    monkeypatch.setattr(bridge, "_load_geometric_coder", lambda: _FakeGeometricCoder)
    monkeypatch.setattr(bridge, "_installed_geco_version", lambda: "0.next-test")
    project = teal.Project.create(tmp_path / "project", name="invalid_topic")
    try:
        docs = _seed_table(project)
        matrix = project.translate(
            CountVectorizer(text_field="text", min_df=1), docs
        )["output"]
        argmax = project.translate(ArgMax(), matrix)["output"]
        with pytest.raises(bridge.GeCoIntegrationError, match="must be a TeAL ArgMax"):
            project.geco.create(
                "invalid", documents=docs, text_field="text", geometry=matrix,
                topic_models={"wrong": {"membership": matrix, "dominant": matrix}},
            )
        assert not (project.storage.teal_dir / "geco" / "links" / "invalid.json").exists()
        assert not (project.storage.teal_dir / "geco" / "workspaces" / "invalid.geco").exists()
        with pytest.raises(bridge.GeCoIntegrationError, match="requires membership"):
            project.geco.create(
                "also_invalid", documents=docs, text_field="text", geometry=matrix,
                topic_models={"incomplete": {"membership": matrix}},
            )
        assert not (project.storage.teal_dir / "geco" / "links" / "also_invalid.json").exists()

        unrelated = project.from_keyed_frame(
            docs,
            argmax.query(
                key_columns=True, data_columns=["max_feature", "max_value"],
                metadata_columns=False, form="table",
            ),
            data_fields=["max_feature", "max_value"],
            require_complete=True,
        )
        with pytest.raises(bridge.GeCoIntegrationError, match="provenance"):
            project.geco.create(
                "unrelated", documents=docs, text_field="text", geometry=matrix,
                topic_models={"bad": {
                    "membership": matrix, "dominant": unrelated,
                }},
            )
        assert argmax.artifact_type.value == "table"
    finally:
        project.close()


def test_topic_batch_persisted_sparse_dense_argmax_and_detached_results(
    tmp_path: Path, monkeypatch,
):
    """The same keyed packets are returned after the batched session closes."""
    from contextlib import contextmanager
    from text_analysis_lab.translators.argmax import ArgMax

    path = tmp_path / "topic_batch"
    with teal.Project.create(path, name="topic_batch") as project:
        dense = _seed_matrix(
            project, "topic_dense", "topic_dense",
            np.array([[10., 1.], [20., 2.], [30., 3.], [40., 4.]]),
            columns=["topic_a", "topic_b"],
        )
        sparse_matrix = _seed_matrix(
            project, "topic_sparse", "topic_sparse",
            sparse.csr_matrix(np.array([
                [0., 1.], [2., 0.], [0., 3.], [4., 0.],
            ])),
            columns=["topic_a", "topic_b"],
        )
        argmax = project.translate(ArgMax(), dense)["output"]
        description = _seed_matrix(
            project, "topic_description", "topic_description",
            np.array([[0.6, 0.4], [0.2, 0.8]]),
            columns=["word_a", "word_b"],
        )
        ids = [dense.artifact_id, sparse_matrix.artifact_id,
               argmax.artifact_id, description.artifact_id]
        # Original and batch APIs must agree, including duplicates and misses.
        keys = [{"row_id": 3}, {"row_id": 90}, {"row_id": 1},
                {"row_id": 3}, {"row_id": 0}]
        requested = [(ids[0], keys), (ids[1], keys),
                     (ids[2], keys), (ids[3], None)]
        provider = TeALGeCoProvider(project)
        expected = [provider.read_artifact(*request) for request in requested]
        original_dense = dense.get_matrix().copy()
        original_sparse = sparse_matrix.get_matrix().copy()
        original_argmax = argmax.query(
            key_columns=False, data_columns=True,
            metadata_columns=False, form="table",
            order_by="_position",
        )
        opens, closes = [], []
        real_session = provider._project_session

        @contextmanager
        def counted_session():
            session = None
            try:
                with real_session() as session:
                    opens.append(session)
                    yield session
            finally:
                if session is not None:
                    closes.append(session)

        # Count only this provider's sessions, not unrelated Project closures
        # performed by Python garbage collection during the test.
        monkeypatch.setattr(provider, "_project_session", counted_session)
        got = provider.read_artifacts(requested)
        assert len(opens) == len(closes) == 1
        assert opens[0] is closes[0]
        assert [packet.kind for packet in got] == [
            "matrix", "matrix", "table", "matrix"
        ]
        for actual, old in zip(got, expected, strict=True):
            assert actual.kind == old.kind
            assert actual.columns == old.columns
            assert actual.positions == old.positions
            assert actual.row_ids == old.row_ids
            if actual.kind == "table":
                pd.testing.assert_frame_equal(actual.values, old.values)
            else:
                a = actual.values.toarray() if sparse.issparse(actual.values) else actual.values
                b = old.values.toarray() if sparse.issparse(old.values) else old.values
                np.testing.assert_array_equal(a, b)
        for packet in got[:3]:
            assert packet.positions == [0, 2, 3, 4]
        np.testing.assert_array_equal(
            got[0].values,
            original_dense[[3, 1, 3, 0]],
        )
        assert sparse.issparse(got[1].values)
        np.testing.assert_array_equal(
            got[1].values.toarray(), original_sparse[[3, 1, 3, 0]].toarray()
        )
        assert got[2].values["max_feature"].tolist() == (
            original_argmax.iloc[[3, 1, 3, 0]]["max_feature"].tolist()
        )
        assert got[3].row_ids == [0, 1]
        np.testing.assert_array_equal(
            got[3].values, np.array([[0.6, 0.4], [0.2, 0.8]])
        )

    # Results remain readable and independently mutable after closure.
    got[0].values[0, 0] = -1
    assert got[0].values[0, 0] == -1
    assert expected[0].values[0, 0] == 40
    got[1].values.data[:] = -7
    assert expected[1].values.data.min() >= 0
    got[2].values.iloc[0, 0] = "changed"
    assert expected[2].values.iloc[0, 0] != "changed"
    assert got[3].values.shape == (2, 2)


def test_topic_batch_concurrent_sessions_and_error_parity(tmp_path: Path, monkeypatch):
    from contextlib import contextmanager
    from text_analysis_lab.translators.argmax import ArgMax
    from threading import get_ident
    from collections import Counter

    path = tmp_path / "topic_parallel"
    with teal.Project.create(path, name="topic_parallel") as project:
        membership = _seed_matrix(
            project, "parallel_membership", "parallel_membership",
            sparse.csr_matrix(np.array([[2., 0.], [0., 5.], [6., 1.]])),
            columns=["topic_a", "topic_b"],
        )
        argmax = project.translate(ArgMax(), membership)["output"]
        provider = TeALGeCoProvider(project)
        requests = [
            (membership.artifact_id, [{"row_id": 2}, {"row_id": 0}]),
            (argmax.artifact_id, [{"row_id": 1}, {"row_id": 2}]),
        ]
        for read in (
            lambda: provider.read_artifact("does-not-exist", []),
            lambda: provider.read_artifacts([("does-not-exist", [])]),
        ):
            with pytest.raises(GeCoIntegrationError, match="not available"):
                read()
        for read in (
            lambda: provider.read_artifact(argmax.artifact_id, None),
            lambda: provider.read_artifacts([(argmax.artifact_id, None)]),
        ):
            with pytest.raises(GeCoIntegrationError, match="must be matrices"):
                read()
        for read in (
            lambda: provider.read_artifact(membership.artifact_id, [{}]),
            lambda: provider.read_artifacts([(membership.artifact_id, [{}])]),
        ):
            with pytest.raises(GeCoIntegrationError, match="missing TeAL primary-key"):
                read()

        events = []
        real_session = provider._project_session

        @contextmanager
        def counted_session():
            session = None
            try:
                with real_session() as session:
                    events.append(("open", get_ident(), session))
                    yield session
            finally:
                if session is not None:
                    events.append(("close", get_ident(), session))

        monkeypatch.setattr(provider, "_project_session", counted_session)

        def fetch_one(_):
            packets = provider.read_artifacts(requests)
            assert [packet.positions for packet in packets] == [[0, 1], [0, 1]]
            return packets[0].values.toarray(), packets[1].values["max_feature"].tolist()

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(fetch_one, range(8)))
        assert len(events) == 16
        opens = Counter((thread, project_id) for kind, thread, project_id in events
                        if kind == "open")
        closes = Counter((thread, project_id) for kind, thread, project_id in events
                         if kind == "close")
        assert opens == closes
        assert sum(opens.values()) == 8
        for matrix, labels in results:
            np.testing.assert_array_equal(matrix, np.array([[6., 1.], [2., 0.]]))
            assert len(labels) == 2


def test_create_reuses_exploratory_workspace_without_rebuilding(tmp_path, monkeypatch):
    import text_analysis_lab.integrations.geco as bridge

    _FakeGeometricCoder._registry.clear()
    monkeypatch.setattr(bridge, "_load_geometric_coder", lambda: _FakeGeometricCoder)
    monkeypatch.setattr(bridge, "_installed_geco_version", lambda: "0.next-test")
    path = tmp_path / "reuse"
    with teal.Project.create(path, name="reuse") as project:
        docs = _seed_table(project)
        display = _seed_display_table(project, field="visible")
        linked = project.geco.create(
            "explore", documents=docs, text_field="text", metadata_fields=["year"],
        )
        manifest = linked.manifest
        db = linked.path / "project.sqlite3"
        stamp = db.stat().st_mtime_ns
        geometry = project.translate(
            CountVectorizer(text_field="text", min_df=1), docs
        )["output"]
        geometry_id = linked.add_geometry("later", geometry)
        coder = linked.coder

        def unexpected(*args, **kwargs):
            pytest.fail("Reuse must not create or materialize a workspace")

        monkeypatch.setattr(_FakeGeometricCoder, "create_external", unexpected)
        monkeypatch.setattr(bridge.GeCoManager, "_source_document_frame", unexpected)
        monkeypatch.setattr(bridge.TeALGeCoProvider, "geometry_matrix", unexpected)
        assert project.geco.create(
            "explore", documents=docs.artifact_id, text_field="text",
            metadata_fields=["year"],
        ) is linked
        assert project.geco.create(
            "explore", documents=docs, text_field="text", metadata_fields=["year"],
            geometry=geometry, geometry_name="later",
        ) is linked
        for changes in (
            {"documents": display},
            {"text": display},
            {"display_text": display},
            {"text_field": "other"},
            {"display_text_field": "other"},
            {"metadata_fields": []},
            {"geometry": geometry, "geometry_name": "missing"},
        ):
            options = dict(documents=docs, text_field="text", metadata_fields=["year"])
            options.update(changes)
            with pytest.raises(GeCoIntegrationError, match="incompatible"):
                project.geco.create("explore", **options)
        assert linked.manifest == manifest
        assert db.stat().st_mtime_ns == stamp

    with teal.Project.open(path) as project:
        reopened = project.geco.create(
            "explore", documents="art_docs", text_field="text", metadata_fields=["year"],
        )
        assert reopened.coder is coder
        assert reopened.manifest == manifest
        assert reopened.coder.geometries()[0]["geometry_id"] == geometry_id
        assert reopened.predictors()[0].id == 17
        assert db.stat().st_mtime_ns == stamp


def test_create_rejects_half_state_and_preserves_explicit_overwrite(tmp_path, monkeypatch):
    import text_analysis_lab.integrations.geco as bridge

    _FakeGeometricCoder._registry.clear()
    monkeypatch.setattr(bridge, "_load_geometric_coder", lambda: _FakeGeometricCoder)
    monkeypatch.setattr(bridge, "_installed_geco_version", lambda: "0.next-test")
    with teal.Project.create(tmp_path / "half", name="half") as project:
        docs = _seed_table(project)
        options = dict(documents=docs, text_field="text")
        manager = project.geco
        orphan = manager._workspace_path("orphan")
        orphan.mkdir()
        marker = orphan / "keep"
        marker.write_text("keep")
        with pytest.raises(GeCoIntegrationError, match="incomplete"):
            manager.create("orphan", **options)
        assert marker.read_text() == "keep"

        linked = manager.create("example", **options)
        replacement = manager.create("example", **options, overwrite=True)
        assert replacement is not linked
        assert linked.coder.closed
        manifest_path = manager._manifest_path("example")
        before = manifest_path.read_bytes()
        (replacement.path / "project.sqlite3").unlink()
        with pytest.raises(GeCoIntegrationError, match="incomplete"):
            manager.create("example", **options)
        assert manifest_path.read_bytes() == before
        assert not (replacement.path / "project.sqlite3").exists()


def test_real_geco_repeat_create_preserves_persisted_judgments_and_fit(
    tmp_path: Path, monkeypatch,
):
    from functools import wraps

    geometric_coder = pytest.importorskip("geometric_coder")
    from sklearn.tree import DecisionTreeClassifier
    from text_analysis_lab.translators.argmax import ArgMax
    import text_analysis_lab.integrations.geco as bridge

    path = tmp_path / "real_reuse"
    texts = [
        "excellent clear useful", "bad confusing weak",
        "excellent helpful strong", "terrible unclear weak",
        "helpful clear useful", "bad difficult confusing",
        "strong helpful excellent", "weak confusing difficult",
        "excellent clear strong", "bad weak",
    ]

    def snapshot(linked):
        coder = linked.coder
        return {
            "manifest": linked.manifest,
            "project": coder.database.project_metadata(),
            "observations": [
                (row["observation_id"], row["unit_id"], row["user_key"])
                for row in coder.database.list_observations()
            ],
            "codes": coder.codes(),
            "annotations": coder.current_annotations(),
            "geometries": coder.geometries(public_only=False),
            "views": coder.views(),
            "topics": coder.topic_models(),
            "predictors": coder.predictors(),
            "fits": coder.database.list_classifier_fits(),
        }

    def export_prediction(linked, predictor_id):
        coder = linked.coder
        ref = next(row for row in coder.predictors() if row.id == predictor_id)
        exported = coder.export_predictor(ref)
        keys = [{"row_id": i} for i in (9, 8, 3, 0)]
        inputs = [
            linked.external_provider.geometry_matrix(source.external_ref, keys)
            for source in exported.sources
        ]
        return exported.members[0].classifier_fit_id, exported.predict_batch(inputs).probability

    with teal.Project.create(path, name="real_reuse") as project:
        docs = _seed_table(project, texts=texts)
        counts = project.translate(CountVectorizer(text_field="text"), docs)["output"]
        dominant = project.translate(ArgMax(), counts)["output"]
        coordinates = np.column_stack([np.arange(10), -np.arange(10)]).astype(float)
        view = _seed_matrix(project, "reuse_view", "view", coordinates, columns=["x", "y"])
        other_view = _seed_matrix(
            project, "other_view", "other view", -coordinates, columns=["x", "y"],
        )
        options = dict(
            documents=docs.artifact_id, text_field="text", metadata_fields=["year"],
            geometry=counts.artifact_id, geometry_name="lexical",
            projections={"plot": view.artifact_id},
            topic_models={
                "topics": {
                    "membership": counts.artifact_id,
                    "dominant": dominant.artifact_id,
                    "topic_labels": {"excellent": "Excellent"},
                },
            },
        )
        linked = project.geco.create("coding", **options)
        coder = linked.coder
        code_id = coder.create_code("quality")
        observations = coder.database.list_observations()
        assert [row["user_key"]["row_id"] for row in observations] == list(range(10))
        events = [
            coder.annotate(
                row["observation_id"], code_id,
                "positive" if i % 2 == 0 else "negative",
            )
            for i, row in enumerate(observations[:8])
        ]
        geometry_id = coder.geometries()[0]["geometry_id"]
        predictor_id = coder.create_classifier_spec(
            code_id=code_id, name="retained tree", geometry_id=geometry_id,
            algorithm="decision_tree", hyperparameters={"threshold": 0.5},
        )
        fit = coder.train_classifier(code_id=code_id, classifier_spec_id=predictor_id)
        expected = snapshot(linked)
        assert len(expected["annotations"]) == len(events) == 8
        assert {row["annotation_event_id"] for row in expected["annotations"]} == set(events)
        assert all(row["origin"] == "human_direct" for row in expected["annotations"])
        assert len(expected["fits"]) == 1
        fit_id, probability = export_prediction(linked, predictor_id)
        assert fit_id == fit["classifier_fit_id"]
        assert len(probability) == 4
        assert np.ptp(probability) > 0
        workspace_path = linked.path

        def forbidden(*args, **kwargs):
            pytest.fail("Repeat creation attempted to recreate, register or refit")

        for method in (
            "create_external", "register_external_geometry", "register_external_view",
            "register_topic_model", "train_classifier", "train_classifier_committee",
        ):
            # Keep the real API signature visible to TeAL's capability check
            # during reopen, while still failing if the method is invoked.
            original = getattr(geometric_coder.GeometricCoder, method)
            guard = wraps(original)(lambda *args, **kwargs: forbidden(*args, **kwargs))
            monkeypatch.setattr(geometric_coder.GeometricCoder, method, guard)
        monkeypatch.setattr(DecisionTreeClassifier, "fit", forbidden)
        monkeypatch.setattr(bridge.GeCoManager, "_source_document_frame", forbidden)
        assert project.geco.create("coding", **options) is linked
        assert snapshot(linked) == expected
        linked.close()

    with teal.Project.open(path) as project:
        reopened = project.geco.create("coding", **options)
        assert reopened.coder is not coder
        assert reopened.path == workspace_path
        assert snapshot(reopened) == expected
        reopened_fit, reopened_probability = export_prediction(reopened, predictor_id)
        assert reopened_fit == fit_id
        np.testing.assert_array_equal(reopened_probability, probability)

        for changes in (
            {"projections": {"plot": other_view.artifact_id}},
            {"projections": {"missing": view.artifact_id}},
            {"topic_models": {
                "topics": {
                    "membership": counts.artifact_id,
                    "dominant": dominant.artifact_id,
                    "topic_labels": {"excellent": "Different label"},
                },
            }},
            {"topic_models": {
                "missing": options["topic_models"]["topics"],
            }},
        ):
            with pytest.raises(GeCoIntegrationError, match="incompatible"):
                project.geco.create("coding", **dict(options, **changes))
        assert snapshot(reopened) == expected
        assert project.geco.create(
            "coding", documents=docs.artifact_id, text_field="text", metadata_fields=["year"],
        ) is reopened
        assert snapshot(reopened) == expected


def test_create_rejects_orphan_manifest_and_focus_mode(tmp_path, monkeypatch):
    import text_analysis_lab.integrations.geco as bridge

    _FakeGeometricCoder._registry.clear()
    monkeypatch.setattr(bridge, "_load_geometric_coder", lambda: _FakeGeometricCoder)
    monkeypatch.setattr(bridge, "_installed_geco_version", lambda: "0.next-test")
    with teal.Project.create(tmp_path / "manifest_cases", name="manifest_cases") as project:
        docs = _seed_table(project)
        options = dict(documents=docs, text_field="text")
        manager = project.geco
        linked = manager.create("existing", **options)
        orphan = dict(
            linked.manifest, name="orphan",
            workspace_path=str(manager._workspace_path("orphan").relative_to(manager.root)),
        )
        manager._write_manifest(orphan)
        orphan_path = manager._manifest_path("orphan")
        original = orphan_path.read_bytes()
        with pytest.raises(GeCoIntegrationError, match="incomplete"):
            manager.create("orphan", **options)
        assert orphan_path.read_bytes() == original
        assert not manager._workspace_path("orphan").exists()

        # A persisted Focus descriptor at the expected path must be rejected
        # before opening it as an exploratory workspace, even with a cached handle.
        focus = dict(linked.manifest, mode="focus_coder")
        manager._write_manifest(focus)
        focus_path = manager._manifest_path("existing")
        original = focus_path.read_bytes()
        with pytest.raises(GeCoIntegrationError, match="incompatible mode"):
            manager.create("existing", **options)
        assert focus_path.read_bytes() == original
        assert (linked.path / "project.sqlite3").is_file()
