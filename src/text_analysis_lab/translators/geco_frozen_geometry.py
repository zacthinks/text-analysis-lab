"""Replay retained GeCo text geometries as ordinary keyed TeAL translators.

The local export is a trusted fitted-object asset, not a new estimator. External
exports retain only a recipe for replay through the owning TeAL project.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from text_analysis_lab.core.errors import ArtifactError, OperatorError
from text_analysis_lab.core.operator import (
    BaseTranslator, BatchResult, ColumnRequest, ExecutionCapabilities, InputBatch,
    OutputSpec, RunRoute, SourceRequest, TranslationMode, TranslationRequest,
)
from text_analysis_lab.core.query_scope import QueryScope
from text_analysis_lab.core.types import DEFAULT_OUTPUT_LABEL, DEFAULT_SOURCE_LABEL


_ASSET = "geometry.joblib"


def _descriptor(export: Any) -> dict[str, Any]:
    if export.format_version != 1 or not export.supports_text_transform:
        raise OperatorError("Expected a version 1 GeCo export supporting text replay.")
    kind = export.kind
    if kind not in {"count", "sentence_transformer", "svd", "external"}:
        raise OperatorError(f"Unsupported frozen GeCo geometry kind {kind!r}.")
    if type(export.feature_width) is not int or export.feature_width < 1:
        raise OperatorError("Frozen GeCo geometry has no valid feature width.")
    deps = [_descriptor(dep) for dep in export.dependencies]
    if kind == "svd" and (len(deps) != 1 or deps[0]["kind"] == "external"):
        raise OperatorError("SVD replay requires a supported retained local dependency.")
    if kind != "svd" and deps:
        raise OperatorError("Unexpected frozen GeCo geometry dependencies.")
    if kind == "sentence_transformer":
        revision = export.configuration.get("revision")
        if (not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision)
                or export.state != {"model_revision": revision}):
            raise OperatorError("Historical sentence encoder lacks a verified immutable fitted model revision.")
    return {
        "format_version": 1, "geometry_id": export.geometry_id, "name": export.name,
        "kind": kind, "feature_width": export.feature_width,
        "matrix_sparse": export.matrix_sparse, "supports_query": export.supports_query,
        "supports_text_transform": export.supports_text_transform,
        "configuration": dict(export.configuration), "provenance": dict(export.provenance),
        "external_ref": export.external_ref, "dependencies": deps,
    }


def _sentence_backed(descriptor: Mapping[str, Any]) -> bool:
    return descriptor["kind"] == "sentence_transformer" or any(
        _sentence_backed(dep) for dep in descriptor["dependencies"]
    )


class GeCoFrozenGeometry(BaseTranslator):
    """An exported, inference-only GeCo text geometry.

    Local state is persisted as a trusted joblib asset. External geometries
    require their original TeAL project and frozen text-to-matrix Pipeline.
    No fit, model substitution or implicit project opening is performed.
    """

    operation_type = "translate"
    frozen_runtime_fields = frozenset({"_input_label", "_pipeline", "_project"})

    def __init__(
        self, export: Any = None, *, text_field: str = "text",
        workspace_name: str, project_id: str,
        external_columns: Sequence[str] | None = None,
        external_project_created_at: str | None = None,
        _state: Mapping[str, Any] | None = None,
        operator_id: str | None = None,
    ) -> None:
        super().__init__(operator_id=operator_id)
        self._input_label = None
        self._pipeline = None
        self._project = None
        self.device = "cpu"
        if _state is not None:
            self._state = json.loads(json.dumps(_state))
            self._export = None
            return
        if not isinstance(text_field, str) or not text_field.strip():
            raise OperatorError("GeCo geometry requires an explicit text field.")
        descriptor = _descriptor(export)
        kind = descriptor["kind"]
        if kind == "count":
            columns = [str(v) for v in export.state["vectorizer"].get_feature_names_out()]
        elif kind == "external" and external_columns is not None:
            columns = list(external_columns)
        else:
            columns = [f"feature_{i}" for i in range(descriptor["feature_width"])]
        if len(columns) != descriptor["feature_width"] or len(set(columns)) != len(columns):
            raise OperatorError("Frozen geometry feature labels do not match its retained width.")
        self._state = json.loads(json.dumps({
            "descriptor": descriptor, "text_field": text_field,
            "workspace_name": workspace_name, "project_id": project_id,
            "columns": columns,
            "external_project_created_at": external_project_created_at,
        }))
        self._export = None if kind == "external" else export

    @property
    def descriptor(self) -> dict[str, Any]:
        return self.to_json_state()["descriptor"]

    @property
    def text_field(self) -> str:
        return self._state["text_field"]

    @property
    def _external(self) -> bool:
        return self._state["descriptor"]["kind"] == "external"

    def supports_execution_device(self) -> bool:
        return not self._external and _sentence_backed(self._state["descriptor"])

    def device_request_for_freeze(self) -> str:
        return "cpu"

    def resolve_execution_device(self, device: str | None = None) -> str:
        if not self.supports_execution_device():
            if device not in (None, "cpu"):
                raise OperatorError("This GeCo geometry replay supports CPU only.")
            return "cpu"
        if self._frozen_device_lock is None and device in (None, "cpu"):
            return "cpu"
        return super().resolve_execution_device(device if device is not None else (
            None if self._frozen_device_lock else "cpu"
        )) or "cpu"

    def execution_capabilities(self, *, project=None) -> ExecutionCapabilities:
        if self._external:
            return ExecutionCapabilities(
                reusable=True, artifact=True, native=project is not None or self._pipeline is not None,
                portable=False, reasons=("External geometry requires its owning TeAL project.",),
            )
        return super().execution_capabilities(project=project)

    def prepare_for_translation(self, *, project, sources) -> None:
        if not self._external:
            return
        self._pipeline = None
        self._project = None
        created_at = json.loads(project.storage.manifest_path.read_text(encoding="utf-8"))["project"].get("created_at")
        if (project.project_id != self._state["project_id"]
                or not self._state.get("external_project_created_at")
                or created_at != self._state["external_project_created_at"]):
            raise OperatorError("External geometry requires its original TeAL project.")
        descriptor = self._state["descriptor"]
        ref = descriptor["external_ref"]
        if not isinstance(ref, Mapping) or not all(
            isinstance(ref.get(key), str) and ref[key] for key in ("artifact_id", "text_artifact_id")
        ):
            raise OperatorError("External geometry lacks a supported TeAL text/matrix reference.")
        try:
            start = project.get_artifact(ref["text_artifact_id"])
            end = project.get_artifact(ref["artifact_id"])
            if (start.artifact_id != ref["text_artifact_id"] or end.artifact_id != ref["artifact_id"]):
                raise OperatorError("External geometry references must identify retained artifact IDs, not aliases.")
            if start.artifact_type.value != "table" or end.artifact_type.value != (
                "sparse_matrix" if descriptor["matrix_sparse"] else "dense_matrix"
            ) or list(end.get_data_columns()) != self._state["columns"]:
                raise OperatorError("External geometry artifact kind or width no longer matches.")
            pipeline = project.pipeline(start=start, end=end, allow_looser_lineage=True)
            caps = pipeline.execution_capabilities(project=project)
            if not (caps.reusable and caps.native and caps.portable):
                raise OperatorError("External geometry has no portable frozen native text replay.")
        except Exception as exc:
            raise OperatorError("Cannot resolve the retained external GeCo geometry Pipeline.") from exc
        self._pipeline = pipeline
        self._project = project

    def _source(self, sources):
        if set(sources) != {DEFAULT_SOURCE_LABEL}:
            raise OperatorError("GeCo geometry requires one table source.")
        source = sources[DEFAULT_SOURCE_LABEL]
        if source.artifact_type.value != "table":
            raise OperatorError("GeCo geometry requires a table source.")
        return source

    def output_specs(self, *, sources, request):
        self._source(sources)
        return OutputSpec(
            artifact_type="sparse_matrix" if self._state["descriptor"]["matrix_sparse"] else "dense_matrix",
            lineage_mode="preserved_key", basis_labels=DEFAULT_SOURCE_LABEL,
            feature_metadata_mode="own",
        )

    def validate_operation_params(self, params, *, sources, mode):
        if set(params) - {"device"} or mode != "translate":
            raise OperatorError("GeCo geometry accepts only an execution device in translate mode.")
        return {"device": self.resolve_execution_device(params.get("device"))}

    def input_request(self, *, sources, mode, request):
        if mode != "translate":
            raise OperatorError("GeCo geometry is inference-only.")
        scope = QueryScope(self._source(sources), metadata_mode="none")
        try:
            self._input_label = scope.data_output_name(self.text_field)
        except ValueError as exc:
            raise OperatorError(str(exc)) from exc
        return scope.source_request(
            artifact_type="table", mode="batches",
            columns=ColumnRequest(keys=True, data=[self._input_label], metadata=False),
            batch_size=request.batch_size or 10_000, form="table", include_position=False,
        )

    def translate(self, texts: Sequence[str] | pd.Series, *, device: str | None = None):
        selected = self.resolve_execution_device(device)
        if isinstance(texts, (str, bytes)):
            raise TypeError("Pass an ordered sequence of text rows.")
        values = list(texts)
        if any(not isinstance(value, str) for value in values):
            raise ArtifactError("GeCo geometry requires string text rows, not missing or non-text values.")
        descriptor = self._state["descriptor"]
        if self._external:
            if self._pipeline is None or self._project is None:
                raise OperatorError("External geometry must be prepared in its owning TeAL project.")
            result = self._pipeline.translate(values, project=self._project, device=selected)["output"]
            if isinstance(result, Mapping) and "columns" in result:
                if list(result["columns"]) != self._state["columns"]:
                    raise ArtifactError("External geometry returned a different ordered feature schema.")
            matrix = result["values"] if isinstance(result, Mapping) else result
        else:
            if self._export is None:
                raise OperatorError("Frozen GeCo geometry asset is unavailable.")
            matrix = self._export.transform_texts(values, device=selected)
        if getattr(matrix, "shape", None) != (len(values), descriptor["feature_width"]):
            raise ArtifactError("Frozen GeCo geometry returned the wrong row count or feature width.")
        if bool(sparse.issparse(matrix)) != descriptor["matrix_sparse"]:
            raise ArtifactError("Frozen GeCo geometry returned the wrong matrix kind.")
        if sparse.issparse(matrix):
            matrix = sparse.csr_matrix(matrix)
        else:
            matrix = np.asarray(matrix)
        return {"values": matrix, "columns": list(self._state["columns"])}

    def translate_batch(self, inputs, *, mode, request):
        if mode != "translate" or set(inputs) != {DEFAULT_SOURCE_LABEL}:
            raise OperatorError("GeCo geometry requires one input in translate mode.")
        packet = inputs[DEFAULT_SOURCE_LABEL]
        frame = packet.data
        label = self._input_label or self.text_field
        if not isinstance(frame, pd.DataFrame) or label not in frame:
            raise ArtifactError("GeCo geometry input is missing its text field.")
        values = frame[label]
        if not isinstance(values, pd.Series):
            raise ArtifactError("GeCo geometry input text field is ambiguous.")
        return BatchResult(outputs={DEFAULT_OUTPUT_LABEL: {
            "keys": frame.loc[:, list(packet.primary_key)].reset_index(drop=True),
            "data": self.translate(values, device=request.params.get("device")),
        }})

    def handle_batch_result(self, result, *, batch_index, mode, request):
        return result.outputs

    def finalize_translation(self, *, mode, request):
        return None

    def to_json_state(self):
        return json.loads(json.dumps(self._state))

    @classmethod
    def from_json_state(cls, state):
        return cls(workspace_name=state["workspace_name"], project_id=state["project_id"], _state=state)

    def save_assets(self, assets_dir: Path):
        if self._external:
            return {}
        if self._export is None:
            raise OperatorError("Frozen GeCo geometry asset is unavailable.")
        assets_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._export, assets_dir / _ASSET)
        return {"geometry_file": _ASSET}

    def load_assets(self, assets_dir: Path, manifest):
        if self._external:
            if manifest:
                raise OperatorError("External GeCo geometry must not contain a local asset.")
            return
        if manifest != {"geometry_file": _ASSET}:
            raise OperatorError("Missing frozen GeCo geometry asset.")
        export = joblib.load(assets_dir / _ASSET)
        if json.loads(json.dumps(_descriptor(export))) != self._state["descriptor"]:
            raise OperatorError("Frozen GeCo geometry asset contradicts its descriptor.")
        self._export = export

    def supports_resume(self, *, mode: TranslationMode, route: RunRoute) -> bool:
        return mode == "translate" and route == "sequential"

    def save_intermediate_state(self, intermediate_dir, *, operator_id, mode, route):
        intermediate_dir.mkdir(parents=True, exist_ok=True)
        state = {
            "config": self.to_json_state(), "assets": self.save_assets(intermediate_dir),
            "input_label": self._input_label, "device_lock": self._frozen_device_lock,
        }
        (intermediate_dir / "state.json").write_text(json.dumps(state), encoding="utf-8")

    @classmethod
    def load_intermediate_state(cls, intermediate_dir, *, operator_id, mode, route):
        state = json.loads((intermediate_dir / "state.json").read_text(encoding="utf-8"))
        obj = cls.from_json_state(state["config"])
        obj.operator_id = operator_id
        obj.load_assets(intermediate_dir, state["assets"])
        obj._input_label = state["input_label"]
        obj._frozen_device_lock = state.get("device_lock")
        return obj
