"""Frozen TeAL execution wrapper for GeCo prediction procedures.

``GeCoPredictor`` is intentionally GeCo-specific. GeCo owns exploratory predictor
construction and fitting; TeAL owns durable execution after GeCo exports a frozen
prediction procedure. The initial implementation supports binary classifiers,
fixed classifier committees, and fitted estimator committees over one or more
row-aligned sparse/dense TeAL matrix artifacts.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy import sparse

from text_analysis_lab.core.errors import ArtifactError, OperatorError
from text_analysis_lab.core.operator import (
    BaseTranslator,
    BatchResult,
    ColumnRequest,
    InputBatch,
    OutputMap,
    OutputSpec,
    RunRoute,
    SourceRequest,
    TranslationMode,
    TranslationRequest,
)
from text_analysis_lab.core.types import DEFAULT_OUTPUT_LABEL, DEFAULT_SOURCE_LABEL
from text_analysis_lab.translators._matrix_transform_utils import (
    clone_estimator,
    unpack_standalone_matrix,
    dump_estimator,
    load_estimator,
)

if TYPE_CHECKING:
    from text_analysis_lab.core.artifact_base import BaseArtifact


_FORMAT_VERSION = 1
_MEMBER_ASSET_PREFIX = "member_"
_STACKER_ASSET = "stacker.pkl"
_MATRIX_TYPES = ("sparse_matrix", "dense_matrix")
_FIXED_AGGREGATIONS = {
    "mean",
    "median",
    "minimum",
    "maximum",
    "harmonic_mean",
    "geometric_mean",
}


def _normalize_aggregation(
    aggregation: str | None, aggregation_kind: str | None
) -> tuple[str, str]:
    """Infer only documented legacy v1 names; explicit kind is structural."""
    name = "single" if aggregation is None else aggregation
    if not isinstance(name, str) or not name.strip():
        raise ValueError("GeCoPredictor aggregation must be a nonempty identifier.")
    if aggregation_kind is None:
        if name == "single":
            aggregation_kind = "single"
        elif name in _FIXED_AGGREGATIONS:
            aggregation_kind = "arithmetic"
        elif name == "logistic_stack":
            aggregation_kind = "estimator"
        else:
            raise ValueError(
                f"Unsupported GeCoPredictor aggregation={name!r} without aggregation_kind."
            )

    if aggregation_kind == "single":
        valid = name == "single"
    elif aggregation_kind == "arithmetic":
        valid = name in _FIXED_AGGREGATIONS
    elif aggregation_kind == "estimator":
        valid = name != "single" and name not in _FIXED_AGGREGATIONS
    else:
        raise ValueError(
            f"Unsupported GeCoPredictor aggregation_kind={aggregation_kind!r}."
        )
    if not valid:
        raise ValueError(
            f"GeCoPredictor aggregation={name!r} contradicts "
            f"aggregation_kind={aggregation_kind!r}."
        )
    return name, aggregation_kind


class GeCoPredictor(BaseTranslator):
    """Execute one frozen GeCo predictor against ordered TeAL geometry sources.

    The class is already fitted when constructed. It never fits or retrains GeCo
    state. Source indices refer to the ordered unique geometry list frozen by GeCo.

    Version 1 supports binary classification procedures only. Every member consumes
    one sparse/dense source matrix and exposes ``predict_proba`` plus ``classes_``.
    Fixed committees aggregate member probabilities; learned committees
    pass the ordered member-probability matrix through a fitted stacker.
    """

    operation_type = "translate"

    def __init__(
        self,
        member_models: Sequence[Any | None],
        *,
        source_specs: Sequence[Mapping[str, Any]],
        member_specs: Sequence[Mapping[str, Any]],
        aggregation: str | None = "single",
        stacker: Any | None = None,
        stacker_positive_class: Any | None = 1,
        threshold: float = 0.5,
        output_semantics: Mapping[str, Any] | None = None,
        provenance: Mapping[str, Any] | None = None,
        stale_at_export: bool = False,
        format_version: int = _FORMAT_VERSION,
        operator_id: str | None = None,
        _allow_unloaded_assets: bool = False,
        aggregation_kind: str | None = None,
    ) -> None:
        super().__init__(operator_id=operator_id)
        self.format_version = int(format_version)
        if self.format_version != _FORMAT_VERSION:
            raise ValueError(
                f"Unsupported GeCoPredictor format_version={self.format_version}; "
                f"expected {_FORMAT_VERSION}."
            )

        self.source_specs = _normalize_source_specs(source_specs)
        self.member_specs = _normalize_member_specs(
            member_specs, source_count=len(self.source_specs)
        )
        self.member_models = list(member_models)
        if len(self.member_models) != len(self.member_specs):
            raise ValueError(
                "GeCoPredictor member_models and member_specs must have equal length."
            )
        if not self.member_models:
            raise ValueError("GeCoPredictor requires at least one fitted member model.")

        self.aggregation, self.aggregation_kind = _normalize_aggregation(
            aggregation, aggregation_kind
        )
        if self.aggregation_kind == "single" and len(self.member_models) != 1:
            raise ValueError("aggregation='single' requires exactly one member model.")
        if self.aggregation_kind == "estimator":
            if stacker is None and not _allow_unloaded_assets:
                raise ValueError("aggregation_kind='estimator' requires a fitted stacker.")
        elif stacker is not None:
            raise ValueError("A fitted stacker is valid only for aggregation_kind='estimator'.")
        self.stacker = stacker
        self.stacker_positive_class = _json_scalar(
            stacker_positive_class, name="stacker_positive_class"
        )

        self.threshold = float(threshold)
        if not np.isfinite(self.threshold) or not 0.0 <= self.threshold <= 1.0:
            raise ValueError(
                "GeCoPredictor threshold must lie in the closed interval [0, 1]."
            )

        semantics = dict(output_semantics or {"kind": "binary_classification"})
        if (
            str(semantics.get("kind", "binary_classification"))
            != "binary_classification"
        ):
            raise ValueError(
                "GeCoPredictor format v1 supports only output_semantics kind "
                "'binary_classification'."
            )
        self.output_semantics = _json_mapping(semantics, name="output_semantics")
        self.provenance = _json_mapping(dict(provenance or {}), name="provenance")
        self.stale_at_export = bool(stale_at_export)

        if not _allow_unloaded_assets:
            self._validate_assets(self.member_models, self.stacker)

    def _validate_assets(self, models: Sequence[Any], stacker: Any) -> None:
        if len(models) != len(self.member_specs):
            raise OperatorError("GeCoPredictor member asset count does not match member specs.")
        for index, (model, spec) in enumerate(zip(models, self.member_specs, strict=True)):
            if spec.get("score_kind") not in (None, "probability"):
                raise OperatorError(f"GeCoPredictor member {index} requires probability scores.")
            name = f"member {index}"
            _positive_class_index(model, positive_class=spec["positive_class"], name=name)
            _validate_model_width(
                model, self.source_specs[spec["source_index"]].get("n_features"), name=name
            )
        if self.aggregation_kind == "estimator":
            _positive_class_index(
                stacker, positive_class=self.stacker_positive_class, name="stacker"
            )
            _validate_model_width(stacker, len(models), name="stacker")
        elif stacker is not None:
            raise OperatorError("GeCoPredictor non-estimator aggregation has a stacker asset.")

    @classmethod
    def single_classifier(
        cls,
        model: Any,
        *,
        geometry_id: Any | None = None,
        geometry_name: str | None = None,
        n_features: int | None = None,
        original_external_ref: Any | None = None,
        positive_class: Any = 1,
        threshold: float = 0.5,
        provenance: Mapping[str, Any] | None = None,
        stale_at_export: bool = False,
    ) -> GeCoPredictor:
        """Construct the one-member case used by legacy GeCo classifier export."""
        source_spec = {
            "source_index": 0,
            "geometry_id": geometry_id,
            "geometry_name": geometry_name,
            "n_features": n_features,
            "original_external_ref": original_external_ref,
        }
        member_spec = {"source_index": 0, "positive_class": positive_class}
        return cls(
            [model],
            source_specs=[source_spec],
            member_specs=[member_spec],
            aggregation="single",
            threshold=threshold,
            provenance=provenance,
            stale_at_export=stale_at_export,
        )

    def translate(self, *matrices: Any) -> pd.DataFrame:
        """Run the frozen predictor on one or more ordered in-memory matrices."""
        if len(matrices) != len(self.source_specs):
            raise ValueError(
                "GeCoPredictor.translate(...) requires one matrix per frozen source; "
                f"expected {len(self.source_specs)}, got {len(matrices)}."
            )

        self._validate_assets(self.member_models, self.stacker)
        normalized: list[Any] = []
        n_rows: int | None = None
        for source_index, (matrix, spec) in enumerate(
            zip(matrices, self.source_specs, strict=True)
        ):
            if isinstance(matrix, Mapping) and "values" in matrix:
                matrix, _, _ = unpack_standalone_matrix(
                    matrix,
                    name="GeCoPredictor source",
                )
            if sparse.issparse(matrix):
                if len(matrix.shape) != 2:
                    raise ArtifactError("GeCoPredictor source matrix must be two-dimensional.")
                values = matrix
            else:
                values = np.asarray(matrix)
                if values.ndim != 2:
                    raise ArtifactError("GeCoPredictor source matrix must be two-dimensional.")
            rows, width = int(values.shape[0]), int(values.shape[1])
            if n_rows is None:
                n_rows = rows
            elif rows != n_rows:
                raise ArtifactError(
                    "GeCoPredictor source matrices must have the same number of rows."
                )
            required_width = spec.get("n_features")
            if required_width is not None and width != int(required_width):
                raise ArtifactError(
                    f"GeCoPredictor source {source_index} requires "
                    f"{int(required_width)} features, got {width}."
                )
            normalized.append(values)

        assert n_rows is not None
        member_probabilities: list[np.ndarray] = []
        for index, (model, spec) in enumerate(
            zip(self.member_models, self.member_specs, strict=True)
        ):
            fitted = _require_probability_model(model, name=f"member {index}")
            source_index = int(spec["source_index"])
            member_probabilities.append(
                _positive_probability(
                    fitted,
                    normalized[source_index],
                    positive_class=spec["positive_class"],
                    expected_rows=n_rows,
                    name=f"member {index}",
                )
            )

        probability = self._combine_probabilities(member_probabilities)
        prediction = (probability >= self.threshold).astype("int64")
        return pd.DataFrame(
            {"prediction": prediction, "probability": probability}
        ).reset_index(drop=True)

    @property
    def supports_parallel_translate(self) -> bool:
        return True

    def supports_resume(self, *, mode: TranslationMode, route: RunRoute) -> bool:
        return mode == "translate" and route in {"sequential", "parallel"}

    def output_specs(
        self,
        *,
        sources: Mapping[str, BaseArtifact],
        request: TranslationRequest,
    ) -> OutputSpec:
        _ = request
        labels = self._validate_source_bindings(sources)
        # The first ordered geometry defines the prediction artifact's key basis.
        # All supplied geometries remain recorded as operation sources/provenance,
        # while the output itself owns new prediction data.  ``joined_key`` is not
        # appropriate here: it is TeAL's lazy horizontal-composition lineage and
        # therefore resolves representation data from its bases instead of the
        # translator-owned prediction columns.
        return OutputSpec(
            artifact_type="table",
            lineage_mode="preserved_key",
            basis_labels=labels[0],
        )

    def validate_operation_params(
        self,
        params: Mapping[str, Any],
        *,
        sources: Mapping[str, BaseArtifact],
        mode: TranslationMode,
    ) -> Mapping[str, Any]:
        _ = sources, mode
        if params:
            raise OperatorError(
                f"GeCoPredictor does not accept operation parameters; got {sorted(params)}."
            )
        return {}

    def input_request(
        self,
        *,
        sources: Mapping[str, BaseArtifact],
        mode: TranslationMode,
        request: TranslationRequest,
    ) -> Mapping[str, SourceRequest]:
        if mode != "translate":
            raise OperatorError(
                "GeCoPredictor is inference-only and supports translate mode."
            )
        labels = self._validate_source_bindings(sources)
        batch_size = request.batch_size or 10_000
        return {
            label: SourceRequest(
                artifact_type=_MATRIX_TYPES,
                mode="batches",
                columns=ColumnRequest(keys=True, data=True, metadata=False),
                batch_size=batch_size,
                form="native",
                metadata_mode="none",
                include_position=False,
            )
            for label in labels
        }

    def translate_batch(
        self,
        inputs: Mapping[str, InputBatch],
        *,
        mode: TranslationMode,
        request: TranslationRequest,
    ) -> BatchResult:
        _ = request
        if mode != "translate":
            raise OperatorError(f"Unsupported GeCoPredictor mode {mode!r}.")
        labels = _ordered_input_labels(inputs, expected_count=len(self.source_specs))
        packets = [inputs[label] for label in labels]
        keys, matrices = _aligned_matrices(packets)
        data = self.translate(*matrices)
        return BatchResult(
            outputs={
                DEFAULT_OUTPUT_LABEL: {
                    "keys": keys,
                    "data": data,
                }
            }
        )

    def handle_batch_result(
        self,
        result: BatchResult,
        *,
        batch_index: int,
        mode: TranslationMode,
        request: TranslationRequest,
    ) -> OutputMap | None:
        _ = batch_index, mode, request
        return result.outputs

    def finalize_translation(
        self,
        *,
        mode: TranslationMode,
        request: TranslationRequest,
    ) -> OutputMap | None:
        _ = mode, request
        return None

    def make_translate_worker(
        self,
        *,
        mode: TranslationMode,
        request: TranslationRequest,
    ) -> GeCoPredictor:
        _ = request
        if mode != "translate":
            raise OperatorError("GeCoPredictor workers support translate mode only.")
        self._validate_assets(self.member_models, self.stacker)
        return GeCoPredictor(
            [
                clone_estimator(
                    _require_probability_model(model, name=f"member {index}")
                )
                for index, model in enumerate(self.member_models)
            ],
            source_specs=self.source_specs,
            member_specs=self.member_specs,
            aggregation=self.aggregation,
            aggregation_kind=self.aggregation_kind,
            stacker=(
                clone_estimator(
                    _require_probability_model(self.stacker, name="stacker")
                )
                if self.aggregation_kind == "estimator"
                else None
            ),
            stacker_positive_class=self.stacker_positive_class,
            threshold=self.threshold,
            output_semantics=self.output_semantics,
            provenance=self.provenance,
            stale_at_export=self.stale_at_export,
            format_version=self.format_version,
        )

    def to_json_state(self) -> dict[str, Any]:
        return {
            "format_version": self.format_version,
            "source_specs": [dict(spec) for spec in self.source_specs],
            "member_specs": [dict(spec) for spec in self.member_specs],
            "aggregation": self.aggregation,
            "aggregation_kind": self.aggregation_kind,
            "stacker_positive_class": self.stacker_positive_class,
            "threshold": self.threshold,
            "output_semantics": dict(self.output_semantics),
            "provenance": dict(self.provenance),
            "stale_at_export": self.stale_at_export,
        }

    @classmethod
    def from_json_state(cls, state: Mapping[str, Any]) -> GeCoPredictor:
        source_specs = state.get("source_specs", [])
        member_specs = state.get("member_specs", [])
        if not isinstance(source_specs, Sequence) or isinstance(
            source_specs, (str, bytes)
        ):
            raise OperatorError("GeCoPredictor source_specs state must be a sequence.")
        if not isinstance(member_specs, Sequence) or isinstance(
            member_specs, (str, bytes)
        ):
            raise OperatorError("GeCoPredictor member_specs state must be a sequence.")
        aggregation = state.get("aggregation", "single")
        return cls(
            [None] * len(member_specs),
            source_specs=source_specs,
            member_specs=member_specs,
            aggregation=aggregation,
            aggregation_kind=state.get("aggregation_kind"),
            stacker=None,
            stacker_positive_class=state.get("stacker_positive_class", 1),
            threshold=float(state.get("threshold", 0.5)),
            output_semantics=_mapping_or_empty(state.get("output_semantics")),
            provenance=_mapping_or_empty(state.get("provenance")),
            stale_at_export=bool(state.get("stale_at_export", False)),
            format_version=int(state.get("format_version", _FORMAT_VERSION)),
            _allow_unloaded_assets=True,
        )

    def save_assets(self, assets_dir: Path) -> Mapping[str, Any]:
        self._validate_assets(self.member_models, self.stacker)
        assets_dir.mkdir(parents=True, exist_ok=True)
        member_files: list[str] = []
        for index, model in enumerate(self.member_models):
            fitted = _require_probability_model(model, name=f"member {index}")
            filename = f"{_MEMBER_ASSET_PREFIX}{index:03d}.pkl"
            dump_estimator(assets_dir / filename, fitted)
            member_files.append(filename)
        manifest: dict[str, Any] = {
            "member_files": member_files,
            "aggregation_kind": self.aggregation_kind,
        }
        if self.aggregation_kind == "estimator":
            stacker = _require_probability_model(self.stacker, name="stacker")
            dump_estimator(assets_dir / _STACKER_ASSET, stacker)
            manifest["stacker_file"] = _STACKER_ASSET
        return manifest

    def load_assets(self, assets_dir: Path, manifest: Mapping[str, Any]) -> None:
        raw_member_files = manifest.get("member_files")
        if not isinstance(raw_member_files, Sequence) or isinstance(
            raw_member_files, (str, bytes)
        ):
            raise OperatorError(
                "GeCoPredictor operator is missing its member asset list."
            )
        member_files = [str(value) for value in raw_member_files]
        if len(member_files) != len(self.member_specs):
            raise OperatorError(
                "GeCoPredictor member asset count does not match serialized member specs."
            )
        expected_files = [
            f"{_MEMBER_ASSET_PREFIX}{index:03d}.pkl"
            for index in range(len(self.member_specs))
        ]
        if member_files != expected_files:
            raise OperatorError("GeCoPredictor member asset filenames are not in frozen order.")
        if (
            "aggregation_kind" in manifest
            and manifest["aggregation_kind"] != self.aggregation_kind
        ):
            raise OperatorError("GeCoPredictor asset manifest contradicts aggregation_kind.")
        filename = manifest.get("stacker_file")
        if self.aggregation_kind == "estimator":
            if not isinstance(filename, str) or not filename:
                raise OperatorError("GeCoPredictor estimator is missing its stacker asset.")
            stacker = load_estimator(assets_dir / filename)
        else:
            if "stacker_file" in manifest:
                raise OperatorError("GeCoPredictor non-estimator aggregation has a stacker asset.")
            stacker = None
        models = [load_estimator(assets_dir / filename) for filename in member_files]
        self._validate_assets(models, stacker)
        # Publish only after all assets have passed structural validation.
        self.member_models = models
        self.stacker = stacker

    def save_intermediate_state(
        self,
        intermediate_dir: Path,
        *,
        operator_id: str,
        mode: TranslationMode,
        route: RunRoute,
    ) -> None:
        _ = mode, route
        intermediate_dir.mkdir(parents=True, exist_ok=True)
        state = {
            **self.to_json_state(),
            "operator_id": operator_id,
            "assets": dict(self.save_assets(intermediate_dir)),
        }
        (intermediate_dir / "state.json").write_text(
            json.dumps(state, indent=2, sort_keys=True), encoding="utf-8"
        )

    @classmethod
    def load_intermediate_state(
        cls,
        intermediate_dir: Path,
        *,
        operator_id: str,
        mode: TranslationMode,
        route: RunRoute,
    ) -> GeCoPredictor:
        _ = mode, route
        state = json.loads(
            (intermediate_dir / "state.json").read_text(encoding="utf-8")
        )
        if not isinstance(state, Mapping):
            raise OperatorError("GeCoPredictor intermediate state must be a mapping.")
        obj = cls.from_json_state(state)
        obj.operator_id = operator_id
        assets = state.get("assets", {})
        if not isinstance(assets, Mapping):
            raise OperatorError("GeCoPredictor intermediate assets must be a mapping.")
        obj.load_assets(intermediate_dir, assets)
        return obj

    def _validate_source_bindings(
        self, sources: Mapping[str, BaseArtifact]
    ) -> list[str]:
        labels = _ordered_source_labels(sources, expected_count=len(self.source_specs))
        first = sources[labels[0]]
        first_key = tuple(str(value) for value in first.primary_key)
        first_rows = first.n_rows
        for source_index, label in enumerate(labels):
            artifact = sources[label]
            if artifact.artifact_type.value not in _MATRIX_TYPES:
                raise OperatorError(
                    "GeCoPredictor requires sparse_matrix or dense_matrix sources; "
                    f"got {artifact.artifact_type.value!r} for {label!r}."
                )
            if tuple(str(value) for value in artifact.primary_key) != first_key:
                raise OperatorError(
                    "GeCoPredictor sources must use the same primary-key schema."
                )
            if (
                first_rows is not None
                and artifact.n_rows is not None
                and int(artifact.n_rows) != int(first_rows)
            ):
                raise OperatorError(
                    "GeCoPredictor sources must have the same number of rows before batching; "
                    f"{labels[0]!r} has {first_rows}, {label!r} has {artifact.n_rows}."
                )
            required_width = self.source_specs[source_index].get("n_features")
            if required_width is not None:
                actual_width = len(artifact.get_data_columns())
                if int(actual_width) != int(required_width):
                    geometry_name = self.source_specs[source_index].get("geometry_name")
                    raise OperatorError(
                        f"GeCoPredictor source {source_index} ({geometry_name!r}) requires "
                        f"{required_width} features, but {label!r} has {actual_width}."
                    )
        return labels

    def _combine_probabilities(
        self, member_probabilities: Sequence[np.ndarray]
    ) -> np.ndarray:
        if not member_probabilities:
            raise OperatorError("GeCoPredictor has no member probabilities to combine.")
        vectors = [np.asarray(value, dtype=float) for value in member_probabilities]
        if len(vectors) != len(self.member_specs) or any(
            value.ndim != 1 or value.shape != vectors[0].shape for value in vectors
        ):
            raise ArtifactError(
                "GeCoPredictor requires one aligned probability vector per member."
            )
        matrix = np.column_stack(vectors)
        _validate_probabilities(matrix, name="member probabilities")

        if self.aggregation_kind == "single":
            probability = matrix[:, 0]
        elif self.aggregation_kind == "estimator":
            probability = _positive_probability(
                self.stacker,
                matrix,
                positive_class=self.stacker_positive_class,
                expected_rows=matrix.shape[0],
                name="stacker",
            )
        elif self.aggregation == "mean":
            probability = np.mean(matrix, axis=1)
        elif self.aggregation == "median":
            probability = np.median(matrix, axis=1)
        elif self.aggregation == "minimum":
            probability = np.min(matrix, axis=1)
        elif self.aggregation == "maximum":
            probability = np.max(matrix, axis=1)
        elif self.aggregation == "harmonic_mean":
            positive = np.all(matrix > 0.0, axis=1)
            probability = np.zeros(matrix.shape[0], dtype=float)
            probability[positive] = matrix.shape[1] / np.sum(
                1.0 / matrix[positive], axis=1
            )
        elif self.aggregation == "geometric_mean":
            positive = np.all(matrix > 0.0, axis=1)
            probability = np.zeros(matrix.shape[0], dtype=float)
            probability[positive] = np.exp(np.mean(np.log(matrix[positive]), axis=1))
        else:  # pragma: no cover - guarded by constructor
            raise OperatorError(
                f"Unsupported GeCoPredictor aggregation {self.aggregation!r}."
            )

        probability = np.asarray(probability, dtype=float).reshape(-1)
        _validate_probabilities(probability, name="final probability")
        return probability


def _ordered_source_labels(
    sources: Mapping[str, Any], *, expected_count: int
) -> list[str]:
    if expected_count <= 0:
        raise OperatorError("GeCoPredictor requires at least one source.")
    if expected_count == 1 and set(sources) == {DEFAULT_SOURCE_LABEL}:
        return [DEFAULT_SOURCE_LABEL]
    expected = [f"source_{index}" for index in range(expected_count)]
    if list(sources) != expected and set(sources) != set(expected):
        raise OperatorError(
            "GeCoPredictor source bindings must correspond to its ordered source list; "
            f"expected {expected}, got {list(sources)}."
        )
    return expected


def _ordered_input_labels(
    inputs: Mapping[str, InputBatch], *, expected_count: int
) -> list[str]:
    if expected_count == 1 and set(inputs) == {DEFAULT_SOURCE_LABEL}:
        return [DEFAULT_SOURCE_LABEL]
    expected = [f"source_{index}" for index in range(expected_count)]
    if set(inputs) != set(expected):
        raise OperatorError(
            "GeCoPredictor execution unit omitted or added a required source; "
            f"expected {expected}, got {list(inputs)}."
        )
    return expected


def _aligned_matrices(packets: Sequence[InputBatch]) -> tuple[pd.DataFrame, list[Any]]:
    if not packets:
        raise OperatorError("GeCoPredictor received no source packets.")
    first_keys: pd.DataFrame | None = None
    first_primary_key: tuple[str, ...] | None = None
    first_batch_index: int | None = None
    first_batch_count: int | None = None
    matrices: list[Any] = []

    for packet in packets:
        if not isinstance(packet.data, Mapping):
            raise ArtifactError("GeCoPredictor expected native matrix packets.")
        info = packet.data.get("info")
        matrix = packet.data.get("matrix")
        if not isinstance(info, pd.DataFrame):
            raise ArtifactError(
                f"GeCoPredictor source {packet.source_label!r} is missing matrix info rows."
            )
        if sparse.issparse(matrix):
            if len(matrix.shape) != 2:
                raise ArtifactError(
                    "GeCoPredictor source matrix must be two-dimensional."
                )
            n_rows = int(matrix.shape[0])
        else:
            matrix = np.asarray(matrix)
            if matrix.ndim != 2:
                raise ArtifactError(
                    "GeCoPredictor source matrix must be two-dimensional."
                )
            n_rows = int(matrix.shape[0])
        if len(info) != n_rows:
            raise ArtifactError(
                f"GeCoPredictor source {packet.source_label!r} has {len(info)} key rows "
                f"but {n_rows} matrix rows."
            )

        primary_key = tuple(str(value) for value in packet.primary_key)
        missing = [column for column in primary_key if column not in info.columns]
        if missing:
            raise ArtifactError(
                f"GeCoPredictor source {packet.source_label!r} is missing key columns {missing}."
            )
        keys = info.loc[:, list(primary_key)].reset_index(drop=True)

        if first_keys is None:
            first_keys = keys
            first_primary_key = primary_key
            first_batch_index = int(packet.batch_index)
            first_batch_count = int(packet.batch_count)
        else:
            if primary_key != first_primary_key:
                raise ArtifactError(
                    "GeCoPredictor source packets use different primary-key schemas."
                )
            if (
                int(packet.batch_index) != first_batch_index
                or int(packet.batch_count) != first_batch_count
            ):
                raise ArtifactError(
                    "GeCoPredictor source packets are not synchronized to the same batch index/count."
                )
            if not keys.equals(first_keys):
                raise ArtifactError(
                    "GeCoPredictor source packets are not row-aligned: primary-key values "
                    "must be exactly equal and in identical order before prediction."
                )
        matrices.append(matrix)

    assert first_keys is not None
    return first_keys, matrices


def _positive_probability(
    model: Any,
    values: Any,
    *,
    positive_class: Any,
    expected_rows: int,
    name: str,
) -> np.ndarray:
    class_index, class_count = _positive_class_index(
        model, positive_class=positive_class, name=name
    )
    if len(values.shape) != 2 or int(values.shape[0]) != int(expected_rows):
        raise ArtifactError(
            f"GeCoPredictor {name} requires a two-dimensional input matrix "
            "with the expected number of rows."
        )
    _validate_model_width(model, int(values.shape[1]), name=name)
    # Many fitted estimators reject an otherwise valid zero-row matrix.
    # Validate the fitted interface, class and width first; no inference is needed.
    if int(expected_rows) == 0:
        return np.empty(0, dtype=float)
    probabilities = np.asarray(model.predict_proba(values), dtype=float)
    if probabilities.shape != (int(expected_rows), class_count):
        raise ArtifactError(
            f"GeCoPredictor {name}.predict_proba(...) must return a two-dimensional "
            "array with one row per input observation and one column per fitted class."
        )
    _validate_probabilities(probabilities, name=f"{name} probability")
    return probabilities[:, class_index]


def _positive_class_index(
    model: Any, *, positive_class: Any, name: str
) -> tuple[int, int]:
    _require_probability_model(model, name=name)
    classes = np.asarray(model.classes_)
    if classes.ndim != 1 or not 1 <= len(classes) <= 2:
        raise OperatorError(f"GeCoPredictor {name} requires one-dimensional binary classes_.")
    # Legacy v1 operators may contain one-class probability models, including
    # committee assets. Normalized state does not distinguish their origin;
    # retain replay compatibility (including worker cloning and asset loading).
    class_values = list(classes)
    matches = [
        index
        for index, value in enumerate(class_values)
        if _class_equal(value, positive_class)
    ]
    if len(matches) != 1:
        raise OperatorError(
            f"GeCoPredictor {name} positive_class={positive_class!r} is not uniquely "
            f"present in classes_={class_values!r}."
        )
    return matches[0], len(class_values)


def _validate_model_width(model: Any, width: int | None, *, name: str) -> None:
    fitted_width = getattr(model, "n_features_in_", None)
    if width is not None and fitted_width is not None and fitted_width != width:
        raise OperatorError(
            f"GeCoPredictor {name} requires {fitted_width} features, got {width}."
        )


def _validate_probabilities(values: Any, *, name: str) -> None:
    array = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ArtifactError(f"GeCoPredictor {name} contains NaN or infinite values.")
    if np.any((array < 0.0) | (array > 1.0)):
        raise ArtifactError(
            f"GeCoPredictor {name} must lie in the closed interval [0, 1]."
        )


def _require_probability_model(model: Any | None, *, name: str) -> Any:
    if model is None:
        raise OperatorError(f"GeCoPredictor fitted {name} asset is unavailable.")
    if not callable(getattr(model, "predict_proba", None)):
        raise OperatorError(f"GeCoPredictor {name} has no callable predict_proba(...).")
    if getattr(model, "classes_", None) is None:
        raise OperatorError(f"GeCoPredictor {name} has no fitted classes_.")
    return model


def _normalize_source_specs(
    source_specs: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    if isinstance(source_specs, (str, bytes)) or not isinstance(source_specs, Sequence):
        raise TypeError("GeCoPredictor source_specs must be a sequence of mappings.")
    if not source_specs:
        raise ValueError("GeCoPredictor requires at least one source specification.")
    normalized: list[dict[str, Any]] = []
    for expected_index, raw in enumerate(source_specs):
        if not isinstance(raw, Mapping):
            raise TypeError("Each GeCoPredictor source spec must be a mapping.")
        spec = dict(raw)
        index = int(spec.get("source_index", expected_index))
        if index != expected_index:
            raise ValueError(
                "GeCoPredictor source_specs must be ordered unique sources with contiguous "
                f"source_index values starting at 0; expected {expected_index}, got {index}."
            )
        spec["source_index"] = index
        if spec.get("n_features") is not None:
            n_features = int(spec["n_features"])
            if n_features <= 0:
                raise ValueError(
                    "GeCoPredictor source n_features must be positive when provided."
                )
            spec["n_features"] = n_features
        normalized.append(_json_mapping(spec, name=f"source_specs[{expected_index}]"))
    return normalized


def _normalize_member_specs(
    member_specs: Sequence[Mapping[str, Any]], *, source_count: int
) -> list[dict[str, Any]]:
    if isinstance(member_specs, (str, bytes)) or not isinstance(member_specs, Sequence):
        raise TypeError("GeCoPredictor member_specs must be a sequence of mappings.")
    if not member_specs:
        raise ValueError("GeCoPredictor requires at least one member specification.")
    normalized: list[dict[str, Any]] = []
    for index, raw in enumerate(member_specs):
        if not isinstance(raw, Mapping):
            raise TypeError("Each GeCoPredictor member spec must be a mapping.")
        spec = dict(raw)
        if "source_index" not in spec:
            raise ValueError(
                f"GeCoPredictor member_specs[{index}] is missing source_index."
            )
        source_index = int(spec["source_index"])
        if source_index < 0 or source_index >= source_count:
            raise ValueError(
                f"GeCoPredictor member_specs[{index}] source_index={source_index} is outside "
                f"the available source range 0..{source_count - 1}."
            )
        spec["source_index"] = source_index
        spec["positive_class"] = _json_scalar(
            spec.get("positive_class", 1), name=f"member_specs[{index}].positive_class"
        )
        normalized.append(_json_mapping(spec, name=f"member_specs[{index}]"))
    return normalized


def _mapping_or_empty(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _json_mapping(value: Mapping[str, Any], *, name: str) -> dict[str, Any]:
    data = dict(value)
    try:
        json.dumps(data)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"GeCoPredictor {name} must be JSON-serializable.") from exc
    return data


def _json_scalar(value: Any, *, name: str) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and not np.isfinite(value):
            raise ValueError(f"GeCoPredictor {name} must be finite when numeric.")
        return value
    raise TypeError(f"GeCoPredictor {name} must be a JSON scalar.")


def _class_equal(left: Any, right: Any) -> bool:
    if isinstance(left, np.generic):
        left = left.item()
    if isinstance(right, np.generic):
        right = right.item()
    with suppress(Exception):
        return bool(left == right)
    return False
