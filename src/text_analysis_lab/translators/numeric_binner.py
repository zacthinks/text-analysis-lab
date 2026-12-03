"""Fixed-edge numeric binning with explicit, frozen scalar labels."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from text_analysis_lab.core.errors import ArtifactError, OperatorError
from text_analysis_lab.core.operator import (
    BaseTranslator, BatchResult, ColumnRequest, InputBatch, OutputMap,
    OutputSpec, RunRoute, SourceRequest, TranslationMode, TranslationRequest,
)
from text_analysis_lab.core.query_scope import QueryScope
from text_analysis_lab.core.types import DEFAULT_OUTPUT_LABEL, DEFAULT_SOURCE_LABEL

if TYPE_CHECKING:
    from text_analysis_lab.core.artifact_base import BaseArtifact


def _sequence(values: Any, name: str) -> tuple:
    if not isinstance(values, (Sequence, np.ndarray, pd.Index)) or isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be an ordered sequence.")
    if isinstance(values, np.ndarray) and values.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")
    return tuple(values)


def _number(value: Any) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError("NumericBinner requires real numeric values (not booleans or strings).")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError("NumericBinner values must be representable as float64.") from exc
    if isinstance(value, (int, np.integer)) and (
        not np.isfinite(number) or int(number) != int(value)
    ):
        raise ValueError("NumericBinner integer values must be exactly representable as float64.")
    if isinstance(value, np.floating) and value.dtype.itemsize > 8 and not np.isnan(value) and value != number:
        raise ValueError("NumericBinner values must be exactly representable as float64.")
    return number


def _labels(values: Any) -> tuple[tuple, str]:
    labels = tuple(v.item() if isinstance(v, np.generic) else v
                   for v in _sequence(values, "labels"))
    kinds = {type(v) for v in labels}
    dtypes = {str: "string", bool: "boolean", int: "Int64", float: "Float64"}
    if len(kinds) != 1 or next(iter(kinds)) not in dtypes:
        raise ValueError("labels must be nonempty, homogeneous string, bool, int or float scalars.")
    kind = next(iter(kinds))
    if kind is int and any(not -(2**63) <= v < 2**63 for v in labels):
        raise ValueError("Integer labels must fit signed int64.")
    if kind is float and any(not np.isfinite(v) for v in labels):
        raise ValueError("Float labels must be finite.")
    if len(set(labels)) != len(labels):
        raise ValueError("labels must be unique.")
    return labels, dtypes[kind]


class NumericBinner(BaseTranslator):
    """Cut a numeric data field into explicitly labeled, fixed intervals.

    By default intervals are right-closed (a, b]; include_lowest=True also
    includes the first edge. With right=False intervals are [a, b) and the
    last edge is excluded. Missing, infinite and out-of-range values yield
    null labels. Inputs and edges use float64 without lossy integer coercion.
    Labels must share a scalar type so all batches have a stable table schema.
    No state is fitted and no source data columns are copied to the output.
    """

    operation_type = "translate"
    frozen_runtime_fields = frozenset({"_input_label"})

    def __init__(
        self, *, field: str, bins: Sequence[float], labels: Sequence[Any],
        output_field: str, right: bool = True, include_lowest: bool = False,
        operator_id: str | None = None,
    ) -> None:
        super().__init__(operator_id=operator_id)
        if not isinstance(field, str) or not field.strip():
            raise ValueError("field must be a nonempty string.")
        if (not isinstance(output_field, str) or not output_field.strip()
                or output_field in {"_position", "_batch", "_row_offset"}):
            raise ValueError("output_field must be a nonempty, non-structural field name.")
        if type(right) is not bool or type(include_lowest) is not bool:
            raise TypeError("right and include_lowest must be booleans.")
        edges = tuple(_number(v) for v in _sequence(bins, "bins"))
        if len(edges) < 2 or not all(np.isfinite(edges)) or any(
            a >= b for a, b in zip(edges, edges[1:])
        ):
            raise ValueError("bins must contain at least two strictly increasing finite edges.")
        labels, dtype = _labels(labels)
        if len(labels) != len(edges) - 1:
            raise ValueError("labels must contain exactly one label per interval.")
        self.field = field
        self.bins = edges
        self.labels = labels
        self.output_field = output_field
        self.right = right
        self.include_lowest = include_lowest
        self._label_dtype = dtype
        self._input_label: str | None = None

    @property
    def supports_parallel_translate(self) -> bool:
        return True

    def supports_resume(self, *, mode: TranslationMode, route: RunRoute) -> bool:
        return mode == "translate" and route in {"sequential", "parallel"}

    def _source(self, sources: Mapping[str, BaseArtifact]) -> BaseArtifact:
        if set(sources) != {DEFAULT_SOURCE_LABEL}:
            raise OperatorError("NumericBinner requires exactly one source.")
        source = sources[DEFAULT_SOURCE_LABEL]
        if source.artifact_type.value != "table":
            raise OperatorError("NumericBinner requires a table artifact.")
        if self.output_field in source.primary_key:
            raise OperatorError("NumericBinner output_field collides with a source primary key.")
        return source

    def output_specs(
        self, *, sources: Mapping[str, BaseArtifact], request: TranslationRequest,
    ) -> OutputSpec:
        self._source(sources)
        return OutputSpec(artifact_type="table", lineage_mode="preserved_key",
                          basis_labels=DEFAULT_SOURCE_LABEL)

    def validate_operation_params(
        self, params: Mapping[str, Any], *, sources: Mapping[str, BaseArtifact],
        mode: TranslationMode,
    ) -> Mapping[str, Any]:
        if params:
            raise OperatorError("NumericBinner does not accept operation parameters.")
        return {}

    def input_request(
        self, *, sources: Mapping[str, BaseArtifact], mode: TranslationMode,
        request: TranslationRequest,
    ) -> SourceRequest:
        if mode != "translate":
            raise OperatorError("NumericBinner supports translate mode only.")
        scope = QueryScope(self._source(sources), metadata_mode="none")
        try:
            self._input_label = scope.data_output_name(self.field)
        except ValueError as exc:
            raise OperatorError(str(exc)) from exc
        return scope.source_request(
            artifact_type="table", mode="batches",
            columns=ColumnRequest(keys=True, data=[self._input_label], metadata=False),
            batch_size=request.batch_size if request.batch_size is not None else 10_000,
            form="table", include_position=False,
        )

    def translate(self, data: pd.DataFrame | pd.Series) -> pd.DataFrame:
        """Return a one-column label frame, retaining the input index."""
        if isinstance(data, pd.DataFrame):
            if self.field not in data or not isinstance(data[self.field], pd.Series):
                raise ValueError(f"NumericBinner requires a unique field {self.field!r}.")
            values = data[self.field]
        elif isinstance(data, pd.Series):
            values = data
        else:
            raise TypeError("NumericBinner.translate expects a pandas DataFrame or Series.")
        # Explicit validation avoids silently coercing numeric strings, booleans,
        # timestamps or imprecise integers. NaN/NA are intentionally unassigned.
        numeric = np.array([
            np.nan if v is None or v is pd.NA else _number(v)
            for v in values
        ], dtype=np.float64)
        codes = pd.cut(numeric, bins=self.bins, labels=False,
                       right=self.right, include_lowest=self.include_lowest)
        assigned = pd.array(
            [pd.NA if pd.isna(code) else self.labels[int(code)] for code in codes],
            dtype=self._label_dtype,
        )
        return pd.DataFrame({self.output_field: assigned}, index=values.index)

    def translate_batch(
        self, inputs: Mapping[str, InputBatch], *, mode: TranslationMode,
        request: TranslationRequest,
    ) -> BatchResult:
        if mode != "translate" or set(inputs) != {DEFAULT_SOURCE_LABEL}:
            raise OperatorError("NumericBinner requires one source in translate mode.")
        packet = inputs[DEFAULT_SOURCE_LABEL]
        frame = packet.data
        if not isinstance(frame, pd.DataFrame):
            raise ArtifactError("NumericBinner expected a table-form pandas batch.")
        keys = list(packet.primary_key)
        if self.output_field in keys:
            raise OperatorError("NumericBinner output_field collides with a source primary key.")
        label = self._input_label or (f"data.{self.field}" if self.field in keys else self.field)
        if any(key not in frame for key in keys) or label not in frame:
            raise ArtifactError("NumericBinner batch is missing required keys or data field.")
        if not isinstance(frame[label], pd.Series):
            raise ArtifactError("NumericBinner source data field is ambiguous.")
        return BatchResult(outputs={DEFAULT_OUTPUT_LABEL: {
            "keys": frame.loc[:, keys].reset_index(drop=True),
            "data": self.translate(frame[label]).reset_index(drop=True),
        }})

    def handle_batch_result(
        self, result: BatchResult, *, batch_index: int, mode: TranslationMode,
        request: TranslationRequest,
    ) -> OutputMap | None:
        return result.outputs

    def finalize_translation(
        self, *, mode: TranslationMode, request: TranslationRequest,
    ) -> OutputMap | None:
        return None

    def make_translate_worker(
        self, *, mode: TranslationMode, request: TranslationRequest,
    ) -> NumericBinner:
        if mode != "translate":
            raise OperatorError("NumericBinner workers support translate mode only.")
        worker = self.from_json_state(self.to_json_state())
        worker._input_label = self._input_label
        return worker

    def to_json_state(self) -> dict[str, Any]:
        return {
            "field": self.field, "bins": list(self.bins), "labels": list(self.labels),
            "output_field": self.output_field, "right": self.right,
            "include_lowest": self.include_lowest,
        }

    @classmethod
    def from_json_state(cls, state: Mapping[str, Any]) -> NumericBinner:
        return cls(**dict(state))

    def save_intermediate_state(
        self, intermediate_dir: Path, *, operator_id: str,
        mode: TranslationMode, route: RunRoute,
    ) -> None:
        intermediate_dir.mkdir(parents=True, exist_ok=True)
        (intermediate_dir / "state.json").write_text(
            json.dumps({"config": self.to_json_state(), "input_label": self._input_label}),
            encoding="utf-8",
        )

    @classmethod
    def load_intermediate_state(
        cls, intermediate_dir: Path, *, operator_id: str,
        mode: TranslationMode, route: RunRoute,
    ) -> NumericBinner:
        state = json.loads((intermediate_dir / "state.json").read_text(encoding="utf-8"))
        obj = cls.from_json_state(state["config"])
        obj.operator_id = operator_id
        obj._input_label = state["input_label"]
        return obj
