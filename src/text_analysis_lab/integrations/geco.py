"""TeAL <-> GeCo linked-workspace integration.

GeCo owns mutable exploratory/coding state while TeAL owns durable analytic
artifacts. Exploratory workspaces may use TeAL-backed numerical resources; compact
focus-coder workspaces are geometry-free local GeCo snapshots of a fixed TeAL key
universe for independent human audit coding.
"""

from __future__ import annotations

import inspect
import json
import re
import shutil
from collections.abc import Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy import sparse

from text_analysis_lab.core.artifact_base import BaseArtifact
from text_analysis_lab.core.errors import (
    ArtifactError,
    ArtifactNotFoundError,
    LineageError,
    OperatorError,
    PipelineError,
)
from text_analysis_lab.core.idempotence import prepare_alias_plan, reused_outputs
from text_analysis_lab.core.lineage import basis_artifact_ids
from text_analysis_lab.core.types import ArtifactType
from text_analysis_lab.core.utils import utc_now_iso
from text_analysis_lab.translators.geco_predictor import GeCoPredictor

if TYPE_CHECKING:
    from text_analysis_lab.core.project import Project


_LINK_SCHEMA_VERSION = 3
_WORKSPACE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_MATRIX_TYPES = {ArtifactType.SPARSE_MATRIX, ArtifactType.DENSE_MATRIX}


class GeCoIntegrationError(RuntimeError):
    """Raised when a linked GeCo workspace cannot be created or reopened safely."""


@dataclass(frozen=True, slots=True)
class GeCoPredictorRef:
    """Stable bridge reference to one exportable GeCo predictor."""

    kind: str
    id: int
    code_id: int | None
    name: str


class TeALGeCoProvider:
    """Resolve opaque GeCo external refs against one TeAL project.

    The provider implements the complete external numerical protocol. GeCo owns
    per-geometry capability declarations and decides whether query or arbitrary-text
    transformation may be requested for a given resource. Every request opens a
    callback-local TeAL project session so no notebook-owned SQLite or DuckDB
    connection crosses a server-thread boundary.
    """

    def __init__(self, project: Project) -> None:
        self.project = project
        project_path = getattr(project, "path", None)
        self._project_path = Path(project_path) if project_path is not None else None

    @contextmanager
    def _project_session(self):
        """Open connection-local TeAL access in the provider caller's thread.

        Real TeAL projects are reopened from their durable project path for every
        provider request. This keeps SQLite and DuckDB connection creation, use,
        and closure in the same thread as the GeCo callback. The fallback exists
        only for lightweight test doubles that do not expose a project path.
        """
        if self._project_path is None:
            yield self.project
            return

        from text_analysis_lab.core.project import Project

        project = Project.open(self._project_path)
        try:
            yield project
        finally:
            project.close()

    def geometry_matrix(
        self,
        external_ref: Any,
        ordered_user_keys: list[dict[str, Any]],
    ) -> Any:
        """Return a TeAL matrix subset/reordered to GeCo's requested user keys."""
        with self._project_session() as project:
            artifact = self._matrix_artifact(project, external_ref, purpose="geometry")
            positions = self._positions_for_keys(project, artifact, ordered_user_keys)
            values = artifact.get_matrix(positions=positions)
            # Detach the result from any project-owned storage/query lifecycle
            # before the call-local project is closed.
            return values.copy() if hasattr(values, "copy") else values

    def view_coordinates(
        self,
        external_ref: Any,
        ordered_user_keys: list[dict[str, Any]],
    ) -> np.ndarray:
        """Return a dense ``(n, 2)`` TeAL view aligned to GeCo's requested keys."""
        with self._project_session() as project:
            artifact = self._matrix_artifact(project, external_ref, purpose="view")
            positions = self._positions_for_keys(project, artifact, ordered_user_keys)
            values = artifact.get_matrix(positions=positions)
            if sparse.issparse(values):
                values = values.toarray()
            array = np.asarray(values)
            if array.ndim != 2 or array.shape[1] != 2:
                raise GeCoIntegrationError(
                    "External GeCo view must resolve to a two-dimensional TeAL matrix "
                    f"with exactly 2 columns; got shape={array.shape!r} for artifact "
                    f"{artifact.artifact_id!r}."
                )
            try:
                coordinates = np.ascontiguousarray(array, dtype="float64")
            except (TypeError, ValueError) as exc:
                raise GeCoIntegrationError(
                    f"External GeCo view {artifact.artifact_id!r} could not be converted "
                    "to numeric coordinates."
                ) from exc
            if not np.isfinite(coordinates).all():
                raise GeCoIntegrationError(
                    f"External GeCo view {artifact.artifact_id!r} contains non-finite "
                    "coordinates; Plotly cannot display this view reliably."
                )
            return coordinates

    def read_artifact(
        self,
        artifact_id: str,
        ordered_user_keys: list[dict[str, Any]] | None,
    ) -> Any:
        """Read one topic matrix/table using the established keyed GeCo contract.

        Partial matches, request positions, and independent description matrices
        retain their original behavior. Geometry/view reads remain strict.
        """
        if not isinstance(artifact_id, str) or not artifact_id.strip():
            raise GeCoIntegrationError("Topic artifact ID must be a nonempty string.")
        with self._project_session() as project:
            return self._read_artifact_in_session(
                project, artifact_id, ordered_user_keys
            )

    def read_artifacts(
        self,
        requests: list[tuple[str, list[dict[str, Any]] | None]],
    ) -> list[Any]:
        """Read several independently keyed topic artifacts in one thread-local session.

        Results correspond to requests in order. Each result is materialized and
        copied before the shared project/query session is closed.
        """
        if not requests:
            return []
        with self._project_session() as project:
            return [
                self._read_artifact_in_session(project, artifact_id, keys)
                for artifact_id, keys in requests
            ]

    def _read_artifact_in_session(
        self,
        project: Project,
        artifact_id: str,
        ordered_user_keys: list[dict[str, Any]] | None,
    ) -> Any:
        # GeCo is optional; import only when a topic resource is requested.
        from geometric_coder.topic_artifacts import ArtifactRows

        if not isinstance(artifact_id, str) or not artifact_id.strip():
            raise GeCoIntegrationError("Topic artifact ID must be a nonempty string.")
        try:
            artifact = project.get_artifact(artifact_id)
        except ArtifactNotFoundError as exc:
            raise GeCoIntegrationError(
                f"Topic artifact {artifact_id!r} is not available."
            ) from exc
        if artifact.artifact_type not in {*_MATRIX_TYPES, ArtifactType.TABLE}:
            raise GeCoIntegrationError(
                f"Topic artifact {artifact_id!r} must be a matrix or table."
            )
        columns = list(artifact.get_data_columns())
        if ordered_user_keys is None:
            if artifact.artifact_type not in _MATRIX_TYPES:
                raise GeCoIntegrationError(
                    "Independent topic descriptions must be matrices."
                )
            key_rows = artifact.query(
                key_columns=True, data_columns=False,
                metadata_columns=False, order_by="_position", form="table"
            )
            row_ids = (
                key_rows[str(artifact.primary_key[0])].tolist()
                if len(artifact.primary_key) == 1 else None
            )
            return ArtifactRows(
                kind="matrix", values=artifact.get_matrix().copy(),
                columns=columns, row_ids=row_ids,
            )

        if not artifact.primary_key:
            raise GeCoIntegrationError(
                f"Topic artifact {artifact_id!r} has no primary key."
            )
        keys = _normalize_ordered_keys(
            ordered_user_keys, artifact.primary_key
        )
        # This batched left-key query reports missing keys as nulls.
        # Public positions_by_keys is strict and rejects partial coverage.
        records = project.query._fetch_by_keys(
            artifact, keys, select_exprs=["k._position AS _position"]
        )
        matched = [
            (i, int(rec["_position"]))
            for i, rec in enumerate(records)
            if rec.get("_position") is not None
        ]
        matched_positions = [i for i, _ in matched]
        positions = [p for _, p in matched]
        if artifact.artifact_type in _MATRIX_TYPES:
            return ArtifactRows(
                kind="matrix",
                values=artifact.get_matrix(positions=positions).copy(),
                columns=columns, positions=matched_positions,
            )
        frame = artifact.query(
            key_columns=False, data_columns=True,
            metadata_columns=False, positions=positions, form="table",
        )
        return ArtifactRows(
            kind="table",
            values=frame.loc[:, columns].reset_index(drop=True).copy(),
            columns=columns, positions=matched_positions,
        )

    def _matrix_artifact(
        self,
        project: Project,
        external_ref: Any,
        *,
        purpose: str,
    ) -> BaseArtifact:
        artifact_id = _artifact_id_from_external_ref(external_ref)
        try:
            artifact = project.get_artifact(artifact_id)
        except ArtifactNotFoundError as exc:
            raise GeCoIntegrationError(
                f"External GeCo {purpose} ref points to unavailable TeAL artifact "
                f"{artifact_id!r}."
            ) from exc
        if artifact.artifact_type not in _MATRIX_TYPES:
            raise GeCoIntegrationError(
                f"External GeCo {purpose} requires a dense_matrix or sparse_matrix "
                f"TeAL artifact; {artifact.artifact_id!r} is "
                f"{artifact.artifact_type.value!r}."
            )
        return artifact

    def _positions_for_keys(
        self,
        project: Project,
        artifact: BaseArtifact,
        ordered_user_keys: Sequence[Mapping[str, Any]],
    ) -> list[int]:
        keys = _normalize_ordered_keys(ordered_user_keys, artifact.primary_key)
        try:
            return project.query.positions_by_keys(artifact, keys)
        except KeyError as exc:
            raise GeCoIntegrationError(
                f"TeAL artifact {artifact.artifact_id!r} does not cover every document "
                "key requested by the linked GeCo workspace. Geometry/view artifacts "
                "may contain extra rows, but every GeCo document key must be present."
            ) from exc

    def transform_texts(
        self, external_ref: Any, texts: list[str], *, device: str | None = None
    ) -> Any:
        """Run a registered geometry's recovered TeAL Pipeline on new text."""
        with self._project_session() as project:
            artifact = self._matrix_artifact(project, external_ref, purpose="geometry")
            start_id = _text_artifact_id_from_external_ref(external_ref)
            try:
                pipeline = project.pipeline(start=start_id, end=artifact, allow_looser_lineage=True)
                execution = {} if device is None else {"device": device}
                result = pipeline.translate(
                    ["" if value is None else str(value) for value in texts],
                    project=project, **execution,
                )["output"]
                values = result["values"] if isinstance(result, Mapping) else result
            except Exception as exc:
                raise GeCoIntegrationError(
                    f"Could not transform new text through TeAL geometry "
                    f"{artifact.artifact_id!r} from text start {start_id!r}."
                ) from exc
            return values.copy() if hasattr(values, "copy") else values

    def transform_query(
        self, external_ref: Any, query: str, *, device: str | None = None
    ) -> Any:
        """Transform one semantic-search string through the geometry's frozen Pipeline."""
        if device is None:
            return self.transform_texts(external_ref, [str(query)])
        return self.transform_texts(external_ref, [str(query)], device=device)


class LinkedGeCoWorkspace:
    """TeAL-side handle for one mutable externally backed GeCo project."""

    def __init__(
        self,
        manager: GeCoManager,
        manifest: Mapping[str, Any],
        coder: Any,
        provider: TeALGeCoProvider | None,
    ) -> None:
        self._manager = manager
        self._project = manager.project
        self._manifest = dict(manifest)
        self._native_coder = coder
        self._provider = provider
        self._closed = False

    @property
    def name(self) -> str:
        return str(self._manifest["name"])

    @property
    def path(self) -> Path:
        return self._manager._workspace_path_from_manifest(self._manifest)

    @property
    def documents(self) -> BaseArtifact:
        return self._project.get_artifact(str(self._manifest["documents_artifact_id"]))

    @property
    def _coder(self) -> Any:
        if self._native_coder is None:
            if self._closed:
                raise GeCoIntegrationError("Linked GeCo workspace is closed.")
            self._native_coder = self._manager._open_native_coder(self._manifest, self._provider)
        return self._native_coder

    @property
    def coder(self) -> Any:
        """Expose the ordinary GeCo project for interactive exploratory work."""
        return self._coder

    @property
    def external_provider(self) -> TeALGeCoProvider | None:
        """Return the TeAL provider for externally backed workspaces, otherwise None."""
        return self._provider

    @property
    def mode(self) -> str:
        """Return the linked workspace mode (``explore`` or ``focus_coder``)."""
        return str(self._manifest.get("mode", "explore"))

    @property
    def is_focus_coder(self) -> bool:
        return self.mode == "focus_coder"

    @property
    def manifest(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._manifest))

    def launch(
        self, *args: Any, environment: str | None = None, **kwargs: Any
    ) -> Any:
        """Launch in the selected TeAL environment, retaining native options locally."""
        if not hasattr(self._project, "environments"):
            # Historical lightweight integrations without a TeAL environment registry.
            if environment is not None:
                raise GeCoIntegrationError("This project has no environment registry.")
            return self._launch_native(*args, **kwargs)
        options = dict(kwargs)
        return self._manager._launch_linked(
            self.name, environment=environment, focus=False,
            device=options.pop("device", None),
            host=options.pop("host", "127.0.0.1"),
            port=options.pop("port", None),
            warmup=options.pop("warmup", True),
            debug=options.pop("debug", False),
            native_args=args, native_kwargs=kwargs, native_passthrough=True,
        )

    def _launch_native(self, *args: Any, **kwargs: Any) -> Any:
        """Call GeCo directly; never route this internal seam back to the manager."""
        launch = getattr(self._coder, "launch", None)
        if not callable(launch):
            raise GeCoIntegrationError(
                "Installed GeCo object does not expose launch(...)."
            )
        return launch(*args, **kwargs)

    def launch_focus(
        self, *args: Any, environment: str | None = None, **kwargs: Any
    ) -> Any:
        """Launch the existing finite Focus task in the selected environment."""
        if not self.is_focus_coder:
            raise GeCoIntegrationError(
                "launch_focus() is available only for a focus-coder workspace."
            )
        if not hasattr(self._project, "environments"):
            if environment is not None:
                raise GeCoIntegrationError("This project has no environment registry.")
            return self._launch_focus_native(*args, **kwargs)
        options = dict(kwargs)
        return self._manager._launch_linked(
            self.name, environment=environment, focus=True, device=None,
            host=options.pop("host", "127.0.0.1"),
            port=options.pop("port", None),
            warmup=False, debug=options.pop("debug", False),
            native_args=args, native_kwargs=kwargs, native_passthrough=True,
        )

    def _launch_focus_native(self, *args: Any, **kwargs: Any) -> Any:
        """Preserve GeCo's configured and historical Focus launch behavior."""
        focus_launch = getattr(self._coder, "launch_focus_coder", None)
        if not callable(focus_launch):
            # Compatibility with the short-lived integrated-UI GeCo seam used by
            # 0.8.14. The workspace remains geometry-free and TeAL's export check
            # still enforces complete binary judgments.
            launch = getattr(self._coder, "launch", None)
            if not callable(launch):
                raise GeCoIntegrationError(
                    "Installed GeCo does not expose a supported Focus Coding launcher."
                )
            return launch(*args, **kwargs)

        options = dict(kwargs)
        focus_session_id = self._manifest.get("focus_session_id")
        if focus_session_id is not None:
            options.setdefault("session_id", int(focus_session_id))
        else:
            # GeCo 0.8.15 can bootstrap a finite task for older TeAL-created
            # geometry-free workspaces. Use public code IDs, not an obsolete
            # ``code_ids`` launcher keyword.
            options.setdefault(
                "codes",
                [int(row["code_id"]) for row in self._manifest.get("codes", [])],
            )
            options.setdefault(
                "allow_unsure", bool(self._manifest.get("allow_unsure", False))
            )
        return focus_launch(*args, **options)

    def export_focus_labels(
        self,
        *,
        fields: Mapping[str, str] | None = None,
        output_label: str = "output",
        memo: str | None = None,
        alias: str | None = None,
        overwrite: bool = False,
        require_valid_environment: bool = True,
    ) -> BaseArtifact:
        """Freeze a complete multi-code focus task into one binary TeAL artifact.

        ``Unsure`` remains a human review state, not a numeric halfway label. Because
        GeCo's binary export omits Unsure and unlabeled cases, this method requires
        every focus document to have a Present/Absent judgment for every requested
        code before producing a DSL-ready artifact.
        """
        if not self.is_focus_coder:
            raise GeCoIntegrationError(
                "export_focus_labels() is available only for a focus-coder workspace."
            )
        plan = prepare_alias_plan(self._project, (output_label,), alias, overwrite=overwrite)
        if plan is not None and plan.reuse:
            return reused_outputs(self._project, plan)[output_label]
        self._project.environments.refresh_local()
        self._project.environments.check_local_validity(
            require_valid_environment=require_valid_environment,
        )
        code_rows = [dict(row) for row in self._manifest.get("codes", [])]
        if not code_rows:
            raise GeCoIntegrationError("Focus-coder manifest contains no codes.")
        requested = dict(fields or {})
        keys = list(self.documents.primary_key)
        base = (
            self.documents.query(
                key_columns=True,
                data_columns=False,
                metadata_columns=False,
                order_by="_position",
                include_position=True,
                form="table",
            )
            .sort_values("_position", kind="stable")
            .drop(columns=["_position"])
        )
        output = base.reset_index(drop=True)
        data_fields: list[str] = []
        for row in code_rows:
            code_name = str(row["name"])
            field = _validate_field_name(
                str(requested.get(code_name, code_name)), kind="focus output field"
            )
            if field in keys or field in data_fields:
                raise GeCoIntegrationError(
                    f"Focus output field {field!r} collides with a key or another code."
                )
            exported = self._coder.export_codes(int(row["code_id"]))
            if not isinstance(exported, pd.DataFrame):
                exported = pd.DataFrame(exported)
            required = [*keys, "label"]
            missing_columns = [
                column for column in required if column not in exported.columns
            ]
            if missing_columns:
                raise GeCoIntegrationError(
                    f"GeCo export for focus code {code_name!r} omitted {missing_columns!r}."
                )
            exported = exported.loc[:, required].copy()
            if exported.duplicated(subset=keys).any():
                raise GeCoIntegrationError(
                    f"GeCo export for focus code {code_name!r} contains duplicate keys."
                )
            exported = exported.rename(columns={"label": field})
            output = output.merge(exported, on=keys, how="left", validate="one_to_one")
            missing_count = int(output[field].isna().sum())
            if missing_count:
                raise GeCoIntegrationError(
                    f"Focus code {code_name!r} is not binary-complete: {missing_count} of "
                    f"{len(output)} audit documents are unlabeled or Unsure. Resolve them "
                    "to Present/Absent before DSL export."
                )
            labels = pd.to_numeric(output[field], errors="coerce")
            if labels.isna().any() or (~labels.isin([0, 1])).any():
                raise GeCoIntegrationError(
                    f"Focus code {code_name!r} contains non-binary exported labels."
                )
            output[field] = labels.astype("int64")
            data_fields.append(field)
        provenance = (
            f"Imported complete multi-code human audit labels from linked GeCo focus "
            f"workspace {self.name!r}."
        )
        if memo:
            provenance = f"{provenance}\n\n{memo}"
        return self._project.from_keyed_frame(
            self.documents,
            output,
            data_fields=data_fields,
            require_complete=True,
            output_label=output_label,
            memo=provenance,
            alias=alias,
            overwrite=overwrite,
            require_valid_environment=require_valid_environment,
        )

    def resource_diagnostics(self) -> pd.DataFrame:
        """Exercise GeCo's authoritative registry through the complete external bridge."""
        rows: list[dict[str, Any]] = []
        for record in self._geometries():
            geometry_id = int(record["geometry_id"])
            values = self._coder.geometry_matrix(geometry_id)
            shape = tuple(int(value) for value in values.shape)
            rows.append(
                {
                    "resource_type": "geometry",
                    "name": str(record["name"]),
                    "artifact_id": _artifact_id_from_external_ref(
                        record["external_ref"]
                    ),
                    "rows": shape[0],
                    "columns": shape[1],
                    "finite": _matrix_is_finite(values),
                    "supports_query": bool(record.get("supports_query", False)),
                    "supports_text_transform": bool(
                        record.get("supports_text_transform", False)
                    ),
                }
            )
        for record in self._views():
            view_id = int(record["view_id"])
            values = self._coder.view_coordinates(view_id)
            shape = tuple(int(value) for value in values.shape)
            rows.append(
                {
                    "resource_type": "view",
                    "name": str(record["name"]),
                    "artifact_id": _artifact_id_from_external_ref(
                        record["external_ref"]
                    ),
                    "rows": shape[0],
                    "columns": shape[1],
                    "finite": bool(np.isfinite(values).all()),
                    "supports_query": None,
                    "supports_text_transform": None,
                }
            )
        return pd.DataFrame(
            rows,
            columns=[
                "resource_type",
                "name",
                "artifact_id",
                "rows",
                "columns",
                "finite",
                "supports_query",
                "supports_text_transform",
            ],
        )

    def export_codes(
        self,
        code: int | str,
        *,
        output_label: str = "output",
        memo: str | None = None,
        alias: str | None = None,
        overwrite: bool = False,
        require_valid_environment: bool = True,
    ) -> BaseArtifact:
        """Freeze current atomic human Present/Absent judgments into TeAL."""
        plan = prepare_alias_plan(self._project, (output_label,), alias, overwrite=overwrite)
        if plan is not None and plan.reuse:
            return reused_outputs(self._project, plan)[output_label]
        self._project.environments.refresh_local()
        self._project.environments.check_local_validity(
            require_valid_environment=require_valid_environment,
        )
        frame = self._coder.export_codes(code)
        if not isinstance(frame, pd.DataFrame):
            frame = pd.DataFrame(frame)
        keys = self.documents.primary_key
        required = [*keys, "label"]
        missing = [column for column in required if column not in frame.columns]
        if missing:
            raise GeCoIntegrationError(
                f"GeCo export_codes(...) omitted required column(s) {missing!r}."
            )
        exported = frame.loc[:, required].copy()
        if exported.empty:
            raise GeCoIntegrationError(
                f"GeCo code {code!r} has no current atomic Present/Absent judgments to export."
            )
        labels = pd.to_numeric(exported["label"], errors="coerce")
        invalid = labels.isna() | ~labels.isin([0, 1])
        if invalid.any():
            raise GeCoIntegrationError(
                "GeCo export_codes(...) must contain only binary label values 0/1."
            )
        exported["label"] = labels.astype("int64")
        provenance = (
            f"Imported human binary codes from linked GeCo workspace {self.name!r}; "
            f"code={code!r}."
        )
        if memo:
            provenance = f"{provenance}\n\n{memo}"
        return self._project.from_keyed_frame(
            self.documents,
            exported,
            data_fields=["label"],
            require_complete=False,
            output_label=output_label,
            memo=provenance,
            alias=alias,
            overwrite=overwrite,
            require_valid_environment=require_valid_environment,
        )

    def predictors(self) -> list[GeCoPredictorRef]:
        """Return stable references for predictors this linked workspace can export.

        Current GeCo builds may expose a unified ``predictors()`` registry. During
        the transition, older classifier-only GeCo builds are adapted from
        ``classifier_specs()`` so existing linked workspaces remain usable.
        """
        method = getattr(self._coder, "predictors", None)
        if callable(method):
            return [_normalize_predictor_ref(record) for record in method()]

        classifier_specs = getattr(self._coder, "classifier_specs", None)
        if not callable(classifier_specs):
            raise GeCoIntegrationError(
                "Installed GeCo exposes neither predictors() nor classifier_specs()."
            )
        refs: list[GeCoPredictorRef] = []
        for record in classifier_specs():
            row = dict(record)
            refs.append(
                GeCoPredictorRef(
                    kind="classifier",
                    id=int(row["classifier_spec_id"]),
                    code_id=int(row["code_id"]),
                    name=str(row["name"]),
                )
            )
        return refs

    def export_predictor(
        self,
        ref: GeCoPredictorRef | str,
        *,
        kind: str | None = None,
        allow_stale: bool = False,
    ) -> GeCoPredictor:
        """Freeze one retained GeCo predictor as a serializable TeAL translator.

        Pass a unique active predictor name or a reference from predictors().
        Use kind="classifier" or kind="committee" to restrict name lookup.
        A supplied reference must still identify the same active predictor.
        Export never retrains. Older classifier-only GeCo builds retain their
        one-member compatibility path.
        """
        if kind is not None and kind not in ("classifier", "committee"):
            raise GeCoIntegrationError("Predictor kind must be 'classifier' or 'committee'.")
        if isinstance(ref, str):
            matches = [
                candidate
                for candidate in self.predictors()
                if candidate.name == ref
                and candidate.kind in ("classifier", "committee")
                and (kind is None or candidate.kind == kind)
            ]
            if len(matches) != 1:
                qualifier = "" if kind is None else f" of kind {kind!r}"
                raise GeCoIntegrationError(
                    f"Expected exactly one active GeCo predictor named {ref!r}"
                    f"{qualifier}; found {len(matches)}. "
                    "Inspect linked.predictors() and specify a kind or an exact reference."
                )
            resolved = matches[0]
        elif isinstance(ref, GeCoPredictorRef):
            resolved = ref
            if kind is not None and kind != resolved.kind:
                raise GeCoIntegrationError(
                    f"Requested kind {kind!r} does not match the reference kind "
                    f"{resolved.kind!r}."
                )
        else:
            raise TypeError("Expected a predictor name or a GeCoPredictorRef.")
        if resolved.kind not in ("classifier", "committee"):
            raise GeCoIntegrationError(
                f"Unsupported GeCo predictor kind {resolved.kind!r} for export."
            )
        method = getattr(self._coder, "export_predictor", None)
        if callable(method):
            # Current GeCo requires the exact native predictor reference returned by
            # coder.predictors(); it intentionally does not accept decomposed
            # kind/id keyword arguments. Resolve a fresh native reference so the
            # bridge also catches renamed/deleted predictors before export.
            native_ref = _resolve_native_predictor_ref(self._coder, resolved)
            frozen = method(native_ref, allow_stale=bool(allow_stale))
            return _geco_predictor_from_export(frozen)

        if resolved.kind != "classifier":
            raise GeCoIntegrationError(
                "Installed GeCo can export only individual classifiers through its legacy "
                "export_classifier(...) API. Update GeCo to export committees/scalers."
            )
        return self._export_legacy_classifier_predictor(
            resolved, allow_stale=allow_stale
        )

    def export_classifier(
        self,
        name: str,
        *,
        probability_class: Any | None = 1,
    ) -> GeCoPredictor:
        """Compatibility wrapper for the pre-``export_predictor`` classifier API."""
        matches = [
            ref
            for ref in self.predictors()
            if ref.kind == "classifier" and ref.name == str(name)
        ]
        if len(matches) != 1:
            raise GeCoIntegrationError(
                f"Expected exactly one active GeCo classifier named {name!r}; "
                f"found {len(matches)}."
            )
        predictor = self.export_predictor(matches[0])
        if probability_class is not None and predictor.member_specs:
            # Preserve the old explicit override only for this compatibility wrapper.
            predictor.member_specs[0]["positive_class"] = probability_class
        return predictor

    def _export_legacy_classifier_predictor(
        self,
        ref: GeCoPredictorRef,
        *,
        allow_stale: bool,
    ) -> GeCoPredictor:
        classifier_specs = getattr(self._coder, "classifier_specs", None)
        export_classifier = getattr(self._coder, "export_classifier", None)
        if not callable(classifier_specs) or not callable(export_classifier):
            raise GeCoIntegrationError(
                "Installed GeCo does not expose the legacy classifier export contract."
            )
        specs = [dict(row) for row in classifier_specs()]
        rows = [
            row for row in specs
            if int(row.get("classifier_spec_id", -1)) == int(ref.id)
        ]
        named = [row for row in specs if row.get("name") == ref.name]
        if (
            len(rows) != 1
            or len(named) != 1
            or rows[0] is not named[0]
            or int(rows[0]["code_id"]) != ref.code_id
        ):
            raise GeCoIntegrationError(
                "The selected legacy GeCo classifier reference is no longer uniquely "
                "current. Refresh linked.predictors() and resolve any duplicate names."
            )
        spec = rows[0]
        status = _legacy_classifier_status(self._coder, spec)
        if status == "stale" and not allow_stale:
            raise GeCoIntegrationError(
                f"GeCo classifier {ref.name!r} has a stale retained fit. Retrain it or "
                "pass allow_stale=True to export the retained fit explicitly."
            )
        estimator = export_classifier(ref.name)
        provenance = {
            "geco_predictor_kind": "classifier",
            "geco_predictor_id": int(ref.id),
            "geco_code_id": ref.code_id,
            "geco_name": ref.name,
            "geco_geometry_id": spec.get("geometry_id"),
            "geco_geometry_name": spec.get("geometry_name"),
            "created_with_geco_version": _installed_geco_version(),
            "legacy_classifier_export": True,
        }
        return GeCoPredictor.single_classifier(
            estimator,
            geometry_id=spec.get("geometry_id"),
            geometry_name=(
                None
                if spec.get("geometry_name") is None
                else str(spec.get("geometry_name"))
            ),
            positive_class=1,
            threshold=0.5,
            provenance=provenance,
            stale_at_export=(status == "stale"),
        )

    def available_spacy_tokens(self) -> list[dict[str, str]]:
        """Return compatible reusable spaCy token choices for this linked text.

        TeAL alone checks operation provenance, lineage, frozen operators and
        replayability. GeCo receives only UI labels and opaque selection IDs.
        """
        from text_analysis_lab.translators import SpacyTranslator

        source = self._project.get_artifact(str(self._manifest["text_artifact_id"]))
        source_id = str(source.artifact_id)
        source_key = tuple(source.primary_key)
        text_field = str(self._manifest.get("text_field", "text"))
        source_operation = self._project.operation_for_artifact(source)
        source_is_sentences = False
        if source_operation is not None:
            source_is_sentences = any(
                str(item.get("artifact_id")) == source_id
                and str(item.get("output_label")) == "sentences"
                for item in self._project.operation_outputs(
                    str(source_operation["operation_id"])
                )
            )

        records: dict[str, dict[str, Any]] = {}
        for row in [
            *self._project.list_artifacts(
                artifact_type="table", source_artifact_id=source_id,
            ),
            *self._project.list_artifacts(
                artifact_type="table", basis_artifact_id=source_id,
            ),
        ]:
            records[str(row["artifact_id"])] = row

        candidates: list[dict[str, str]] = []
        for artifact_id, row in records.items():
            try:
                candidate = self._project.get_artifact(artifact_id)
                operation = self._project.operation_for_artifact(candidate)
                if operation is None or str(operation.get("status")) != "complete":
                    continue
                operation_id = str(operation["operation_id"])
                if not any(
                    str(item.get("artifact_id")) == artifact_id
                    and str(item.get("output_label")) == "tokens"
                    for item in self._project.operation_outputs(operation_id)
                ):
                    continue
                translator = self._project.get_operator(str(operation["operator_id"]))
                if not isinstance(translator, SpacyTranslator):
                    continue

                key = tuple(candidate.primary_key)
                direct = (
                    len(key) == len(source_key) + 2
                    and key[:len(source_key)] == source_key
                    and translator.text_field == text_field
                    and any(
                        str(item.get("source_artifact_id")) == source_id
                        for item in self._project.operation_sources(operation_id)
                    )
                )
                sibling = (
                    source_is_sentences
                    and source_operation is not None
                    and str(source_operation["operation_id"]) == operation_id
                    and len(key) == len(source_key) + 1
                    and key[:len(source_key)] == source_key
                    and any(
                        str(edge.get("basis_artifact_id")) == source_id
                        for edge in self._project.catalog.artifact_basis(artifact_id)
                    )
                )
                if not (direct or sibling):
                    continue

                self._project.pipeline(
                    start=source, end=candidate, allow_looser_lineage=True,
                )
                aliases = row.get("aliases") or []
                display = str(aliases[0]) if aliases else f"Tokens {artifact_id[:8]}"
                candidates.append({
                    "label": f"{display} — {translator.model}",
                    "value": artifact_id,
                })
            except (ArtifactError, OperatorError, PipelineError, KeyError, ValueError):
                # A failed saved candidate must not hide other reusable tokens.
                # Do not mask unrelated programming errors such as TypeError.
                continue
        return sorted(candidates, key=lambda item: item["label"].casefold())

    def export_geometry(self, name: str | int):
        """Export retained GeCo text geometry as an inference-only TeAL translator.

        Local exports retain fitted state; external exports replay the owning
        TeAL project's frozen Pipeline. Historical unpinned sentence encoders
        cannot establish immutable model identity and are not substituted.
        """
        from text_analysis_lab.translators.geco_frozen_geometry import GeCoFrozenGeometry

        method = getattr(self._coder, "export_geometry", None)
        if not callable(method):
            raise GeCoIntegrationError(
                "Installed GeCo does not support versioned frozen geometry export. Update GeCo."
            )
        if "text_field" not in self._manifest:
            raise GeCoIntegrationError("Linked GeCo workspace has no declared text field.")
        exported = method(name)
        external_columns = None
        external_project_created_at = None
        if exported.kind == "external":
            if self._provider is None:
                raise GeCoIntegrationError("External geometry requires its original TeAL provider.")
            ref = exported.external_ref
            if not isinstance(ref, Mapping) or not isinstance(ref.get("artifact_id"), str):
                raise GeCoIntegrationError("External geometry lacks a supported TeAL artifact reference.")
            external_columns = self._project.get_artifact(ref["artifact_id"]).get_data_columns()
            external_project_created_at = _read_json(self._project.storage.manifest_path)["project"].get("created_at")
        translator = GeCoFrozenGeometry(
            exported, text_field=self._manifest["text_field"],
            workspace_name=self.name, project_id=self._project.project_id,
            external_columns=external_columns, external_project_created_at=external_project_created_at,
        )
        if exported.kind == "external":
            translator.prepare_for_translation(project=self._project, sources={})
        return translator

    def validate_text_replay(self, geometry: BaseArtifact | str) -> None:
        """Verify that a frozen text-to-numeric replay works for this workspace.

        GeCo requests a text transformation, not provenance reconstruction.
        """
        artifact = self._project.get_artifact(geometry)
        text_source = self._project.get_artifact(str(self._manifest["text_artifact_id"]))
        try:
            pipeline = self._project.pipeline(
                start=text_source, end=artifact, allow_looser_lineage=True,
            )
            result = pipeline.translate(
                ["geco replay probe"], project=self._project,
            )["output"]
            values = result["values"]
            expected = (1, len(artifact.get_data_columns()))
            if values.shape != expected:
                raise ValueError(
                    f"Text replay returned shape {values.shape}, expected {expected}."
                )
        except Exception as exc:
            raise GeCoIntegrationError(
                "The selected geometry does not support frozen text replay "
                "from the linked text source."
            ) from exc

    def add_geometry(
        self,
        name: str,
        artifact: BaseArtifact | str,
    ) -> int:
        """Register another TeAL-backed geometry in GeCo's authoritative registry."""
        geometry_name = _validate_resource_name(name, kind="geometry")
        geometry = self._manager._validate_numerical_resource(
            artifact, self.documents, purpose=f"geometry {geometry_name!r}"
        )
        if self._provider is None:
            raise GeCoIntegrationError(
                "This GeCo workspace has no external TeAL provider."
            )
        keys = self._manager._document_keys(self.documents)
        self._provider.geometry_matrix(_external_ref(geometry), keys)
        text_source = self._project.get_artifact(
            str(self._manifest["text_artifact_id"])
        )
        try:
            self._project.pipeline(start=text_source, end=geometry, allow_looser_lineage=True)
        except PipelineError as exc:
            raise GeCoIntegrationError(
                f"TeAL geometry {geometry.artifact_id!r} is not replayable from "
                f"declared text {text_source.artifact_id!r}."
            ) from exc
        text_replay = True
        resolved_supports_query = True
        return int(
            self._coder.register_external_geometry(
                name=geometry_name,
                external_ref=_external_ref(
                    geometry,
                    text=text_source,
                ),
                supports_query=resolved_supports_query,
                supports_text_transform=text_replay,
            )
        )

    def add_projection(
        self,
        name: str,
        artifact: BaseArtifact | str,
        *,
        geometry: str | None = None,
    ) -> int:
        """Register another TeAL-backed 2D view in GeCo's authoritative registry."""
        view_name = _validate_resource_name(name, kind="projection")
        geometry_record = self._resolve_geometry_record(geometry)
        view = self._manager._validate_numerical_resource(
            artifact, self.documents, purpose=f"projection {view_name!r}"
        )
        if self._provider is None:
            raise GeCoIntegrationError(
                "This GeCo workspace has no external TeAL provider."
            )
        keys = self._manager._document_keys(self.documents)
        self._provider.view_coordinates(_external_ref(view), keys)
        return int(
            self._coder.register_external_view(
                geometry_id=int(geometry_record["geometry_id"]),
                name=view_name,
                external_ref=_external_ref(view),
            )
        )

    def add_topic_model(
        self,
        name: str,
        *,
        membership: BaseArtifact | str,
        dominant: BaseArtifact | str,
        description: BaseArtifact | str | None = None,
        topic_labels: Mapping[str, str] | None = None,
        if_exists: str = "error",
    ) -> int:
        """Register TeAL artifacts in GeCo's sole authoritative topic registry."""
        if self._provider is None:
            raise GeCoIntegrationError("Topic registration requires an external provider.")
        model_name = _validate_resource_name(name, kind="topic model")
        matrix = self._project.get_artifact(membership)
        argmax = self._project.get_artifact(dominant)
        terms = self._project.get_artifact(description) if description is not None else None
        if matrix.artifact_type not in _MATRIX_TYPES:
            raise GeCoIntegrationError("Topic membership must be a TeAL matrix.")
        if not matrix.primary_key or not set(matrix.primary_key).issubset(
            self.documents.primary_key
        ):
            raise GeCoIntegrationError("Topic membership keys must be contained in document keys.")
        if argmax.artifact_type != ArtifactType.TABLE:
            raise GeCoIntegrationError("Topic dominant assignments must be a TeAL ArgMax table.")
        if argmax.primary_key != matrix.primary_key:
            raise GeCoIntegrationError("Topic membership and ArgMax key schemas disagree.")
        if not {"max_feature", "max_value"}.issubset(argmax.get_data_columns()):
            raise GeCoIntegrationError("Topic ArgMax needs max_feature and max_value.")
        if int(matrix.n_rows or 0) != int(argmax.n_rows or 0):
            raise GeCoIntegrationError("Topic memberships and ArgMax row counts disagree.")
        try:
            basis = basis_artifact_ids(argmax)
        except LineageError as exc:
            raise GeCoIntegrationError(
                "Topic ArgMax must declare its membership artifact as a TeAL lineage basis."
            ) from exc
        if matrix.artifact_id not in basis:
            raise GeCoIntegrationError(
                "Topic ArgMax provenance does not match membership artifact."
            )
        if terms is not None:
            if terms.artifact_type not in _MATRIX_TYPES:
                raise GeCoIntegrationError("Topic descriptions must be a TeAL matrix.")
            names = matrix.get_data_columns()
            if int(terms.n_rows or 0) != len(names):
                raise GeCoIntegrationError("Topic description topic count does not match memberships.")
            if len(terms.primary_key) == 1:
                key_frame = terms.query(
                    key_columns=True, data_columns=False, metadata_columns=False,
                    order_by="_position", form="table",
                )
                ids = key_frame[str(terms.primary_key[0])].tolist()
                suffixes = [re.fullmatch(r".*_(\d+)", n) for n in names]
                if all(suffixes) and all(str(i).isdigit() for i in ids):
                    expected = [int(m.group(1)) for m in suffixes if m is not None]
                    if [int(i) for i in ids] != expected:
                        raise GeCoIntegrationError("Topic description topic ordering differs from memberships.")
        register = getattr(self._coder, "register_topic_model", None)
        if not callable(register):
            raise GeCoIntegrationError("Installed GeCo does not support topic registration.")
        return int(register(
            name=model_name,
            membership_artifact_id=str(matrix.artifact_id),
            dominant_artifact_id=str(argmax.artifact_id),
            description_artifact_id=str(terms.artifact_id) if terms is not None else None,
            topic_labels=topic_labels,
            if_exists=if_exists,
        ))

    def _geometries(self) -> list[dict[str, Any]]:
        method = getattr(self._coder, "geometries", None)
        if not callable(method):
            raise GeCoIntegrationError(
                "Installed GeCo does not expose the required geometries() registry API."
            )
        return [dict(record) for record in method(public_only=True)]

    def _views(self, geometry_id: int | None = None) -> list[dict[str, Any]]:
        method = getattr(self._coder, "views", None)
        if not callable(method):
            raise GeCoIntegrationError(
                "Installed GeCo does not expose the required views() registry API."
            )
        return [dict(record) for record in method(geometry_id)]

    def _resolve_geometry_record(self, geometry: str | None) -> dict[str, Any]:
        records = self._geometries()
        if geometry is None:
            if len(records) != 1:
                raise GeCoIntegrationError(
                    "geometry= is required when a linked GeCo workspace has anything "
                    "other than exactly one registered geometry."
                )
            return records[0]
        matches = [record for record in records if str(record.get("name")) == geometry]
        if not matches:
            available = sorted(str(record.get("name")) for record in records)
            raise GeCoIntegrationError(
                f"Unknown linked GeCo geometry {geometry!r}; available={available}."
            )
        return matches[0]

    def close(self) -> None:
        if self._closed:
            return
        close = getattr(self._native_coder, "close", None)
        if callable(close):
            close()
        self._closed = True
        self._manager._forget_handle(self.name, self)

    def __enter__(self) -> LinkedGeCoWorkspace:  # noqa: PYI034 - keep Python 3.10 base deps minimal
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()


class GeCoManager:
    """Create, reopen, list, and manage TeAL-linked GeCo workspaces."""

    def __init__(self, project: Project) -> None:
        self.project = project
        self.root = project.storage.teal_dir / "geco"
        self.links_dir = self.root / "links"
        self.workspaces_dir = self.root / "workspaces"
        self.links_dir.mkdir(parents=True, exist_ok=True)
        self.workspaces_dir.mkdir(parents=True, exist_ok=True)
        self._handles: dict[str, LinkedGeCoWorkspace] = {}
        self._servers: list[Any] = []

    def create(
        self,
        name: str,
        *,
        documents: BaseArtifact | str,
        text_field: str,
        geometry: BaseArtifact | str | None = None,
        text: BaseArtifact | str | None = None,
        display_text: BaseArtifact | str | None = None,
        display_text_field: str | None = None,
        projections: Mapping[str, BaseArtifact | str] | None = None,
        topic_models: Mapping[str, Mapping[str, Any]] | None = None,
        metadata_fields: Sequence[str] | None = None,
        geometry_name: str | None = None,
        overwrite: bool = False,
    ) -> LinkedGeCoWorkspace:
        """Create or reuse a compatible fixed-universe linked GeCo workspace.

        For example, repeat ``project.geco.create("aera_abstracts",
        documents=cleaned, text_field="text",
        metadata_fields=["record_type", "session_type"])`` to resume exploration.
        Explicit resources must already match on reuse; omitted resources do not
        constrain subsequent exploratory additions. Use overwrite=True only to
        intentionally replace the existing workspace.
        """
        workspace_name = _validate_workspace_name(name)
        text_field = _validate_field_name(text_field, kind="text_field")
        display_field = _validate_field_name(
            display_text_field or text_field, kind="display_text_field"
        )
        metadata = _normalize_metadata_fields(metadata_fields)
        documents_artifact = self.project.get_artifact(documents)
        if not documents_artifact.primary_key:
            raise GeCoIntegrationError(
                "GeCo documents artifact must have a primary key."
            )
        if not documents_artifact.n_rows:
            raise GeCoIntegrationError(
                "GeCo documents artifact must contain at least one row."
            )
        text_artifact = self.project.get_artifact(
            documents_artifact if text is None else text
        )
        display_artifact = self.project.get_artifact(
            text_artifact if display_text is None else display_text
        )
        for label, artifact in (
            ("text", text_artifact),
            ("display_text", display_artifact),
        ):
            if artifact.primary_key != documents_artifact.primary_key:
                raise GeCoIntegrationError(
                    f"GeCo {label} primary key {artifact.primary_key!r} does not match "
                    f"documents primary key {documents_artifact.primary_key!r}."
                )

        # Geometry construction can happen later in the GeCo research interface.
        # Preserve the existing fully validated numerical path when supplied.
        if geometry is None and (projections or geometry_name):
            raise GeCoIntegrationError(
                "A named geometry or projection requires a geometry artifact."
            )
        geometry_artifact = (
            self._validate_numerical_resource(
                geometry, documents_artifact, purpose="geometry"
            )
            if geometry is not None else None
        )
        external_geometry_name = (
            _validate_resource_name(
                geometry_name or _default_resource_name(geometry_artifact), kind="geometry"
            )
            if geometry_artifact is not None else None
        )
        projection_artifacts: dict[str, BaseArtifact] = {}
        for raw_name, ref in dict(projections or {}).items():
            view_name = _validate_resource_name(str(raw_name), kind="projection")
            if view_name in projection_artifacts:
                raise GeCoIntegrationError(f"Duplicate projection name {view_name!r}.")
            projection_artifacts[view_name] = self._validate_numerical_resource(
                ref, documents_artifact, purpose=f"projection {view_name!r}"
            )

        manifest_path = self._manifest_path(workspace_name)
        workspace_path = self._workspace_path(workspace_name)
        if not overwrite and (
            manifest_path.exists() or manifest_path.is_symlink()
            or workspace_path.exists() or workspace_path.is_symlink()
        ):
            return self._reuse_exploratory_workspace(
                workspace_name,
                expected={
                    "documents_artifact_id": documents_artifact.artifact_id,
                    "text_artifact_id": text_artifact.artifact_id,
                    "display_text_artifact_id": display_artifact.artifact_id,
                    "text_field": text_field,
                    "display_text_field": display_field,
                    "metadata_fields": list(metadata),
                },
                geometry=geometry_artifact,
                geometry_name=external_geometry_name,
                text=text_artifact,
                projections=projection_artifacts,
                topic_models=topic_models,
            )

        document_frame = self._source_document_frame(
            documents_artifact,
            display_artifact,
            text_field=text_field,
            display_text_field=display_field,
            metadata_fields=metadata,
        )
        ordered_keys = _key_records(document_frame, documents_artifact.primary_key)

        # Geometry-free startup must retain a usable numerical text source;
        # the display-text artifact is not a substitute.
        if geometry_artifact is None:
            if text_artifact.artifact_type != ArtifactType.TABLE:
                raise GeCoIntegrationError(
                    "GeCo numerical text source must be a TeAL table."
                )
            if text_field not in text_artifact.get_data_columns():
                raise GeCoIntegrationError(
                    f"GeCo numerical text source {text_artifact.artifact_id!r} "
                    f"must contain data column text_field={text_field!r}."
                )
            try:
                self.project.query.positions_by_keys(text_artifact, ordered_keys)
            except KeyError as exc:
                raise GeCoIntegrationError(
                    "GeCo numerical text source does not cover all document keys."
                ) from exc
        provider = TeALGeCoProvider(self.project)
        if geometry_artifact is not None:
            try:
                self.project.pipeline(
                    start=text_artifact,
                    end=geometry_artifact,
                    allow_looser_lineage=True,
                )
            except PipelineError as exc:
                raise GeCoIntegrationError(
                    f"TeAL geometry {geometry_artifact.artifact_id!r} is not replayable "
                    f"from declared text {text_artifact.artifact_id!r}."
                ) from exc
            # Preflight the exact stable-key order before creating mutable GeCo state.
            matrix = provider.geometry_matrix(
                _external_ref(geometry_artifact, text=text_artifact), ordered_keys
            )
            _validate_matrix_rows(
                matrix, expected_rows=len(document_frame), purpose="geometry"
            )
        for view_name, view in projection_artifacts.items():
            coordinates = provider.view_coordinates(_external_ref(view), ordered_keys)
            _validate_matrix_rows(
                coordinates,
                expected_rows=len(document_frame),
                purpose=f"projection {view_name!r}",
            )

        manifest_path = self._manifest_path(workspace_name)
        workspace_path = self._workspace_path(workspace_name)
        if manifest_path.exists() or workspace_path.exists():
            if not overwrite:
                raise GeCoIntegrationError(
                    f"Linked GeCo workspace {workspace_name!r} already exists. "
                    "Use project.geco.open(name) or create(..., overwrite=True)."
                )
            existing = self._handles.pop(workspace_name, None)
            if existing is not None:
                existing.close()
            manifest_path.unlink(missing_ok=True)
            if workspace_path.exists():
                shutil.rmtree(workspace_path)

        GeometricCoder = _load_geometric_coder()
        coder = None
        try:
            coder = GeometricCoder.create_external(
                project_dir=workspace_path,
                data=document_frame,
                keys=list(documents_artifact.primary_key),
                text=text_field,
                metadata=list(metadata),
                external_provider=provider,
                overwrite=False,
            )
            geometry_id = (
                int(coder.register_external_geometry(
                    name=external_geometry_name,
                    external_ref=_external_ref(
                        geometry_artifact, text=text_artifact,
                    ),
                    supports_query=True,
                    supports_text_transform=True,
                ))
                if geometry_artifact is not None else None
            )
            for view_name, view in projection_artifacts.items():
                coder.register_external_view(
                    geometry_id=geometry_id,
                    name=view_name,
                    external_ref=_external_ref(view),
                )

            if topic_models:
                # Registration is GeCo-owned, not repeated in TeAL's manifest.
                temporary_manifest = {
                    "name": workspace_name,
                    "mode": "explore",
                    "documents_artifact_id": documents_artifact.artifact_id,
                    "workspace_path": str(workspace_path.relative_to(self.root)),
                }
                linked_for_registration = LinkedGeCoWorkspace(
                    self, temporary_manifest, coder, provider
                )
                for topic_name, specification in topic_models.items():
                    if not isinstance(specification, Mapping):
                        raise GeCoIntegrationError(
                            f"Topic Model {topic_name!r} settings must be a mapping."
                        )
                    extra = set(specification) - {
                        "membership", "dominant", "description", "topic_labels"
                    }
                    if extra:
                        raise GeCoIntegrationError(
                            f"Unknown Topic Model registration parameters: {sorted(extra)}."
                        )
                    if "membership" not in specification or "dominant" not in specification:
                        raise GeCoIntegrationError(
                            f"Topic Model {topic_name!r} requires membership and dominant."
                        )
                    linked_for_registration.add_topic_model(
                        topic_name, **dict(specification)
                    )

            manifest: dict[str, Any] = {
                "schema_version": _LINK_SCHEMA_VERSION,
                "name": workspace_name,
                "mode": "explore",
                "workspace_path": str(workspace_path.relative_to(self.root)),
                "documents_artifact_id": documents_artifact.artifact_id,
                "text_artifact_id": text_artifact.artifact_id,
                "display_text_artifact_id": display_artifact.artifact_id,
                "display_text_field": display_field,
                "text_field": text_field,
                "metadata_fields": list(metadata),
                "created_with_geco_version": _installed_geco_version(),
                "created_at": utc_now_iso(),
            }
            self._write_manifest(manifest)
            handle = LinkedGeCoWorkspace(self, manifest, coder, provider)
            self._handles[workspace_name] = handle
            self.project.storage.touch_manifest()
            return handle
        except Exception:
            if coder is not None:
                close = getattr(coder, "close", None)
                if callable(close):
                    with suppress(Exception):
                        close()
            manifest_path.unlink(missing_ok=True)
            if workspace_path.exists():
                shutil.rmtree(workspace_path, ignore_errors=True)
            raise

    def _reuse_exploratory_workspace(
        self,
        name: str,
        *,
        expected: Mapping[str, Any],
        geometry: BaseArtifact | None,
        geometry_name: str | None,
        text: BaseArtifact,
        projections: Mapping[str, BaseArtifact],
        topic_models: Mapping[str, Mapping[str, Any]] | None,
    ) -> LinkedGeCoWorkspace:
        """Check persisted associations without registering or fitting resources."""
        def conflict(field: str) -> GeCoIntegrationError:
            return GeCoIntegrationError(
                f"Linked GeCo workspace {name!r} already exists with incompatible "
                f"{field}. Use project.geco.open(name), choose another name, "
                "or explicitly create(..., overwrite=True) to replace it."
            )

        manifest_path = self._manifest_path(name)
        workspace_path = self._workspace_path(name)
        try:
            if (
                not manifest_path.is_file()
                or not workspace_path.is_dir()
                or not (workspace_path / "project.sqlite3").is_file()
            ):
                raise GeCoIntegrationError("Missing manifest, workspace or GeCo database.")
            manifest = self._read_manifest(name)
            if self._workspace_path_from_manifest(manifest) != workspace_path.resolve():
                raise GeCoIntegrationError("Manifest workspace path does not match its name.")
        except Exception as exc:
            raise GeCoIntegrationError(
                f"Linked GeCo workspace {name!r} has incomplete or invalid persisted "
                "state. Inspect the manifest and workspace before attempting recovery."
            ) from exc

        if manifest.get("mode", "explore") != "explore":
            raise conflict("mode")
        for field, value in expected.items():
            if manifest.get(field) != value:
                raise conflict(field)

        try:
            handle = self.open(name)
        except Exception as exc:
            raise GeCoIntegrationError(
                f"Could not reopen linked GeCo workspace {name!r}; inspect its "
                "persisted state before attempting recovery."
            ) from exc

        if geometry is not None:
            matches = [
                row for row in handle.coder.geometries(public_only=False)
                if row.get("name") == geometry_name
                and row.get("external_ref") == _external_ref(geometry, text=text)
                and row.get("supports_query")
                and row.get("supports_text_transform")
                and row.get("public")
            ]
            if len(matches) != 1:
                raise conflict(f"geometry {geometry_name!r}")
            geometry_id = matches[0]["geometry_id"]
            views = handle.coder.views(geometry_id) if projections else ()
            for view_name, artifact in projections.items():
                if not any(
                    row.get("name") == view_name
                    and row.get("external_ref") == _external_ref(artifact)
                    for row in views
                ):
                    raise conflict(f"projection {view_name!r}")

        if topic_models:
            records = handle.coder.topic_models()
            for raw_name, specification in topic_models.items():
                topic_name = _validate_resource_name(raw_name, kind="topic model")
                if (
                    not isinstance(specification, Mapping)
                    or set(specification) - {
                        "membership", "dominant", "description", "topic_labels"
                    }
                    or not {"membership", "dominant"}.issubset(specification)
                ):
                    raise conflict(f"topic model {topic_name!r} settings")
                labels = specification.get("topic_labels")
                if labels is not None and (
                    not isinstance(labels, Mapping)
                    or any(
                        not isinstance(key, str) or not key.strip()
                        or not isinstance(value, str) or not value.strip()
                        for key, value in labels.items()
                    )
                ):
                    raise conflict(f"topic model {topic_name!r} labels")
                requested = {
                    "membership_artifact_id": self.project.get_artifact(
                        specification["membership"]
                    ).artifact_id,
                    "dominant_artifact_id": self.project.get_artifact(
                        specification["dominant"]
                    ).artifact_id,
                    "description_artifact_id": (
                        self.project.get_artifact(specification["description"]).artifact_id
                        if specification.get("description") is not None else None
                    ),
                    "topic_labels": {
                        key: value.strip() for key, value in (labels or {}).items()
                    },
                }
                if not any(
                    row.get("name") == topic_name
                    and all(row.get(key) == value for key, value in requested.items())
                    for row in records
                ):
                    raise conflict(f"topic model {topic_name!r}")
        return handle

    def create_focus(
        self,
        name: str,
        *,
        documents: BaseArtifact | str,
        text_field: str,
        codes: Mapping[str, str] | Sequence[Mapping[str, str]],
        text_source: BaseArtifact | str | None = None,
        metadata_fields: Sequence[str] | None = None,
        allow_unsure: bool = False,
        overwrite: bool = False,
    ) -> LinkedGeCoWorkspace:
        """Create a geometry-free local GeCo workspace for multi-code audit coding.

        ``documents`` defines the exact fixed audit universe and canonical order.
        ``text_source`` may point to a larger same-key artifact (for example the full
        eligible corpus) when the audit artifact itself contains only sampled keys.
        """
        workspace_name = _validate_workspace_name(name)
        text_field = _validate_field_name(text_field, kind="text_field")
        metadata = _normalize_metadata_fields(metadata_fields)
        documents_artifact = self.project.get_artifact(documents)
        source_artifact = (
            documents_artifact
            if text_source is None
            else self.project.get_artifact(text_source)
        )
        if not documents_artifact.primary_key or not documents_artifact.n_rows:
            raise GeCoIntegrationError(
                "Focus coder documents must contain at least one row and a primary key."
            )
        if source_artifact.primary_key != documents_artifact.primary_key:
            raise GeCoIntegrationError(
                "Focus coder text_source must use the same primary key as documents."
            )
        code_specs = _normalize_focus_codes(codes)
        manifest_path = self._manifest_path(workspace_name)
        workspace_path = self._workspace_path(workspace_name)
        if manifest_path.exists() or workspace_path.exists():
            if not overwrite:
                raise GeCoIntegrationError(
                    f"Linked GeCo workspace {workspace_name!r} already exists. "
                    "Use project.geco.open(name) or create_focus(..., overwrite=True)."
                )
            existing = self._handles.pop(workspace_name, None)
            if existing is not None:
                existing.close()
            manifest_path.unlink(missing_ok=True)
            if workspace_path.exists():
                shutil.rmtree(workspace_path)

        document_frame = self._focus_document_frame(
            documents_artifact,
            source_artifact,
            text_field=text_field,
            metadata_fields=metadata,
        )
        GeometricCoder = _load_geometric_coder()
        coder = None
        try:
            coder = GeometricCoder.create(
                project_dir=workspace_path,
                data=document_frame,
                keys=list(documents_artifact.primary_key),
                text=text_field,
                metadata=list(metadata),
                geometries=None,
                overwrite=False,
            )
            persisted_codes: list[dict[str, Any]] = []
            for spec in code_specs:
                code_id = int(coder.create_code(spec["name"], spec["description"]))
                persisted_codes.append({**spec, "code_id": code_id})

            # GeCo 0.8.15+ has a first-class finite Focus Coding protocol. Configure
            # the exact ordered audit universe once at creation time. Stable TeAL
            # primary keys are the cross-system identity; GeCo-local unit IDs are
            # never persisted as TeAL identity.
            focus_session_id: int | None = None
            configure_focus = getattr(coder, "configure_focus", None)
            if callable(configure_focus):
                ordered_user_keys = document_frame.loc[
                    :, list(documents_artifact.primary_key)
                ].to_dict(orient="records")
                focus_session_id = int(
                    configure_focus(
                        codes=[int(row["code_id"]) for row in persisted_codes],
                        allow_unsure=bool(allow_unsure),
                        user_keys=ordered_user_keys,
                        title=workspace_name,
                    )
                )
            else:
                # Compatibility with GeCo 0.8.14, which temporarily integrated
                # audit coding into the ordinary UI rather than exposing
                # configure_focus(...). Prime that UI as before.
                sessions = getattr(coder, "sessions", None)
                patch_session_state = getattr(coder, "patch_session_state", None)
                if callable(sessions) and callable(patch_session_state):
                    session_rows = list(sessions())
                    if session_rows:
                        patch_session_state(
                            int(session_rows[0]["session_id"]),
                            {
                                "workspace": "explore",
                                "explore_code_palette": [
                                    int(row["code_id"]) for row in persisted_codes
                                ],
                                "navigation_new_only": True,
                            },
                        )
            manifest: dict[str, Any] = {
                "schema_version": _LINK_SCHEMA_VERSION,
                "name": workspace_name,
                "mode": "focus_coder",
                "workspace_path": str(workspace_path.relative_to(self.root)),
                "documents_artifact_id": documents_artifact.artifact_id,
                "text_source_artifact_id": source_artifact.artifact_id,
                "text_field": text_field,
                "metadata_fields": list(metadata),
                "codes": persisted_codes,
                "allow_unsure": bool(allow_unsure),
                "focus_session_id": focus_session_id,
                "created_with_geco_version": _installed_geco_version(),
                "created_at": utc_now_iso(),
            }
            self._write_manifest(manifest)
            handle = LinkedGeCoWorkspace(self, manifest, coder, None)
            self._handles[workspace_name] = handle
            self.project.storage.touch_manifest()
            return handle
        except Exception:
            if coder is not None:
                close = getattr(coder, "close", None)
                if callable(close):
                    with suppress(Exception):
                        close()
            manifest_path.unlink(missing_ok=True)
            if workspace_path.exists():
                shutil.rmtree(workspace_path, ignore_errors=True)
            raise

    def launch(
        self,
        name: str,
        *,
        environment: str | None = None,
        device: str | None = None,
        host: str = "127.0.0.1",
        port: int | None = None,
        warmup: bool = True,
        debug: bool = False,
    ) -> Any:
        """Launch a persisted exploratory workspace in the selected interpreter.

        Unlike open(name), selecting another interpreter does not import GeCo
        into this notebook process. Environment and device are independent.
        """
        return self._launch_linked(
            name, environment=environment, focus=False, device=device,
            host=host, port=port, warmup=warmup, debug=debug,
        )

    def launch_focus(
        self,
        name: str,
        *,
        environment: str | None = None,
        host: str = "127.0.0.1",
        port: int | None = None,
        debug: bool = False,
    ) -> Any:
        """Launch a persisted geometry-free finite Focus Coding task."""
        return self._launch_linked(
            name, environment=environment, focus=True, device=None,
            host=host, port=port, warmup=False, debug=debug,
        )

    def _launch_linked(
        self, name: str, *, environment: str | None, focus: bool,
        device: str | None, host: str, port: int | None, warmup: bool,
        debug: bool, native_args: tuple[Any, ...] = (),
        native_kwargs: Mapping[str, Any] | None = None,
        native_passthrough: bool = False,
    ) -> Any:
        workspace_name = _validate_workspace_name(name)
        manifest = self._read_manifest(workspace_name)
        self._workspace_path_from_manifest(manifest)
        is_focus = manifest.get("mode", "explore") == "focus_coder"
        if focus != is_focus:
            expected = "launch_focus" if is_focus else "launch"
            raise GeCoIntegrationError(
                f"Workspace {workspace_name!r} requires project.geco.{expected}(...)."
            )
        selected = self.project.environments.resolve(environment)
        from text_analysis_lab.integrations.geco_process import assert_port_available

        assert_port_available(host, port)
        if self.project.environments.is_current_interpreter(selected):
            linked = self.open(workspace_name)
            if native_passthrough:
                native = linked._launch_focus_native if focus else linked._launch_native
                server = native(*native_args, **dict(native_kwargs or {}))
            elif focus:
                options = {
                    "host": host, "port": port, "debug": debug,
                    "use_reloader": False, **dict(native_kwargs or {}),
                }
                server = linked._launch_focus_native(*native_args, **options)
            else:
                options = {
                    "host": host, "port": port, "warmup": warmup,
                    "device": device, "debug": debug, "use_reloader": False,
                    **dict(native_kwargs or {}),
                }
                server = linked._launch_native(*native_args, **options)
        else:
            allowed = {"host", "port", "debug", "use_reloader"}
            if not focus:
                allowed.update({"warmup", "device"})
            unsupported = {
                key: value for key, value in dict(native_kwargs or {}).items()
                if key not in allowed
                or (key == "use_reloader" and value is not False)
            }
            if native_args or unsupported:
                raise GeCoIntegrationError(
                    "Cross-interpreter GeCo launch cannot forward native positional "
                    f"arguments or options {sorted(unsupported)!r}; use the current "
                    "interpreter for custom native launcher options."
                )
            from text_analysis_lab.integrations.geco_process import launch

            server = launch(
                self.project, workspace_name, environment=selected,
                focus=focus, device=device, host=host, port=port,
                warmup=warmup, debug=debug,
            )
        self._servers.append(server)
        return server

    def open(self, name: str, *, defer_native: bool = False) -> LinkedGeCoWorkspace:
        """Reopen a workspace; defer native access when launching a selected child.

        Ordinary open retains native GeCo schema migration behavior. Pass
        defer_native=True to obtain a linked handle without opening or migrating
        its GeCo database in the parent. Direct coder access remains native.
        """
        if type(defer_native) is not bool:
            raise TypeError("defer_native must be a bool.")
        workspace_name = _validate_workspace_name(name)
        cached = self._handles.get(workspace_name)
        if cached is not None and not cached._closed:
            if not defer_native:
                _ = cached.coder
            return cached
        manifest = self._read_manifest(workspace_name)
        self.project.get_artifact(str(manifest["documents_artifact_id"]))
        if str(manifest.get("mode", "explore")) == "explore":
            self.project.get_artifact(str(manifest["text_artifact_id"]))
            self.project.get_artifact(str(manifest["display_text_artifact_id"]))
        mode = str(manifest.get("mode", "explore"))
        provider = TeALGeCoProvider(self.project) if mode == "explore" else None
        coder = None if defer_native else self._open_native_coder(manifest, provider)
        handle = LinkedGeCoWorkspace(self, manifest, coder, provider)
        self._handles[workspace_name] = handle
        return handle

    def _open_native_coder(
        self, manifest: Mapping[str, Any], provider: TeALGeCoProvider | None,
    ) -> Any:
        GeometricCoder = _load_geometric_coder()
        if provider is None:
            return GeometricCoder.open(self._workspace_path_from_manifest(manifest))
        return GeometricCoder.open(
            self._workspace_path_from_manifest(manifest), external_provider=provider
        )

    def list(self) -> list[dict[str, Any]]:
        """List persisted linked-workspace manifests without importing GeCo."""
        rows: list[dict[str, Any]] = []
        for path in sorted(self.links_dir.glob("*.json")):
            try:
                manifest = _read_json(path)
            except Exception as exc:
                raise GeCoIntegrationError(
                    f"Could not read linked GeCo manifest {path}."
                ) from exc
            name = _validate_workspace_name(str(manifest.get("name", path.stem)))
            manifest = self._read_manifest(name)
            rows.append(
                {
                    "name": manifest["name"],
                    "mode": manifest.get("mode", "explore"),
                    "documents_artifact_id": manifest["documents_artifact_id"],
                    "text_artifact_id": manifest.get(
                        "text_artifact_id"
                    ),
                    "display_text_artifact_id": manifest.get(
                        "display_text_artifact_id"
                    ),
                    "codes": [dict(row) for row in manifest.get("codes", [])],
                    "allow_unsure": manifest.get("allow_unsure"),
                    "text_field": manifest.get("text_field"),
                    "metadata_fields": list(manifest.get("metadata_fields", [])),
                    "workspace_path": str(self._workspace_path_from_manifest(manifest)),
                    "created_with_geco_version": manifest.get(
                        "created_with_geco_version"
                    ),
                    "created_at": manifest.get("created_at"),
                }
            )
        return rows

    def close(self) -> None:
        for server in self._servers:
            with suppress(Exception):
                server.close()
        self._servers.clear()
        for handle in list(self._handles.values()):
            with suppress(Exception):
                handle.close()
        self._handles.clear()

    def _forget_handle(self, name: str, handle: LinkedGeCoWorkspace) -> None:
        if self._handles.get(name) is handle:
            self._handles.pop(name, None)

    def _focus_document_frame(
        self,
        documents: BaseArtifact,
        source: BaseArtifact,
        *,
        text_field: str,
        metadata_fields: Sequence[str],
    ) -> pd.DataFrame:
        """Resolve source text/metadata onto a fixed target key universe in target order."""
        key_columns = list(documents.primary_key)
        overlap = sorted(set(metadata_fields).intersection([*key_columns, text_field]))
        if text_field in key_columns or overlap:
            raise GeCoIntegrationError(
                "Focus coder text/metadata fields may not collide with primary-key columns."
            )
        target = documents.query(
            key_columns=True,
            data_columns=False,
            metadata_columns=False,
            order_by="_position",
            include_position=True,
            form="table",
        ).sort_values("_position", kind="stable")
        target = target.loc[:, [*key_columns, "_position"]].rename(
            columns={"_position": "_focus_position"}
        )
        try:
            source_frame = source.query(
                key_columns=True,
                data_columns=[text_field],
                metadata_columns=list(metadata_fields) if metadata_fields else False,
                metadata_mode="full" if metadata_fields else "none",
                order_by="_position",
                include_position=False,
                form="table",
            )
        except Exception as exc:
            raise GeCoIntegrationError(
                f"Could not resolve focus text_field={text_field!r} and requested metadata "
                f"from source artifact {source.artifact_id!r}."
            ) from exc
        expected = [*key_columns, text_field, *metadata_fields]
        missing = [column for column in expected if column not in source_frame.columns]
        if missing:
            raise GeCoIntegrationError(
                f"Focus coder source is missing requested column(s) {missing!r}."
            )
        if source_frame.duplicated(subset=key_columns).any():
            raise GeCoIntegrationError(
                "Focus coder text_source contains duplicate stable keys."
            )
        merged = target.merge(
            source_frame.loc[:, expected],
            on=key_columns,
            how="left",
            validate="one_to_one",
        ).sort_values("_focus_position", kind="stable")
        if merged[text_field].isna().any():
            missing_keys = int(merged[text_field].isna().sum())
            raise GeCoIntegrationError(
                f"Focus coder text_source does not cover {missing_keys} document key(s)."
            )
        merged[text_field] = merged[text_field].astype(str)
        return (
            merged.drop(columns=["_focus_position"])
            .loc[:, expected]
            .reset_index(drop=True)
        )

    def _source_document_frame(
        self,
        documents: BaseArtifact,
        source: BaseArtifact,
        *,
        text_field: str,
        display_text_field: str,
        metadata_fields: Sequence[str],
    ) -> pd.DataFrame:
        """Resolve display text onto the fixed GeCo document/metadata universe."""
        key_columns = list(documents.primary_key)
        overlap = sorted(set(metadata_fields).intersection([*key_columns, text_field]))
        if text_field in key_columns or overlap:
            raise GeCoIntegrationError(
                "GeCo display text/metadata fields may not collide with primary-key columns."
            )
        try:
            target = documents.query(
                key_columns=True,
                data_columns=False,
                metadata_columns=list(metadata_fields) if metadata_fields else False,
                metadata_mode="full" if metadata_fields else "none",
                order_by="_position",
                include_position=True,
                form="table",
            ).sort_values("_position", kind="stable")
        except Exception as exc:
            raise GeCoIntegrationError(
                f"Could not resolve requested metadata from documents artifact "
                f"{documents.artifact_id!r}."
            ) from exc
        expected_document_columns = [*key_columns, *metadata_fields, "_position"]
        missing_document_columns = [
            column for column in expected_document_columns if column not in target.columns
        ]
        if missing_document_columns:
            raise GeCoIntegrationError(
                "GeCo documents source is missing requested metadata column(s) "
                f"{missing_document_columns!r}."
            )
        target = target.loc[:, expected_document_columns].rename(
            columns={"_position": "_geco_position"}
        )
        try:
            source_frame = source.query(
                key_columns=True,
                data_columns=[display_text_field],
                metadata_columns=False,
                metadata_mode="none",
                order_by="_position",
                include_position=False,
                form="table",
            )
        except Exception as exc:
            raise GeCoIntegrationError(
                f"Could not resolve text_field={display_text_field!r} from display_text "
                f"artifact {source.artifact_id!r}."
            ) from exc
        expected_source_columns = [*key_columns, display_text_field]
        missing_source_columns = [
            column for column in expected_source_columns if column not in source_frame.columns
        ]
        if missing_source_columns:
            raise GeCoIntegrationError(
                "GeCo display_text source is missing requested column(s) "
                f"{missing_source_columns!r}."
            )
        if source_frame.duplicated(subset=key_columns).any():
            raise GeCoIntegrationError(
                "GeCo display_text source contains duplicate stable keys."
            )
        display_source = source_frame.loc[:, expected_source_columns].rename(
            columns={display_text_field: text_field}
        )
        merged = target.merge(
            display_source,
            on=key_columns,
            how="left",
            validate="one_to_one",
        ).sort_values("_geco_position", kind="stable")
        if merged[text_field].isna().any():
            missing_keys = int(merged[text_field].isna().sum())
            raise GeCoIntegrationError(
                f"GeCo display_text does not cover {missing_keys} document key(s)."
            )
        merged[text_field] = merged[text_field].astype(str)
        expected = [*key_columns, text_field, *metadata_fields]
        return (
            merged.drop(columns=["_geco_position"])
            .loc[:, expected]
            .reset_index(drop=True)
        )

    def _document_frame(
        self,
        documents: BaseArtifact,
        *,
        text_field: str,
        metadata_fields: Sequence[str],
    ) -> pd.DataFrame:
        key_columns = list(documents.primary_key)
        if text_field in key_columns:
            raise GeCoIntegrationError(
                "text_field cannot also be a primary-key column."
            )
        overlap = sorted(set(metadata_fields).intersection([*key_columns, text_field]))
        if overlap:
            raise GeCoIntegrationError(
                f"metadata_fields overlap TeAL key/text columns: {overlap!r}."
            )
        try:
            frame = documents.query(
                key_columns=True,
                data_columns=[text_field],
                metadata_columns=list(metadata_fields) if metadata_fields else False,
                metadata_mode="full" if metadata_fields else "none",
                order_by="_position",
                include_position=True,
                form="table",
            )
        except Exception as exc:
            raise GeCoIntegrationError(
                f"Could not resolve text_field={text_field!r} and requested metadata from "
                f"documents artifact {documents.artifact_id!r}."
            ) from exc
        if "_position" not in frame.columns:
            raise GeCoIntegrationError(
                "TeAL document query did not expose canonical _position."
            )
        frame = frame.sort_values("_position", kind="stable").drop(
            columns=["_position"]
        )
        expected = [*key_columns, text_field, *metadata_fields]
        missing = [column for column in expected if column not in frame.columns]
        if missing:
            raise GeCoIntegrationError(
                f"Resolved GeCo document frame is missing requested column(s) {missing!r}; "
                "avoid key/data/metadata name collisions for linked workspaces."
            )
        frame = frame.loc[:, expected].reset_index(drop=True)
        if frame[text_field].isna().any():
            raise GeCoIntegrationError("GeCo text_field contains null values.")
        frame[text_field] = frame[text_field].astype(str)
        if frame.duplicated(subset=key_columns).any():
            raise GeCoIntegrationError(
                "GeCo documents frame contains duplicate stable keys."
            )
        return frame

    def _document_keys(self, documents: BaseArtifact) -> list[dict[str, Any]]:
        frame = documents.query(
            key_columns=True,
            data_columns=False,
            metadata_columns=False,
            order_by="_position",
            include_position=True,
            form="table",
        )
        frame = frame.sort_values("_position", kind="stable")
        return _key_records(frame, documents.primary_key)

    def _validate_numerical_resource(
        self,
        ref: BaseArtifact | str,
        documents: BaseArtifact,
        *,
        purpose: str,
    ) -> BaseArtifact:
        artifact = self.project.get_artifact(ref)
        if artifact.artifact_type not in _MATRIX_TYPES:
            raise GeCoIntegrationError(
                f"Linked GeCo {purpose} must be a dense_matrix or sparse_matrix TeAL "
                f"artifact; got {artifact.artifact_type.value!r}."
            )
        if artifact.primary_key != documents.primary_key:
            raise GeCoIntegrationError(
                f"Linked GeCo {purpose} primary key {artifact.primary_key!r} does not "
                f"match documents primary key {documents.primary_key!r}."
            )
        return artifact

    def _manifest_path(self, name: str) -> Path:
        return self.links_dir / f"{name}.json"

    def _workspace_path(self, name: str) -> Path:
        return self.workspaces_dir / f"{name}.geco"

    def _workspace_path_from_manifest(self, manifest: Mapping[str, Any]) -> Path:
        relative = Path(str(manifest["workspace_path"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise GeCoIntegrationError(
                "Linked GeCo manifest has an unsafe workspace path."
            )
        path = (self.root / relative).resolve()
        root = self.root.resolve()
        if path != root and root not in path.parents:
            raise GeCoIntegrationError(
                "Linked GeCo manifest workspace escapes .teal/geco."
            )
        return path

    def _read_manifest(self, name: str) -> dict[str, Any]:
        path = self._manifest_path(name)
        if not path.exists():
            raise GeCoIntegrationError(
                f"No linked GeCo workspace named {name!r} exists."
            )
        manifest = _read_json(path)
        if int(manifest.get("schema_version", -1)) != _LINK_SCHEMA_VERSION:
            raise GeCoIntegrationError(
                "Incompatible pre-1.0 linked GeCo descriptor schema "
                f"{manifest.get('schema_version')!r}; this TeAL build supports only "
                f"schema {_LINK_SCHEMA_VERSION}. Recreate the linked workspace."
            )
        if manifest.get("name") != name:
            raise GeCoIntegrationError(
                f"Linked GeCo manifest name mismatch: expected {name!r}, "
                f"got {manifest.get('name')!r}."
            )
        return manifest

    def _write_manifest(self, manifest: Mapping[str, Any]) -> None:
        name = _validate_workspace_name(str(manifest["name"]))
        path = self._manifest_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".json.tmp")
        temp.write_text(
            json.dumps(dict(manifest), indent=2, sort_keys=True), encoding="utf-8"
        )
        temp.replace(path)


def _normalize_predictor_ref(record: Any) -> GeCoPredictorRef:
    if isinstance(record, GeCoPredictorRef):
        return record
    if isinstance(record, Mapping):
        row = dict(record)
        kind = row.get("kind")
        predictor_id = row.get("id", row.get("predictor_id"))
        code_id = row.get("code_id")
        name = row.get("name")
    else:
        kind = getattr(record, "kind", None)
        predictor_id = getattr(record, "id", getattr(record, "predictor_id", None))
        code_id = getattr(record, "code_id", None)
        name = getattr(record, "name", None)
    if not isinstance(kind, str) or not kind.strip():
        raise GeCoIntegrationError(
            "GeCo predictor registry row is missing a non-empty kind."
        )
    if predictor_id is None:
        raise GeCoIntegrationError("GeCo predictor registry row is missing an id.")
    if not isinstance(name, str) or not name.strip():
        raise GeCoIntegrationError(
            "GeCo predictor registry row is missing a non-empty name."
        )
    return GeCoPredictorRef(
        kind=kind.strip(),
        id=int(predictor_id),
        code_id=(None if code_id is None else int(code_id)),
        name=name.strip(),
    )


def _resolve_native_predictor_ref(coder: Any, ref: GeCoPredictorRef) -> Any:
    """Resolve a bridge ref back to GeCo's exact native predictor-reference object."""
    method = getattr(coder, "predictors", None)
    if not callable(method):
        raise GeCoIntegrationError(
            "Installed GeCo exposes export_predictor(...) but not predictors()."
        )
    matches: list[Any] = []
    for native_ref in method():
        normalized = _normalize_predictor_ref(native_ref)
        if (
            normalized.kind == ref.kind
            and int(normalized.id) == int(ref.id)
            and normalized.code_id == ref.code_id
            and normalized.name == ref.name
        ):
            matches.append(native_ref)
    if len(matches) != 1:
        raise GeCoIntegrationError(
            "The selected GeCo predictor reference is no longer uniquely current. "
            "Refresh linked.predictors() and select the predictor again."
        )
    return matches[0]


def _legacy_classifier_status(coder: Any, spec: Mapping[str, Any]) -> str | None:
    method = getattr(coder, "classifier_status", None)
    if not callable(method):
        return None
    try:
        result = method(
            code_id=int(spec["code_id"]),
            classifier_spec_ids=[int(spec["classifier_spec_id"])],
        )
    except Exception:  # noqa: BLE001 - optional legacy GeCo compatibility probe
        return None
    if not isinstance(result, Mapping):
        return None
    rows = result.get("classifiers")
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)) or not rows:
        return None
    row = rows[0]
    if not isinstance(row, Mapping):
        return None
    value = row.get("status")
    return None if value is None else str(value)


def _geco_predictor_from_export(frozen: Any) -> GeCoPredictor:
    """Convert GeCo's neutral frozen-export contract into TeAL state.

    Contract version 1 intentionally uses ordinary attributes/mapping fields so
    GeCo does not import TeAL. Fitted estimators remain live Python objects only
    during this handoff; TeAL serializes them as its own operator assets.
    """
    format_version = int(_export_value(frozen, "format_version", 1))
    if format_version != 1:
        raise GeCoIntegrationError(
            f"Unsupported GeCo frozen predictor format_version={format_version}; expected 1."
        )

    # The current frozen-predictor contract names the ordered unique source tuple
    # ``sources``. Accept the earlier proposal-era ``source_specs`` spelling only
    # as a compatibility read.
    raw_sources = _export_value(
        frozen, "sources", _export_value(frozen, "source_specs", None)
    )
    raw_members = _export_value(frozen, "members", None)
    if not isinstance(raw_sources, Sequence) or isinstance(raw_sources, (str, bytes)):
        raise GeCoIntegrationError(
            "GeCo frozen predictor export must provide source_specs."
        )
    if not isinstance(raw_members, Sequence) or isinstance(raw_members, (str, bytes)):
        raise GeCoIntegrationError("GeCo frozen predictor export must provide members.")

    source_specs = [_plain_mapping(item, name="source spec") for item in raw_sources]
    member_models: list[Any] = []
    member_specs: list[dict[str, Any]] = []
    for index, raw_member in enumerate(raw_members):
        member = _object_mapping(raw_member)
        estimator = member.pop("estimator", member.pop("model", None))
        if estimator is None:
            estimator = getattr(
                raw_member, "estimator", getattr(raw_member, "model", None)
            )
        if estimator is None:
            raise GeCoIntegrationError(
                f"GeCo frozen predictor member {index} is missing its fitted estimator."
            )
        if "source_index" not in member:
            source_index = getattr(raw_member, "source_index", None)
            if source_index is None:
                raise GeCoIntegrationError(
                    f"GeCo frozen predictor member {index} is missing source_index."
                )
            member["source_index"] = source_index
        if "positive_class" not in member:
            member["positive_class"] = getattr(raw_member, "positive_class", 1)
        member_models.append(estimator)
        member_specs.append(member)

    aggregation_raw = _export_value(frozen, "aggregation", None)
    if aggregation_raw is None:
        aggregation = "single"
    elif isinstance(aggregation_raw, Mapping):
        aggregation = aggregation_raw.get("kind", "single")
    else:
        aggregation = aggregation_raw

    stacker = _export_value(frozen, "stacker", None)
    # The current contract exposes one positive_class for the frozen predictor/stacker.
    stacker_positive_class = _export_value(frozen, "stacker_positive_class", None)
    if stacker_positive_class is None:
        stacker_positive_class = _export_value(frozen, "positive_class", 1)
    threshold = float(_export_value(frozen, "threshold", 0.5))
    output_fields = _export_value(
        frozen, "output_fields", ("prediction", "probability")
    )
    if not isinstance(output_fields, Sequence) or isinstance(
        output_fields, (str, bytes)
    ):
        raise GeCoIntegrationError(
            "GeCo frozen predictor output_fields must be a sequence."
        )
    output_semantics = {
        "kind": "binary_classification",
        "output_fields": [str(value) for value in output_fields],
    }
    provenance = _export_value(frozen, "provenance", {})
    stale_at_export = bool(_export_value(frozen, "stale_at_export", False))

    if not isinstance(output_semantics, Mapping):
        raise GeCoIntegrationError(
            "GeCo frozen predictor output_semantics must be a mapping."
        )
    if not isinstance(provenance, Mapping):
        raise GeCoIntegrationError(
            "GeCo frozen predictor provenance must be a mapping."
        )

    return GeCoPredictor(
        member_models,
        source_specs=source_specs,
        member_specs=member_specs,
        aggregation=aggregation,
        aggregation_kind=_export_value(frozen, "aggregation_kind", None),
        stacker=stacker,
        stacker_positive_class=stacker_positive_class,
        threshold=threshold,
        output_semantics=dict(output_semantics),
        provenance=dict(provenance),
        stale_at_export=stale_at_export,
        format_version=format_version,
    )


def _export_value(obj: Any, name: str, default: Any) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _object_mapping(obj: Any) -> dict[str, Any]:
    if isinstance(obj, Mapping):
        return dict(obj)
    fields = getattr(obj, "__dict__", None)
    if isinstance(fields, Mapping):
        return dict(fields)
    names = (
        # FrozenPredictorMember fields (estimator intentionally excluded).
        "classifier_spec_id",
        "classifier_fit_id",
        "classifier_name",
        "fit_classifier_name",
        "source_index",
        "algorithm",
        "hyperparameters",
        "score_kind",
        "positive_class",
        # PredictorSourceSpec fields.
        "geometry_id",
        "geometry_name",
        "n_features",
        "storage_kind",
        "external_ref",
        # Proposal/legacy compatibility fields.
        "member_id",
        "name",
        "original_external_ref",
    )
    return {name: getattr(obj, name) for name in names if hasattr(obj, name)}


def _plain_mapping(obj: Any, *, name: str) -> dict[str, Any]:
    value = _object_mapping(obj)
    if not value:
        raise GeCoIntegrationError(
            f"GeCo frozen predictor {name} must be mapping-like."
        )
    return value


def _normalize_focus_codes(
    codes: Mapping[str, str] | Sequence[Mapping[str, str]],
) -> list[dict[str, str]]:
    """Normalize ordered focus-code names/descriptions without inventing labels."""
    if isinstance(codes, Mapping):
        rows = [
            {"name": str(name), "description": str(description)}
            for name, description in codes.items()
        ]
    else:
        rows = []
        for raw in codes:
            if not isinstance(raw, Mapping) or "name" not in raw:
                raise GeCoIntegrationError(
                    "Each focus code must provide at least a name and optional description."
                )
            rows.append(
                {
                    "name": str(raw["name"]),
                    "description": str(
                        raw.get("description", raw.get("definition", ""))
                    ),
                }
            )
    if not rows:
        raise GeCoIntegrationError("Focus coder requires at least one code.")
    seen: set[str] = set()
    for row in rows:
        name = row["name"].strip()
        if not name:
            raise GeCoIntegrationError("Focus code names may not be empty.")
        if name in seen:
            raise GeCoIntegrationError(f"Duplicate focus code name {name!r}.")
        seen.add(name)
        row["name"] = name
        row["description"] = row["description"].strip()
    return rows


def _load_geometric_coder() -> Any:
    try:
        import geometric_coder
    except ImportError as exc:
        raise GeCoIntegrationError(
            "TeAL's linked-GeCo integration requires a current pre-1.0 GeCo build "
            "with the external-resource capability contract. Install the "
            "`geometric-coder` package from zacthinks/GeCo in the environment that "
            "runs the linked workspace."
        ) from exc
    coder = getattr(geometric_coder, "GeometricCoder", None)
    if coder is None:
        raise GeCoIntegrationError(
            "Installed geometric_coder package does not expose GeometricCoder."
        )
    register = getattr(coder, "register_external_geometry", None)
    if not callable(register):
        raise GeCoIntegrationError(
            "Installed GeCo does not expose register_external_geometry(...)."
        )
    try:
        parameters = inspect.signature(register).parameters
    except (TypeError, ValueError):
        parameters = {}
    if "supports_text_transform" not in parameters:
        version = str(getattr(geometric_coder, "__version__", "")) or "unknown"
        raise GeCoIntegrationError(
            "Installed GeCo does not implement TeAL's current pre-1.0 integration "
            "contract: register_external_geometry(...) must accept the persisted "
            f"supports_text_transform capability (installed version {version!r}). "
            "Older development-era GeCo workspaces/builds are not backward compatible; "
            "update GeCo and recreate the linked workspace."
        )
    return coder


def _installed_geco_version() -> str | None:
    try:
        import geometric_coder
    except ImportError:
        return None
    value = getattr(geometric_coder, "__version__", None)
    return str(value) if value is not None else None


def _matrix_is_finite(values: Any) -> bool:
    if sparse.issparse(values):
        return bool(np.isfinite(values.data).all())
    try:
        return bool(np.isfinite(np.asarray(values, dtype="float64")).all())
    except (TypeError, ValueError):
        return False


def _artifact_id_from_external_ref(external_ref: Any) -> str:
    if not isinstance(external_ref, Mapping):
        raise GeCoIntegrationError(
            "TeAL-backed GeCo external_ref must be a JSON-like mapping containing artifact_id."
        )
    artifact_id = external_ref.get("artifact_id")
    if not isinstance(artifact_id, str) or not artifact_id:
        raise GeCoIntegrationError(
            "TeAL-backed GeCo external_ref must contain a non-empty string artifact_id."
        )
    return artifact_id


def _text_artifact_id_from_external_ref(external_ref: Any) -> str:
    if not isinstance(external_ref, Mapping):
        raise GeCoIntegrationError(
            "TeAL-backed GeCo external_ref must be a mapping."
        )
    artifact_id = external_ref.get("text_artifact_id")
    if not isinstance(artifact_id, str) or not artifact_id:
        raise GeCoIntegrationError(
            "TeAL-backed GeCo geometry ref is missing text_artifact_id. "
            "Recreate the linked workspace with the current text/display-text contract."
        )
    return artifact_id


def _external_ref(
    artifact: BaseArtifact,
    *,
    text: BaseArtifact | None = None,
) -> dict[str, str]:
    ref = {"artifact_id": artifact.artifact_id}
    if text is not None:
        ref["text_artifact_id"] = text.artifact_id
    return ref


def _normalize_ordered_keys(
    ordered_user_keys: Sequence[Mapping[str, Any]],
    primary_key: Sequence[str],
) -> list[dict[str, Any]]:
    keys: list[dict[str, Any]] = []
    expected = list(primary_key)
    for index, raw in enumerate(ordered_user_keys):
        if not isinstance(raw, Mapping):
            raise GeCoIntegrationError(
                f"GeCo ordered_user_keys[{index}] is not a mapping."
            )
        missing = [column for column in expected if column not in raw]
        if missing:
            raise GeCoIntegrationError(
                f"GeCo ordered_user_keys[{index}] is missing TeAL primary-key "
                f"column(s) {missing!r}."
            )
        record: dict[str, Any] = {}
        for column in expected:
            value = raw[column]
            if isinstance(value, np.generic):
                value = value.item()
            record[column] = value
        keys.append(record)
    return keys


def _key_records(
    frame: pd.DataFrame, primary_key: Sequence[str]
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for values in frame.loc[:, list(primary_key)].itertuples(index=False, name=None):
        record: dict[str, Any] = {}
        for column, value in zip(primary_key, values, strict=True):
            if isinstance(value, np.generic):
                value = value.item()
            record[str(column)] = value
        records.append(record)
    return records


def _validate_matrix_rows(values: Any, *, expected_rows: int, purpose: str) -> None:
    shape = getattr(values, "shape", None)
    if not isinstance(shape, tuple) or len(shape) != 2:
        raise GeCoIntegrationError(
            f"Linked GeCo {purpose} provider result must be a 2D matrix; got shape={shape!r}."
        )
    if int(shape[0]) != int(expected_rows):
        raise GeCoIntegrationError(
            f"Linked GeCo {purpose} provider result has {shape[0]} rows; expected "
            f"{expected_rows} document rows."
        )


def _validate_workspace_name(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("Linked GeCo workspace name must be a string.")
    name = value.strip()
    if not _WORKSPACE_NAME_RE.fullmatch(name):
        raise ValueError(
            "Linked GeCo workspace name must start with an alphanumeric character "
            "and contain only letters, numbers, '.', '_', or '-'."
        )
    return name


def _validate_resource_name(value: str, *, kind: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Linked GeCo {kind} name must be a non-empty string.")
    return value.strip()


def _validate_field_name(value: str, *, kind: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{kind} must be a non-empty string.")
    return value.strip()


def _normalize_metadata_fields(value: Sequence[str] | None) -> tuple[str, ...]:
    if value is None:
        return ()
    fields = tuple(str(field).strip() for field in value)
    if any(not field for field in fields):
        raise ValueError("metadata_fields cannot contain empty names.")
    if len(set(fields)) != len(fields):
        raise ValueError("metadata_fields cannot contain duplicates.")
    return fields


def _default_resource_name(artifact: BaseArtifact) -> str:
    aliases = artifact.aliases
    if aliases:
        return str(aliases[0])
    return artifact.label


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise GeCoIntegrationError(f"Expected JSON object in {path}.")
    return value
