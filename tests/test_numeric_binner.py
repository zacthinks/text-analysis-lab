"""Fixed numeric cuts, persistence and probability-sampling regressions."""

import numpy as np
import pandas as pd
import pytest

import text_analysis_lab as teal
from text_analysis_lab.core.errors import OperatorError
from text_analysis_lab.core.operator import InputBatch, TranslationRequest
from text_analysis_lab.translators import NumericBinner


def _binner(**kwargs):
    config = dict(field="probability", bins=[0, .2, .4, .6, .8, 1],
                  labels=[1, 2, 3, 4, 5], output_field="stratum", include_lowest=True)
    return NumericBinner(**(config | kwargs))


@pytest.mark.parametrize("right,lowest", [(True, True), (True, False), (False, True), (False, False)])
def test_boundaries_and_missing_match_pandas(right, lowest):
    edges = [0, .2, .4, .6, .8, 1]
    values = pd.Series([
        *edges, np.nextafter(.2, 0), np.nextafter(.2, 1),
        -0.1, 1.1, np.nan, np.inf, -np.inf, None, pd.NA,
    ], dtype="Float64")
    expected = pd.cut(values.to_numpy(dtype=float, na_value=np.nan), edges,
                      labels=[1, 2, 3, 4, 5], right=right, include_lowest=lowest)
    out = _binner(right=right, include_lowest=lowest).translate(values)
    pd.testing.assert_series_equal(
        out["stratum"], pd.Series(pd.array(expected, dtype="Int64"), name="stratum"),
    )
    if right and lowest:
        assert out["stratum"].iloc[:6].tolist() == [1, 1, 2, 3, 4, 5]


@pytest.mark.parametrize("kwargs", [
    {"bins": [0]}, {"bins": [0, .2, .2, 1]}, {"bins": [0, 1, .5]},
    {"bins": [0, np.inf]}, {"bins": [0, np.nan]}, {"bins": "0,1"},
    {"bins": [0, True]}, {"bins": [0, 2**53+1]},
    {"labels": [1, 2]}, {"labels": [1, 1, 2, 3, 4]},
    {"labels": [1, "2", 3, 4, 5]}, {"labels": [1, 2, 3, 4, None]},
    {"labels": [1., 2., 3., 4., np.inf]}, {"labels": [1, 2, 3, 4, 2**63]},
    {"field": ""}, {"output_field": "_position"}, {"right": 1},
])
def test_invalid_configuration(kwargs):
    with pytest.raises((TypeError, ValueError)):
        _binner(**kwargs)


@pytest.mark.parametrize("value", ["0.1", True, 1j, pd.Timestamp("2020-01-01"), 2**53+1])
def test_invalid_input(value):
    with pytest.raises((TypeError, ValueError)):
        _binner().translate(pd.Series([value]))


@pytest.mark.parametrize("labels,dtype", [
    ([1, 2], "Int64"), (["low", "high"], "string"),
    ([True, False], "boolean"), ([.1, .9], "Float64"),
])
def test_stable_nullable_schema_and_json(labels, dtype):
    op = _binner(bins=[0, .5, 1], labels=labels)
    assert op.to_json_state() == NumericBinner.from_json_state(op.to_json_state()).to_json_state()
    for vals in ([None, np.nan], [0, .8], []):
        out = op.translate(pd.Series(vals, dtype=float))
        assert str(out["stratum"].dtype) == dtype
    assert op.execution_capabilities().reusable
    assert not op.requires_fit


def test_batch_worker_checkpoint_and_composite_keys(tmp_path):
    op = _binner()
    frame = pd.DataFrame({"doc_id": [9, 2], "segment": [1, 3], "probability": [.2, 1.]}, index=[6, 4])
    packet = InputBatch(source_label="source", artifact_id="source",
                        primary_key=("doc_id", "segment"), data=frame,
                        batch_index=0, batch_count=1, is_first=True, is_last=True)
    request = TranslationRequest()
    op._input_label = "probability"
    op.save_intermediate_state(tmp_path, operator_id="binner", mode="translate", route="parallel")
    restored = op.load_intermediate_state(tmp_path, operator_id="binner", mode="translate", route="parallel")
    for current in (op, op.make_translate_worker(mode="translate", request=request), restored):
        result = current.translate_batch({"source": packet}, mode="translate", request=request).outputs["output"]
        pd.testing.assert_frame_equal(result["keys"], frame[["doc_id", "segment"]].reset_index(drop=True))
        assert result["data"]["stratum"].tolist() == [1, 5]
        assert list(result["data"]) == ["stratum"]


def _query(artifact):
    return artifact.query(key_columns=True, data_columns=True, metadata_columns=False,
                          metadata_mode="none", form="table")


def test_project_reopen_alias_and_five_stratum_sampling(tmp_path):
    root = tmp_path / "binner"
    project = teal.Project.create(root, name="binner")
    try:
        # Twelve cases per bin, with a deliberately nonmonotonic row key order.
        keys = list(range(59, -1, -1))
        probabilities = np.repeat([.1, .3, .5, .7, .9], 12)
        source = project.register_external(
            pd.DataFrame({"row_id": keys, "probability": probabilities, "unused": "x"}),
            primary_key="row_id", data_fields=["probability", "unused"],
        )
        op = _binner()
        strata = project.translate(op, source, batch_size=7, alias="five_strata")["output"]
        assert strata.primary_key == ["row_id"]
        assert strata.get_data_columns() == ["stratum"]
        assert strata.descriptor["lineage"]["lineage_mode"] == "preserved_key"
        assert strata.descriptor["lineage"]["basis_artifact_ids"] == [source.artifact_id]
        expected = _query(strata)
        assert expected["row_id"].tolist() == keys
        assert expected["stratum"].tolist() == np.repeat([1, 2, 3, 4, 5], 12).tolist()
        assert project.translate(_binner(), source, alias="five_strata")["output"].artifact_id == strata.artifact_id
        result = project.probability_sample(source, n=50, strata=strata, allocation="equal", random_state=42)
        chosen = set(result["sample"].query(key_columns=True, data_columns=False, metadata_columns=False)["row_id"])
        assert len(chosen) == 50
        assert expected.loc[expected.row_id.isin(chosen), "stratum"].value_counts().to_dict() == {i: 10 for i in range(1, 6)}
        assert _query(result["pi"])["pi"].tolist() == pytest.approx([10/12]*50)
        source_id, strata_id, operator_id = source.artifact_id, strata.artifact_id, op.operator_id
    finally:
        project.close()
    reopened = teal.Project.open(root)
    try:
        frozen = reopened.get_operator(operator_id)
        assert frozen.to_json_state() == _binner().to_json_state()
        pd.testing.assert_frame_equal(_query(reopened.get_artifact(strata_id)), expected)
        replay = reopened.translate(frozen, reopened.get_artifact(source_id), batch_size=13,
                                    alias="replayed_strata")["output"]
        pd.testing.assert_frame_equal(_query(replay), expected)
    finally:
        reopened.close()


def test_project_all_null_batch_and_sampling_rejection(tmp_path):
    project = teal.Project.create(tmp_path / "missing", name="missing")
    try:
        source = project.register_external(
            pd.DataFrame({"row_id": [1, 2, 3, 4], "probability": [np.nan, -1, .4, 1.]}),
            primary_key="row_id", data_fields="probability",
        )
        strata = project.translate(_binner(), source, batch_size=2)["output"]
        values = _query(strata)["stratum"]
        assert values.isna().tolist() == [True, True, False, False]
        assert values.iloc[2:].tolist() == [2, 5]
        with pytest.raises(ValueError, match="strata.*null"):
            project.probability_sample(source, n=2, strata=strata, allocation="equal", random_state=42)
        with pytest.raises(OperatorError, match="primary key"):
            project.translate(_binner(output_field="row_id"), source)
    finally:
        project.close()
