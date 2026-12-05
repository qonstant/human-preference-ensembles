"""Synthetic contract tests, not estimates of competition performance."""

import json

import numpy as np
import pandas as pd
import pytest

from baseline.bow import (
    Config, TARGETS, TextFeatures, load_frame, make_splits, parse_turns,
    run, validate_probabilities,
)


def synthetic_frame():
    rows = []
    for i in range(36):
        label = i % 3
        rows.append({"id": i, "prompt": json.dumps([f"Question group {i // 2}"]),
                     "response_a": json.dumps(["useful clear answer" if label == 0 else "uncertain short reply"]),
                     "response_b": json.dumps(["useful clear answer" if label == 1 else "uncertain short reply"]),
                     **{name: int(j == label) for j, name in enumerate(TARGETS)}})
    return pd.DataFrame(rows)


def test_json_parsing():
    assert parse_turns('["hello", null, "world"]') == ["hello", "", "world"]
    for invalid in ('not JSON', '{"x": 1}', '[42]'):
        with pytest.raises(ValueError):
            parse_turns(invalid)


def test_input_validation_and_grouping(tmp_path):
    data = synthetic_frame()
    data.loc[1, "prompt"] = '[" QUESTION   GROUP 0 "]'
    path = tmp_path / "train.csv"
    data.to_csv(path, index=False)
    frame = load_frame(path, True)
    assert frame.group.iloc[0] == frame.group.iloc[1]
    _, splits = make_splits(frame, 3, 42)
    for train, val in splits:
        assert not set(frame.group.iloc[train]) & set(frame.group.iloc[val])
    data.loc[0, TARGETS] = [1, 1, 0]
    data.to_csv(path, index=False)
    with pytest.raises(ValueError, match="one-hot"):
        load_frame(path, True)


@pytest.mark.parametrize("weighting", ["count", "tfidf"])
@pytest.mark.parametrize("pairwise", [False, True])
def test_vocabulary_is_training_only(weighting, pairwise):
    train = pd.DataFrame({"prompt": ["hello world"] * 3,
                          "response_a": ["good answer"] * 3,
                          "response_b": ["bad answer"] * 3})
    val = train.copy()
    val["response_a"] = "validationsecret validationsecret"
    features = TextFeatures(Config(weighting=weighting, pairwise=pairwise)).fit(train)
    x = features.transform(val)
    assert "validationsecret" not in features.response.vocabulary_
    assert x.shape[0] == 3
    assert np.isfinite(x.data).all()


def test_probability_validation():
    validate_probabilities(np.full((2, 3), 1 / 3), 2)
    for invalid in (np.zeros((2, 3)), np.full((2, 3), np.nan), np.ones((2, 2))):
        with pytest.raises(ValueError):
            validate_probabilities(invalid, 2)


def test_end_to_end_oof_and_submission(tmp_path):
    train = synthetic_frame()
    test = train.iloc[:3].drop(columns=TARGETS).copy()
    test["id"] = [101, 102, 103]
    sample = pd.DataFrame({"id": [103, 101, 102], **{c: [1 / 3] * 3 for c in TARGETS}})
    train.to_csv(tmp_path / "train.csv", index=False)
    test.to_csv(tmp_path / "test.csv", index=False)
    sample.to_csv(tmp_path / "sample.csv", index=False)
    output = tmp_path / "run"
    summary = run(tmp_path / "train.csv", output, tmp_path / "test.csv",
                  tmp_path / "sample.csv", folds=3, quick=True)
    assert len(summary["results"]) == 4
    assert np.isfinite([r["oof_log_loss"] for r in summary["results"]]).all()
    oof = pd.read_csv(output / "oof_00.csv")
    assert len(oof) == len(train) and set(oof.fold) == {0, 1, 2}
    assert list(oof.id) == list(train.id)
    submission = pd.read_csv(output / "submission.csv")
    assert list(submission.columns) == ["id", *TARGETS]
    assert list(submission.id) == list(sample.id)
    validate_probabilities(submission[TARGETS].to_numpy(), 3)
    with pytest.raises(FileExistsError):
        run(tmp_path / "train.csv", output, folds=3, quick=True)
