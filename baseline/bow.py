"""Leakage-aware sparse text baselines; no model identities or external data."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize

TARGETS = ["winner_model_a", "winner_model_b", "winner_tie"]
TEXT = ["prompt", "response_a", "response_b"]


def parse_turns(value: str) -> list[str]:
    """Decode competition JSON arrays; null turns become empty strings."""
    try:
        turns = json.loads(value)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Expected a JSON-encoded conversation array") from exc
    if not isinstance(turns, list) or any(t is not None and not isinstance(t, str) for t in turns):
        raise ValueError("Conversation must be a list of strings or nulls")
    return [t if t is not None else "" for t in turns]


def load_frame(path: Path, training: bool) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = ["id", *TEXT, *(TARGETS if training else [])]
    if missing := set(required) - set(frame.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if frame.empty or frame.id.isna().any() or frame.id.duplicated().any():
        raise ValueError("Expected nonempty data with unique, nonnull IDs")
    for col in TEXT:
        turns = frame[col].map(parse_turns)
        frame[col] = turns.map(lambda ts: "\n\n".join(ts))
        if col == "prompt":
            # Preserve turn boundaries in grouping, normalize only whitespace/case.
            frame["group"] = turns.map(lambda ts: hashlib.sha256(json.dumps(
                [" ".join(t.casefold().split()) for t in ts], ensure_ascii=False
            ).encode()).hexdigest())
    if training:
        labels = frame[TARGETS].to_numpy()
        if not np.isin(labels, [0, 1]).all() or not (labels.sum(axis=1) == 1).all():
            raise ValueError("Targets must be exactly one-hot in A, B, tie order")
    return frame


@dataclass(frozen=True)
class Config:
    weighting: str = "tfidf"
    c: float = 1.0
    pairwise: bool = False
    max_features: int = 40_000


class TextFeatures:
    """Shared response vocabulary, separate A/B blocks, optional pair features."""

    def __init__(self, config: Config):
        self.config = config
        if config.weighting not in {"count", "tfidf"}:
            raise ValueError("Unknown weighting")
        factory = TfidfVectorizer if config.weighting == "tfidf" else CountVectorizer
        kwargs = dict(ngram_range=(1, 2), min_df=2, max_features=config.max_features,
                      strip_accents="unicode", dtype=np.float32)
        if config.weighting == "tfidf":
            kwargs["sublinear_tf"] = True
        self.prompt = factory(**kwargs)
        self.response = factory(**kwargs)

    def fit(self, frame: pd.DataFrame) -> TextFeatures:
        self.prompt.fit(frame.prompt)
        self.response.fit(pd.concat([frame.response_a, frame.response_b]))
        return self

    def components(self, frame: pd.DataFrame):
        p = self.prompt.transform(frame.prompt)
        a = self.response.transform(frame.response_a)
        b = self.response.transform(frame.response_b)
        if self.config.weighting == "count":
            p, a, b = (normalize(x, copy=False) for x in (p, a, b))
        return p, a, b

    def combine(self, frame, components, pairwise=None):
        p, a, b = components
        blocks = [p, a, b]
        use_pairwise = self.config.pairwise if pairwise is None else pairwise
        if use_pairwise:
            # Difference is linear-redundant but changes regularization;
            # absolute difference and overlap add nonlinear pair information.
            blocks += [a - b, abs(a - b), a.multiply(b)]
            lengths = np.array([[len(x.split()), len(y.split())]
                                for x, y in zip(frame.response_a, frame.response_b)])
            # Fixed scaling, with no dataset statistics: dense length columns
            # otherwise dominate the curvature of unit-normalized text blocks.
            logs = np.log1p(lengths).astype(np.float32) / 10.0
            blocks.append(sparse.csr_matrix(np.column_stack(
                [logs, logs[:, 0] - logs[:, 1], abs(logs[:, 0] - logs[:, 1])]
            )))
        return sparse.hstack(blocks, format="csr", dtype=np.float32)

    def transform(self, frame: pd.DataFrame):
        return self.combine(frame, self.components(frame))


def train_classifier(x, y, config: Config):
    # lbfgs supports multinomial probabilities; no class balancing for log loss.
    model = LogisticRegression(C=config.c, solver="lbfgs", max_iter=1000, tol=1e-3)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x, y)
    if list(model.classes_) != [0, 1, 2]:
        raise ValueError("Each training fold must contain all three classes")
    return model


def validate_probabilities(p, n):
    p = np.asarray(p)
    if p.shape != (n, 3) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Expected finite N x 3 probabilities in [0, 1]")
    if not np.allclose(p.sum(axis=1), 1, atol=1e-6):
        raise ValueError("Probabilities do not sum to one")


def predict_probabilities(model, x):
    probabilities = model.predict_proba(x).astype(np.float64)
    validate_probabilities(probabilities, x.shape[0])
    # Float32 softmax roundoff otherwise triggers metrics' float64 sum checks.
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def make_splits(frame, folds, seed):
    y = frame[TARGETS].to_numpy().argmax(axis=1)
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    splits = list(splitter.split(frame, y, frame.group))
    for tr, va in splits:
        if set(frame.group.iloc[tr]) & set(frame.group.iloc[va]):
            raise AssertionError("Prompt group leakage")
        if set(y[tr]) != {0, 1, 2} or set(y[va]) != {0, 1, 2}:
            raise ValueError("Not enough independent groups per class for these folds")
    return y, splits


def cross_validate(frame, configs, folds=5, seed=42, progress_path=None):
    y, splits = make_splits(frame, folds, seed)
    predictions = [np.zeros((len(frame), 3)) for _ in configs]
    prior = np.zeros((len(frame), 3))
    fold_ids = np.full(len(frame), -1)
    fold_scores = [[] for _ in configs]
    # Reuse fold-local feature matrices across regularization strengths.
    feature_keys = sorted({(c.weighting, c.max_features) for c in configs})
    for fold, (tr, va) in enumerate(splits):
        fold_ids[va] = fold
        prior[va] = np.bincount(y[tr], minlength=3) / len(tr)
        for weighting, max_features in feature_keys:
            feature_config = Config(weighting, 1.0, False, max_features)
            print(f"Fold {fold + 1}: fitting {weighting} vocabulary", flush=True)
            features = TextFeatures(feature_config).fit(frame.iloc[tr])
            train_components = features.components(frame.iloc[tr])
            val_components = features.components(frame.iloc[va])
            for pairwise in sorted({c.pairwise for c in configs}):
                xtr = features.combine(frame.iloc[tr], train_components, pairwise)
                xva = features.combine(frame.iloc[va], val_components, pairwise)
                for i, config in enumerate(configs):
                    if (config.weighting, config.pairwise, config.max_features) != (weighting, pairwise, max_features):
                        continue
                    model = train_classifier(xtr, y[tr], config)
                    p = predict_probabilities(model, xva)
                    predictions[i][va] = p
                    loss = float(log_loss(y[va], p, labels=[0, 1, 2]))
                    fold_scores[i].append(loss)
                    print(f"Fold {fold + 1}: {config} log loss={loss:.6f}", flush=True)
                    if progress_path is not None:
                        with progress_path.open("a") as handle:
                            handle.write(json.dumps({"fold": fold, "candidate": i,
                                "config": asdict(config), "log_loss": loss}) + "\n")
                del xtr, xva, model
            del train_components, val_components, features
    results = [{**asdict(c), "oof_log_loss": float(log_loss(y, p, labels=[0, 1, 2])),
                "accuracy": float(accuracy_score(y, p.argmax(axis=1))),
                "fold_log_loss": scores}
               for c, p, scores in zip(configs, predictions, fold_scores)]
    return results, predictions, prior, fold_ids


def run(train_path: Path, output: Path, test_path: Path | None = None,
        sample_path: Path | None = None, folds=5, seed=42, quick=False):
    frame = load_frame(train_path, training=True)
    configs = [Config(w, c, pairwise) for w in ("count", "tfidf")
               for pairwise in (False, True) for c in ((0.1,) if quick else (0.01, 0.1, 1.0))]
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    source = Path(__file__)
    (output / "source_bow.py").write_bytes(source.read_bytes())
    (output / "started.json").write_text(json.dumps({
        "configs": [asdict(c) for c in configs], "folds": folds, "seed": seed,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }, indent=2) + "\n")
    results, predictions, prior, fold_ids = cross_validate(
        frame, configs, folds, seed, output / "progress.jsonl")
    best = min(range(len(results)), key=lambda i: results[i]["oof_log_loss"])
    y = frame[TARGETS].to_numpy().argmax(axis=1)
    p = predictions[best]
    # Store only IDs, probabilities and labels; no prompts or response text.
    for i, probs in enumerate(predictions):
        oof = pd.DataFrame(probs, columns=TARGETS)
        oof.insert(0, "id", frame.id.to_numpy())
        oof["fold"] = fold_ids
        oof["label"] = y
        oof.to_csv(output / f"oof_{i:02d}.csv", index=False)
    errors = pd.DataFrame({"id": frame.id, "fold": fold_ids, "label": y,
                           "prediction": p.argmax(axis=1),
                           "true_class_probability": p[np.arange(len(y)), y]})
    errors["log_loss"] = -np.log(np.maximum(errors.true_class_probability, np.finfo(float).eps))
    errors["response_a_words"] = frame.response_a.str.split().str.len()
    errors["response_b_words"] = frame.response_b.str.split().str.len()
    errors.sort_values("log_loss", ascending=False).to_csv(output / "error_analysis.csv", index=False)
    summary = {
        "results": results, "selected_index": best,
        "prior_oof_log_loss": float(log_loss(y, prior, labels=[0, 1, 2])),
        "uniform_log_loss": float(np.log(3)),
        "confusion_matrix_true_rows_predicted_columns": confusion_matrix(y, p.argmax(axis=1), labels=[0, 1, 2]).tolist(),
        "selection_caveat": "OOF scores used for selection; not an independent final estimate.",
        "seed": seed, "folds": folds, "rows": len(frame), "prompt_groups": frame.group.nunique(),
        "class_order": TARGETS,
        "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__},
    }
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    if test_path is not None:
        test = load_frame(test_path, training=False)
        features = TextFeatures(configs[best]).fit(frame)
        model = train_classifier(features.transform(frame), y, configs[best])
        probs = predict_probabilities(model, features.transform(test))
        validate_probabilities(probs, len(test))
        submission = pd.DataFrame(probs, columns=TARGETS)
        submission.insert(0, "id", test.id.to_numpy())
        if sample_path is not None:
            sample = pd.read_csv(sample_path)
            if list(sample.columns) != ["id", *TARGETS] or sample.id.duplicated().any() or set(sample.id) != set(test.id):
                raise ValueError("Sample submission does not match test IDs/schema")
            submission = submission.set_index("id").loc[sample.id].reset_index()
        submission.to_csv(output / "submission.csv", index=False)
    (output / "completed.json").write_text(json.dumps({
        "elapsed_seconds": time.monotonic() - started,
        "submission_written": test_path is not None,
    }, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--sample", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="C=0.1 per feature configuration; still full CV")
    args = parser.parse_args()
    if args.sample and not args.test:
        parser.error("--sample requires --test")
    run(args.train, args.output, args.test, args.sample, args.folds, args.seed, args.quick)


if __name__ == "__main__":
    main()
