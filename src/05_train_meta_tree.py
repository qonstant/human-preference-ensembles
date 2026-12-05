"""Fit/tune/calibrate on disjoint prompt groups; report development estimates only."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from src.contracts import MODELS, entropy, file_digest, load_predictions, new_directory, write_json
from src.meta import (apply_calibration, calibrate, calibration_logits, meta_features,
                      routing_mask, tree_predict, base_blend)
from src.data import validate_prepared


def read_oof(data, artifacts):
    validate_prepared(data)
    official = pd.read_parquet(data / "train_folds.parquet")
    frame = official[official.fold.isin([0, 1, 2])].reset_index(drop=True)
    predictions = {}
    expected_manifest = file_digest(data / "manifest.json")
    for name in [*MODELS, "lgbm_s1"]:
        for orientation in (["ab"] if name in ("modernbert", "lgbm_s1") else ["ab", "ba"]):
            z = np.full((len(frame), 3), np.nan)
            for fold in range(3):
                indexes = np.flatnonzero(frame.fold.to_numpy() == fold)
                part, info = load_predictions(artifacts / name / f"fold{fold}" / f"oof_{orientation}.npz", frame.iloc[indexes]) if name != "lgbm_s1" else load_predictions(artifacts / name / f"fold{fold}_{orientation}.npz", frame.iloc[indexes])
                if info["fold"] != fold or info["family"] != name or info["manifest_sha256"] != expected_manifest:
                    raise ValueError("OOF provenance mismatch")
                if info.get("pilot"):
                    raise ValueError("Pilot predictions cannot train a production stacker")
                z[indexes] = part
            predictions[f"{name}_{orientation}"] = z
    return frame, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from lightgbm import LGBMClassifier
    from catboost import CatBoostClassifier
    frame, predictions = read_oof(args.data, args.artifacts)
    out = new_directory(args.output)
    # Fold 0: fit meta weights, fold 1: select routing, fold 2: calibration only.
    # Base models across folds share training labels; these remain development estimates.
    train, tune, calibration = [frame.fold.to_numpy() == k for k in range(3)]
    trials, candidates = [], []
    for fraction in (0.30, 0.35, 0.40):
        mask = np.zeros(len(frame), dtype=bool)
        # Gate independently within each held-out role, as for a test batch.
        for role in (train, tune, calibration):
            indexes = np.flatnonzero(role)
            sub = {k: v[indexes] for k, v in predictions.items()}
            mask[indexes] = routing_mask(frame.iloc[indexes], sub, fraction)
        full = meta_features(frame, predictions, mask)
        # Prefix completion masks reproduce hard-cutoff fallback, including all-stop.
        train_x, train_y = [], []
        for completion in (0.0, 0.25, 0.5, 0.75, 1.0):
            partial = mask.copy()
            order = np.lexsort((frame.id.to_numpy().astype(str), -entropy(base_blend(predictions))))
            eligible = order[mask[order] & train[order]]
            partial[train] = False
            partial[eligible[:int(np.ceil(len(eligible) * completion))]] = True
            train_x.append(meta_features(frame, predictions, partial).loc[train])
            train_y.append(frame.label[train])
        x, y = pd.concat(train_x, ignore_index=True), pd.concat(train_y, ignore_index=True)
        models = [LGBMClassifier(max_depth=3, num_leaves=7, n_estimators=200, reg_lambda=10,
                                 learning_rate=0.03, random_state=42, verbosity=-1, n_jobs=4),
                  CatBoostClassifier(depth=3, l2_leaf_reg=10, iterations=200, learning_rate=0.03,
                                     loss_function="MultiClass", random_seed=42, verbose=False,
                                     thread_count=4, allow_writing_files=False)]
        for model in models:
            model.fit(x, y)
            if list(model.classes_) != [0, 1, 2]:
                raise ValueError("Meta class order mismatch")
        score = log_loss(frame.label[tune], tree_predict(models, full.loc[tune]), labels=[0, 1, 2])
        trials.append({"fraction": fraction, "tune_log_loss": score})
        candidates.append((models, full))
    best = int(np.argmin([r["tune_log_loss"] for r in trials]))
    models, features = candidates[best]
    p_cal = tree_predict(models, features.loc[calibration])
    scale = calibrate(calibration_logits(p_cal), frame.label[calibration])
    # Separate all-stop model supports a pre-Stage-2 timeout. It uses root features only.
    fallback_columns = [c for c in features if c.startswith(("modernbert_", "lgbm_s1_"))]
    fallback = LGBMClassifier(max_depth=3, num_leaves=7, n_estimators=200, reg_lambda=10,
                             learning_rate=0.03, random_state=42, verbosity=-1, n_jobs=4)
    fallback.fit(features.loc[train, fallback_columns], frame.label[train])
    fallback_cal = calibrate(calibration_logits(fallback.predict_proba(features.loc[calibration, fallback_columns])), frame.label[calibration])
    bundle = {"models": models, "columns": list(features.columns), "routing_fraction": trials[best]["fraction"],
              "calibration": scale, "root_model": fallback, "root_columns": fallback_columns,
              "root_calibration": fallback_cal, "protocol": "cascade-v1", "fold": 0,
              "inference_tta": "same_checkpoint_as_ab", "encoder_folds": [0],
              "manifest_sha256": file_digest(args.data / "manifest.json")}
    with (out / "meta_ensemble.pkl").open("xb") as stream:
        pickle.dump(bundle, stream)
    write_json(out / "report.json", {"trials": trials, "chosen": trials[best],
               "roles": {"meta_fit": 0, "routing_tune": 1, "calibration": 2},
               "calibration": scale, "independent_final_score": None,
               "limitations": ["OOF checkpoint selection uses official validation labels.",
                 "Cross-fold base models share training labels; meta-role separation is not nested CV.",
                 "No untouched final score is claimed. Full nested CV or a new sealed holdout is needed.",
                 "Deployment uses one held-out-equivalent checkpoint per family, including ModernBERT.",
                 "8.4-hour budget and 30-40% routing require measured T4 throughput."]})
    print(json.dumps(trials, indent=2))


if __name__ == "__main__":
    main()
