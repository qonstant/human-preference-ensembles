"""Stage 1 LightGBM, five prompt-grouped official-only folds."""
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from src.contracts import PROTOCOL, TARGETS, new_directory, normalized_probabilities, save_predictions, file_digest, write_json
from src.features import PairFeatures
from src.data import validate_prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trees", type=int, default=500)
    args = parser.parse_args()
    from lightgbm import LGBMClassifier
    validate_prepared(args.data)
    frame = pd.read_parquet(args.data / "train_folds.parquet")
    out = new_directory(args.output)
    metrics = []
    for fold in range(5):
        train, val = frame[frame.fold != fold], frame[frame.fold == fold]
        features = PairFeatures().fit(train)
        model = LGBMClassifier(n_estimators=args.trees, max_depth=4, num_leaves=15,
                               learning_rate=0.03, colsample_bytree=0.8, reg_lambda=5.0,
                               objective="multiclass", num_class=3, random_state=42, n_jobs=4, verbosity=-1)
        model.fit(features.transform(train), train.label)
        if list(model.classes_) != [0, 1, 2]:
            raise ValueError("Missing training class")
        p = normalized_probabilities(model.predict_proba(features.transform(val)))
        with (out / f"fold{fold}.pkl").open("xb") as stream:
            pickle.dump({"features": features, "model": model, "protocol": PROTOCOL,
                         "fold": fold, "class_order": TARGETS,
                         "manifest_sha256": file_digest(args.data / "manifest.json")}, stream)
        save_predictions(out / f"fold{fold}_ab.npz", val, np.log(p), family="lgbm_s1", fold=fold,
                         manifest_sha256=file_digest(args.data / "manifest.json"))
        metrics.append({"fold": fold, "rows": len(val), "log_loss": log_loss(val.label, p, labels=[0, 1, 2])})
    write_json(out / "completed.json", metrics)
    print(metrics)


if __name__ == "__main__":
    main()
