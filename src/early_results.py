"""Evaluate completed same-fold readers immediately; fixed blends, development only."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss

from .contracts import (MODELS, PROTOCOL, TARGETS, file_digest, load_predictions,
                        new_directory, normalized_probabilities, probabilities, write_json)
from .data import validate_prepared


def evaluate(data, matrix, families, fold, output):
    data, matrix = Path(data), Path(matrix)
    validate_prepared(data)
    frame = pd.read_parquet(data / "train_folds.parquet")
    frame = frame[frame.fold == fold].reset_index(drop=True)
    if frame.empty:
        raise ValueError("Empty validation fold")
    all_predictions, scores = {}, []
    def score(name, p):
        p = normalized_probabilities(p)
        scores.append({"model": name, "rows": len(frame),
                       "log_loss": log_loss(frame.label, p, labels=[0, 1, 2]),
                       "accuracy": accuracy_score(frame.label, p.argmax(1))})
        all_predictions[name] = p
    for family in families:
        folder = matrix / family / f"fold{fold}"
        done = json.loads((folder / "completed.json").read_text())
        if done.get("pilot"):
            raise ValueError("Pilot predictions are not full validation results")
        ab, info = load_predictions(folder / "oof_ab.npz", frame)
        ba, info_ba = load_predictions(folder / "oof_ba.npz", frame)
        for metadata in (info, info_ba):
            if (metadata["family"] != family or metadata["fold"] != fold
                    or metadata["manifest_sha256"] != file_digest(data / "manifest.json")
                    or metadata.get("pilot")):
                raise ValueError("Validation provenance mismatch")
        score(family + "_ab", probabilities(ab))
        score(family + "_tta", (probabilities(ab) + probabilities(ba)) / 2)
    score("equal_blend_ab", sum(all_predictions[f + "_ab"] for f in families) / len(families))
    score("equal_blend_tta", sum(all_predictions[f + "_tta"] for f in families) / len(families))
    output = new_directory(output)
    report = {"protocol": PROTOCOL, "fold": fold, "families": families, "class_order": TARGETS,
              "manifest_sha256": file_digest(data / "manifest.json"), "scores": scores,
              "blend_weights": {f: 1 / len(families) for f in families},
              "independent_final_score": None,
              "interpretation": "Development comparisons only: this fold selected each checkpoint. Equal blend weights are fixed, not label-tuned. No calibration/meta-tree or Kaggle score is claimed."}
    write_json(output / "summary.json", report)
    # Private artifact for later error analysis; do not publish row-level predictions.
    np.savez_compressed(output / "predictions.npz", ids=frame.id.astype(str).to_numpy(dtype=str),
                        **all_predictions)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--families", nargs="+", choices=list(MODELS), required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.data, args.matrix, args.families, args.fold, args.output), indent=2))


if __name__ == "__main__":
    main()
