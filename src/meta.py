"""Fixed feature schema, complete routed bundles, and separate calibration."""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import log_loss

from .contracts import PRIMARY, SECONDARY, entropy, normalized_probabilities, probabilities, route
from .features import extract_pair_features


def base_blend(predictions):
    return sum(probabilities(predictions[f"{name}_ab"]) for name in PRIMARY) / len(PRIMARY)


def meta_features(frame, predictions, routed):
    """Only completed Stage 3 rows expose extra-pass features; all others are NaN."""
    result = extract_pair_features(frame).reset_index(drop=True)
    models = ["modernbert", "lgbm_s1", *PRIMARY]
    ps = []
    for name in models:
        p = probabilities(predictions[f"{name}_ab"])
        ps.append(p)
        for j in range(3):
            result[f"{name}_logp_{j}"] = np.log(np.maximum(p[:, j], 1e-12))
        result[f"{name}_entropy"] = entropy(p)
    base = base_blend(predictions)
    result["stage2_entropy"] = entropy(base)
    result["is_stage3_routed"] = np.asarray(routed, dtype=int)
    std = np.stack(ps).std(axis=0)
    for j in range(3):
        result[f"disagreement_{j}"] = std[:, j]
    for name in PRIMARY + SECONDARY:
        for orientation in (["ba"] if name in PRIMARY else ["ab", "ba"]):
            z = predictions.get(f"{name}_{orientation}")
            if np.any(routed):
                if z is None or not np.isfinite(z[routed]).all():
                    raise ValueError("Routed rows require all six extra predictions")
                p = np.full((len(frame), 3), np.nan)
                p[routed] = probabilities(z[routed])
            else:
                p = np.full((len(frame), 3), np.nan)
            for j in range(3):
                result[f"{name}_{orientation}_logp_{j}"] = np.log(np.maximum(p[:, j], 1e-12))
    return result


def calibration_logits(p):
    return np.log(normalized_probabilities(p))


def calibrate(z, y):
    """Fit log-temperature and two biases; tie bias is fixed for identifiability."""
    def objective(theta):
        p = probabilities(z / np.exp(theta[0]) + np.array([theta[1], theta[2], 0.0]))
        return log_loss(y, p, labels=[0, 1, 2]) + 1e-4 * np.dot(theta, theta)
    fit = minimize(objective, np.zeros(3), method="L-BFGS-B", bounds=[(-2, 2), (-2, 2), (-2, 2)])
    if not fit.success or not np.isfinite(fit.fun):
        raise RuntimeError(f"Calibration failed: {fit.message}")
    return {"temperature": float(np.exp(fit.x[0])), "bias": [float(fit.x[1]), float(fit.x[2]), 0.0]}


def apply_calibration(p, config):
    return probabilities(calibration_logits(p) / config["temperature"] + np.asarray(config["bias"]))


def tree_predict(models, features):
    return normalized_probabilities(sum(m.predict_proba(features) for m in models) / len(models))


def routing_mask(frame, predictions, fraction):
    mask = np.zeros(len(frame), dtype=bool)
    mask[route(base_blend(predictions), fraction, frame.id)] = True
    return mask
