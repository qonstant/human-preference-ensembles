"""CPU-only contracts shared by training and offline inference."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import unicodedata

import numpy as np
from scipy.special import softmax

TARGETS = ["winner_model_a", "winner_model_b", "winner_tie"]
FIELDS = ["prompt", "response_a", "response_b"]
MODELS = {
    "modernbert": "answerdotai/ModernBERT-large",
    "qwen3_14b": "Qwen/Qwen3-14B",
    "qwen25_14b": "Qwen/Qwen2.5-14B-Instruct",
    "qwen3_8b": "Qwen/Qwen3-8B",
    "llama31_8b": "meta-llama/Llama-3.1-8B-Instruct",
}
PRIMARY = ["qwen3_14b", "qwen25_14b"]
SECONDARY = ["qwen3_8b", "llama31_8b"]
HEADERS = ["### User Prompt:\n", "\n\n### Response A:\n", "\n\n### Response B:\n"]
SUFFIX = "\n\n### Which response is better?\n"
PROTOCOL = "cascade-v1"


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def base_fingerprint(path):
    """Hash actual base weights, not just a path or an unverified revision label."""
    path = Path(path)
    if (path / "adapter_config.json").exists():
        raise ValueError("A base-model directory must not be an adapter")
    weights = sorted(path.glob("model*.safetensors")) or sorted(path.glob("pytorch_model*.bin"))
    if not weights:
        raise FileNotFoundError(f"No base weight shards found in {path}")
    return {"config_sha256": file_digest(path / "config.json"),
            "weights_sha256": {p.name: file_digest(p) for p in weights}}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def new_directory(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path


def probabilities(logits):
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != 3 or not np.isfinite(z).all():
        raise ValueError("Expected finite N x 3 logits in A/B/tie order")
    return softmax(z, axis=1)


def normalized_probabilities(p, clip=1e-12):
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Invalid three-class probabilities")
    if (p.sum(axis=1) <= 0).any():
        raise ValueError("Zero probability row")
    p = np.clip(p / p.sum(axis=1, keepdims=True), clip, 1 - clip)
    return p / p.sum(axis=1, keepdims=True)


def entropy(p):
    p = normalized_probabilities(p)
    return -(p * np.log(p)).sum(axis=1)


def route(p, fraction, ids):
    if not 0 <= fraction <= 1 or len(p) != len(ids):
        raise ValueError("Invalid routing inputs")
    # ID tie-break makes routing independent of input order.
    order = np.lexsort((np.asarray(ids).astype(str), -entropy(p)))
    return order[:int(np.ceil(len(p) * fraction))]


def swapped(row):
    row = dict(row)
    row["response_a"], row["response_b"] = row["response_b"], row["response_a"]
    if "label" in row:
        row["label"] = (1, 0, 2)[int(row["label"])]
    return row


def trim(ids, budget, marker):
    if len(ids) <= budget:
        return ids
    if budget < len(marker):
        raise ValueError("Context too small for headers and truncation markers")
    remain = budget - len(marker)
    head, tail = (remain + 1) // 2, remain // 2
    return ids[:head] + marker + (ids[-tail:] if tail else [])


def encode_pair(row, tokenizer, max_length=2048, encoder=False):
    """Measure real special-token overhead, include markers inside each budget."""
    enc = lambda s: tokenizer.encode(s, add_special_tokens=False)
    pieces = [enc(row[c]) for c in FIELDS]
    marker = enc("\n...[TRUNCATED]...\n")
    if encoder:
        if tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
            raise ValueError("Encoder requires CLS and SEP")
        headers = [[tokenizer.cls_token_id], [tokenizer.sep_token_id], [tokenizer.sep_token_id]]
        suffix = [tokenizer.sep_token_id]
    else:
        if tokenizer.eos_token_id is None:
            raise ValueError("Decoder requires EOS")
        headers = [enc(s) for s in HEADERS]
        suffix = enc(SUFFIX) + [tokenizer.eos_token_id]
    budget = max_length - sum(map(len, headers)) - len(suffix)
    # Preserve requested 400:820:820 proportions after real overhead.
    caps = [budget * 400 // 2040, budget * 820 // 2040, 0]
    caps[2] = budget - sum(caps[:2])
    result = []
    for h, ids, cap in zip(headers, pieces, caps):
        result += h + trim(ids, cap, marker)
    result += suffix
    if len(result) > max_length:
        raise AssertionError("Token budget overflow")
    return {"input_ids": result, "attention_mask": [1] * len(result)}


def save_predictions(path, frame, logits, **metadata):
    """ID-keyed per-fold shards: no positional NPY merges or partially filled zeros."""
    logits = np.asarray(logits, dtype=np.float64)
    probabilities(logits)
    if len(logits) != len(frame) or frame.id.astype(str).duplicated().any():
        raise ValueError("Prediction IDs are not unique/aligned")
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    np.savez_compressed(path, ids=frame.id.astype(str).to_numpy(dtype=str), logits=logits)
    write_json(path.with_suffix(".json"), {"protocol": PROTOCOL, "class_order": TARGETS, **metadata})


def load_predictions(path, frame):
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta["protocol"] != PROTOCOL or meta["class_order"] != TARGETS:
        raise ValueError("Prediction protocol/class order mismatch")
    with np.load(path, allow_pickle=False) as data:
        ids, z = data["ids"], data["logits"]
    if len(set(ids)) != len(ids) or set(ids) != set(frame.id.astype(str)):
        raise ValueError("Prediction IDs do not exactly match validation fold")
    index = {key: i for i, key in enumerate(ids)}
    z = z[[index[key] for key in frame.id.astype(str)]]
    probabilities(z)
    return z, meta
