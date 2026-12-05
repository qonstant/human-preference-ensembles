"""CPU-testable split and balanced token-budget contracts for Qwen training."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from baseline.bow import TARGETS

ROLES = ("train", "selection", "controller", "calibration", "final")
HEADERS = ("Judge human preference: A wins, B wins, or tie.\nPrompt:\n",
           "\nResponse A:\n", "\nResponse B:\n")
SUFFIX = "\nPreference judgment:"


def assign_roles(frame, seed=42):
    """Approximate 70/10/10/5/5 split by whole normalized prompt groups."""
    y = frame[TARGETS].to_numpy().argmax(axis=1)
    roles = np.full(len(frame), "train", dtype=object)
    splitter = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    role_for_fold = {0: "final", 1: "calibration", 2: "controller", 3: "controller",
                     4: "selection", 5: "selection"}
    for fold, (_, indexes) in enumerate(splitter.split(frame, y, frame.group)):
        roles[indexes] = role_for_fold.get(fold, "train")
    assert_disjoint_roles(frame, roles)
    return roles


def assert_disjoint_roles(frame, roles):
    if len(frame) != len(roles) or set(roles) != set(ROLES):
        raise ValueError("Expected every role and one assignment per row")
    groups = {}
    y = frame[TARGETS].to_numpy().argmax(axis=1)
    for role in ROLES:
        mask = roles == role
        if set(y[mask]) != {0, 1, 2}:
            raise ValueError(f"Role {role} must contain all classes")
        for group in frame.group[mask]:
            if group in groups and groups[group] != role:
                raise ValueError("A normalized prompt group crosses data roles")
            groups[group] = role


def allocate_budget(lengths, budget):
    """Reserve 1/4 for prompt and equal response budgets, then reuse spare space."""
    if budget < 0 or len(lengths) != 3 or min(lengths) < 0:
        raise ValueError("Invalid budget or lengths")
    initial = [budget // 4, (budget - budget // 4) // 2, 0]
    initial[2] = budget - sum(initial[:2])
    assigned = [min(n, cap) for n, cap in zip(lengths, initial)]
    spare = budget - sum(assigned)
    # Responses have priority for spare capacity; unused capacity then returns to prompt.
    while spare and any(n > a for n, a in zip(lengths, assigned)):
        for index in (1, 2, 0):
            if spare and assigned[index] < lengths[index]:
                assigned[index] += 1
                spare -= 1
    return assigned


def trim_tokens(ids, budget, marker):
    if len(ids) <= budget:
        return ids
    if budget < len(marker):
        raise ValueError("Token budget is too short for a truncation marker")
    head = (budget - len(marker) + 1) // 2
    tail = budget - len(marker) - head
    return ids[:head] + marker + (ids[-tail:] if tail else [])


def encode_pair(row, tokenizer, max_length=2048):
    """Bound all three text fields without silently discarding response B."""
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    headers = [encode(s) for s in HEADERS]
    suffix = encode(SUFFIX)
    marker = encode("\n[TRUNCATED]\n")
    pieces = [encode(row[c]) for c in ("prompt", "response_a", "response_b")]
    fixed = sum(map(len, headers)) + len(suffix) + 1
    budgets = allocate_budget(list(map(len, pieces)), max_length - fixed)
    content = []
    for header, ids, budget in zip(headers, pieces, budgets):
        content += header + trim_tokens(ids, budget, marker)
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must define EOS")
    content += suffix + [tokenizer.eos_token_id]
    if len(content) > max_length:
        raise AssertionError("Encoding exceeded token budget")
    return {
        "input_ids": content, "attention_mask": [1] * len(content),
        "original_tokens": fixed + sum(map(len, pieces)),
        "truncated": any(len(ids) > b for ids, b in zip(pieces, budgets)),
        "retained_field_tokens": budgets,
    }


def controller_features(probabilities):
    """Inference-time uncertainty only; no labels or future extra-pass outputs."""
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError("Expected finite three-class probabilities")
    if (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(axis=1), 1):
        raise ValueError("Invalid probabilities")
    ranked = np.sort(p, axis=1)
    return {
        "entropy": -(p * np.log(np.maximum(p, np.finfo(float).tiny))).sum(axis=1),
        "margin": ranked[:, -1] - ranked[:, -2],
        "max_probability": ranked[:, -1],
    }
