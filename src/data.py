"""Strict text-only schema alignment, orientation-invariant dedup and new folds."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .contracts import FIELDS, TARGETS, PROTOCOL, digest, normalize, file_digest, new_directory, write_json

SOURCES = ["lmsys/chatbot_arena_conversations", "lmarena-ai/arena-human-preference-100k",
           "lmarena-ai/arena-human-preference-140k"]
LABELS = {"model_a": 0, "model_b": 1, "tie": 2, "both_bad": 2, "tie (bothbad)": 2,
          "tie (both bad)": 2}


def turns(value):
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, (list, np.ndarray)):
        raise ValueError("Expected a JSON turn list")
    result = ["" if x is None else x for x in value]
    if not all(isinstance(x, str) for x in result):
        raise ValueError("Non-text turn")
    return result


def text_content(value):
    if isinstance(value, str):
        return value
    if not isinstance(value, (list, np.ndarray)):
        raise ValueError("Unsupported content")
    if any(x.get("type") != "text" or not isinstance(x.get("text"), str) for x in value):
        raise ValueError("Multimodal content")
    return "".join(x["text"] for x in value)


def conversation(value):
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, (list, np.ndarray)) or len(value) % 2 or not len(value):
        raise ValueError("Incomplete conversation")
    prompts, responses = [], []
    for i in range(0, len(value), 2):
        if value[i]["role"] != "user" or value[i + 1]["role"] != "assistant":
            raise ValueError("Unsupported conversation role/order")
        prompts.append(text_content(value[i]["content"]))
        responses.append(text_content(value[i + 1]["content"]))
    return prompts, responses


def canonical_row(raw, source="official", labeled=True):
    if source == "official":
        p, a, b = [turns(raw[c]) for c in FIELDS]
        if labeled:
            labels = np.asarray([raw[c] for c in TARGETS], dtype=float)
            if not np.isin(labels, [0, 1]).all() or labels.sum() != 1:
                raise ValueError("Expected one-hot target")
            label = int(labels.argmax())
    else:
        p, a = conversation(raw["conversation_a"])
        pb, b = conversation(raw["conversation_b"])
        if [normalize(s) for s in p] != [normalize(s) for s in pb]:
            raise ValueError("A/B user turns differ")
        if raw["winner"] not in LABELS:
            raise ValueError("Unknown winner label")
        label = LABELS[raw["winner"]]
    if not len(p) or not (len(p) == len(a) == len(b)):
        raise ValueError("Unaligned turns")
    # Keep ordered turns and boundaries, rather than ambiguous string concatenation.
    texts = ["\n\n".join(f"[Turn {i + 1}]\n{s}" for i, s in enumerate(seq)) for seq in (p, a, b)]
    nprompt = [normalize(s) for s in p]
    na, nb = ([normalize(s) for s in seq] for seq in (a, b))
    key = sorted([na, nb])
    out = {"id": str(raw.get("id", raw.get("question_id", ""))), "source": source,
           **dict(zip(FIELDS, texts)), "prompt_hash": digest(nprompt),
           "pair_hash": digest([nprompt, *key])}
    if labeled:
        out["label"] = label
    return out


def load_official(path, labeled=True):
    df = pd.read_csv(path, dtype={"id": str})
    if df.id.isna().any() or df.id.duplicated().any():
        raise ValueError("Missing/duplicate official IDs")
    return pd.DataFrame([canonical_row(r, labeled=labeled) for r in df.to_dict("records")])


def assign_folds(frame, seed=42, n_splits=5):
    result = frame.copy()
    result["fold"] = -1
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (_, val) in enumerate(cv.split(frame, frame.label, frame.prompt_hash)):
        result.loc[result.index[val], "fold"] = k
    if result.groupby("prompt_hash").fold.nunique().max() != 1:
        raise AssertionError("Prompt crosses folds")
    return result


def fold_training(official, external, fold):
    train, val = official[official.fold != fold], official[official.fold == fold]
    if val.empty or train.empty:
        raise ValueError("Empty fold")
    allowed = external[~external.prompt_hash.isin(val.prompt_hash)]
    combined = pd.concat([train, allowed], ignore_index=True)
    if set(combined.prompt_hash) & set(val.prompt_hash):
        raise AssertionError("Validation prompt leaked into training")
    return combined, val.copy()


def all_official_training(official, external):
    """Preserve prepared folds on disk; use every official row without a holdout."""
    if not external.empty:
        raise ValueError("All-data/no-validation mode requires zero external rows")
    if official.empty or official.id.duplicated().any() or not official.source.eq("official").all():
        raise ValueError("Expected nonempty unique official training rows")
    if not official.label.isin([0, 1, 2]).all():
        raise ValueError("Invalid official labels")
    return official.copy().reset_index(drop=True), official.iloc[:0].copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, default=Path("data/lmsys-chatbot-arena/train.csv"))
    parser.add_argument("--download-official", action="store_true")
    parser.add_argument("--external", choices=["none", "hf"], default="none")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-140k", type=int, default=50000)
    args = parser.parse_args()
    if args.download_official:
        if args.official.exists():
            raise FileExistsError("Official file already exists; refusing to replace it")
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        api.competition_download_file("lmsys-chatbot-arena", "train.csv", path=str(args.official.parent))
        zipped = args.official.with_suffix(".csv.zip")
        if not args.official.exists() and zipped.exists():
            import zipfile
            with zipfile.ZipFile(zipped) as z:
                with z.open("train.csv") as source, args.official.open("xb") as target:
                    import shutil
                    shutil.copyfileobj(source, target)
    out = new_directory(args.output)
    official = assign_folds(load_official(args.official), args.seed)
    official.to_parquet(out / "train_folds.parquet", index=False)
    seen = set(official.pair_hash)
    external, counts, revisions = [], Counter(), {}
    if args.external == "hf":
        from datasets import load_dataset
        from huggingface_hub import HfApi
        for source in SOURCES:
            revision = HfApi().dataset_info(source).sha
            revisions[source] = revision
            ds = load_dataset(source, revision=revision, split="train")
            # Deterministic bounded sample for the 140k source, before normalization.
            if source.endswith("140k"):
                ds = ds.filter(lambda r: str(r.get("language", "")).casefold() == "english" or r.get("is_code") is True)
                ds = ds.shuffle(seed=args.seed).select(range(min(args.max_140k, len(ds))))
            for index, raw in enumerate(ds):
                counts[f"{source}:examined"] += 1
                try:
                    row = canonical_row(raw, source)
                except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                    counts[f"{source}:rejected:{str(exc)}"] += 1
                    continue
                if row["pair_hash"] in seen:
                    counts[f"{source}:duplicate"] += 1
                    continue
                seen.add(row["pair_hash"])
                row["id"] = f"{source}:{row['id'] or index}"
                external.append(row)
                counts[f"{source}:accepted"] += 1
    ext = pd.DataFrame(external, columns=[c for c in official if c != "fold"])
    ext.to_parquet(out / "external_dedup.parquet", index=False)
    manifest = {"protocol": PROTOCOL, "official_sha256": file_digest(args.official),
                "seed": args.seed, "folds": 5, "official_rows": len(official), "external_rows": len(ext),
                "external_revisions": revisions, "counts": dict(counts),
                "fold_counts": official.fold.value_counts().sort_index().to_dict(),
                "prepared_sha256": {name: file_digest(out / name) for name in
                                    ("train_folds.parquet", "external_dedup.parquet")}}
    write_json(out / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


def validate_prepared(path):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["protocol"] != PROTOCOL:
        raise ValueError("Prepared-data protocol mismatch")
    for name in ("train_folds.parquet", "external_dedup.parquet"):
        if file_digest(path / name) != manifest["prepared_sha256"][name]:
            raise ValueError(f"Prepared data changed: {name}")
    return manifest


if __name__ == "__main__":
    main()
