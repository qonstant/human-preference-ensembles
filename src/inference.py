"""Offline two-worker cascade with a parent-enforced deadline and durable fallback."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import queue
import time

import numpy as np
import pandas as pd

from .contracts import (MODELS, PRIMARY, SECONDARY, PROTOCOL, TARGETS, probabilities, route,
                        base_fingerprint, new_directory, normalized_probabilities, write_json, digest)
from .data import load_official
from .meta import apply_calibration, base_blend, meta_features, tree_predict


def atomic_npz(path, **arrays):
    temp = path.with_suffix(".partial.npz")
    np.savez_compressed(temp, **arrays)
    os.replace(temp, path)


def check_bundle(entry, expected_family, expected_fold, manifest, max_length):
    info = json.loads((Path(entry["bundle"]) / "bundle.json").read_text())
    if (info["protocol"] != PROTOCOL or info["class_order"] != TARGETS or info["family"] != expected_family
            or info["fold"] != expected_fold or info["manifest_sha256"] != manifest
            or info["max_length"] != max_length or info.get("pilot")):
        raise ValueError(f"Invalid production bundle: {expected_family}")
    # All assets must be mounted locally; no implicit Hub downloads.
    if not Path(entry["base"]).is_dir() or not Path(entry["bundle"]).is_dir():
        raise FileNotFoundError("Offline base and bundle paths must be local directories")
    fingerprint = base_fingerprint(entry["base"])
    if any(info["base"].get(key) != value for key, value in fingerprint.items()):
        raise ValueError("Base config/weight fingerprint mismatch")


def worker(gpu, frame, config, work, events, commands, deadline):
    # Preserve Slurm GPU UUIDs or nonzero physical indices during cluster pilots.
    os.environ["CUDA_VISIBLE_DEVICES"] = config["assigned_devices"][gpu]
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import gc
    import torch
    from .neural import make_model, predict
    try:
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Worker must see exactly one assigned CUDA device")
        if torch.cuda.get_device_capability(0)[0] < 7:
            raise RuntimeError("Unsupported GPU for FP16/NF4 inference")
        model = tokenizer = None

        def unload():
            nonlocal model, tokenizer
            model = tokenizer = None
            gc.collect()
            torch.cuda.empty_cache()

        def load(name):
            nonlocal model, tokenizer
            unload()
            if time.monotonic() + config["load_reserve_seconds"] >= deadline:
                raise TimeoutError("Insufficient model loading reserve")
            entry = config["models"][name]
            start = time.monotonic()
            model, tokenizer = make_model(entry["base"], name == "modernbert", bundle=entry["bundle"], offline=True)
            events.put({"event": "loaded", "gpu": gpu, "family": name,
                        "load_seconds": time.monotonic() - start})

        def run(name, subset, swap=False):
            return predict(model, tokenizer, subset, name == "modernbert", config["max_length"],
                           config["batch_size"], swap=swap, deadline=deadline,
                           reserve_seconds=config["batch_reserve_seconds"])

        if gpu == 0:
            load("modernbert")
            z = run("modernbert", frame)
            atomic_npz(work / "modernbert_ab.npz", logits=z)
            events.put({"event": "root_done", "gpu": gpu})
        # Keep GPU1 idle until Stage 1 finishes to implement the specified stages.
        command = commands.get()
        if command["event"] != "start_primary":
            return
        primary, secondary = PRIMARY[gpu], SECONDARY[gpu]
        load(primary)
        z = run(primary, frame)
        atomic_npz(work / f"{primary}_ab.npz", logits=z)
        events.put({"event": "primary_done", "gpu": gpu})
        command = commands.get()
        if command["event"] != "route":
            return
        indexes = np.asarray(command["indexes"], dtype=int)
        chunk_size = config["chunk_size"]
        # Persist each primary swap before switching to the secondary model.
        chunks = [indexes[i:i + chunk_size] for i in range(0, len(indexes), chunk_size)]
        for i, ix in enumerate(chunks):
            ba = run(primary, frame.iloc[ix], swap=True)
            atomic_npz(work / f"primary_ba_gpu{gpu}_{i}.npz", indexes=ix, logits=ba)
        if not len(chunks):
            return
        load(secondary)
        for i, ix in enumerate(chunks):
            ab = run(secondary, frame.iloc[ix])
            ba = run(secondary, frame.iloc[ix], swap=True)
            # Only complete AB+BA chunks become visible to the parent.
            atomic_npz(work / f"secondary_gpu{gpu}_{i}.npz", indexes=ix, ab=ab, ba=ba)
            events.put({"event": "chunk_done", "gpu": gpu, "chunk": i, "rows": len(ix)})
        events.put({"event": "done", "gpu": gpu})
    except BaseException as exc:
        events.put({"event": "worker_error", "gpu": gpu, "type": type(exc).__name__, "error": str(exc)})
        raise


def write_submission(path, sample, frame, p):
    p = normalized_probabilities(p, clip=1e-4)
    if len(p) != len(frame) or set(sample.id.astype(str)) != set(frame.id.astype(str)) or sample.id.duplicated().any():
        raise ValueError("Submission IDs do not match test/sample")
    values = pd.DataFrame(p, columns=TARGETS, index=frame.id.astype(str))
    result = sample[["id"]].copy()
    result[TARGETS] = values.loc[sample.id.astype(str)].to_numpy()
    temporary = path.with_suffix(".partial.csv")
    result.to_csv(temporary, index=False)
    os.replace(temporary, path)


def assemble_extras(work, frame, predictions):
    complete = np.zeros(len(frame), dtype=bool)
    for name in PRIMARY:
        predictions[f"{name}_ba"] = np.full((len(frame), 3), np.nan)
    for name in SECONDARY:
        for orientation in ("ab", "ba"):
            predictions[f"{name}_{orientation}"] = np.full((len(frame), 3), np.nan)
    for path in sorted(work.glob("secondary_gpu0_*.npz")):
        chunk = path.stem.rsplit("_", 1)[1]
        paths = [work / f"primary_ba_gpu{gpu}_{chunk}.npz" for gpu in (0, 1)]
        paths += [work / f"secondary_gpu{gpu}_{chunk}.npz" for gpu in (0, 1)]
        if not all(p.exists() for p in paths):
            continue
        arrays = []
        for item in paths:
            with np.load(item, allow_pickle=False) as data:
                arrays.append({key: data[key] for key in data.files})
        ix = arrays[0]["indexes"]
        if not all(np.array_equal(ix, item["indexes"]) for item in arrays):
            raise ValueError("Stage 3 chunk alignment mismatch")
        for gpu in (0, 1):
            predictions[f"{PRIMARY[gpu]}_ba"][ix] = arrays[gpu]["logits"]
            predictions[f"{SECONDARY[gpu]}_ab"][ix] = arrays[gpu + 2]["ab"]
            predictions[f"{SECONDARY[gpu]}_ba"][ix] = arrays[gpu + 2]["ba"]
        complete[ix] = True
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget-seconds", type=float, default=8.4 * 3600)
    args = parser.parse_args()
    start = time.monotonic()
    if not 0 < args.budget_seconds <= 8.4 * 3600:
        parser.error("Budget must be positive and at most 8.4 hours")
    deadline = start + args.budget_seconds
    config = json.loads(args.config.read_text())
    # Defaults are conservative placeholders until model load and batch pilots are measured.
    config = {"max_length": 2048, "batch_size": 1, "chunk_size": 128,
              "load_reserve_seconds": 180, "batch_reserve_seconds": 120,
              "finalize_reserve_seconds": 180, **config}
    assigned = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    if len(assigned) != 2 or not all(assigned) or len(set(assigned)) != 2:
        raise ValueError("Expose exactly two assigned GPUs for the offline runner")
    config["assigned_devices"] = assigned
    if not Path("/kaggle/input").is_dir() and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Outside Kaggle, GPU inference must run in a Slurm allocation")
    compute_deadline = deadline - config["finalize_reserve_seconds"]
    if config["max_length"] % 8 or config["batch_size"] < 1 or config["chunk_size"] < 1:
        raise ValueError("Invalid batch/context/chunk configuration")
    with open(config["meta"], "rb") as stream:
        meta = pickle.load(stream)  # Load only project-generated trusted artifacts.
    if meta["protocol"] != PROTOCOL or meta["encoder_folds"] != [0] or meta["inference_tta"] != "same_checkpoint_as_ab":
        raise ValueError("Deployment does not match the OOF stacker feature distribution")
    for family in MODELS:
        check_bundle(config["models"][family], family, meta["fold"], meta["manifest_sha256"], config["max_length"])
    frame = load_official(args.test, labeled=False)
    sample = pd.read_csv(args.sample, dtype={"id": str})
    output = new_directory(args.output)
    work = new_directory(output / "work")
    events_log = []
    predictions = {}
    # Durable emergency file before any GPU model is loaded. Report its degraded status.
    write_submission(output / "submission.csv", sample, frame, np.full((len(frame), 3), 1 / 3))
    ctx = mp.get_context("spawn")
    events, commands = ctx.Queue(), [ctx.Queue(), ctx.Queue()]
    workers = [ctx.Process(target=worker, args=(gpu, frame, config, work, events, commands[gpu], compute_deadline)) for gpu in (0, 1)]
    stage = "emergency_uniform"
    try:
        with open(config["lgbm_s1"], "rb") as stream:
            tabular = pickle.load(stream)
        if (tabular["protocol"] != PROTOCOL or tabular["class_order"] != TARGETS
                or tabular["fold"] != meta["fold"] or tabular["manifest_sha256"] != meta["manifest_sha256"]):
            raise ValueError("Root tabular artifact provenance mismatch")
        predictions["lgbm_s1_ab"] = np.log(normalized_probabilities(tabular["model"].predict_proba(tabular["features"].transform(frame))))
        for process in workers:
            process.start()
        primary_done = set()
        while time.monotonic() < compute_deadline:
            try:
                event = events.get(timeout=min(0.5, max(0.001, compute_deadline - time.monotonic())))
            except queue.Empty:
                if not any(p.is_alive() for p in workers):
                    break
                continue
            event["elapsed_seconds"] = time.monotonic() - start
            events_log.append(event)
            write_json(output / "events.json", events_log)
            if event["event"] == "worker_error":
                # A peer may be blocked awaiting a command; fail back promptly.
                break
            if event["event"] == "root_done":
                with np.load(work / "modernbert_ab.npz", allow_pickle=False) as data:
                    predictions["modernbert_ab"] = data["logits"]
                dummy = {**predictions, **{f"{name}_ab": np.zeros((len(frame), 3)) for name in PRIMARY}}
                features = meta_features(frame, dummy, np.zeros(len(frame), dtype=bool))
                p = meta["root_model"].predict_proba(features[meta["root_columns"]])
                write_submission(output / "submission.csv", sample, frame, apply_calibration(p, meta["root_calibration"]))
                stage = "stage1_root"
                for command in commands:
                    command.put({"event": "start_primary"})
            elif event["event"] == "primary_done":
                primary_done.add(event["gpu"])
                if primary_done == {0, 1}:
                    for name in PRIMARY:
                        with np.load(work / f"{name}_ab.npz", allow_pickle=False) as data:
                            predictions[f"{name}_ab"] = data["logits"]
                    features = meta_features(frame, predictions, np.zeros(len(frame), dtype=bool))
                    p = tree_predict(meta["models"], features[meta["columns"]])
                    write_submission(output / "submission.csv", sample, frame, apply_calibration(p, meta["calibration"]))
                    stage = "stage2_primary"
                    indexes = route(base_blend(predictions), meta["routing_fraction"], frame.id).tolist()
                    for command in commands:
                        command.put({"event": "route", "indexes": indexes})
        # Parent supervises model loading as well as individual inference batches.
    finally:
        for process in workers:
            if process.pid is not None:
                if process.is_alive():
                    process.terminate()
                process.join(timeout=5)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=2)
        write_json(output / "events.json", events_log)
    routed = np.zeros(len(frame), dtype=bool)
    if stage == "stage2_primary":
        routed = assemble_extras(work, frame, predictions)
        features = meta_features(frame, predictions, routed)
        p = tree_predict(meta["models"], features[meta["columns"]])
        write_submission(output / "submission.csv", sample, frame, apply_calibration(p, meta["calibration"]))
        if routed.any():
            stage = "stage3_partial_or_full"
    write_json(output / "run_report.json", {"stage": stage, "rows": len(frame), "routed_rows": int(routed.sum()),
        "elapsed_seconds": time.monotonic() - start, "budget_seconds": args.budget_seconds,
        "stage3_completed_any_rows": bool(routed.any()),
        "input_ids_sha256": digest(frame.id.tolist()), "config": config,
        "note": "A valid fallback file is not evidence that every model ran or that Kaggle accepted a submission."})
    print(json.dumps({"stage": stage, "submission": str(output / "submission.csv"), "routed_rows": int(routed.sum())}))


if __name__ == "__main__":
    main()
