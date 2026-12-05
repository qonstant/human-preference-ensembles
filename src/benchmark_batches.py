"""Measure per-family full-context training batches inside a two-GPU Slurm job.

Benchmarks discard their mutated weights. They never select on prediction
quality or alter the official data split. The subsequent pilots/full fits
load fresh base models.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .contracts import MODELS, PROTOCOL, encode_pair, file_digest, new_directory, write_json
from .tuning import EFFECTIVE_BATCH, candidates, choose_trial, settings_from_trial


def stress_tokens(ids, length):
    if not ids or length < 2 or len(ids) > length:
        raise ValueError("Invalid stress input")
    return (ids * ((length + len(ids) - 1) // len(ids)))[:length - 1] + [ids[-1]]


def benchmark_update(model, optimizer, ids, batch_size, encoder):
    import torch
    from .neural import logits_for
    optimizer.zero_grad(set_to_none=True)
    accumulation = EFFECTIVE_BATCH // batch_size
    batch = {"input_ids": ids.unsqueeze(0).repeat(batch_size, 1),
             "attention_mask": torch.ones((batch_size, len(ids)), dtype=torch.long, device=ids.device)}
    labels = torch.arange(batch_size, device=ids.device) % 3
    for _ in range(accumulation):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = logits_for(model, batch, encoder)
            loss = torch.nn.functional.cross_entropy(logits, labels, label_smoothing=0.0)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite benchmark loss")
        (loss / accumulation).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def run_family(args):
    import pandas as pd
    import torch
    from .data import fold_training, validate_prepared
    from .neural import make_model
    if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Benchmark worker requires exactly one GPU inside Slurm")
    gpu = torch.cuda.get_device_properties(0)
    if "A100" not in gpu.name or not 38 <= gpu.total_memory / 2**30 <= 42:
        raise RuntimeError("Expected one assigned A100 40GB GPU")
    validate_prepared(args.data)
    official = pd.read_parquet(args.data / "train_folds.parquet")
    external = pd.read_parquet(args.data / "external_dedup.parquet")
    train, validation = fold_training(official, external, 0)
    lengths = sum(train[c].str.len() for c in ("prompt", "response_a", "response_b"))
    row = train.loc[lengths.idxmax()].to_dict()
    del official, external, train, validation, lengths
    gc.collect()
    output = new_directory(args.output)
    info = {"protocol": PROTOCOL, "family": args.family, "attention": args.attention,
            "max_length": args.max_length, "gpu": gpu.name, "total_memory_bytes": gpu.total_memory,
            "manifest_sha256": file_digest(args.data / "manifest.json"),
            "benchmark_only_weights_discarded": True, "effective_batch_size": EFFECTIVE_BATCH,
            "memory_fraction": args.memory_fraction,
            "method": "Training-only full-context stress test; repeated training-side tokens, not a quality estimate",
            "warmup_updates": args.warmup_updates, "measured_updates": args.measured_updates}
    write_json(output / "run_info.json", info)
    trials = []
    started = time.monotonic()
    for checkpointing in ([False, True] if args.family == "modernbert" else [True]):
        if trials and time.monotonic() - started > args.max_family_seconds:
            break
        torch.manual_seed(42)
        model, tokenizer = make_model(args.base, args.family == "modernbert", training=True,
                                      attention=args.attention, gradient_checkpointing=checkpointing)
        ids = torch.tensor(stress_tokens(encode_pair(row, tokenizer, args.max_length,
                           args.family == "modernbert")["input_ids"], args.max_length),
                           dtype=torch.long, device="cuda:0")
        model.train()
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                    lr=2e-5 if args.family == "modernbert" else 1e-4, weight_decay=0.01)
        for batch_size in candidates(args.family):
            if trials and time.monotonic() - started > args.max_family_seconds:
                break
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            trial = {"batch_size": batch_size, "grad_accum": EFFECTIVE_BATCH // batch_size,
                     "gradient_checkpointing": checkpointing, "total_memory_bytes": gpu.total_memory}
            try:
                for _ in range(args.warmup_updates):
                    benchmark_update(model, optimizer, ids, batch_size, args.family == "modernbert")
                torch.cuda.synchronize()
                begin = time.monotonic()
                for _ in range(args.measured_updates):
                    benchmark_update(model, optimizer, ids, batch_size, args.family == "modernbert")
                torch.cuda.synchronize()
                seconds = time.monotonic() - begin
                peak = torch.cuda.max_memory_reserved()
                trial.update(status="ok" if peak <= gpu.total_memory * args.memory_fraction else "memory_margin",
                    elapsed_seconds=seconds, examples_per_second=args.measured_updates * EFFECTIVE_BATCH / seconds,
                    peak_reserved_bytes=peak, peak_allocated_bytes=torch.cuda.max_memory_allocated())
            except torch.cuda.OutOfMemoryError:
                optimizer.zero_grad(set_to_none=True)
                trial.update(status="oom")
            trials.append(trial)
            write_json(output / "trials.json", trials)
            print(json.dumps({"event": "batch_benchmark", "family": args.family, **trial}), flush=True)
            if trial["status"] in ("oom", "memory_margin"):
                break
        del model, optimizer, tokenizer, ids
        gc.collect()
        torch.cuda.empty_cache()
    chosen = choose_trial(trials, args.memory_fraction)
    result = {**info, "settings": settings_from_trial(chosen, args.family), "chosen_trial": chosen,
              "elapsed_seconds": time.monotonic() - started}
    write_json(output / "completed.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bases", type=Path)
    parser.add_argument("--family", choices=list(MODELS))
    parser.add_argument("--families", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--base")
    parser.add_argument("--attention", choices=["sdpa", "flash_attention_2"], default="sdpa")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--memory-fraction", type=float, default=0.90)
    parser.add_argument("--warmup-updates", type=int, default=1)
    parser.add_argument("--measured-updates", type=int, default=2)
    parser.add_argument("--max-family-seconds", type=int, default=1800)
    args = parser.parse_args()
    if (not 0 < args.memory_fraction < 1 or args.warmup_updates < 1 or args.measured_updates < 1
            or args.max_length != 2048 or args.max_family_seconds < 1):
        parser.error("Invalid benchmark configuration")
    if args.family:
        if not args.base:
            parser.error("Worker requires --base")
        run_family(args)
        return
    if not args.bases or not os.environ.get("SLURM_JOB_ID"):
        parser.error("Driver requires --bases inside Slurm")
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(devices) != 2 or not all(devices) or len(set(devices)) != 2:
        raise RuntimeError("Expose exactly two assigned GPUs to the benchmark driver")
    bases = json.loads(args.bases.read_text())
    if set(bases) != set(MODELS):
        raise ValueError("Expected all five model base paths")
    output = new_directory(args.output)
    selected = list(dict.fromkeys(args.families))
    for offset in range(0, len(selected), 2):
        processes = []
        try:
            for slot, family in enumerate(selected[offset:offset + 2]):
                command = [sys.executable, "-u", "-m", "src.benchmark_batches", "--family", family,
                    "--base", bases[family], "--data", str(args.data), "--output", str(output / family),
                    "--attention", args.attention, "--memory-fraction", str(args.memory_fraction),
                    "--max-family-seconds", str(args.max_family_seconds),
                    "--warmup-updates", str(args.warmup_updates), "--measured-updates", str(args.measured_updates)]
                log = (output / f"{family}.log").open("x")
                process = subprocess.Popen(command, env={**os.environ, "CUDA_VISIBLE_DEVICES": devices[slot]},
                                           stdout=log, stderr=subprocess.STDOUT)
                processes.append((process, log, family))
            failed = []
            for process, log, family in processes:
                if process.wait():
                    failed.append(family)
                log.close()
            if failed:
                raise RuntimeError(f"Benchmark failed; inspect preserved family logs: {failed}")
        finally:
            for process, log, _ in processes:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                log.close()
    reports = {family: json.loads((output / family / "completed.json").read_text()) for family in selected}
    write_json(output / "batch_settings.json", {"protocol": PROTOCOL, "attention": args.attention,
        "manifest_sha256": file_digest(args.data / "manifest.json"), "max_length": args.max_length,
        "bases_sha256": file_digest(args.bases),
        "families": {family: report["settings"] for family, report in reports.items()}})
    write_json(output / "completed.json", {"families": list(reports), "measured_gpu_results": True})


if __name__ == "__main__":
    main()
