"""Schedule at most two independent single-GPU processes inside ONE Slurm job."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .contracts import MODELS, PROTOCOL, file_digest, new_directory, write_json
from .tuning import validate_settings

TRAINING_ORDER = ["qwen3_14b", "qwen25_14b", "modernbert", "qwen3_8b", "llama31_8b"]


def build_tasks(families, mode, folds=None):
    families = list(dict.fromkeys(families))
    if mode == "pilot":
        return [(family, 0) for family in families]
    if folds is not None and any(k > 2 for k in folds) and any(f != "modernbert" for f in families):
        raise ValueError("Decoder folds are limited to 0, 1, 2")
    # Complete a first checkpoint for each reader before additional folds.
    return [(family, fold) for fold in (sorted(set(folds)) if folds is not None else range(5))
            for family in families if fold < (5 if family == "modernbert" else 3)]


def training_command(args, family, fold, base, destination):
    """Pass the selected backend explicitly to every independent reader."""
    settings = getattr(args, "family_settings", {}).get(family,
        {"batch_size": 1, "grad_accum": 32, "gradient_checkpointing": True, "workers": 0})
    validate_settings(settings)
    command = [sys.executable, "-u", "-m", "src.continue_entry",
               "--family", family, "--fold", str(fold), "--base", str(base),
               "--data", str(args.data), "--output", str(destination),
               "--batch-size", str(settings["batch_size"]), "--grad-accum", str(settings["grad_accum"]),
               "--attention", args.attention, "--workers", str(settings.get("workers", 0)),
               "--gradient-checkpointing" if settings["gradient_checkpointing"] else "--no-gradient-checkpointing"]
    command += ["--continue-bundle", str(args.source_root / family / "fold0" / "checkpoint_final"), "--epochs", "1"]
    if getattr(args, "train_all", False):
        command += ["--train-all"]
    if getattr(args, "single_split", False):
        command += ["--validation-at-end"]
    if args.mode == "pilot":
        command += ["--pilot-rows", "48", "--epochs", "0.25"]
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--bases", type=Path, required=True, help="family -> absolute local model directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--attention", choices=["sdpa", "flash_attention_2"], default="sdpa",
                        help="SDPA uses PyTorch directly; FlashAttention-2 requires its separate installed extension")
    parser.add_argument("--pilot-evidence", type=Path, help="Required for full matrix: completed per-family pilot directory")
    parser.add_argument("--batch-settings", type=Path, help="Measured per-family settings from the batch benchmark")
    parser.add_argument("--families", nargs="+", choices=list(MODELS), default=TRAINING_ORDER)
    parser.add_argument("--folds", nargs="+", type=int, choices=range(5), help="Explicit full-training folds; e.g. --folds 0")
    parser.add_argument("--continue-completed", action="store_true", help="Append tasks or skip complete folds; interrupted-fold optimizer resume is unsupported")
    parser.add_argument("--early-report", action="store_true", help="Evaluate ModernBERT + Qwen3-8B as soon as their full fold-0 fits complete")
    parser.add_argument("--train-all", action="store_true", help="One all-official fit per family; no validation or OOF stages")
    parser.add_argument("--single-split", action="store_true", help="Train once per family on fold-0 training rows; validate final checkpoint once")
    parser.add_argument("--source-root", type=Path, required=True, help="Original job 20974 full directory")
    args = parser.parse_args()
    if args.mode != "full" or not args.single_split or args.continue_completed:
        parser.error("One-epoch weight continuation requires a new full --single-split output")
    if not args.source_root.is_dir():
        parser.error("Original full-run directory is missing")
    if args.single_split and (args.train_all or args.mode != "full" or args.folds or args.early_report):
        parser.error("--single-split requires full mode, no train-all/folds/early-report")
    if args.train_all and (args.mode != "full" or args.folds or args.early_report):
        parser.error("--train-all requires full mode without --folds or --early-report")
    args.families = list(dict.fromkeys(args.families))
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("GPU matrix must execute within a Slurm allocation")
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(devices) != 2 or not all(devices) or len(set(devices)) != 2:
        raise RuntimeError("Expected exactly two assigned GPUs in CUDA_VISIBLE_DEVICES")
    bases = json.loads(args.bases.read_text())
    args.family_settings = {}
    if args.batch_settings:
        tuned = json.loads(args.batch_settings.read_text())
        if (tuned["protocol"] != PROTOCOL or tuned["attention"] != args.attention
                or tuned["max_length"] != 2048
                or tuned["manifest_sha256"] != file_digest(args.data / "manifest.json")
                or tuned["bases_sha256"] != file_digest(args.bases)
                or not set(args.families).issubset(tuned["families"])):
            raise ValueError("Batch benchmark provenance mismatch")
        args.family_settings = {name: validate_settings(config) for name, config in tuned["families"].items()}
    for family in args.families:
        if not Path(bases[family]).is_absolute() or not (Path(bases[family]) / "config.json").is_file():
            raise FileNotFoundError(f"Missing local base for {family}")
    if args.mode == "full":
        if args.pilot_evidence is None:
            parser.error("Full matrix requires --pilot-evidence after reviewing pilot outputs")
        for family in args.families:
            folder = args.pilot_evidence / family / "fold0"
            report = json.loads((folder / "completed.json").read_text())
            info = json.loads((folder / "run_info.json").read_text())
            if not report["pilot"] or info["manifest_sha256"] != file_digest(args.data / "manifest.json"):
                raise ValueError("Pilot provenance mismatch")
            if info["arguments"].get("attention") != args.attention:
                raise ValueError("Pilot attention backend differs from the requested full run")
            if args.batch_settings:
                settings = args.family_settings[family]
                for key in ("batch_size", "grad_accum", "gradient_checkpointing", "workers"):
                    if info["arguments"].get(key) != settings[key]:
                        raise ValueError(f"Pilot batch settings differ for {family}: {key}")
    tasks = ([(family, 0) for family in args.families] if args.train_all or args.single_split
             else build_tasks(args.families, args.mode, args.folds))
    signature = {"mode": args.mode, "manifest_sha256": file_digest(args.data / "manifest.json"),
                 "bases_sha256": file_digest(args.bases), "attention": args.attention}
    signature["continuation_source"] = str(args.source_root.resolve())
    signature["additional_epochs"] = 1.0
    signature["optimizer_state_restored"] = False
    if args.train_all:
        signature["training_scope"] = "all_official_no_validation"
    if args.single_split:
        signature["training_scope"] = "fixed_holdout_final"
    previous = None
    if args.continue_completed:
        output = args.output
        previous = json.loads((output / "matrix.json").read_text())
        if any(previous.get(k) != value for k, value in signature.items()):
            raise ValueError("Continuation data/base/backend mismatch")
    else:
        output = new_directory(args.output)
    planned = [tuple(x) for x in previous["tasks"]] if previous else []
    planned += [task for task in tasks if task not in planned]
    settings = {**(previous.get("family_settings", {}) if previous else {}), **args.family_settings}
    def destination_for(family, fold):
        return output / family / ("all" if args.train_all else f"fold{fold}")
    def log_for(family, fold):
        return output / family / ("all.log" if args.train_all else f"fold{fold}.log")
    def completed(family, fold):
        folder = destination_for(family, fold)
        if not (folder / "completed.json").exists():
            return False
        info = json.loads((folder / "run_info.json").read_text())
        result = json.loads((folder / "completed.json").read_text())
        if (info["manifest_sha256"] != signature["manifest_sha256"] or info["family"] != family
                or info["fold"] != (None if args.train_all else fold) or result["pilot"] != (args.mode == "pilot")
                or info["arguments"]["attention"] != args.attention):
            raise ValueError("Existing completed checkpoint provenance mismatch")
        if args.train_all and (info.get("training_scope") != "all_official_no_validation"
                or result.get("training_scope") != "all_official_no_validation"
                or not Path(result.get("final_bundle", "__missing__")).is_dir()):
            raise ValueError("All-data completion must include a verified final bundle")
        if args.single_split and (info.get("training_scope") != "fixed_holdout_final"
                or result.get("training_scope") != "fixed_holdout_final"
                or not (folder / "validation_ab.npz").is_file()
                or not Path(result.get("final_bundle", "__missing__")).is_dir()):
            raise ValueError("Fixed-holdout completion needs final weights and held-out predictions")
        if family in args.family_settings:
            for key, value in args.family_settings[family].items():
                if info["arguments"].get(key) != value:
                    raise ValueError("Existing checkpoint batch settings mismatch")
        return True
    pending = []
    for family, fold in planned:
        if completed(family, fold):
            continue
        if destination_for(family, fold).exists() or log_for(family, fold).exists():
            raise RuntimeError("Interrupted fold cannot resume optimizer state; use a new output directory")
        pending.append((family, fold))
    if previous:
        write_json(output / f"matrix_before_{os.environ['SLURM_JOB_ID']}.json", previous)
        if (output / "completed.json").exists():
            (output / "completed.json").rename(output / f"completed_before_{os.environ['SLURM_JOB_ID']}.json")
    write_json(output / "matrix.json", {**signature, "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "tasks": planned, "devices": devices, "bases": bases, "family_settings": settings})
    def early_report():
        if (args.early_report and args.mode == "full" and not (output / "early_pair").exists()
                and completed("modernbert", 0) and completed("qwen3_8b", 0)):
            subprocess.run([sys.executable, "-m", "src.early_results", "--data", str(args.data),
                "--matrix", str(output), "--fold", "0", "--families", "modernbert", "qwen3_8b",
                "--output", str(output / "early_pair")], check=True,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    # This coordinator runs INSIDE Slurm. A free GPU takes the next task
    # immediately; it does not wait for the slower reader on the other GPU.
    active = {}
    try:
        early_report()
        while pending or active:
            for slot in range(2):
                if slot in active or not pending:
                    continue
                family, fold = pending.pop(0)
                destination = destination_for(family, fold)
                destination.parent.mkdir(exist_ok=True, parents=True)
                command = training_command(args, family, fold, bases[family], destination)
                log = log_for(family, fold).open("x")
                process = subprocess.Popen(command, env={**os.environ, "CUDA_VISIBLE_DEVICES": devices[slot]},
                                           stdout=log, stderr=subprocess.STDOUT)
                active[slot] = (process, log, family, fold, command)
            changed = False
            for slot, (process, log, family, fold, command) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                log.close()
                del active[slot]
                if code or not completed(family, fold):
                    write_json(output / "failed.json", {"command": command, "exit_code": code,
                        "message": "Missing application completion marker" if not code else "Nonzero exit"})
                    raise RuntimeError("Matrix stopped after failed task; inspect preserved logs")
                changed = True
                early_report()
                if args.mode == "full":
                    from .reporting import snapshot_after_fold
                    snapshot_after_fold(args.data, output, family, fold)
            if active and not changed:
                time.sleep(0.5)
    finally:
        for process, log, *_ in active.values():
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            log.close()
    write_json(output / "completed.json", {"tasks": len(planned), "mode": args.mode,
                                           "scope": "Only the tasks listed in matrix.json"})


if __name__ == "__main__":
    main()
