"""One-process/one-GPU supervised training and reusable offline loaders.

Heavy imports stay here so CPU data/probability tests run without CUDA packages.
No language-model vocabulary logits are materialized by the decoder classifier.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import time
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForCausalLM, AutoModelForSequenceClassification,
                          AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup)

from .contracts import (MODELS, PROTOCOL, TARGETS, encode_pair, swapped, probabilities,
                        base_fingerprint, file_digest, new_directory, save_predictions, write_json)
from .data import fold_training, validate_prepared, all_official_training
from .reporting import training_bar


class WeightedHead(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.layer_weights = nn.Parameter(torch.zeros(4))
        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(0.1)
        self.linear = nn.Linear(hidden_size, 3)

    def forward(self, hidden_states, attention_mask):
        # Correct for left or right padding, including EOS == PAD token IDs.
        positions = torch.arange(attention_mask.shape[1], device=attention_mask.device)
        last = positions.masked_fill(attention_mask == 0, -1).max(dim=1).values
        if (last < 0).any():
            raise ValueError("All-padding input")
        batch = torch.arange(len(last), device=last.device)
        states = torch.stack([state[batch, last].float() for state in hidden_states[-4:]])
        weights = self.layer_weights.softmax(0).view(4, 1, 1)
        return self.linear(self.dropout(self.norm((states * weights).sum(0))))


class MultiLayerSequenceClassifier(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        config = backbone.config
        self.head = WeightedHead(config.hidden_size).to(next(backbone.parameters()).device)

    def forward(self, input_ids, attention_mask):
        # The LoRA modules are installed in-place. Bypass only the vocabulary LM head.
        causal = self.backbone.get_base_model()
        states = causal.model(input_ids=input_ids, attention_mask=attention_mask,
                              output_hidden_states=True, use_cache=False, return_dict=True)
        return self.head(states.hidden_states, attention_mask)


class PairDataset(Dataset):
    def __init__(self, frame, tokenizer, encoder, max_length, augment=False, swap=False):
        self.rows = frame.to_dict("records")
        self.tokenizer, self.encoder, self.max_length = tokenizer, encoder, max_length
        self.augment, self.swap = augment, swap

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if self.swap or (self.augment and random.random() < 0.5):
            row = swapped(row)
        tokens = encode_pair(row, self.tokenizer, self.max_length, self.encoder)
        if "label" in row:
            tokens["labels"] = int(row["label"])
        return tokens


class Collator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, rows):
        rows = [dict(row) for row in rows]
        labels = [row.pop("labels") for row in rows] if "labels" in rows[0] else None
        batch = self.tokenizer.pad(rows, padding=True, pad_to_multiple_of=8, return_tensors="pt")
        if labels is not None:
            batch["labels"] = torch.tensor(labels, dtype=torch.long)
        return batch


def resolve_revision(base, revision=None):
    if Path(base).exists():
        return revision, {"local_path": str(Path(base).resolve()),
                          **base_fingerprint(base)}
    from huggingface_hub import HfApi
    sha = HfApi().model_info(base, revision=revision).sha
    return sha, {"hub_id": base, "revision": sha}


def load_encoder_classifier(source, **kwargs):
    """Use eager ModernBERT blocks; GPU auto-compilation needs system headers.

    This setting controls embeddings/MLPs, independently of SDPA attention.
    Pass it before construction for training, reload and offline inference.
    """
    model = AutoModelForSequenceClassification.from_pretrained(
        source, num_labels=3, reference_compile=False, **kwargs)
    if model.config.reference_compile is not False:
        raise RuntimeError("ModernBERT reference compilation must stay disabled")
    return model


def make_model(base, encoder, revision=None, training=False, bundle=None, offline=False, attention=None,
               precision=None, gradient_checkpointing=True):
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    dtype = precision or (torch.bfloat16 if training else torch.float16)
    attention = attention or "sdpa"
    if offline and (attention != "sdpa" or dtype != torch.float16):
        raise ValueError("Offline T4 inference requires SDPA")
    tokenizer_source = bundle if bundle is not None else base
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, revision=revision if bundle is None else None,
                                              local_files_only=offline, trust_remote_code=False)
    tokenizer.padding_side = "right" if encoder else "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    common = dict(torch_dtype=dtype, attn_implementation=attention, local_files_only=offline,
                  revision=revision, trust_remote_code=False)
    if encoder:
        model = load_encoder_classifier(bundle if bundle is not None else base, **common).to("cuda:0")
        model.config.problem_type = "single_label_classification"
        if training:
            if gradient_checkpointing:
                model.gradient_checkpointing_enable()
            else:
                model.gradient_checkpointing_disable()
    else:
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
        backbone = AutoModelForCausalLM.from_pretrained(base, quantization_config=quant,
                                                        device_map={"": 0}, **common)
        backbone.config.pad_token_id = tokenizer.pad_token_id
        backbone.config.use_cache = False
        if training:
            backbone = prepare_model_for_kbit_training(backbone, use_gradient_checkpointing=gradient_checkpointing)
            if bundle is None:
                raise ValueError("Continuation requires a saved adapter and head")
            backbone = PeftModel.from_pretrained(backbone, bundle, is_trainable=True, local_files_only=offline)
        else:
            if bundle is None:
                raise ValueError("Decoder inference requires adapter + custom head bundle")
            if dtype == torch.bfloat16:
                # Match PEFT training's FP32 non-quantized modules for reload parity.
                # T4 deployment intentionally keeps its non-quantized modules FP16.
                backbone = prepare_model_for_kbit_training(backbone, use_gradient_checkpointing=False)
            backbone = PeftModel.from_pretrained(backbone, bundle, is_trainable=False, local_files_only=offline)
        model = MultiLayerSequenceClassifier(backbone)
        if bundle is not None:
            state = torch.load(Path(bundle) / "custom_head.pt", map_location="cpu", weights_only=True)
            model.head.load_state_dict(state, strict=True)
    return model, tokenizer


def logits_for(model, batch, encoder):
    result = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    return result.logits.float() if encoder else result.float()


@torch.inference_mode()
def predict(model, tokenizer, frame, encoder, max_length=2048, batch_size=8, swap=False,
            deadline=None, reserve_seconds=120):
    """Sort by actual encoded length; restore row order. Incomplete passes raise."""
    dataset = PairDataset(frame, tokenizer, encoder, max_length, swap=swap)
    lengths = [len(dataset[i]["input_ids"]) for i in range(len(dataset))]
    order = np.argsort(-np.asarray(lengths), kind="stable")
    collator = Collator(tokenizer)
    output = np.empty((len(frame), 3), dtype=np.float64)
    model.eval()
    longest_batch = 0.0
    for offset in range(0, len(order), batch_size):
        if deadline is not None and time.monotonic() + max(reserve_seconds, longest_batch * 1.5) >= deadline:
            raise TimeoutError("Inference batch would consume finalization reserve")
        start = time.monotonic()
        indexes = order[offset:offset + batch_size]
        batch = {k: v.to("cuda:0") for k, v in collator([dataset[int(i)] for i in indexes]).items() if k != "labels"}
        with torch.autocast("cuda", dtype=torch.bfloat16 if model.training else torch.float16):
            logits = logits_for(model, batch, encoder)
        output[indexes] = logits.cpu().numpy()
        torch.cuda.synchronize()
        longest_batch = max(longest_batch, time.monotonic() - start)
    # BA is mapped back exactly once, at the artifact boundary.
    return output[:, [1, 0, 2]] if swap else output


def save_bundle(path, model, tokenizer, encoder, info):
    path.mkdir(parents=True, exist_ok=False)
    if encoder:
        model.save_pretrained(path, safe_serialization=True)
    else:
        model.backbone.save_pretrained(path, safe_serialization=True)
        torch.save(model.head.state_dict(), path / "custom_head.pt")
    tokenizer.save_pretrained(path)
    write_json(path / "bundle.json", info)


def train_main(encoder=False):
    parser = argparse.ArgumentParser(description="Independent fold classifier; invoke under Slurm")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--family", choices=list(MODELS), default="modernbert" if encoder else "qwen3_14b")
    parser.add_argument("--base", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--train-all", action="store_true", help="All official rows, no local validation; save final weights once")
    parser.add_argument("--validation-at-end", action="store_true", help="One fixed holdout; evaluate final checkpoint once")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=25, help="Optimizer updates between progress snapshots")
    parser.add_argument("--epochs", type=float, default=1.5)
    parser.add_argument("--continue-bundle", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--pilot-rows", type=int, default=0, help="Smoke test only: bounded train/validation rows")
    parser.add_argument("--attention", choices=["sdpa", "flash_attention_2"], default="sdpa")
    args = parser.parse_args()
    if args.epochs != 1.0 or not args.validation_at_end or args.train_all or args.fold != 0:
        parser.error("Continuation requires one additional epoch and the existing fold-0 holdout")
    if args.train_all and args.validation_at_end:
        parser.error("Choose all-data OR fixed-holdout evaluation")
    if args.train_all and (args.pilot_rows or args.fold != 0):
        parser.error("All-data training cannot use pilot rows or CV fold selection")
    if (args.family == "modernbert") != encoder or (not encoder and args.fold > 2):
        parser.error("Encoder/decoder family or requested fold is inconsistent")
    if (args.batch_size < 1 or args.grad_accum < 1 or args.epochs <= 0 or args.max_length % 8
            or not 0 <= args.workers <= 4 or args.log_every < 1):
        parser.error("Invalid batch/epoch/context configuration")
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("A100 training must execute inside a Slurm allocation")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA GPU per independent training process")
    if torch.cuda.get_device_capability(0)[0] < 8:
        raise RuntimeError("BF16 training requires an Ampere-or-later allocation")
    random.seed(42 + args.fold)
    np.random.seed(42 + args.fold)
    torch.manual_seed(42 + args.fold)
    validate_prepared(args.data)
    prior = json.loads((args.continue_bundle / "bundle.json").read_text())
    if (prior.get("family") != args.family or prior.get("fold") != 0
            or prior.get("training_scope") != "fixed_holdout_final" or prior.get("pilot")
            or prior.get("manifest_sha256") != file_digest(args.data / "manifest.json")
            or prior.get("max_length") != args.max_length
            or float(prior.get("arguments", {}).get("epochs", -1)) != 1.5
            or prior.get("class_order") != TARGETS):
        raise ValueError("Source bundle does not match the original job 20974 protocol")
    official = pd.read_parquet(args.data / "train_folds.parquet")
    external = pd.read_parquet(args.data / "external_dedup.parquet")
    train, val = (all_official_training(official, external) if args.train_all
                  else fold_training(official, external, args.fold))
    if args.pilot_rows:
        # Deterministic stratified bounded subset, not the first N rows of one class.
        def subset(df):
            return df.groupby("label", group_keys=False).head(max(1, args.pilot_rows // 3)).reset_index(drop=True)
        train, val = subset(train), subset(val)
    output = new_directory(args.output)
    revision, base_info = resolve_revision(args.base, args.revision)
    if any(prior.get("base", {}).get(k) != v for k, v in base_info.items()
           if k in ("config_sha256", "weights_sha256")):
        raise ValueError("Source checkpoint base fingerprint mismatch")
    info = {"protocol": PROTOCOL, "class_order": TARGETS, "family": args.family, "fold": None if args.train_all else args.fold,
            "training_scope": "all_official_no_validation" if args.train_all else ("fixed_holdout_final" if args.validation_at_end else "cross_validation"),
            "base": base_info, "max_length": args.max_length, "encoder": encoder,
            "manifest_sha256": file_digest(args.data / "manifest.json"), "pilot": bool(args.pilot_rows),
            "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "train_rows": len(train), "validation_rows": len(val)}
    info["continuation"] = {"source_bundle": str(args.continue_bundle.resolve()),
        "prior_epochs": 1.5, "additional_epochs": 1.0,
        "optimizer_state_restored": False, "sampler_state_restored": False,
        "note": "New optimizer, scheduler, and shuffle. Total exposure is approximately 2.5 epochs; per-row visits are not known."}
    write_json(output / "run_info.json", info)
    model, tokenizer = make_model(args.base, encoder, revision, training=True, bundle=args.continue_bundle, attention=args.attention,
                                   gradient_checkpointing=args.gradient_checkpointing)
    if not any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("Continuation loaded no trainable parameters")
    if not encoder and (not any(p.requires_grad for p in model.head.parameters()) or
                        not any(p.requires_grad for name, p in model.backbone.named_parameters() if "lora_" in name)):
        raise RuntimeError("Decoder continuation requires a trainable saved adapter and classification head")
    if "weights_sha256" not in base_info:
        from huggingface_hub import snapshot_download
        cached = snapshot_download(args.base, revision=revision, local_files_only=True)
        base_info.update(base_fingerprint(cached))
        write_json(output / "run_info.json", info)
    loader = DataLoader(PairDataset(train, tokenizer, encoder, args.max_length, augment=True),
                        batch_size=args.batch_size, shuffle=True, collate_fn=Collator(tokenizer),
                        **loader_options(args.workers))
    steps = math.ceil(len(loader) * args.epochs)
    optimizer_steps = math.ceil(steps / args.grad_accum)
    lr = 2e-5 if encoder else 1e-4
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, math.ceil(optimizer_steps * 0.05), optimizer_steps)
    evaluate_every = max(1, math.ceil(len(loader) * 0.25 / args.grad_accum))
    best, best_path, best_reference, history = math.inf, None, None, []
    tick = time.monotonic()
    processed_examples = 0
    validation_seconds = checkpoint_seconds = 0.0
    optimizer.zero_grad(set_to_none=True)
    iterator = iter(loader)
    progress_bar = training_bar(optimizer_steps, f"{args.family} {'all official' if args.train_all else f'fold {args.fold}'} train updates")
    update_loss_sum = torch.zeros((), device="cuda:0")
    update_examples = interval_examples = 0
    interval_loss_sum = 0.0
    last_validation = None
    for step in range(steps):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        model.train()
        batch = {k: v.to("cuda:0", non_blocking=True) for k, v in batch.items()}
        processed_examples += len(batch["labels"])
        accumulation_size = min(args.grad_accum, steps - (step // args.grad_accum) * args.grad_accum)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = logits_for(model, batch, encoder)
            loss = nn.functional.cross_entropy(z, batch["labels"], label_smoothing=0.0)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        update_loss_sum += loss.detach() * len(batch["labels"])
        update_examples += len(batch["labels"])
        (loss / accumulation_size).backward()
        if (step + 1) % args.grad_accum == 0 or step + 1 == steps:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            update = math.ceil((step + 1) / args.grad_accum)
            update_loss = float(update_loss_sum.item() / update_examples)
            interval_loss_sum += update_loss * update_examples
            interval_examples += update_examples
            update_loss_sum.zero_()
            update_examples = 0
            elapsed = time.monotonic() - tick
            train_elapsed = max(elapsed - validation_seconds - checkpoint_seconds, 1e-9)
            stats = {"loss": f"{update_loss:.4f}", "lr": f"{scheduler.get_last_lr()[0]:.2e}",
                     "ex/s": f"{processed_examples / train_elapsed:.2f}"}
            if last_validation is not None:
                stats["val_logloss"] = f"{last_validation:.5f}"
            progress_bar.set_postfix(stats, refresh=False)
            progress_bar.update(1)
            if update == 1 or update % args.log_every == 0 or step + 1 == steps:
                torch.cuda.synchronize()
                elapsed = time.monotonic() - tick
                train_elapsed = max(elapsed - validation_seconds - checkpoint_seconds, 1e-9)
                progress = {"event": "training_progress", "microstep": step + 1, "update": update,
                    "total_updates": optimizer_steps, "examples_seen": processed_examples,
                    "training_seconds": train_elapsed, "elapsed_seconds": elapsed,
                    "validation_seconds": validation_seconds, "checkpoint_seconds": checkpoint_seconds,
                    "examples_per_second": processed_examples / train_elapsed,
                    "training_loss_interval": interval_loss_sum / interval_examples,
                    "last_update_loss": update_loss, "learning_rate": scheduler.get_last_lr()[0],
                    "epoch": (step + 1) / len(loader), "validation_log_loss": last_validation,
                    "training_updates_eta_seconds": (optimizer_steps - update) * train_elapsed / update,
                    "batch_size": args.batch_size, "grad_accum": args.grad_accum,
                    "gradient_checkpointing": args.gradient_checkpointing,
                    "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                    "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}
                write_json(output / "progress.json", progress)
                with (output / "training_history.jsonl").open("a") as history_stream:
                    history_stream.write(json.dumps(progress) + "\n")
                interval_loss_sum = 0.0
                interval_examples = 0
                progress_bar.write(json.dumps(progress))
                sys.stdout.flush()
            if not (args.train_all or args.validation_at_end) and (update % evaluate_every == 0 or step + 1 == steps):
                # Selection eval uses the same BF16 compute as training.
                validation_start = time.monotonic()
                progress_bar.set_description(f"{args.family} fold {args.fold} validating", refresh=True)
                z = predict_bf16(model, tokenizer, val, encoder, args.max_length, args.batch_size, workers=args.workers)
                from sklearn.metrics import log_loss
                score = log_loss(val.label, probabilities(z), labels=[0, 1, 2])
                last_validation = score
                validation_seconds += time.monotonic() - validation_start
                history.append({"step": step + 1, "update": update, "validation_log_loss": score,
                                "elapsed_seconds": time.monotonic() - tick})
                write_json(output / "history.json", history)
                if score < best:
                    save_start = time.monotonic()
                    best, best_path = score, output / f"checkpoint_{step + 1}"
                    best_reference = z[:min(3, len(val))].copy()
                    save_bundle(best_path, model, tokenizer, encoder, info)
                    checkpoint_seconds += time.monotonic() - save_start
                progress_bar.write(json.dumps(history[-1]))
                progress_bar.set_description(f"{args.family} {'all official' if args.train_all else f'fold {args.fold}'} train updates", refresh=True)
                progress_bar.set_postfix(loss=f"{update_loss:.4f}", val_logloss=f"{score:.5f}")
                sys.stdout.flush()
    progress_bar.close()
    print(json.dumps({"event": "training_updates_finished", "note": "Final save/reload check pending" if args.train_all or args.validation_at_end else "OOF evaluation and checkpoint reload checks are still pending"}), flush=True)
    if args.train_all or args.validation_at_end:
        # Fixed training duration: no held-out selection, OOF scoring or BA passes.
        final_path = output / "checkpoint_final"
        probe = train.iloc[:min(3, len(train))].copy()
        reference = predict_bf16(model, tokenizer, probe, encoder, args.max_length, args.batch_size)
        save_bundle(final_path, model, tokenizer, encoder, info)
        del optimizer, scheduler, model, iterator, loader, batch, loss, update_loss_sum
        gc.collect()
        torch.cuda.empty_cache()
        model, tokenizer = reload_bf16(args.base, final_path, encoder, revision, args.attention)
        reloaded = predict_bf16(model, tokenizer, probe, encoder, args.max_length, args.batch_size)
        difference = float(np.max(np.abs(reference - reloaded)))
        if not np.allclose(reference, reloaded, atol=0.02, rtol=0.01):
            raise AssertionError(f"Final checkpoint reload parity failed: {difference}")
        validation_score = None
        if args.validation_at_end:
            from sklearn.metrics import log_loss
            validation_start = time.monotonic()
            z = predict_bf16(model, tokenizer, val, encoder, args.max_length, args.batch_size, workers=args.workers)
            validation_score = log_loss(val.label, probabilities(z), labels=[0, 1, 2])
            save_predictions(output / "validation_ab.npz", val, z, **info)
            write_json(output / "history.json", [{"update": optimizer_steps, "validation_log_loss": validation_score}])
            validation_seconds = time.monotonic() - validation_start
            print(json.dumps({"event": "final_holdout_evaluation", "validation_log_loss": validation_score,
                              "validation_rows": len(val), "validation_seconds": validation_seconds}), flush=True)
        write_json(output / "completed.json", {"final_bundle": str(final_path.resolve()),
            "training_scope": info["training_scope"], "validation_ab_log_loss": validation_score,
            "validation_seconds": validation_seconds, "checkpoint_selection": "fixed_duration_final",
            "train_rows": len(train), "validation_rows": len(val), "pilot": bool(args.pilot_rows),
            "elapsed_seconds": time.monotonic() - tick,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "reload_max_abs_logit_difference": difference,
            "reload_probe": "Up to 3 training rows; serialization check only, no validation score"})
        return
    # Reload saved adapter/head and verify actual logits before writing OOF artifacts.
    # BF16 reload is deliberate; deployment quantization parity is a separate T4 pilot.
    del optimizer, scheduler, model, iterator, loader, batch, loss, update_loss_sum
    gc.collect()
    torch.cuda.empty_cache()
    model, tokenizer = reload_bf16(args.base, best_path, encoder, revision, args.attention)
    z_ab = predict_bf16(model, tokenizer, val, encoder, args.max_length, args.batch_size, workers=args.workers)
    z_ba = predict_bf16(model, tokenizer, val, encoder, args.max_length, args.batch_size, swap=True, workers=args.workers)
    reload_difference = float(np.max(np.abs(best_reference - z_ab[:len(best_reference)])))
    if not np.allclose(best_reference, z_ab[:len(best_reference)], atol=0.02, rtol=0.01):
        raise AssertionError(f"Saved adapter/head reload parity failed: {reload_difference}")
    save_predictions(output / "oof_ab.npz", val, z_ab, **info)
    save_predictions(output / "oof_ba.npz", val, z_ba, **info)
    batch_difference = None
    if args.pilot_rows:
        ref = z_ab[:min(3, len(val))]
        del model
        gc.collect()
        torch.cuda.empty_cache()
        model, tokenizer = reload_bf16(args.base, best_path, encoder, revision, args.attention)
        repeated = predict_bf16(model, tokenizer, val.iloc[:len(ref)], encoder, args.max_length, 1)
        batch_difference = float(np.max(np.abs(ref - repeated)))
        if not np.allclose(ref, repeated, atol=0.15, rtol=0.02):
            raise AssertionError(f"Reload/batch parity failed: {batch_difference}")
    from sklearn.metrics import log_loss
    write_json(output / "completed.json", {"best_bundle": str(best_path.resolve()), "best_selection_log_loss": best,
        "oof_ab_log_loss": log_loss(val.label, probabilities(z_ab), labels=[0, 1, 2]),
        "elapsed_seconds": time.monotonic() - tick, "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "reload_max_abs_logit_difference": reload_difference,
        "batch_max_abs_logit_difference": batch_difference, "pilot": bool(args.pilot_rows)})


def reload_bf16(base, bundle, encoder, revision, attention):
    """Reload training precision, without creating a new adapter or resetting its head."""
    model, tokenizer = make_model(base, encoder, revision, training=False, bundle=bundle,
                                  attention=attention, precision=torch.bfloat16)
    return model, tokenizer


def loader_options(workers):
    options = {"num_workers": workers, "pin_memory": True}
    if workers:
        options.update(persistent_workers=True, multiprocessing_context="spawn", prefetch_factor=2)
    return options


@torch.inference_mode()
def predict_bf16(model, tokenizer, frame, encoder, max_length, batch_size, swap=False, workers=0):
    dataset = PairDataset(frame, tokenizer, encoder, max_length, swap=swap)
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=Collator(tokenizer), **loader_options(workers))
    model.eval()
    result = []
    with training_bar(len(loader), "Evaluation batches", unit="batch", leave=False) as bar:
        for batch in loader:
            batch = {k: v.to("cuda:0") for k, v in batch.items() if k != "labels"}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result.append(logits_for(model, batch, encoder).cpu().numpy())
            bar.update(1)
    z = np.concatenate(result).astype(np.float64)
    probabilities(z)
    return z[:, [1, 0, 2]] if swap else z
