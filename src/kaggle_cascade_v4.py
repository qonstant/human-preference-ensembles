"""Experimental deadline-aware Kaggle cascade. Not validated on Kaggle GPUs.

Workers are independent processes: each sees exactly one physical GPU as cuda:0.
A per-row uniform fallback keeps the output well formed, but is not a quality guarantee.
"""
from __future__ import annotations
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import numpy as np
import pandas as pd
from .contracts import TARGETS, probabilities
from .kaggle_blend import WEIGHTS, validate_paths

FAST = ('modernbert', 'qwen3_8b', 'llama31_8b')
SLOW = ('qwen3_14b', 'qwen25_14b')
BATCHES = {'modernbert': 16, 'qwen3_8b': 8, 'llama31_8b': 8,
           'qwen3_14b': 4, 'qwen25_14b': 4}


def difficulty(preds):
    """Entropy plus mean pairwise Jensen-Shannon divergence, per row."""
    arr = np.asarray(preds, dtype=float)
    if arr.ndim != 3 or arr.shape[2] != 3 or not np.isfinite(arr).all():
        raise ValueError('Expected finite model x row x class probabilities')
    arr = np.clip(arr, 1e-12, 1); arr /= arr.sum(axis=2, keepdims=True)
    mean = arr.mean(axis=0)
    ent = -(mean * np.log(mean)).sum(axis=1)
    pairs = []
    for i in range(len(arr)):
        for j in range(i + 1, len(arr)):
            mid = (arr[i] + arr[j]) / 2
            pairs.append(((arr[i] * np.log(arr[i] / mid)).sum(axis=1) +
                          (arr[j] * np.log(arr[j] / mid)).sum(axis=1)) / 2)
    return ent + (np.mean(pairs, axis=0) if pairs else 0)


def rank_rows(predictions, ids):
    available = [predictions[k] for k in FAST if k in predictions and np.isfinite(predictions[k]).all()]
    if not available:
        raise ValueError('No complete Tier 1 model is available for routing')
    score = difficulty(available)
    order = np.lexsort((np.asarray(ids).astype(str), -score))
    rank = np.empty(len(order), dtype=float)
    rank[order] = np.arange(len(order)) / max(len(order) - 1, 1)
    return order, rank


def blend(predictions, rank, coverage=.45, low=.45, high=.60):
    """Weighted logarithmic opinion pool; partial per-row outputs permitted."""
    if not 0 <= coverage <= 1 or not 0 <= low <= high <= 1:
        raise ValueError('Invalid cascade parameters')
    n = len(rank)
    logs = np.zeros((n, 3)); mass = np.zeros(n)
    tier2_share = np.interp(rank, [min(.1, max(coverage, 1e-9)), max(coverage, .100000001)], [high, low])
    tier2_share[rank > coverage] = 0
    # A missing tier is automatically renormalized row-by-row.
    for family, p in predictions.items():
        p = np.asarray(p, dtype=float)
        if family not in WEIGHTS or p.shape != (n, 3):
            raise ValueError('Invalid model prediction shape or name')
        valid = np.isfinite(p).all(axis=1) & (p >= 0).all(axis=1) & (p.sum(axis=1) > 0)
        share = tier2_share if family in SLOW else 1 - tier2_share
        share = share * WEIGHTS[family] / sum(WEIGHTS[x] for x in (SLOW if family in SLOW else FAST))
        weight = np.where(valid, share, 0)
        norm = np.where(valid[:, None], p, 1 / 3)
        norm = norm / norm.sum(axis=1, keepdims=True)
        logs += weight[:, None] * np.log(np.clip(norm, 1e-6, 1))
        mass += weight
    output = np.full((n, 3), 1/3, dtype=float)
    ok = mass > 0
    output[ok] = probabilities(logs[ok] / mass[ok, None])
    return output, int((~ok).sum())


def replay_oof(predictions, labels, ids, coverage=.45, low=.45, high=.60):
    """Evaluate an already-aligned holdout, not automatically an independent OOF test."""
    from sklearn.metrics import log_loss
    order, rank = rank_rows(predictions, ids)
    partial = {k: np.array(v, copy=True) for k, v in predictions.items()}
    selected = np.zeros(len(ids), dtype=bool)
    selected[order[:int(np.ceil(len(ids) * coverage))]] = True
    for k in SLOW:
        if k in partial: partial[k][~selected] = np.nan
    cascade, fallback = blend(partial, rank, coverage, low, high)
    full = sum(WEIGHTS[k] * predictions[k] for k in WEIGHTS)
    return {'cascade_log_loss': float(log_loss(labels, cascade, labels=[0, 1, 2])),
            'full_probability_blend_log_loss': float(log_loss(labels, full, labels=[0, 1, 2])),
            'coverage': coverage, 'uniform_fallback_rows': fallback}


def _save(path, result):
    tmp = str(path) + '.partial'
    with open(tmp, 'wb') as f: np.save(f, result)
    os.replace(tmp, path)


def _worker(config):
    # CUDA_VISIBLE_DEVICES is set by the parent before this Python process starts.
    import torch
    from .data import load_official
    from . import neural
    from transformers import AutoConfig, AutoModelForSequenceClassification
    def encoder_loader(source, **kwargs):
        config = AutoConfig.from_pretrained(source, local_files_only=True, trust_remote_code=False)
        config.reference_compile = False; config.num_labels = 3
        return AutoModelForSequenceClassification.from_pretrained(source, config=config, **kwargs)
    neural.load_encoder_classifier = encoder_loader
    family = config['family']; encoder = family == 'modernbert'
    indices = np.load(config['indices'], allow_pickle=False)
    result = np.full((config['n'], 3), np.nan)
    start = time.monotonic(); model = tokenizer = None
    try:
        frame = load_official(config['test_path'], labeled=False).iloc[indices].reset_index(drop=True)
        model, tokenizer = neural.make_model(config['base'], encoder, bundle=config['bundle'], offline=True)
        model.eval(); loaded = time.monotonic()
        print(f'{family}: load_seconds={loaded-start:.1f}', flush=True)
        dataset = neural.PairDataset(frame, tokenizer, encoder, config['max_length'])
        encoded = []
        for i in range(len(dataset)):
            if time.monotonic() >= config['deadline']: break
            encoded.append(dataset[i])
        # Encode once and process longest first. Results are assigned to original row positions.
        # For expensive readers, retain difficulty priority between windows so
        # a deadline cannot silently favour long, easier selected examples.
        if family in SLOW:
            order = []
            for first in range(0, len(encoded), 128):
                order.extend(sorted(range(first, min(first + 128, len(encoded))),
                                    key=lambda i: -len(encoded[i]['input_ids'])))
        else:
            order = sorted(range(len(encoded)), key=lambda i: -len(encoded[i]['input_ids']))
        collate = neural.Collator(tokenizer); offset = 0; batch_size = BATCHES[family]
        infer_start = time.monotonic(); completed = 0; batches = 0; last_save = infer_start
        row_limit = len(order)
        while offset < row_limit and time.monotonic() < config['deadline']:
            items = order[offset:min(offset+batch_size, row_limit)]
            try:
                batch = {k:v.to('cuda:0') for k,v in collate([encoded[i] for i in items]).items() if k != 'labels'}
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
                    z = neural.logits_for(model, batch, encoder)
                result[indices[items]] = probabilities(z.cpu().numpy())
                torch.cuda.synchronize(); del batch, z
            except torch.cuda.OutOfMemoryError:
                gc.collect(); torch.cuda.empty_cache()
                if batch_size == 1: raise
                batch_size = max(1, batch_size // 2)
                print(f'{family}: OOM; retrying batch size {batch_size}', flush=True)
                continue
            offset += len(items); completed += len(items); batches += 1
            now = time.monotonic()
            if batches == 5:
                rate = completed / max(now - infer_start, 1e-6)
                affordable = int(max(0, config['deadline'] - now) * rate * .8)
                if family in SLOW:
                    row_limit = min(row_limit, completed + affordable)
                print(f'{family}: rows_per_sec={rate:.4f} affordable_additional_rows~{affordable}; estimated 25000-row seconds={25000/rate:.1f}', flush=True)
            if now-last_save >= 30:
                _save(config['output'], result); last_save = now
        print(f'{family}: scored={completed}/{len(indices)} inference_seconds={time.monotonic()-infer_start:.1f}', flush=True)
    except Exception as exc:
        print(f'{family}: stage failed: {type(exc).__name__}: {exc}', flush=True)
    finally:
        _save(config['output'], result)
        del model, tokenizer
        gc.collect(); torch.cuda.empty_cache()


# These weights were fitted on the 2048-token selection subset, and are
# experimental outside the replay's original 85%/5% routing proportions.
CONDITIONAL_WEIGHTS = {'easy': {'modernbert': 0.07645813663761113, 'qwen3_8b': 0.44906599587673757, 'llama31_8b': 0.4744758674856513}, 'qwen25_only': {'modernbert': 0.0971823046858129, 'qwen3_8b': 0.3040745223538846, 'llama31_8b': 0.17611046514818132, 'qwen25_14b': 0.42263270781212126}, 'qwen3_only': {'modernbert': 0.09895694597791753, 'qwen3_8b': 0.30495937907245707, 'llama31_8b': 0.21431736746763258, 'qwen3_14b': 0.38176630748199286}, 'both': {'modernbert': 0.11657609413771651, 'qwen3_8b': 0.022695337599033017, 'llama31_8b': 0.0, 'qwen3_14b': 0.4885025649129823, 'qwen25_14b': 0.3722260033502681}}

def conditional_blend(predictions, n):
    """Select fitted weights by available readers; renormalize missing models."""
    available = {}
    for k, p in predictions.items():
        p = np.asarray(p, dtype=float)
        if k not in WEIGHTS or p.shape != (n, 3):
            raise ValueError('Invalid family or prediction shape')
        available[k] = np.isfinite(p).all(axis=1) & (p >= 0).all(axis=1) & (p.sum(axis=1) > 0)
    q3 = available.get('qwen3_14b', np.zeros(n, dtype=bool))
    q25 = available.get('qwen25_14b', np.zeros(n, dtype=bool))
    groups = [('easy', ~(q3 | q25)), ('qwen25_only', q25 & ~q3),
              ('qwen3_only', q3 & ~q25), ('both', q3 & q25)]
    result = np.zeros((n, 3)); mass = np.zeros(n)
    for group, mask in groups:
        for family, weight in CONDITIONAL_WEIGHTS[group].items():
            if family not in predictions: continue
            valid = mask & available[family]
            rows = np.flatnonzero(valid)
            if len(rows):
                p = np.asarray(predictions[family])[rows]
                result[rows] += weight * p / p.sum(axis=1, keepdims=True)
                mass[rows] += weight
    ok = mass > 0
    result[ok] /= mass[ok, None]
    result[~ok] = 1/3
    print(f'Coverage groups: easy={int((~(q3|q25)).sum())} qwen25_only={int((q25&~q3).sum())} qwen3_only={int((q3&~q25).sum())} both={int((q3&q25).sum())}', flush=True)
    return result, int((~ok).sum())

def run(models, test_path, sample_path, output_path, *, start_time=None,
        limit=0, benchmark_rows=0, stage_seconds=30300, max_length=1024):
    """Experimental best-effort deadline, not a runtime or quality guarantee."""
    from .data import load_official
    start = start_time if start_time is not None else time.monotonic()
    if max_length < 64 or max_length > 2048:
        raise ValueError('max_length must be between 64 and the trained limit of 2048')
    finish = start + 30300 - 900
    output_path = Path(output_path)
    if (limit or benchmark_rows) and output_path.name == 'submission.csv':
        raise ValueError('A partial run may not write submission.csv')
    if output_path.exists(): raise FileExistsError(output_path)
    manifest = validate_paths(models)
    frame = load_official(test_path, labeled=False)
    if limit or benchmark_rows: frame = frame.iloc[:limit or benchmark_rows].copy()
    sample = pd.read_csv(sample_path, dtype={'id': str})
    if limit or benchmark_rows: sample = sample[sample.id.isin(frame.id.astype(str))]
    ids = pd.Index(frame.id.astype(str))
    if ids.has_duplicates or sample.id.duplicated().any() or set(ids) != set(sample.id.astype(str)):
        raise ValueError('Test/sample IDs do not match')
    preds = {}; n = len(frame)
    module_root = str(Path(__file__).resolve().parent.parent)
    pythonpath = os.pathsep.join(filter(None, [module_root, os.environ.get('PYTHONPATH', '')]))
    envbase = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                   TOKENIZERS_PARALLELISM='false', PYTHONPATH=pythonpath)
    # A subprocess can be terminated if a CUDA call or model load hangs.
    with tempfile.TemporaryDirectory(prefix='lmsys-cascade-') as tmp:
        def stage(families, indices):
            active = []
            for device, family in enumerate(families):
                if time.monotonic() >= finish: break
                ipath = Path(tmp)/f'{family}-indices.npy'; np.save(ipath, indices)
                opath = Path(tmp)/f'{family}-pred.npy'
                deadline = min(finish, time.monotonic() + stage_seconds) if family in SLOW else finish
                config = dict(family=family, base=str(models[family]['base']), bundle=str(models[family]['bundle']),
                              test_path=str(test_path), indices=str(ipath), output=str(opath), n=n,
                              deadline=deadline, max_length=max_length)
                cpath = Path(tmp)/f'{family}.json'; cpath.write_text(json.dumps(config))
                env = dict(envbase, CUDA_VISIBLE_DEVICES=str(device))
                proc = subprocess.Popen([sys.executable, '-m', 'src.kaggle_cascade_v4', '--worker', str(cpath)], env=env)
                active.append((family, proc, opath, deadline))
            for family, proc, opath, deadline in active:
                try: proc.wait(timeout=max(0, deadline-time.monotonic()))
                except subprocess.TimeoutExpired:
                    proc.kill(); proc.wait(); print(f'{family}: deadline reached; worker stopped', flush=True)
                if opath.exists(): preds[family] = np.load(opath, allow_pickle=False)
                print(f'{family}: worker_exit={proc.returncode}; rows_saved={int(np.isfinite(preds[family]).all(axis=1).sum()) if family in preds else 0}', flush=True)
        all_rows = np.arange(n)
        stage(FAST[:2], all_rows); stage(FAST[2:], all_rows)
        try:
            order, rank = rank_rows(preds, ids)
            # Both GPU workers receive the full uncertainty-ranked queue.
            # They stop at the deadline and periodically save partial output.
            stage(SLOW, order)
        except ValueError as exc:
            print(f'Routing unavailable: {exc}; producing best-effort fallback', flush=True)
            rank = np.ones(n)
        result, fallback = conditional_blend(preds, n)
        print(f'Uniform fallback rows: {fallback}; manifest={manifest}', flush=True)
        if fallback:
            raise RuntimeError(f'{fallback} rows have no usable model predictions; refusing to write a submission')
        values = pd.DataFrame(result, index=ids, columns=TARGETS)
        out = sample[['id']].copy(); out[TARGETS] = values.loc[sample.id.astype(str)].to_numpy()
        if not np.isfinite(out[TARGETS].to_numpy()).all() or not np.allclose(out[TARGETS].sum(axis=1), 1):
            raise ValueError('Invalid output probabilities')
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open('x') as f: out.to_csv(f, index=False)
        print(f'Wrote {len(out)} rows to {output_path}; elapsed={time.monotonic()-start:.1f}s', flush=True)
    return {'fallback_rows': fallback, 'model_rows': {k:int(np.isfinite(v).all(axis=1).sum()) for k,v in preds.items()}}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--worker')
    p.add_argument('--oof_replay', help='NPZ with ids, labels and one Nx3 probability array per family')
    p.add_argument('--coverage', type=float, default=.45)
    p.add_argument('--low', type=float, default=.45)
    p.add_argument('--high', type=float, default=.60)
    a = p.parse_args()
    if bool(a.worker) == bool(a.oof_replay):
        p.error('Choose exactly one of --worker and --oof_replay')
    if a.worker:
        _worker(json.loads(Path(a.worker).read_text()))
    else:
        with np.load(a.oof_replay, allow_pickle=False) as data:
            arrays = {k: data[k] for k in WEIGHTS}
            print(json.dumps(replay_oof(arrays, data['labels'], data['ids'], a.coverage, a.low, a.high), indent=2))
