"""Sequential five-model offline inference for job 20974; experimental on T4."""
import gc
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .contracts import TARGETS, base_fingerprint, probabilities
from .data import load_official

WEIGHTS = {'qwen3_14b': 0.3032650444558793, 'qwen25_14b': 0.34085339003326215,
           'qwen3_8b': 0.16601931358679603, 'llama31_8b': 0.12097975689864893,
           'modernbert': 0.0688824950254136}


def validate_paths(models):
    if set(models) != set(WEIGHTS):
        raise ValueError('Exactly the five fitted models must be provided')
    manifests = set()
    for family, entry in models.items():
        base, bundle = Path(entry['base']), Path(entry['bundle'])
        info = json.loads((bundle/'bundle.json').read_text())
        if (info.get('family') != family or info.get('class_order') != TARGETS or info.get('fold') != 0
                or info.get('training_scope') != 'fixed_holdout_final' or info.get('pilot')
                or info.get('max_length') != 2048):
            raise ValueError(f'Wrong checkpoint metadata for {family}')
        manifests.add(info['manifest_sha256'])
        # ModernBERT is saved in full; its bundle loads directly without the base.
        # Decoder bases must match the precise training base shards.
        if family != 'modernbert':
            actual = base_fingerprint(base)
            if any(info['base'].get(k) != v for k, v in actual.items()):
                raise ValueError(f'Base fingerprint mismatch for {family}')
    if len(manifests) != 1: raise ValueError('Mixed training manifests')
    return manifests.pop()


def run(models, test_path, sample_path, output_path, batch_size=2, limit=0):
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    if batch_size < 1 or limit < 0: raise ValueError('Invalid batch or limit')
    output_path = Path(output_path)
    if limit and output_path.name == 'submission.csv':
        raise ValueError('A partial pilot cannot create submission.csv')
    if output_path.exists(): raise FileExistsError(output_path)
    manifest = validate_paths(models)
    import torch
    from .neural import make_model, predict
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Expose exactly one CUDA GPU to this sequential worker')
    frame = load_official(test_path, labeled=False)
    if limit: frame = frame.iloc[:limit].copy()
    sample = pd.read_csv(sample_path, dtype={'id':str})
    if limit: sample = sample[sample.id.isin(frame.id.astype(str))].copy()
    ids = pd.Index(frame.id.astype(str))
    if ids.has_duplicates or sample.id.duplicated().any() or set(ids) != set(sample.id.astype(str)):
        raise ValueError('Test/sample ID mismatch')
    total = np.zeros((len(frame), 3), dtype=np.float64)
    timings = {}
    for family, weight in WEIGHTS.items():
        entry = models[family]; start = time.monotonic()
        model, tokenizer = make_model(str(entry['base']), family == 'modernbert',
                                      bundle=entry['bundle'], offline=True)
        loaded = time.monotonic()
        logits = predict(model, tokenizer, frame, family == 'modernbert', max_length=2048, batch_size=batch_size)
        total += weight * probabilities(logits)
        timings[family] = {'load_seconds': loaded-start, 'inference_seconds': time.monotonic()-loaded}
        print(f'{family}: {timings[family]}', flush=True)
        del model, tokenizer, logits
        gc.collect(); torch.cuda.empty_cache()
    if not np.isfinite(total).all() or (total < 0).any() or not np.allclose(total.sum(axis=1), 1):
        raise ValueError('Invalid blended probabilities')
    values = pd.DataFrame(total, index=ids, columns=TARGETS)
    result = sample[['id']].copy(); result[TARGETS] = values.loc[sample.id.astype(str)].to_numpy()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('x') as f: result.to_csv(f, index=False)
    print(f'Wrote {len(result)} rows; training manifest {manifest}; pilot={bool(limit)}')
    return timings
