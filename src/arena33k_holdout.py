"""One preserved official holdout, with only deduplicated Arena 33K augmentation."""
import argparse
import json
from pathlib import Path
import shutil

import pandas as pd

from .contracts import PROTOCOL, file_digest, new_directory, write_json
from .data import fold_training, validate_prepared
from .tuning import validate_settings

SOURCE = 'lmsys/chatbot_arena_conversations'


def derive(official_source, external_source, output):
    official_source, external_source = Path(official_source), Path(external_source)
    original = validate_prepared(official_source)
    external_manifest = validate_prepared(external_source)
    official = pd.read_parquet(official_source / 'train_folds.parquet')
    if file_digest(official_source / 'train_folds.parquet') != file_digest(external_source / 'train_folds.parquet'):
        raise ValueError('Official rows/fold bytes differ across prepared sources')
    external = pd.read_parquet(external_source / 'external_dedup.parquet')
    external = external[external.source.eq(SOURCE)].copy()
    available = len(external)
    external = external[~external.pair_hash.isin(official.pair_hash)]
    external = external.drop_duplicates('pair_hash', keep='first')
    excluded = set(official.loc[official.fold.eq(0), 'prompt_hash'])
    external = external[~external.prompt_hash.isin(excluded)].reset_index(drop=True)
    if external.empty:
        raise ValueError('No eligible cached Arena 33K rows; inspect source provenance before downloading')
    train, validation = fold_training(official, external, 0)
    if set(train.prompt_hash) & set(validation.prompt_hash):
        raise AssertionError('Validation prompt overlap')
    output = new_directory(output)
    shutil.copy2(official_source / 'train_folds.parquet', output / 'train_folds.parquet')
    # Preserve actual parent provenance, permitting explicit benchmark-setting reuse.
    shutil.copy2(official_source / 'manifest.json', output / 'parent_manifest.json')
    external.to_parquet(output / 'external_dedup.parquet', index=False)
    manifest = {**original, 'data_policy': 'arena33k_single_holdout', 'validation_fold': 0,
        'external_rows': len(external), 'external_revisions': {SOURCE: external_manifest['external_revisions'][SOURCE]},
        'parent_manifest_sha256': file_digest(official_source / 'manifest.json'),
        'external_parent_manifest_sha256': file_digest(external_source / 'manifest.json'),
        'counts': {'cached_33k_before_filtering': available, 'eligible_external': len(external),
                   'official_training': len(train)-len(external), 'validation': len(validation)},
        'prepared_sha256': {name: file_digest(output/name) for name in
                            ('train_folds.parquet', 'external_dedup.parquet')}}
    write_json(output / 'manifest.json', manifest)
    validate_prepared(output)
    return manifest


def reuse_batch_settings(prepared, settings, bases, output):
    """Reuse measured full-context batch sizes, clearly recording changed data scope."""
    prepared, settings, bases, output = map(Path, (prepared, settings, bases, output))
    manifest = validate_prepared(prepared)
    parent = prepared / 'parent_manifest.json'
    old = json.loads(settings.read_text())
    parent_info = json.loads(parent.read_text())
    if (old['protocol'] != PROTOCOL or old['max_length'] != 2048 or old['attention'] != 'sdpa'
            or old['manifest_sha256'] != file_digest(parent)
            or manifest['parent_manifest_sha256'] != file_digest(parent)
            or old['bases_sha256'] != file_digest(bases)
            or parent_info['prepared_sha256']['train_folds.parquet'] != file_digest(prepared/'train_folds.parquet')):
        raise ValueError('Cannot reuse batch settings: parent/base/backend mismatch')
    for config in old['families'].values():
        validate_settings(config)
    if output.exists():
        raise FileExistsError(output)
    write_json(output, {**old, 'manifest_sha256': file_digest(prepared/'manifest.json'),
        'reused_benchmark': {'source_settings_sha256': file_digest(settings),
         'original_manifest_sha256': old['manifest_sha256'],
         'note': 'Settings reused from prior full-context stress measurements; not a new benchmark or timing estimate'}})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--official-source', type=Path, required=True)
    p.add_argument('--external-source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--batch-settings', type=Path)
    p.add_argument('--bases', type=Path)
    args = p.parse_args()
    if bool(args.batch_settings) != bool(args.bases):
        p.error('--batch-settings and --bases must be supplied together')
    result = derive(args.official_source, args.external_source, args.output)
    if args.batch_settings:
        reuse_batch_settings(args.output, args.batch_settings, args.bases, args.output/'reused_batch_settings.json')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
