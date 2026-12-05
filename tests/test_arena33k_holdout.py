"""Preserve the fixed holdout and prove Arena-only, non-leaking augmentation."""
from argparse import Namespace
import json
from pathlib import Path

import pandas as pd
import pytest

from src.arena33k_holdout import SOURCE, derive, reuse_batch_settings
from src.contracts import PROTOCOL, file_digest, write_json
from src.data import fold_training
from src.launch_matrix import training_command


def prepared(path, official, external):
    path.mkdir()
    official.to_parquet(path/'train_folds.parquet',index=False)
    external.to_parquet(path/'external_dedup.parquet',index=False)
    write_json(path/'manifest.json', {'protocol':PROTOCOL,'official_rows':len(official),
        'external_rows':len(external),'external_revisions':{SOURCE:'pinned-revision'},
        'prepared_sha256':{name:file_digest(path/name) for name in
         ['train_folds.parquet','external_dedup.parquet']}})


def test_only_33k_no_pair_duplicates_or_validation_prompts(tmp_path):
    official=pd.DataFrame({'id':[str(i) for i in range(10)],'fold':[i%5 for i in range(10)],
        'source':['official']*10,'prompt_hash':[f'g{i}' for i in range(10)],
        'pair_hash':[f'p{i}' for i in range(10)],'label':[i%3 for i in range(10)]})
    external=pd.DataFrame([
        {'id':'good','source':SOURCE,'prompt_hash':'new','pair_hash':'new','label':0},
        {'id':'duplicate','source':SOURCE,'prompt_hash':'new','pair_hash':'new','label':0},
        {'id':'official-pair','source':SOURCE,'prompt_hash':'x','pair_hash':'p1','label':1},
        {'id':'val-prompt','source':SOURCE,'prompt_hash':'g0','pair_hash':'different','label':1},
        {'id':'wrong-source','source':'lmarena-ai/arena-human-preference-100k','prompt_hash':'new2','pair_hash':'new2','label':1}])
    prepared(tmp_path/'official',official,external.iloc[:0])
    prepared(tmp_path/'external',official,external)
    before=(tmp_path/'official/train_folds.parquet').read_bytes()
    manifest=derive(tmp_path/'official',tmp_path/'external',tmp_path/'derived')
    assert (tmp_path/'derived/train_folds.parquet').read_bytes()==before
    result=pd.read_parquet(tmp_path/'derived/external_dedup.parquet')
    assert list(result.id)==['good'] and manifest['external_rows']==1
    train,val=fold_training(official,result,0)
    assert len(val)==2 and len(train)==9 and not (set(train.prompt_hash)&set(val.prompt_hash))
    bases=tmp_path/'bases.json';bases.write_text('{}')
    settings=tmp_path/'settings.json'
    write_json(settings,{'protocol':PROTOCOL,'max_length':2048,'attention':'sdpa',
        'manifest_sha256':file_digest(tmp_path/'official/manifest.json'),'bases_sha256':file_digest(bases),
        'families':{'modernbert':{'batch_size':8,'grad_accum':4,'gradient_checkpointing':False}}})
    output=tmp_path/'reused.json'
    reuse_batch_settings(tmp_path/'derived',settings,bases,output)
    record=json.loads(output.read_text())
    assert record['reused_benchmark']['source_settings_sha256']==file_digest(settings)
    assert record['manifest_sha256']==file_digest(tmp_path/'derived/manifest.json')
    bases.write_text('{"changed":true}')
    with pytest.raises(ValueError,match='mismatch'):
        reuse_batch_settings(tmp_path/'derived',settings,bases,tmp_path/'invalid.json')


def test_single_split_command_has_only_end_validation(tmp_path):
    args=Namespace(data=tmp_path,mode='full',attention='sdpa',single_split=True)
    command=training_command(args,'qwen3_14b',0,tmp_path,tmp_path/'out')
    assert '--validation-at-end' in command and '--train-all' not in command
