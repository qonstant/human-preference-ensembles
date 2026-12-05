"""All-data mode uses no holdout, never produces OOF or repeats fold training."""
from argparse import Namespace
from pathlib import Path
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.data import all_official_training
from src.launch_matrix import training_command


def test_all_rows_are_used_without_mutating_preserved_folds():
    frame = pd.DataFrame({'id': list('abcde'), 'source': ['official'] * 5,
                          'label': [0, 1, 2, 0, 1], 'fold': range(5)})
    before = frame.copy(deep=True)
    train, validation = all_official_training(frame, frame.iloc[:0])
    assert list(train.id) == list(frame.id) and validation.empty
    pd.testing.assert_frame_equal(frame, before)
    with pytest.raises(ValueError, match='zero external'):
        all_official_training(frame, frame.iloc[:1])
    with pytest.raises(ValueError, match='unique official'):
        all_official_training(pd.concat([frame, frame.iloc[:1]]), frame.iloc[:0])


def test_command_explicitly_selects_all_data_without_pilot_or_cv(tmp_path):
    args = Namespace(data=tmp_path, mode='full', attention='sdpa', train_all=True)
    command = training_command(args, 'qwen3_14b', 0, tmp_path, tmp_path / 'out')
    assert '--train-all' in command and '--pilot-rows' not in command


@pytest.mark.parametrize("holdout", [False, True])
def test_actual_training_loop_skips_validation_and_saves_final(tmp_path, holdout):
    # Real CPU optimizer/backpropagation, with GPU placement and persistence mocked.
    # Isolated from native tree-library thread pools; no CUDA or model download.
    script = r'''
import contextlib, copy, json, os, sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from torch import nn
import src.neural as n
root=Path(sys.argv[1]); data=root/'data'; data.mkdir()
frame=pd.DataFrame({'id':[str(i) for i in range(15)], 'source':['official']*15,
 'label':[i%3 for i in range(15)], 'fold':[i%5 for i in range(15)],
 'prompt_hash':[str(i) for i in range(15)]})
frame.to_parquet(data/'train_folds.parquet',index=False)
frame.iloc[:0].to_parquet(data/'external_dedup.parquet',index=False)
(data/'manifest.json').write_text('{}')
class Model(nn.Module):
 def __init__(self): super().__init__(); self.linear=nn.Linear(1,3)
 def forward(self,input_ids,attention_mask):
  class Output: pass
  o=Output(); o.logits=self.linear(input_ids.float()); return o
model=Model(); saved={}; probes=[]
def dataset(frame,*args,**kwargs):
 return [{'input_ids':torch.tensor([1]),'attention_mask':torch.tensor([1]),'labels':torch.tensor(int(r.label))} for r in frame.itertuples()]
def save(path,model,tokenizer,encoder,info):
 path.mkdir(); saved['model']=copy.deepcopy(model)
 assert info['train_rows']==15 and info['validation_rows']==0 and info['fold'] is None
 assert info['training_scope']=='all_official_no_validation'
def probe(model,tokenizer,frame,*args,**kwargs):
 assert len(frame)<=3, 'Unexpected full validation/inference pass'
 probes.append(list(frame.id)); return np.zeros((len(frame),3))
original_to=torch.Tensor.to
original_zeros=torch.zeros
def cpu_to(self,*args,**kwargs):
 if args and isinstance(args[0],str) and args[0].startswith('cuda'): args=('cpu',*args[1:])
 return original_to(self,*args,**kwargs)
def zeros(*args,**kwargs):
 if str(kwargs.get('device','')).startswith('cuda'): kwargs['device']='cpu'
 return original_zeros(*args,**kwargs)
os.environ['SLURM_JOB_ID']='CPU-mock'
sys.argv=['train','--data',str(data),'--output',str(root/'out'),'--family','modernbert',
 '--base','unused','--train-all','--batch-size','3','--grad-accum','2','--workers','0']
with contextlib.ExitStack() as stack:
 for name,value in {'is_available':lambda:True,'device_count':lambda:1,
  'get_device_capability':lambda _: (8,0),'synchronize':lambda:None,'empty_cache':lambda:None,
  'max_memory_allocated':lambda:0,'max_memory_reserved':lambda:0}.items():
  stack.enter_context(patch.object(torch.cuda,name,value))
 for name,value in {'validate_prepared':lambda _: {}, 'resolve_revision':lambda *args:(None,{'weights_sha256':{}}),
  'make_model':lambda *args,**kwargs:(model,None),'PairDataset':dataset,
  'Collator':lambda _:torch.utils.data.default_collate,'save_bundle':save,
  'reload_bf16':lambda *args:(saved['model'],None), 'predict_bf16':probe,
  'save_predictions':lambda *args,**kwargs:(_ for _ in ()).throw(AssertionError('OOF forbidden'))}.items():
  stack.enter_context(patch.object(n,name,value))
 stack.enter_context(patch.object(torch.Tensor,'to',cpu_to))
 stack.enter_context(patch.object(torch,'zeros',zeros))
 stack.enter_context(patch.object(torch,'autocast',lambda *args,**kwargs:contextlib.nullcontext()))
 n.train_main(encoder=True)
record=json.loads((root/'out/completed.json').read_text())
assert record['validation_rows']==0 and record['train_rows']==15
assert record['checkpoint_selection']=='fixed_duration_final'
assert len(probes)==2 and probes[0]==probes[1]
assert not (root/'out/history.json').exists()
assert not list((root/'out').glob('oof*'))
assert (root/'out/checkpoint_final').is_dir()
progress=json.loads((root/'out/progress.json').read_text())
assert progress['update']==progress['total_updates'] and progress['validation_seconds']==0
assert progress['validation_log_loss'] is None
'''
    if holdout:
        script = script.replace("'--train-all'", "'--validation-at-end'")
        script = script.replace("info['train_rows']==15 and info['validation_rows']==0 and info['fold'] is None",
                                "info['train_rows']==12 and info['validation_rows']==3 and info['fold']==0")
        script = script.replace("'all_official_no_validation'", "'fixed_holdout_final'")
        script = script.replace("'save_predictions':lambda *args,**kwargs:(_ for _ in ()).throw(AssertionError('OOF forbidden'))",
                                "'save_predictions':__import__('src.contracts',fromlist=['save_predictions']).save_predictions")
        script = script.replace("record['validation_rows']==0 and record['train_rows']==15",
                                "record['validation_rows']==3 and record['train_rows']==12")
        script = script.replace("len(probes)==2 and probes[0]==probes[1]",
                                "len(probes)==3 and probes[0]==probes[1] and probes[2]==['0','5','10']")
        script = script.replace("assert not (root/'out/history.json').exists()",
                                "assert len(json.loads((root/'out/history.json').read_text()))==1\nassert abs(record['validation_ab_log_loss']-np.log(3))<1e-8\nassert (root/'out/validation_ab.npz').is_file()")
    result = subprocess.run([sys.executable, '-c', script, str(tmp_path)],
                            text=True, capture_output=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("single_split", [False, True])
def test_all_data_dispatches_exactly_five_models_two_at_a_time(tmp_path, monkeypatch, single_split):
    import src.launch_matrix as launcher
    from src.contracts import MODELS, file_digest, write_json
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'manifest.json').write_text('{}')
    bases = {}
    for family in MODELS:
        base = tmp_path / 'bases' / family
        base.mkdir(parents=True)
        (base / 'config.json').write_text('{}')
        bases[family] = str(base)
        pilot = tmp_path / 'pilot' / family / 'fold0'
        write_json(pilot / 'completed.json', {'pilot': True})
        write_json(pilot / 'run_info.json', {'manifest_sha256': file_digest(data/'manifest.json'),
                                           'arguments': {'attention': 'sdpa'}})
    write_json(tmp_path / 'bases.json', bases)
    events = []
    live = set()
    class Process:
        def __init__(self, command, env, **kwargs):
            assert ('--validation-at-end' if single_split else '--train-all') in command
            self.name = command[command.index('--family')+1]
            self.path = Path(command[command.index('--output')+1])
            assert self.path.name == ('fold0' if single_split else 'all')
            self.path.mkdir()
            self.code = None
            live.add(self.name)
            assert len(live) <= 2
            events.append((self.name, env['CUDA_VISIBLE_DEVICES']))
            bundle = self.path / 'checkpoint_final'
            bundle.mkdir()
            write_json(self.path/'run_info.json', {'manifest_sha256':file_digest(data/'manifest.json'),
                'family':self.name,'fold':0 if single_split else None,
                'training_scope':'fixed_holdout_final' if single_split else 'all_official_no_validation',
                'arguments':{'attention':'sdpa'}})
            write_json(self.path/'completed.json', {'pilot':False,'training_scope':'fixed_holdout_final' if single_split else 'all_official_no_validation',
                                                   'final_bundle':str(bundle)})
            if single_split:
                (self.path/'validation_ab.npz').write_bytes(b'fixture')
        def poll(self):
            if self.code is None:
                live.remove(self.name)
                self.code = 0
            return self.code
    monkeypatch.setattr(launcher.subprocess, 'Popen', Process)
    monkeypatch.setenv('SLURM_JOB_ID','cpu-test')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','owned0,owned1')
    monkeypatch.delenv('CASCADE_NOTEBOOK_SNAPSHOTS', raising=False)
    monkeypatch.setattr(sys, 'argv', ['launch','--mode','full','--single-split' if single_split else '--train-all',
        '--data',str(data),'--bases',str(tmp_path/'bases.json'),
        '--output',str(tmp_path/'full'),'--pilot-evidence',str(tmp_path/'pilot')])
    launcher.main()
    assert [name for name, _ in events] == launcher.TRAINING_ORDER
    assert events[:2] == [('qwen3_14b','owned0'),('qwen25_14b','owned1')]
    assert json.loads((tmp_path/'full/completed.json').read_text())['tasks'] == 5
