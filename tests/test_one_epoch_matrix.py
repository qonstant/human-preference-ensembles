import argparse
from pathlib import Path
import pytest
from src.one_epoch_matrix import one_epoch_command


def params():
    return argparse.Namespace(data=Path('/data'),attention='sdpa',mode='full',
        single_split=True,train_all=False,family_settings={})


def test_one_epoch_starts_original_fresh_trainer():
    command=one_epoch_command(params(),'qwen3_14b',0,'/base',Path('/new'))
    assert command[command.index('--epochs')+1]=='1'
    assert command[command.index('--base')+1]=='/base'
    assert '--validation-at-end' in command
    assert '--continue-bundle' not in command
    assert 'src.04_train_llm' in command


def test_no_pilot_or_wrong_fold():
    a=params();a.mode='pilot'
    with pytest.raises(ValueError):one_epoch_command(a,'modernbert',0,'/base',Path('/new'))
    a=params()
    with pytest.raises(ValueError):one_epoch_command(a,'modernbert',1,'/base',Path('/new'))
