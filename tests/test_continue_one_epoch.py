"""Check saved-weight continuation without importing CUDA libraries into other tests."""
import argparse
import subprocess
import sys
from src.continue_matrix import training_command


def test_launcher_uses_original_bundle_and_one_epoch(tmp_path):
    args = argparse.Namespace(data=tmp_path/'data', attention='sdpa', mode='full',
        single_split=True, train_all=False, source_root=tmp_path/'original', family_settings={})
    command = training_command(args, 'qwen3_8b', 0, '/base', tmp_path/'output')
    assert command[command.index('--epochs')+1] == '1'
    assert command[command.index('--continue-bundle')+1] == str(tmp_path/'original/qwen3_8b/fold0/checkpoint_final')
    assert '--validation-at-end' in command and 'src.continue_entry' in command


def test_decoder_loads_saved_trainable_adapter_and_head(tmp_path):
    # Isolate native Torch and LightGBM libraries on macOS.
    script = r'''
import argparse, sys
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn
import src.neural_continue as n
root = Path(sys.argv[1])
class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([1.]))
        self.config = argparse.Namespace(hidden_size=4)
class Tok:
    pad_token_id = 0
    eos_token_id = 0
    padding_side = 'left'
saved = Backbone()
expected = n.WeightedHead(4)
with torch.no_grad(): expected.linear.weight.fill_(3)
torch.save(expected.state_dict(), root/'custom_head.pt')
seen = {}
def adapter_load(model, bundle, **kwargs):
    seen['path'] = str(bundle)
    seen.update(kwargs)
    return model
with patch.object(n.AutoTokenizer, 'from_pretrained', return_value=Tok()), \
     patch.object(n.AutoModelForCausalLM, 'from_pretrained', return_value=saved), \
     patch.object(n, 'BitsAndBytesConfig', lambda **kw: None), \
     patch('peft.prepare_model_for_kbit_training', lambda model, **kw: model), \
     patch('peft.PeftModel.from_pretrained', side_effect=adapter_load), \
     patch('peft.get_peft_model', side_effect=AssertionError('Must not create a new adapter')):
    model, _ = n.make_model('/base', False, training=True, bundle=root, gradient_checkpointing=False)
assert seen['path'] == str(root) and seen['is_trainable'] is True
torch.testing.assert_close(model.head.linear.weight, expected.linear.weight)
'''
    result = subprocess.run([sys.executable, '-c', script, str(tmp_path)], capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
