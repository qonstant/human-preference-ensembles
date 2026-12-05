import numpy as np
from src.kaggle_cascade_v4 import conditional_blend


def test_dynamic_model_availability_keeps_valid_probabilities():
    # Four rows have 3, 4 (each 14B), and 5 available readers.
    base=np.tile([.2,.3,.5],(4,1))
    p={k:base.copy() for k in ('modernbert','qwen3_8b','llama31_8b','qwen3_14b','qwen25_14b')}
    p['qwen3_14b'][[0,2]]=np.nan
    p['qwen25_14b'][[0,1]]=np.nan
    result,missing=conditional_blend(p,4)
    assert missing==0
    np.testing.assert_allclose(result,base)


def test_missing_all_predictions_is_reported():
    result,missing=conditional_blend({},2)
    assert missing==2
    np.testing.assert_allclose(result,np.full((2,3),1/3))
