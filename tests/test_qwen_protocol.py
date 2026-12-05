import numpy as np
import pandas as pd
import pytest

from baseline.bow import TARGETS
from qwen.protocol import (
    allocate_budget, assert_disjoint_roles, assign_roles, controller_features,
    encode_pair, trim_tokens,
)


def test_budget_keeps_both_responses_and_reuses_space():
    assert allocate_budget([1000, 1000, 1000], 100) == [25, 37, 38]
    assigned = allocate_budget([2, 1000, 1000], 100)
    assert sum(assigned) == 100 and abs(assigned[1] - assigned[2]) <= 1
    assert allocate_budget([1, 2, 3], 100) == [1, 2, 3]


def test_head_tail_truncation_preserves_exact_budget_and_marker():
    assert trim_tokens(list(range(20)), 8, [99, 98]) == [0, 1, 2, 99, 98, 17, 18, 19]
    with pytest.raises(ValueError):
        trim_tokens(list(range(20)), 1, [99, 98])


class CharacterTokenizer:
    eos_token_id = 1

    def encode(self, text, add_special_tokens=False):
        return [ord(char) + 10 for char in text]


def test_encoding_bounds_long_pairs_and_preserves_both_response_headers():
    row = {c: "abcdef" * 1000 for c in ("prompt", "response_a", "response_b")}
    tokenizer = CharacterTokenizer()
    encoded = encode_pair(row, tokenizer, max_length=512)
    assert len(encoded["input_ids"]) == 512
    assert encoded["truncated"] and encoded["input_ids"][-1] == 1
    decoded = "".join(chr(i - 10) for i in encoded["input_ids"][:-1])
    assert "Response A:" in decoded and "Response B:" in decoded
    assert decoded.count("[TRUNCATED]") == 3


def test_reproducible_roles_keep_prompt_groups_together():
    rows = [{"group": f"prompt {i // 2}", **{c: int(j == i % 3) for j, c in enumerate(TARGETS)}}
            for i in range(600)]
    frame = pd.DataFrame(rows)
    roles = assign_roles(frame)
    assert np.array_equal(roles, assign_roles(frame))
    assert_disjoint_roles(frame, roles)
    assert frame.assign(role=roles).groupby("group").role.nunique().max() == 1
    broken = roles.copy()
    broken[0] = "selection" if broken[1] != "selection" else "controller"
    with pytest.raises(ValueError, match="crosses"):
        assert_disjoint_roles(frame, broken)


def test_controller_features_use_only_probabilities():
    features = controller_features([[1 / 3] * 3, [1, 0, 0]])
    np.testing.assert_allclose(features["entropy"], [np.log(3), 0])
    np.testing.assert_allclose(features["margin"], [0, 1])
    with pytest.raises(ValueError):
        controller_features([[1, 1, 1]])
