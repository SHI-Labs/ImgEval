"""emu35's patched Emu3 attention (it adds the Q/K norms Emu3.5 has) uses the KV cache.

The decoder layer hands the cache to the attention module by keyword, and transformers renamed that keyword
(``past_key_values`` -> ``cache`` in 5.24). A forward that misses it attends to the current token only: generation
still runs and returns noise. Decoding token by token with the cache must equal one pass over the whole sequence.
"""

from __future__ import annotations

import pytest
import torch
from transformers import Emu3ForCausalLM, Emu3TextConfig
from transformers.models.emu3.modeling_emu3 import Emu3Attention

from img_eval.models.emu35 import _patch_emu3_qk_norm


@pytest.fixture
def qk_norm_model(monkeypatch: pytest.MonkeyPatch) -> Emu3ForCausalLM:
    # Registered with monkeypatch so the class is restored after the test.
    monkeypatch.setattr(Emu3Attention, "__init__", Emu3Attention.__init__)
    monkeypatch.setattr(Emu3Attention, "forward", Emu3Attention.forward)
    monkeypatch.setattr(Emu3Attention, "_img_eval_qk_norm", False, raising=False)
    _patch_emu3_qk_norm()
    torch.manual_seed(0)
    config = Emu3TextConfig(
        vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=4, max_position_embeddings=64, pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    model = Emu3ForCausalLM(config).eval()
    assert hasattr(model.model.layers[0].self_attn, "q_norm")
    return model


@torch.no_grad()
def test_patched_attention_decodes_with_the_kv_cache(qk_norm_model: Emu3ForCausalLM) -> None:
    model = qk_norm_model
    ids = torch.randint(3, 97, (1, 12))
    full = model(ids).logits

    # As _Emu35ImageLogitsProcessor runs its unconditional branch: a prefix, then one token at a time.
    out = model(ids[:, :6], use_cache=True)
    for position in range(6, 12):
        out = model(ids[:, position : position + 1], past_key_values=out.past_key_values, use_cache=True)
        assert torch.allclose(out.logits[:, -1], full[:, position], atol=1e-5), f"cache ignored at {position}"

    # As the conditional branch runs: generate() manages the cache itself.
    generated = model.generate(ids[:, :6], max_new_tokens=6, do_sample=False, pad_token_id=0)
    greedy = ids[:, :6]
    while greedy.shape[1] < generated.shape[1]:
        greedy = torch.cat([greedy, model(greedy).logits[:, -1].argmax(-1, keepdim=True)], dim=1)
    assert generated.tolist() == greedy.tolist()
