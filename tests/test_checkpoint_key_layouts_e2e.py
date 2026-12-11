"""Adapters that load a transformers 4 checkpoint of a custom Qwen2.5-VL model type still get its weights on 5.x."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

from img_eval.models.blip3o import _BLIP3O_KEY_MAPPING


class _CustomConfig(Qwen2_5_VLConfig):
    model_type = "img_eval_blip3o_like"


class _CustomModel(Qwen2_5_VLForConditionalGeneration):
    config_class = _CustomConfig


def test_blip3o_checkpoint_layout_loads_the_language_model(tmp_path: Path) -> None:
    """Custom Qwen2.5-VL models map checkpoint keys correctly on transformers 5.x so language model weights
    load into the model rather than being left uninitialized."""
    config = _CustomConfig(
        text_config={"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2,
                     "num_key_value_heads": 1, "vocab_size": 128, "rope_scaling": {"type": "mrope",
                                                                                     "mrope_section": [2, 2, 4]}},
        vision_config={"depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2, "out_hidden_size": 32,
                       "fullatt_block_indexes": [0]},
    )
    torch.manual_seed(0)
    reference = _CustomModel(config).eval()
    # A transformers 4 checkpoint names the language model model.layers.*, model.embed_tokens.*, model.norm.*
    legacy = {key.replace("model.language_model.", "model."): value.contiguous()
              for key, value in reference.state_dict().items()}
    assert any(key.startswith("model.layers.") for key in legacy)
    save_file(legacy, str(tmp_path / "model.safetensors"))
    config.save_pretrained(tmp_path)

    loaded = _CustomModel.from_pretrained(tmp_path, key_mapping=_BLIP3O_KEY_MAPPING)

    for key, value in reference.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value), key
