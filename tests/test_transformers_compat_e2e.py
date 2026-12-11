"""The transformers 5 compatibility shims give vendored transformers 4 code the values it expects."""

from __future__ import annotations

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast
from transformers.cache_utils import DynamicCache

from img_eval.models._transformers5_compat import install_all


@pytest.fixture(autouse=True)
def _shims() -> None:
    install_all()


def _filled_cache() -> tuple[DynamicCache, list[tuple[torch.Tensor, torch.Tensor]]]:
    cache = DynamicCache()
    layers = []
    for layer_idx in range(2):
        keys = torch.full((1, 2, 3, 4), float(layer_idx + 1))
        values = torch.full((1, 2, 3, 4), float(-(layer_idx + 1)))
        cache.update(keys, values, layer_idx)
        layers.append((keys, values))
    return cache, layers


def test_to_legacy_cache_returns_the_keys_and_values_of_a_filled_cache() -> None:
    """`DynamicCache.to_legacy_cache()` is one `(keys, values)` pair per layer, as in transformers 4, read from the
    layers of the transformers 5 cache (which has no `key_cache` / `value_cache`)."""
    cache, layers = _filled_cache()

    legacy = cache.to_legacy_cache()

    assert len(legacy) == 2
    for (keys, values), (expected_keys, expected_values) in zip(legacy, layers):
        assert torch.equal(keys, expected_keys) and torch.equal(values, expected_values)


def test_a_legacy_cache_round_trips() -> None:
    cache, layers = _filled_cache()

    restored = DynamicCache.from_legacy_cache(cache.to_legacy_cache())

    assert restored.get_seq_length() == cache.get_seq_length() == 3
    assert restored.seen_tokens == restored.get_usable_length(1) == 3
    assert DynamicCache().seen_tokens == DynamicCache().get_usable_length() == 0
    for (keys, values), (expected_keys, expected_values) in zip(restored.to_legacy_cache(), layers):
        assert torch.equal(keys, expected_keys) and torch.equal(values, expected_values)


def _tokenizer() -> PreTrainedTokenizerFast:
    vocabulary = {"<unk>": 0, "<pad>": 1, "hello": 2}
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocabulary, unk_token="<unk>")), unk_token="<unk>", pad_token="<pad>"
    )


def test_additional_special_tokens_can_be_assigned() -> None:
    """Transformers 4 code assigns `tokenizer.additional_special_tokens`: the shim's property stores the tokens,
    makes them special (transformers 5 calls them `extra_special_tokens`) and reads them back."""
    tokenizer = _tokenizer()

    tokenizer.additional_special_tokens = ["<image>", "<mask_1>"]

    assert tokenizer.additional_special_tokens == ["<image>", "<mask_1>"]
    assert tokenizer.extra_special_tokens == ["<image>", "<mask_1>"]
    assert {"<image>", "<mask_1>"} <= set(tokenizer.all_special_tokens)

    tokenizer.additional_special_tokens = []
    assert tokenizer.additional_special_tokens == [] and tokenizer.extra_special_tokens == []


def test_additional_special_tokens_reads_the_added_tokens_until_assigned() -> None:
    tokenizer = _tokenizer()
    tokenizer.add_special_tokens({"extra_special_tokens": ["<image>"]})

    assert tokenizer.additional_special_tokens == ["<image>"]
