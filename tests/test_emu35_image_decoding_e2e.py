from __future__ import annotations

from types import SimpleNamespace

import torch

from img_eval.models.emu35 import (
    _BOI_ID,
    _EOI_ID,
    _EOL_ID,
    _IMG_ID,
    _VISUAL_OFFSET,
    _Emu35ImageLogitsProcessor,
)

VOCAB = _VISUAL_OFFSET + 8
HEADER = [10, 11, 12]  # stands in for the tokenized "2*3"


class _UnconditionalBranch:
    """Fake model for the guidance branch: records its inputs, prefers visual code 0."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[int], bool]] = []

    def __call__(self, ids, past_key_values=None, use_cache=True):
        self.calls.append((ids[0].tolist(), past_key_values is not None))
        logits = torch.zeros(1, ids.shape[1], VOCAB)
        logits[0, -1, _VISUAL_OFFSET] = 4.0
        return SimpleNamespace(logits=logits, past_key_values="cache")


def _decode(guidance_scale: float) -> tuple[list[int], _UnconditionalBranch]:
    branch = _UnconditionalBranch()
    processor = _Emu35ImageLogitsProcessor(
        model=branch,
        unconditional_ids=torch.tensor([[1, 2]]),
        header_ids=HEADER,
        height=2,
        width=3,
        guidance_scale=guidance_scale,
        image_sampling=(0, 1.0, 1.0),
        text_sampling=(0, 1.0, 1.0),
    )
    ids = torch.tensor([[7, 8]])
    generated: list[int] = []
    for _ in range(14):
        scores = torch.zeros(1, VOCAB)
        scores[0, _VISUAL_OFFSET + 5] = 2.0  # what the conditional branch prefers among visual codes
        scores[0, _VISUAL_OFFSET + 6] = 1.0
        if not generated:
            scores[0, _BOI_ID] = 1.0  # the model opens the image right after the prompt
        token = int(processor(ids, scores).argmax(-1))
        generated.append(token)
        ids = torch.cat([ids, torch.tensor([[token]])], dim=1)
        if token == _EOI_ID:
            break
    return generated, branch


def test_emu35_decoding_forces_upstream_image_layout_and_guides_visual_tokens() -> None:
    generated, branch = _decode(guidance_scale=3.0)

    # Text phase masks visual codes (the conditional favourite) so BOI wins, then the size header and IMG are forced.
    assert generated[:5] == [_BOI_ID, *HEADER, _IMG_ID]
    rows = generated[5:]
    assert rows[3] == _EOL_ID and rows[7] == _EOI_ID  # EOL after each row except the last, then EOI
    visual = rows[:3] + rows[4:7]
    # Guided log-probs: 3 * (cond - uncond) + uncond favours code 5 (cond) over code 0 (uncond's favourite).
    assert visual == [_VISUAL_OFFSET + 5] * 6

    # The unconditional branch starts from its own prompt and then follows every image-phase token with its cache.
    first_ids, first_cached = branch.calls[0]
    assert first_ids == [1, 2, _BOI_ID] and not first_cached
    assert all(cached and len(ids) == 1 for ids, cached in branch.calls[1:])
    assert [ids[0] for ids, _ in branch.calls[1:]] == generated[1:-1]


def test_emu35_decoding_without_guidance_skips_the_unconditional_branch() -> None:
    generated, branch = _decode(guidance_scale=1.0)

    assert generated[:5] == [_BOI_ID, *HEADER, _IMG_ID]
    assert generated[-1] == _EOI_ID and generated.count(_EOL_ID) == 1
    assert branch.calls == []
