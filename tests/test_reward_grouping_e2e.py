"""Group-aware reward sharding: a reward model that compares the images of one prompt (DreamSim) must see each
prompt's whole group on one rank and in one batch, for any world size and batch size."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
from PIL import Image

from img_eval.config import RewardConfig
from img_eval.evaluators.backends.accelerate_backend import AccelerateBackend
from img_eval.evaluators.mllm.base import ScoringRequest
from img_eval.evaluators.reward_adapter import RewardModelEvaluator
from img_eval.evaluators.reward_base import BaseRewardModel
from img_eval.evaluators.reward_registry import register_reward_model
from img_eval.utils.distributed import DistributedContext, shard_batches, shard_round_robin

# "a cat" is asked by two docs, so its group spans 8 requests that are not contiguous.
PROMPTS = ["a cat"] * 4 + ["a dog"] * 4 + ["a bird"] * 3 + ["a cat"] * 4
EXPECTED_GROUP_SIZE = {"a cat": 8.0, "a dog": 4.0, "a bird": 3.0}


@register_reward_model("test_group_size", supported_inference_backends=("accelerate",))
class _GroupSizeReward(BaseRewardModel):
    """Scores each image with how many same-prompt images were scored in the same call."""

    groups_by_prompt = True

    @classmethod
    def from_config(cls, cfg: RewardConfig, backend: object) -> _GroupSizeReward:
        return cls()

    def score(self, prompts: list[str], images: list[Image.Image]) -> list[float]:
        counts = Counter(prompts)
        return [float(counts[prompt]) for prompt in prompts]


def _context(rank: int, world_size: int) -> DistributedContext:
    return DistributedContext(
        enabled=world_size > 1, world_size=world_size, rank=rank, local_rank=rank, is_main_process=rank == 0
    )


def _requests(tmp_path: Path) -> list[ScoringRequest]:
    image_path = tmp_path / "image.png"
    Image.new("RGB", (8, 8), (10, 20, 30)).save(image_path)
    return [
        ScoringRequest(
            request_id=f"bench:{index:06d}:000:000",
            payload={
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_path", "image_path": str(image_path)},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ]
            },
        )
        for index, prompt in enumerate(PROMPTS)
    ]


@pytest.mark.parametrize("world_size", [1, 2, 3, 4])
@pytest.mark.parametrize("batch_size", [1, 3, 5, 64])
def test_grouped_reward_sees_whole_groups(tmp_path: Path, world_size: int, batch_size: int) -> None:
    config = RewardConfig.model_validate({"backend": "test_group_size", "inference_backend": "accelerate"})
    scorer = RewardModelEvaluator(backend=AccelerateBackend(config), reward_model=_GroupSizeReward())
    assert scorer.groups_by_prompt

    requests = _requests(tmp_path)
    scores: dict[str, float | None] = {}
    for rank in range(world_size):
        batches = shard_batches(requests, _context(rank, world_size), batch_size, group_key=scorer.request_group_key)
        for batch in batches:
            for response in scorer.generate_batch(batch):
                assert response.request_id not in scores
                scores[response.request_id] = response.score

    assert scores == {
        request.request_id: EXPECTED_GROUP_SIZE[prompt] for request, prompt in zip(requests, PROMPTS, strict=True)
    }


@pytest.mark.parametrize("world_size", [1, 2, 3])
@pytest.mark.parametrize("batch_size", [1, 4, 64])
def test_ungrouped_sharding_is_round_robin_with_fixed_batches(world_size: int, batch_size: int) -> None:
    items = list(range(23))
    seen: list[int] = []
    for rank in range(world_size):
        context = _context(rank, world_size)
        local = shard_round_robin(items, context)
        batches = shard_batches(items, context, batch_size)
        assert batches == [local[start : start + batch_size] for start in range(0, len(local), batch_size)]
        seen.extend(item for batch in batches for item in batch)
    assert sorted(seen) == items


def test_dreamsim_embeds_batch_size_images_at_a_time() -> None:
    """`backend_kwargs.batch_size` bounds DreamSim's forward passes (a call can hold a whole benchmark's images, e.g.
    GenEval's 2,212); the per-prompt diversity does not depend on it."""
    import torch

    from img_eval.evaluators.rewards.dreamsim import DreamSimRewardModel

    class FakeDreamSim:
        def __init__(self) -> None:
            self.batches: list[int] = []

        def embed(self, batch: torch.Tensor) -> torch.Tensor:
            self.batches.append(int(batch.shape[0]))
            return batch.flatten(1)

    def scorer(batch_size: int) -> DreamSimRewardModel:
        model = DreamSimRewardModel.__new__(DreamSimRewardModel)
        model.device, model.batch_size, model._model = "cpu", batch_size, FakeDreamSim()
        model._preprocess = lambda image: torch.tensor(image.getpixel((0, 0)), dtype=torch.float32)[None, :]
        return model

    prompts = ["a"] * 3 + ["b"] * 3
    images = [Image.new("RGB", (2, 2), (10 * i + 1, 3 * i + 2, 50 - i)) for i in range(6)]
    chunked, whole = scorer(2), scorer(99)
    assert chunked.score(prompts, images) == pytest.approx(whole.score(prompts, images))
    assert chunked._model.batches == [2, 2, 2] and whole._model.batches == [6]


def test_dreamsim_loads_without_the_github_api_and_one_process_at_a_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DreamSim downloads model assets without unauthenticated GitHub API rate limits, synchronizing multi-GPU
    ranks with a file lock."""
    import torch

    dreamsim = pytest.importorskip("dreamsim")
    from img_eval.evaluators.rewards import dreamsim as dreamsim_module

    def rate_limited(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("asked the GitHub API")

    monkeypatch.setattr(torch.hub, "_validate_not_a_forked_repo", rate_limited)

    def fake_dreamsim(pretrained: bool, device: str, cache_dir: str) -> tuple[object, object]:
        torch.hub._validate_not_a_forked_repo("facebookresearch", "dino", "main")  # what torch.hub.load does on a miss
        assert (Path(cache_dir) / ".img_eval_download.lock").exists()  # loading under the lock
        return torch.nn.Identity(), lambda image: image

    monkeypatch.setattr(dreamsim, "dreamsim", fake_dreamsim)  # the backend imports it when the model is built
    dreamsim_module.DreamSimRewardModel(device="cpu", cache_dir=str(tmp_path))
    assert torch.hub._validate_not_a_forked_repo is rate_limited  # restored afterwards
