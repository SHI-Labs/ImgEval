"""Accelerate/local reward backend for evaluator runtimes."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PIL import Image

from img_eval.config import RewardConfig
from img_eval.evaluators.backends.base import BackendOperation, BackendRequest, BackendResponse, BaseBackend
from img_eval.evaluators.reward_base import BaseRewardModel

if TYPE_CHECKING:
    from img_eval.utils.progress import ProgressSink


class AccelerateBackend(BaseBackend):
    """Backend that executes in-process reward-model scoring."""

    def __init__(self, cfg: RewardConfig) -> None:
        self.cfg = cfg
        self._reward_model: BaseRewardModel | None = None

    def bind_reward_model(self, reward_model: BaseRewardModel) -> None:
        """Bind the accelerate reward model instance after config-driven construction."""
        self._reward_model = reward_model

    def close(self) -> None:
        if self._reward_model is not None:
            self._reward_model.close()

    def supports_operation(self, operation: BackendOperation) -> bool:
        return operation == "reward_score"

    def infer_batch(
        self,
        requests: list[BackendRequest],
        progress: ProgressSink | None = None,
    ) -> list[BackendResponse]:
        if not requests:
            return []

        prompts: list[str] = []
        images: list[Image.Image] = []
        request_ids: list[str] = []

        for request in requests:
            if request.operation != "reward_score":
                raise ValueError(
                    "AccelerateBackend only supports operation='reward_score'; "
                    f"received operation={request.operation!r} request_id={request.request_id}"
                )

            prompt_raw = request.payload.get("prompt")
            image_raw = request.payload.get("image")
            if prompt_raw is None:
                raise ValueError(f"Reward request payload missing 'prompt' for request_id={request.request_id}")
            if not isinstance(image_raw, Image.Image):
                raise TypeError(
                    "Reward request payload missing PIL image for "
                    f"request_id={request.request_id}; received {type(image_raw).__name__}"
                )

            request_ids.append(request.request_id)
            prompts.append(str(prompt_raw))
            images.append(image_raw)

        if self._reward_model is None:
            raise RuntimeError("AccelerateBackend has no bound reward model instance")

        scores = self._reward_model.score(prompts, images)
        if len(scores) != len(request_ids):
            raise RuntimeError(
                f"Reward backend returned mismatched score count: expected {len(request_ids)} got {len(scores)}"
            )

        responses: list[BackendResponse] = []
        for request_id, score in zip(request_ids, scores, strict=True):
            value = float(score)
            responses.append(
                BackendResponse(
                    request_id=request_id,
                    operation="reward_score",
                    text=str(value),
                    score=value,
                    raw=value,
                )
            )
            if progress is not None:
                progress.update()

        return responses
