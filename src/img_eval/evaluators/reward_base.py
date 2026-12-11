"""Reward-model evaluator abstractions and runtime helpers."""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING, Any, ClassVar

from PIL import Image

from img_eval.evaluators.backends.base import BackendRequest, BackendResponse

if TYPE_CHECKING:
    from img_eval.config import RewardConfig
    from img_eval.evaluators.backends.base import BaseBackend
    from img_eval.utils.progress import ProgressSink


class BaseRewardModel(abc.ABC):
    """Unified reward-model abstraction for both accelerate and OpenAI inference backends."""

    # True when score() compares the images of one prompt with each other (e.g. diversity): the framework then
    # never splits a prompt's requests across ranks or batches.
    groups_by_prompt: ClassVar[bool] = False

    # Packages the backend needs that an install of img_eval can lack (an extra, a package installed apart), under
    # the names they are imported by, and the command that installs them. A launch file that names the backend is
    # rejected when it is loaded if one of them cannot be found. Import them where the model is built, not at the
    # top of the backend's module: the module is imported to read this declaration.
    required_packages: ClassVar[tuple[str, ...]] = ()
    install_command: ClassVar[str] = ""

    # YAML dtype string -> torch.dtype, shared by every backend. Filled when the first backend class is defined, so
    # importing this module (config validation, judge-only runs) does not import torch.
    _DTYPE_MAP: ClassVar[dict[str, Any]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if not BaseRewardModel._DTYPE_MAP:
            import torch

            BaseRewardModel._DTYPE_MAP.update({
                "float32": torch.float32,
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
            })

    @staticmethod
    def _resolve_device(device: str) -> str:
        """Resolve ``device`` string with ``"auto"`` → CUDA-if-available."""
        d = str(device).strip()
        if d == "auto":
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        return d

    @classmethod
    @abc.abstractmethod
    def from_config(
        cls,
        cfg: RewardConfig,
        backend: BaseBackend,
    ) -> BaseRewardModel:
        """Build reward model from typed reward config and selected backend."""

    def close(self) -> None:
        """Release optional model resources."""

    def score(self, prompts: list[str], images: list[Image.Image]) -> list[float]:
        """Score aligned prompt-image batches for accelerate/local inference."""
        raise NotImplementedError(f"{type(self).__name__} does not implement local score()")

    def build_backend_request(self, request_id: str, prompt: str, image: Image.Image) -> BackendRequest:
        """Build backend request payload for one prompt/image pair."""
        return BackendRequest(
            request_id=request_id,
            operation="reward_score",
            payload={
                "prompt": prompt,
                "image": image,
            },
        )

    def infer_backend_batch(
        self,
        backend: BaseBackend,
        requests: list[BackendRequest],
        progress: ProgressSink | None = None,
    ) -> list[BackendResponse]:
        """Send the requests of one batch and return one response per request, for ``parse_backend_response``.

        Override it when a score takes more than one request per image (a second request that depends on the reply
        to the first): send each round with ``backend.infer_batch`` and return one response per image.
        """
        return backend.infer_batch(requests, progress=progress)

    def parse_backend_response(self, response: BackendResponse) -> float:
        """Parse one backend response into a scalar reward score."""
        if response.score is not None:
            return float(response.score)
        if response.text is None:
            raise ValueError(f"Reward response missing both score and text for request_id={response.request_id}")
        return float(response.text)
