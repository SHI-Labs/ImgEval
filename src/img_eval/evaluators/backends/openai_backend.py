"""OpenAI-compatible backend adapter for evaluator runtimes."""

from __future__ import annotations

from typing import TYPE_CHECKING

from img_eval.config import JudgeConfig, RewardOpenAIConfig
from img_eval.evaluators.backends.base import BackendOperation, BackendRequest, BackendResponse, BaseBackend
from img_eval.evaluators.mllm.base import ScoringRequest
from img_eval.evaluators.mllm.openai_judge import OpenAIJudge

if TYPE_CHECKING:
    from img_eval.utils.progress import ProgressSink


def _coerce_judge_config(cfg: RewardOpenAIConfig) -> JudgeConfig:
    judge_cfg = JudgeConfig.model_validate(cfg.model_dump(mode="python"))
    source_path = getattr(cfg, "_source_path", None)
    if isinstance(source_path, str) and source_path.strip():
        judge_cfg._source_path = source_path
    return judge_cfg


class OpenAIBackend(BaseBackend):
    """Backend that routes chat requests through an OpenAI-compatible runtime."""

    def __init__(self, cfg: RewardOpenAIConfig) -> None:
        self.cfg = cfg
        try:
            self._judge = OpenAIJudge(cfg=_coerce_judge_config(cfg))
        except RuntimeError as exc:
            detail = str(exc).replace("mllm_as_judge.api.api_key", "reward_model.openai.api.api_key")
            raise RuntimeError(detail) from exc

    def close(self) -> None:
        self._judge.close()

    def supports_operation(self, operation: BackendOperation) -> bool:
        return operation == "chat_completion"

    def infer_batch(
        self,
        requests: list[BackendRequest],
        progress: ProgressSink | None = None,
    ) -> list[BackendResponse]:
        if not requests:
            return []

        scoring_requests: list[ScoringRequest] = []
        for request in requests:
            if request.operation != "chat_completion":
                raise ValueError(
                    "OpenAIBackend only supports operation='chat_completion'; "
                    f"received operation={request.operation!r} request_id={request.request_id}"
                )
            scoring_requests.append(ScoringRequest(request_id=request.request_id, payload=dict(request.payload)))

        responses = self._judge.generate_batch(scoring_requests, progress=progress)
        return [
            BackendResponse(
                request_id=response.request_id,
                operation="chat_completion",
                text=response.text,
                score=response.score,
                raw=response,
                logprobs=response.logprobs,
                error=response.error,
            )
            for response in responses
        ]
