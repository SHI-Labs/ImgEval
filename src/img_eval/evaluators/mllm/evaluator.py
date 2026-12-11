"""The MLLM judge scorer: fills default sampling settings and sends chat requests through ``OpenAIJudge``."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from img_eval.evaluators.mllm.base import BaseScorer, ScoringRequest, ScoringResponse

if TYPE_CHECKING:
    from img_eval.evaluators.mllm.openai_judge import OpenAIJudge
    from img_eval.utils.progress import ProgressSink

logger = logging.getLogger(__name__)

# For a request whose process_request hook sets no temperature / max_tokens.
_DEFAULT_TEMPERATURE = 0.0
_DEFAULT_MAX_TOKENS = 1024


class MLLMJudgeEvaluator(BaseScorer):
    """Scores benchmark judge requests with an OpenAI-compatible VLM (local vLLM server or remote API)."""

    def __init__(self, judge: OpenAIJudge) -> None:
        self._judge = judge

    def close(self) -> None:
        self._judge.close()

    def _with_defaults(self, request: ScoringRequest) -> ScoringRequest:
        payload: dict[str, Any] = dict(request.payload)
        if not isinstance(payload.get("messages"), list):
            raise ValueError(
                f"Scoring request payload missing list-valued 'messages' for request_id={request.request_id}"
            )
        payload.setdefault("temperature", _DEFAULT_TEMPERATURE)
        payload.setdefault("max_tokens", _DEFAULT_MAX_TOKENS)
        return ScoringRequest(request_id=request.request_id, payload=payload)

    def generate_batch(
        self,
        requests: list[ScoringRequest],
        progress: ProgressSink | None = None,
    ) -> list[ScoringResponse]:
        if not requests:
            return []
        with_defaults = [self._with_defaults(request) for request in requests]
        responses = self._judge.generate_batch(with_defaults, progress=progress)
        by_id = {response.request_id: response for response in responses}
        missing = [request.request_id for request in requests if request.request_id not in by_id]
        if missing:
            raise RuntimeError(f"Judge returned incomplete responses; missing request ids: {missing[:5]}")
        # A truncated reply may contain unfinished reasoning mistaken for an answer. Keep logprob requests,
        # which deliberately score the first token (GenEval2).
        cut_off = {
            request.request_id
            for request in with_defaults
            if by_id[request.request_id].truncated and not request.payload.get("logprobs")
        }
        if cut_off:
            limit = next(request.payload["max_tokens"] for request in with_defaults if request.request_id in cut_off)
            logger.warning(
                "[EVALUATION] %d of %d judge replies reached their token limit (%s) before they finished: they count "
                "as no reply, which the benchmark asks again for or leaves out. A judge that repeats itself runs to "
                "the limit; a limit too small for the judge's reasoning cuts off every reply.",
                len(cut_off),
                len(requests),
                "the server's" if limit == -1 else f"max_tokens={limit}",
            )
        return [
            ScoringResponse(
                request_id=request.request_id,
                text="" if request.request_id in cut_off else str(by_id[request.request_id].text or "").strip(),
                score=by_id[request.request_id].score,
                logprobs=by_id[request.request_id].logprobs,
                error=by_id[request.request_id].error,
                truncated=by_id[request.request_id].truncated,
            )
            for request in requests
        ]
