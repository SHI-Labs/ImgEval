"""ProbScore: prompt-image alignment as the expected 1-10 rating under a vision-language model's token probabilities.

The model, served behind an OpenAI-compatible API (by default Qwen3.5-9B on vLLM), is asked to rate from 1 to 10 how
well the image matches the prompt and to answer in JSON. Its reply is pre-filled up to the score, and the score is the
expected rating under the distribution of the next token, divided by 10:

    score = E[s] / 10,   E[s] = sum_s s * p(s) / sum_s p(s),   s = 1..10        (0.1 to 1)

Request 1 pre-fills ``{\\n    "score":`` and reads the top-20 log-probabilities of the rating's first digit, which
gives ``p(d)`` for ``d = 1..9``. The tokenizer splits "10" into "1" + "0", so when ``p("1")`` is not negligible,
request 2 pre-fills ``{\\n    "score": 1`` and splits ``p("1")`` between a rating of 10 (next token "0") and a rating
of 1 (any token that ends the number).

ProbScore comes from Imago (https://github.com/SHI-Labs/Imago). For the same image, prompt and server this backend
sends the requests of Imago's implementation and computes the same value, with one difference: a reply that cannot be
scored is a failed sample here (left out of the averages and counted), where Imago assigns it the score 0.1.
"""

from __future__ import annotations

import base64
import logging
import math
from collections.abc import Callable
from dataclasses import replace
from io import BytesIO
from typing import TYPE_CHECKING, Any, NamedTuple

from PIL import Image

from img_eval.evaluators.backends.base import BackendRequest, BackendResponse, BaseBackend
from img_eval.evaluators.reward_base import BaseRewardModel
from img_eval.evaluators.reward_registry import register_reward_model

if TYPE_CHECKING:
    from img_eval.config import RewardConfig
    from img_eval.utils.progress import ProgressSink

logger = logging.getLogger(__name__)

# The system prompt, the pre-filled reply, the request parameters and the score arithmetic are those of
# src/imago/rewards/probscore.py in https://github.com/SHI-Labs/Imago (Apache-2.0), rewritten for ImgEval's reward
# interface and changed in how an unusable reply is treated (module docstring). That file carries the header
# "Copyright 2026 Jayce-Ping"; Imago's notices are reproduced in THIRD_PARTY_NOTICES.md.
SYSTEM_PROMPT = (
    "You are an expert image evaluator. Please assess how accurately the provided image matches "
    "the text prompt. Apply maximum strictness.\n"
    "Score the alignment on a scale from 1 to 10, where 1 means completely mismatched and 10 "
    "means perfectly matched. \n"
    "Output your response strictly in the following JSON format:\n"
    "{\n"
    '    "score": <integer_between_1_and_10>\n'
    "}\n"
)
PREFILL = '{\n    "score":'
PREFILL_AFTER_ONE = PREFILL + " 1"
TOP_LOGPROBS = 20
DIGITS = "123456789"
# Below this probability of a leading "1", telling a 10 from a 1 cannot change the score noticeably: no request 2.
P1_MIN = 1e-4
# Images are uploaded as JPEG at this quality whatever the server config's image_jpeg_quality says: the encoding is
# part of what the model sees, so of the score.
JPEG_QUALITY = 85

# A reply as the OpenAI backend returns it in BackendResponse.logprobs: one entry per generated token, each with
# "token" and "top_logprobs" (the candidates for that position as {"token", "logprob"}, most likely first).
TokenLogprobs = list[dict[str, Any]]


class _Replies(NamedTuple):
    """The token log-probabilities one image is scored from."""

    first: TokenLogprobs | None  # reply to request 1
    after_one: TokenLogprobs | None  # reply to request 2; None when it was not needed


def _mass(candidates: list[dict[str, Any]], matches: Callable[[str], bool]) -> float:
    """Total probability of the candidate tokens selected by ``matches``."""
    return sum(math.exp(candidate["logprob"]) for candidate in candidates if matches(candidate["token"]))


def first_digit_probabilities(reply: TokenLogprobs | None) -> dict[str, float]:
    """``p(d)`` of the rating's first digit, ``d = "1".."9"``, from the two-token reply to request 1.

    The chat template trims the trailing space of the pre-filled text, so a well-formed reply continues with " "
    followed by the first digit. Any other reply raises ``ValueError``.
    """
    if not reply:
        raise ValueError(
            "ProbScore reads the reply's token log-probabilities and the server returned none; it needs an "
            "OpenAI-compatible server that honours logprobs and top_logprobs, such as vLLM"
        )
    if reply[0]["token"] != " " or len(reply) < 2:
        raise ValueError(
            f"ProbScore reply does not continue the pre-filled JSON with a space and the score: "
            f"tokens {[entry['token'] for entry in reply]!r}"
        )
    candidates = reply[1]["top_logprobs"]
    return {digit: _mass(candidates, lambda token, digit=digit: token == digit) for digit in DIGITS}


def after_one_probabilities(reply: TokenLogprobs) -> tuple[float, float]:
    """How a leading "1" continues, from the one-token reply to request 2: ``(p_ten, p_one)``.

    ``p_ten`` is the probability of "0" (the rating is 10), ``p_one`` that of any token that ends the number (the
    rating is 1). Other continuations ("11", "1.5") count for neither.
    """
    candidates = reply[0]["top_logprobs"]
    p_ten = _mass(candidates, lambda token: token == "0")
    p_one = _mass(candidates, lambda token: not (token[:1].isdigit() or token[:1] == "."))
    return p_ten, p_one


def expected_rating(first_digit: dict[str, float], after_one: tuple[float, float] | None = None) -> float | None:
    """``E[s]`` over ``s = 1..10``, or None when no digit has any probability.

    Without ``after_one`` (request 2 was not sent) a leading "1" counts as the rating 1.
    """
    distribution = [0.0] * 10
    for digit in DIGITS:
        distribution[int(digit) - 1] = first_digit[digit]
    if after_one is not None:
        p_ten, p_one = after_one
        total = p_ten + p_one
        if total > 0:
            distribution[0] = first_digit["1"] * p_one / total
            distribution[9] = first_digit["1"] * p_ten / total
    total = sum(distribution)
    if not total > 0:
        return None
    distribution = [p / total for p in distribution]
    return sum((index + 1) * p for index, p in enumerate(distribution))


def _jpeg_data_uri(image: Image.Image, quality: int) -> str:
    with BytesIO() as buffer:
        image.convert("RGB").save(buffer, format="JPEG", quality=quality)
        return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _chat_payload(image_uri: str, prompt: str, prefill: str, max_tokens: int) -> dict[str, Any]:
    """One request: instructions, image and prompt, and the reply pre-filled with ``prefill`` for the model to
    continue greedily by ``max_tokens`` tokens."""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_uri}},
                    {"type": "text", "text": f'Text Prompt: "{prompt}"'},
                ],
            },
            {"role": "assistant", "content": prefill},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "logprobs": True,
        "top_logprobs": TOP_LOGPROBS,
        "extra_body": {
            "chat_template_kwargs": {"enable_thinking": False},
            "add_generation_prompt": False,
            "continue_final_message": True,
        },
    }


def _request_after_one(request: BackendRequest) -> BackendRequest:
    """Request 2 for the image of ``request``: the same messages with the reply pre-filled up to a leading "1"."""
    payload = {
        **request.payload,
        "messages": [*request.payload["messages"][:-1], {"role": "assistant", "content": PREFILL_AFTER_ONE}],
        "max_tokens": 1,
    }
    return BackendRequest(request_id=f"{request.request_id}/after-one", operation="chat_completion", payload=payload)


def _needs_request_after_one(response: BackendResponse) -> bool:
    if response.error is not None:
        return False
    try:
        return first_digit_probabilities(response.logprobs)["1"] >= P1_MIN
    except ValueError:  # parse_backend_response reports the reply
        return False


@register_reward_model("probscore", supported_inference_backends=("openai",))
class ProbScoreRewardModel(BaseRewardModel):
    """ProbScore in [0.1, 1]: the expected 1-10 alignment rating of the served model, divided by 10."""

    def __init__(self, jpeg_quality: int = JPEG_QUALITY) -> None:
        self._jpeg_quality = int(jpeg_quality)

    @classmethod
    def from_config(cls, cfg: RewardConfig, backend: BaseBackend) -> ProbScoreRewardModel:
        if not backend.supports_operation("chat_completion"):
            raise TypeError(
                "reward_model.backend='probscore' requires OpenAI-compatible backend when inference_backend='openai'"
            )
        return cls(jpeg_quality=int(cfg.backend_kwargs.get("jpeg_quality", JPEG_QUALITY)))

    def build_backend_request(self, request_id: str, prompt: str, image: Image.Image) -> BackendRequest:
        payload = _chat_payload(_jpeg_data_uri(image, self._jpeg_quality), prompt, PREFILL, max_tokens=2)
        return BackendRequest(request_id=request_id, operation="chat_completion", payload=payload)

    def infer_backend_batch(
        self,
        backend: BaseBackend,
        requests: list[BackendRequest],
        progress: ProgressSink | None = None,
    ) -> list[BackendResponse]:
        """Request 1 for every image, then request 2 for the images whose rating may start with the "1" of a 10."""
        request_by_id = {request.request_id: request for request in requests}
        responses = backend.infer_batch(requests, progress=progress)
        followups = [
            _request_after_one(request_by_id[response.request_id])
            for response in responses
            if _needs_request_after_one(response)
        ]
        after_one: dict[str, BackendResponse] = {}
        if followups:
            logger.info(
                "[EVALUATION] ProbScore: second request for %d of %d images (is the rating a 10 or a 1?)",
                len(followups), len(requests),
            )
            after_one = {response.request_id: response for response in backend.infer_batch(followups)}

        merged: list[BackendResponse] = []
        for response in responses:
            second = after_one.get(f"{response.request_id}/after-one")
            if second is None:
                merged.append(replace(response, logprobs=_Replies(response.logprobs, None)))
            elif second.error is None and not second.logprobs:
                error = "ProbScore's second request (is the rating 10 or 1?) came back without token log-probabilities"
                merged.append(replace(response, error=error))
            else:
                replies = _Replies(response.logprobs, second.logprobs)
                merged.append(replace(response, logprobs=replies, error=second.error))
        return merged

    def parse_backend_response(self, response: BackendResponse) -> float:
        replies = response.logprobs
        if not isinstance(replies, _Replies):  # a reply to request 1 alone would score every leading "1" as a 1
            raise TypeError("ProbScore scores the responses of infer_backend_batch, not a backend's own")
        first_digit = first_digit_probabilities(replies.first)
        after_one = after_one_probabilities(replies.after_one) if replies.after_one else None
        rating = expected_rating(first_digit, after_one)
        if rating is None:
            raise ValueError("ProbScore reply has no digit from 1 to 9 among the top log-probabilities of the score")
        return rating / 10.0
