"""Reward evaluator implementations under the shared scorer interface."""

from __future__ import annotations

import base64
import logging
import math
import os
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

import requests
from PIL import Image, ImageOps

from img_eval.evaluators.backends.base import BackendResponse, BaseBackend
from img_eval.evaluators.mllm.base import BaseScorer, ScoringRequest, ScoringResponse
from img_eval.evaluators.reward_base import BaseRewardModel

if TYPE_CHECKING:
    from img_eval.utils.progress import ProgressSink

logger = logging.getLogger(__name__)


def _load_pil_from_bytes(data: bytes) -> Image.Image:
    with Image.open(BytesIO(data)) as image:
        normalized = ImageOps.exif_transpose(image)
        return normalized.convert("RGB")


def _load_pil_from_path(path_token: str) -> Image.Image:
    path = Path(path_token)
    with Image.open(path) as image:
        normalized = ImageOps.exif_transpose(image)
        return normalized.convert("RGB")


def _load_pil_from_data_uri(uri: str) -> Image.Image:
    _, _, encoded = uri.partition(",")
    return _load_pil_from_bytes(base64.b64decode(encoded))


def _load_pil_from_image_ref(image_ref: Any) -> Image.Image | None:
    if isinstance(image_ref, Image.Image):
        return image_ref.convert("RGB").copy()
    if not isinstance(image_ref, str):
        return None

    token = image_ref.strip()
    if not token:
        return None
    if token.startswith("data:"):
        return _load_pil_from_data_uri(token)
    if token.startswith("file://"):
        return _load_pil_from_path(token.removeprefix("file://"))
    if token.startswith(("http://", "https://")):
        if os.environ.get("IMG_EVAL_ALLOW_REMOTE_IMAGE_REFS") != "1":
            raise ValueError(
                f"Remote image reference is disabled: {token[:80]!r}. "
                "Set IMG_EVAL_ALLOW_REMOTE_IMAGE_REFS=1 to enable."
            )
        logger.warning(
            "Fetching remote image (IMG_EVAL_ALLOW_REMOTE_IMAGE_REFS=1): %s",
            token[:120],
        )
        response = requests.get(token, timeout=15)
        response.raise_for_status()
        return _load_pil_from_bytes(response.content)
    return _load_pil_from_path(token)


def _user_contents(payload: dict[str, Any], request_id: str) -> list[Any]:
    messages = payload.get("messages", [])
    if not isinstance(messages, list):
        raise ValueError(f"Reward request payload missing list-valued 'messages' for request_id={request_id}")

    user_contents = [
        message.get("content")
        for message in messages
        if isinstance(message, dict) and str(message.get("role", "")).strip().lower() == "user"
    ]
    if not user_contents:
        user_contents = [message.get("content") for message in messages if isinstance(message, dict)]
    return user_contents


def _payload_prompt(payload: dict[str, Any], request_id: str) -> str:
    """Text the reward model sees as the prompt; reads no images."""
    text_parts: list[str] = []
    for content in _user_contents(payload, request_id):
        if isinstance(content, str):
            text_parts.append(content)
            continue
        if not isinstance(content, list):
            text_parts.append(str(content))
            continue
        for item in content:
            if isinstance(item, dict):
                if str(item.get("type", "")).strip().lower() == "text":
                    text_parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                text_parts.append(item)
    return "\n".join(part.strip() for part in text_parts if part is not None and str(part).strip()).strip()


def _extract_user_payload(payload: dict[str, Any], request_id: str) -> tuple[str, Image.Image]:
    image: Image.Image | None = None
    for content in _user_contents(payload, request_id):
        if not isinstance(content, list):
            continue
        for item in content:
            if image is not None:
                break
            if isinstance(item, dict):
                item_type = str(item.get("type", "")).strip().lower()
                if item_type in {"image_pil", "image"}:
                    image = _load_pil_from_image_ref(item.get("image"))
                elif item_type == "image_path":
                    image = _load_pil_from_image_ref(item.get("image_path"))
                elif item_type == "image_url":
                    image_url = item.get("image_url")
                    image = _load_pil_from_image_ref(image_url.get("url") if isinstance(image_url, dict) else image_url)
            else:
                image = _load_pil_from_image_ref(item)
        if image is not None:
            break

    if image is None:
        raise ValueError(f"Reward request missing image payload for request_id={request_id}")
    return _payload_prompt(payload, request_id), image


class RewardModelEvaluator(BaseScorer):
    """Task-layer reward evaluator that delegates inference to an injected backend."""

    is_reward_scorer: bool = True

    def __init__(
        self, backend: BaseBackend, reward_model: BaseRewardModel, parse_retry_max_rounds: int = 0
    ) -> None:
        self.backend = backend
        self._reward_model = reward_model
        self._parse_retry_max_rounds = max(0, int(parse_retry_max_rounds))
        bind_method = getattr(self.backend, "bind_reward_model", None)
        if callable(bind_method):
            bind_method(reward_model)

    def close(self) -> None:
        self.backend.close()

    @property
    def groups_by_prompt(self) -> bool:
        return self._reward_model.groups_by_prompt

    @staticmethod
    def request_group_key(request: ScoringRequest) -> str:
        return _payload_prompt(request.payload, request_id=request.request_id)

    @staticmethod
    def _responses_by_request_id(
        requests: list[ScoringRequest],
        backend_responses: list[BackendResponse],
    ) -> list[BackendResponse]:
        response_by_id: dict[str, BackendResponse] = {}
        duplicate_ids: list[str] = []
        for response in backend_responses:
            if response.request_id in response_by_id:
                duplicate_ids.append(response.request_id)
            response_by_id[response.request_id] = response

        if duplicate_ids:
            raise RuntimeError(f"Reward backend returned duplicate request ids: {sorted(set(duplicate_ids))[:5]}")

        ordered: list[BackendResponse] = []
        missing_ids: list[str] = []
        for request in requests:
            response = response_by_id.get(request.request_id)
            if response is None:
                missing_ids.append(request.request_id)
                continue
            ordered.append(response)

        if missing_ids:
            raise RuntimeError(f"Reward backend returned incomplete responses; missing ids: {missing_ids[:5]}")
        return ordered

    def _score(self, backend_response: BackendResponse) -> tuple[ScoringResponse, bool]:
        """Return the scored response and False only for a scoreless reply worth retrying.

        Failed or scoreless replies are omitted from averages, not scored as zero.
        """
        request_id = backend_response.request_id
        if backend_response.error is not None:
            return ScoringResponse(request_id=request_id, text="", error=backend_response.error), True
        try:
            score = float(self._reward_model.parse_backend_response(backend_response))
        except ValueError as exc:
            return ScoringResponse(request_id=request_id, text=str(backend_response.text or ""), error=str(exc)), False
        if not math.isfinite(score):
            # NaN or infinity would carry into every average. A model that computed it computes it again: not resent.
            error = f"the reward model returned {score}, not a finite score"
            return ScoringResponse(request_id=request_id, text=str(score), error=error), True
        return ScoringResponse(request_id=request_id, text=str(score), score=score), True

    def generate_batch(
        self,
        requests: list[ScoringRequest],
        progress: ProgressSink | None = None,
    ) -> list[ScoringResponse]:
        if not requests:
            return []

        backend_requests = []
        loaded_images: list[Image.Image] = []
        for request in requests:
            prompt, image = _extract_user_payload(request.payload, request_id=request.request_id)
            loaded_images.append(image)
            backend_request = self._reward_model.build_backend_request(request.request_id, prompt, image)
            backend_requests.append(backend_request)

        try:
            backend_responses = self._reward_model.infer_backend_batch(
                self.backend, backend_requests, progress=progress
            )
            responses: list[ScoringResponse] = []
            unparsed: list[int] = []
            for index, backend_response in enumerate(
                self._responses_by_request_id(requests=requests, backend_responses=backend_responses)
            ):
                response, parsed = self._score(backend_response)
                responses.append(response)
                if not parsed:
                    unparsed.append(index)
            for retry_round in range(1, self._parse_retry_max_rounds + 1):
                if not unparsed:
                    break
                logger.info(
                    "[EVALUATION] Parse-retry round %d/%d: resending %d reward request(s) whose reply had no score",
                    retry_round, self._parse_retry_max_rounds, len(unparsed),
                )
                retried = self._reward_model.infer_backend_batch(
                    self.backend, [backend_requests[index] for index in unparsed]
                )
                ordered = self._responses_by_request_id(
                    requests=[requests[index] for index in unparsed], backend_responses=retried
                )
                still_unparsed: list[int] = []
                for index, backend_response in zip(unparsed, ordered):
                    responses[index], parsed = self._score(backend_response)
                    if not parsed:
                        still_unparsed.append(index)
                unparsed = still_unparsed
            return responses
        finally:
            for image in loaded_images:
                image.close()
