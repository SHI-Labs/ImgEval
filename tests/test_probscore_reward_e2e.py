"""ProbScore: the expected 1-10 rating under the served model's token probabilities, divided by 10.

The backend runs against a fake OpenAI-compatible server that returns scripted token log-probabilities: the
first-digit distribution, the second request that tells a 10 from a 1 (sent only when a leading "1" has probability
1e-4 or more), replies it cannot score (failed samples, never a score), and the exact requests it sends.
"""

from __future__ import annotations

import base64
import json
from contextlib import AbstractContextManager
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from img_eval.config import RewardConfig, load_launch_config
from img_eval.evaluators.backends.base import BackendResponse
from img_eval.evaluators.backends.factory import build_reward_backend
from img_eval.evaluators.mllm.base import ScoringRequest, ScoringResponse
from img_eval.evaluators.reward_adapter import RewardModelEvaluator
from img_eval.evaluators.reward_factory import build_reward_model
from img_eval.evaluators.rewards.probscore import ProbScoreRewardModel
from img_eval.utils.io import load_yaml
from tests.golden_support import (
    CONFIG_ROOT,
    REPO_ROOT,
    ChatReply,
    ChatServer,
    chat_server,
    run_cli,
    token_logprobs,
    write_launch,
)

# Written out, not imported: a change of the prompt or of the pre-filled reply must fail the pinned-request test.
SYSTEM_PROMPT = (
    "You are an expert image evaluator. Please assess how accurately the provided image matches the text prompt. "
    "Apply maximum strictness.\n"
    "Score the alignment on a scale from 1 to 10, where 1 means completely mismatched and 10 means perfectly "
    "matched. \n"
    "Output your response strictly in the following JSON format:\n"
    "{\n"
    '    "score": <integer_between_1_and_10>\n'
    "}\n"
)
PREFILL = '{\n    "score":'
PREFILL_AFTER_ONE = '{\n    "score": 1'

Token = tuple[str, dict[str, float]]  # a generated token and the probabilities of the candidates at its position


def _digit(candidates: dict[str, float]) -> list[Token]:
    """A well-formed reply to request 1: " " and the first digit, with ``candidates`` at the digit's position."""
    return [(" ", {" ": 1.0}), (max(candidates, key=candidates.__getitem__), candidates)]


def _next(candidates: dict[str, float]) -> list[Token]:
    """A reply to request 2: the token after the leading "1"."""
    return [(max(candidates, key=candidates.__getitem__), candidates)]


def _server(script: dict[str, Any]) -> AbstractContextManager[ChatServer]:
    """A fake server that answers by the prompt in the request: ``script[prompt]`` is the reply to request 1 and
    ``script[prompt + "#2"]`` the reply to request 2. A reply is a token list, 500 (HTTP error) or None (no
    logprobs)."""

    def reply(body: dict[str, Any]) -> int | ChatReply:
        text = body["messages"][1]["content"][1]["text"]
        prompt = text.removeprefix('Text Prompt: "').removesuffix('"')
        second = body["messages"][-1]["content"] == PREFILL_AFTER_ONE
        tokens = script[f"{prompt}#2" if second else prompt]
        if tokens == 500:
            return 500
        if tokens is None:
            return ChatReply(content="", finish_reason="length")
        logprobs = [
            token_logprobs(sorted(candidates.items(), key=lambda item: -item[1]), token)
            for token, candidates in tokens
        ]
        return ChatReply(content="".join(token for token, _ in tokens), finish_reason="length", logprobs=logprobs)

    return chat_server(reply)


def _score(server: ChatServer, image: Path, prompts: list[str]) -> dict[str, ScoringResponse]:
    """Score ``image`` against each prompt the way a run does: profile -> backend -> reward model -> evaluator."""
    cfg = RewardConfig(
        backend="probscore",
        inference_backend="openai",
        openai={"backend": "remote", "api": server.api("fake-probscore")},  # type: ignore[arg-type]
    )
    backend = build_reward_backend(cfg)
    scorer = RewardModelEvaluator(backend=backend, reward_model=build_reward_model(cfg, backend=backend))
    requests = [
        ScoringRequest(
            request_id=prompt,
            payload={"messages": [{"role": "user", "content": [
                {"type": "image_path", "image_path": str(image)}, {"type": "text", "text": prompt},
            ]}]},
        )
        for prompt in prompts
    ]
    try:
        responses = scorer.generate_batch(requests)
    finally:
        scorer.close()
    assert [response.request_id for response in responses] == prompts
    return {response.request_id: response for response in responses}


def _second_requests(server: ChatServer) -> list[str]:
    return sorted(
        body["messages"][1]["content"][1]["text"]
        for body in server.bodies
        if body["messages"][-1]["content"] == PREFILL_AFTER_ONE
    )


@pytest.fixture
def image(tmp_path: Path) -> Path:
    path = tmp_path / "image.png"
    Image.new("RGB", (48, 32), (200, 30, 30)).save(path)
    return path


def test_score_is_the_expected_first_digit_over_ten(image: Path) -> None:
    script = {
        # Candidates that are no digit from 1 to 9 ("0", a word, a two-digit token) carry no rating: the rest is
        # renormalised. (8 * 0.4 + 7 * 0.3 + 9 * 0.1) / 0.8 = 7.75
        "renormalised": _digit({"8": 0.4, "7": 0.3, "9": 0.1, "null": 0.1, "0": 0.06, "10": 0.04}),
        "certain": _digit({"3": 1.0}),
        "spread": _digit({str(d): 1 / 8 for d in range(2, 10)}),  # mean of 2..9 = 5.5
    }
    with _server(script) as server:
        scores = _score(server, image, list(script))
        assert _second_requests(server) == [], "no leading 1: one request per image"
        assert len(server.bodies) == 3

    assert scores["renormalised"].score == pytest.approx(0.775, abs=1e-12)
    assert scores["certain"].score == pytest.approx(0.3, abs=1e-12)
    assert scores["spread"].score == pytest.approx(0.55, abs=1e-12)
    assert all(response.error is None for response in scores.values())


def test_a_leading_one_is_split_between_ten_and_one_by_a_second_request(image: Path) -> None:
    script = {
        # p("1") = 0.9, of which 0.6 / (0.6 + 0.2) continues with "0" (a 10) and 0.2 / 0.8 ends the number (a 1);
        # "5" (15) and "." (1.5) count for neither. E = 1 * 0.225 + 9 * 0.1 + 10 * 0.675 = 7.875
        "mostly ten": _digit({"1": 0.9, "9": 0.1}),
        "mostly ten#2": _next({"0": 0.6, "\n": 0.15, ",": 0.05, "5": 0.1, ".": 0.1}),
        # Every continuation ends the number: the rating is 1. E = 1 * 0.5 + 2 * 0.5 = 1.5
        "one": _digit({"1": 0.5, "2": 0.5}),
        "one#2": _next({"\n": 0.7, "}": 0.3}),
        # Neither "0" nor an end among the candidates: nothing to split by, the leading 1 stays a 1.
        "undecided": _digit({"1": 0.5, "2": 0.5}),
        "undecided#2": _next({"5": 1.0}),
    }
    prompts = [prompt for prompt in script if "#" not in prompt]
    with _server(script) as server:
        scores = _score(server, image, prompts)
        assert _second_requests(server) == sorted(f'Text Prompt: "{prompt}"' for prompt in prompts)

    assert scores["mostly ten"].score == pytest.approx(0.7875, abs=1e-12)
    assert scores["one"].score == pytest.approx(0.15, abs=1e-12)
    assert scores["undecided"].score == pytest.approx(0.15, abs=1e-12)


def test_the_second_request_is_sent_from_a_probability_of_one_in_ten_thousand(image: Path) -> None:
    script = {
        # Above the threshold the server is asked, and here says "0": the 2e-4 is a 10.
        # E = 5 * 0.9998 + 10 * 0.0002 = 5.001
        "above": _digit({"5": 0.9998, "1": 2e-4}),
        "above#2": _next({"0": 1.0}),
        # Below it the leading 1 counts as a 1 and no second request is sent (the server would say "0" too).
        # E = 5 * 0.99995 + 1 * 0.00005 = 4.9998
        "below": _digit({"5": 0.99995, "1": 5e-5}),
        "below#2": _next({"0": 1.0}),
    }
    with _server(script) as server:
        scores = _score(server, image, ["above", "below"])
        assert _second_requests(server) == ['Text Prompt: "above"']

    assert scores["above"].score == pytest.approx(0.5001, abs=1e-12)
    assert scores["below"].score == pytest.approx(0.49998, abs=1e-12)


def test_replies_of_another_form_are_failed_samples_not_scores(image: Path) -> None:
    script = {
        "newline first": [("\n", {"\n": 1.0}), ("8", {"8": 1.0})],
        "one token": [(" ", {" ": 1.0})],
        "no digit": _digit({"null": 0.7, "0": 0.3}),
        "second request fails": _digit({"1": 0.5, "2": 0.5}),
        "second request fails#2": 500,
        "second reply without logprobs": _digit({"1": 0.5, "2": 0.5}),
        "second reply without logprobs#2": None,
        "fine": _digit({"6": 1.0}),
    }
    prompts = [prompt for prompt in script if "#" not in prompt]
    with _server(script) as server:
        scores = _score(server, image, prompts)

    assert scores["fine"].score == pytest.approx(0.6, abs=1e-12)
    for prompt in prompts[:-1]:
        assert scores[prompt].score is None, prompt
    assert "does not continue the pre-filled JSON" in scores["newline first"].error
    assert "'\\n', '8'" in scores["newline first"].error
    assert "does not continue the pre-filled JSON" in scores["one token"].error
    assert "no digit from 1 to 9" in scores["no digit"].error
    assert "failed after 1 retries" in scores["second request fails"].error
    assert "second request" in scores["second reply without logprobs"].error


def test_a_reply_to_the_first_request_alone_is_not_scored() -> None:
    """Scoring the first reply without the second request would turn every 10 into a 1: the model refuses a response
    that did not pass through its two-request round."""
    reply = [{"token": " ", "top_logprobs": []}, {"token": "1", "top_logprobs": [{"token": "1", "logprob": 0.0}]}]
    response = BackendResponse(request_id="r", operation="chat_completion", text="1", logprobs=reply)
    with pytest.raises(TypeError, match="infer_backend_batch"):
        ProbScoreRewardModel().parse_backend_response(response)


def test_a_server_without_logprobs_scores_nothing(image: Path) -> None:
    with _server({"a": None, "b": None}) as server:
        scores = _score(server, image, ["a", "b"])

    for response in scores.values():
        assert response.score is None
        assert "the server returned none" in response.error


def test_the_requests_are_pinned(image: Path) -> None:
    """What the model is asked decides the score: any change to these two bodies changes ProbScore."""
    script = {"a red cube": _digit({"1": 0.5, "2": 0.5}), "a red cube#2": _next({"0": 1.0})}
    with _server(script) as server:
        _score(server, image, ["a red cube"])
        first, second = server.bodies

    # The image goes as JPEG quality 85 of its RGB pixels, whatever image_jpeg_quality (default 90) says.
    with Image.open(image) as source, BytesIO() as buffer:
        source.convert("RGB").save(buffer, format="JPEG", quality=85)
        image_url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")

    def body(prefill: str, max_tokens: int) -> dict[str, Any]:
        return {
            "model": "fake-probscore",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_url}},
                        {"type": "text", "text": 'Text Prompt: "a red cube"'},
                    ],
                },
                {"role": "assistant", "content": prefill},
            ],
            "temperature": 0,
            "max_tokens": max_tokens,
            "logprobs": True,
            "top_logprobs": 20,
            "chat_template_kwargs": {"enable_thinking": False},
            "add_generation_prompt": False,
            "continue_final_message": True,
        }

    assert first == body(PREFILL, max_tokens=2)
    assert second == body(PREFILL_AFTER_ONE, max_tokens=1)


def _launch(tmp_path: Path, server: ChatServer) -> Path:
    server.write_api_config(tmp_path / "probscore_api.yaml", "fake-probscore")
    profiles = tmp_path / "reward_probscore.yaml"
    profile = "probscore:\n  inference_backend: openai\n  config_path: probscore_api.yaml\n"
    profiles.write_text(profile, encoding="utf-8")
    return write_launch(
        tmp_path,
        ["    reward_model_config:", "      backend: probscore", f"      config_path: {profiles}"],
        benchmarks="golden_t2i",
        images_per_prompt=1,
    )


def test_a_run_counts_unscored_replies_and_fails_without_logprobs(tmp_path: Path) -> None:
    script = {
        "a red apple on a wooden table": _digit({"8": 0.5, "6": 0.5}),  # 0.7
        "two cats sleeping on a sofa": [("\n", {"\n": 1.0}), ("8", {"8": 1.0})],
        "a blue car parked next to a tree": _digit({"1": 1.0}),
        "a blue car parked next to a tree#2": _next({"0": 0.5, "\n": 0.5}),  # (1 + 10) / 2 = 5.5
        "three yellow balloons in the sky": 500,
    }
    with _server(script) as server:
        proc = run_cli(_launch(tmp_path, server))

    eval_dir = tmp_path / "out" / "runs" / "dummy" / "none" / "golden_t2i" / "eval_probscore"
    summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["overall_score"] == pytest.approx(0.625, abs=1e-12)
    assert summary["num_evaluated"] == 2
    assert summary["num_samples_failed"] == 2
    rows = [json.loads(line) for line in (eval_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["overall_score"] for row in rows] == [pytest.approx(0.7), None, pytest.approx(0.55), None]
    assert "2/4 reward requests failed and are left out of the scores" in proc.stderr

    (tmp_path / "no_logprobs").mkdir()
    with _server(dict.fromkeys(script)) as server:
        proc = run_cli(_launch(tmp_path / "no_logprobs", server), expect_success=False)
    assert proc.returncode == 1
    assert "All 4 reward requests failed; first error: ProbScore reads the reply's token log-prob" in proc.stderr


def test_logged_replies_to_both_requests_are_reused(tmp_path: Path) -> None:
    """With `log_judge_responses` and `overwrite_responses: false`, a second run takes the first run's replies to
    request 1 and to request 2 from the log and asks the server nothing."""
    script = {
        "a red apple on a wooden table": _digit({"8": 0.5, "6": 0.5}),
        "two cats sleeping on a sofa": _digit({"1": 0.5, "2": 0.5}),
        "two cats sleeping on a sofa#2": _next({"0": 0.5, "\n": 0.5}),  # (1 + 10) / 4 + 2 / 2 = 3.75
        "a blue car parked next to a tree": _digit({"1": 1.0}),
        "a blue car parked next to a tree#2": _next({"0": 0.5, "\n": 0.5}),
        "three yellow balloons in the sky": _digit({"3": 1.0}),
    }
    eval_dir = tmp_path / "out" / "runs" / "dummy" / "none" / "golden_t2i" / "eval_probscore"
    with _server(script) as server:
        launch = _launch(tmp_path, server)
        with open(launch, "a", encoding="utf-8") as handle:
            handle.write("  log_judge_responses: true\n  overwrite_responses: false\n")
        run_cli(launch)
        assert len(server.bodies) == 6
        results = (eval_dir / "results.jsonl").read_text(encoding="utf-8")
        run_cli(launch)
        assert len(server.bodies) == 6, "the second run sent requests"

    assert (eval_dir / "results.jsonl").read_text(encoding="utf-8") == results
    scores = [json.loads(line)["overall_score"] for line in results.splitlines()]
    assert scores == [pytest.approx(0.7), pytest.approx(0.375), pytest.approx(0.55), pytest.approx(0.3)]


def test_the_shipped_profile_starts_the_documented_server(tmp_path: Path) -> None:
    """`backend: probscore` with the shipped reward.yaml loads, and the server it starts is the one the docs and
    remote.yaml tell a user to start."""
    launch = write_launch(
        tmp_path,
        ["    reward_model_config:", "      backend: probscore", "      config_path: reward.yaml"],
        benchmarks="drawbench",
    )
    (run,) = load_launch_config(launch, config_root=CONFIG_ROOT).runs
    reward = run.reward_model
    assert reward is not None and reward.backend == "probscore" and reward.openai is not None
    assert reward.backend_kwargs == {"jpeg_quality": 85}
    assert reward.parse_retry_max_rounds == 0, "the same request gets the same reply: nothing to ask again"
    assert reward.openai.backend == "local" and reward.openai.api.model == "Qwen/Qwen3.5-9B"

    serve = dict(reward.openai.vllm.serve_config)
    assert serve.pop("model") == "Qwen/Qwen3.5-9B"
    assert serve.pop("host") == "127.0.0.1" and "port" not in serve
    assert (serve.pop("tensor-parallel-size"), serve.pop("data-parallel-size")) == (1, 1)
    flags = " ".join(f"--{key}" if value is True else f"--{key} {value}" for key, value in serve.items())
    assert flags == (
        "--gpu-memory-utilization 0.85 --max-model-len 32768 --max-num-seqs 512 --enable-prefix-caching "
        "--reasoning-parser qwen3"
    )
    command = f"vllm serve Qwen/Qwen3.5-9B --host 127.0.0.1 --port 8080 {flags}"
    eval_dir = REPO_ROOT / "configs" / "eval"
    for path in (REPO_ROOT / "docs" / "reward-models.md", eval_dir / "probscore" / "remote.yaml"):
        text = " ".join(path.read_text(encoding="utf-8").replace("\\\n", " ").replace("#", " ").split())
        assert command in text, f"{path.name} does not give the command for the server local.yaml starts"

    remote = load_yaml(eval_dir / "probscore" / "remote.yaml")
    assert remote["backend"] == "remote"
    assert remote["api"]["model"] == "Qwen/Qwen3.5-9B" and remote["api"]["base_url"] == "http://127.0.0.1:8080/v1"
