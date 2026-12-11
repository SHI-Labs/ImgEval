"""The shared-judge configs must reproduce the judge that judge_local.yaml starts for every run, and
judge_remote.yaml is a template that works once its base_url and model are filled in."""

from __future__ import annotations

from pathlib import Path

import pytest

from img_eval.config import RewardOpenAIConfig, _load_mllm_as_judge_config
from img_eval.evaluators.mllm.base import ScoringRequest
from img_eval.evaluators.mllm.openai_judge import OpenAIJudge
from img_eval.utils.io import load_yaml
from tests.golden_support import CONFIG_ROOT, chat_server

EVAL_DIR = CONFIG_ROOT / "eval"


def test_shared_judge_matches_the_managed_local_judge() -> None:
    local = _load_mllm_as_judge_config(EVAL_DIR / "judge_local.yaml")
    shared = _load_mllm_as_judge_config(EVAL_DIR / "judge_shared.yaml")
    server = load_yaml(EVAL_DIR / "judge_server.yaml")

    # Except the port: the managed judge takes a free one at each start, the shared server a fixed one.
    assert "port" not in local.vllm.serve_config
    assert {key: value for key, value in server.items() if key != "port"} == local.vllm.serve_config, (
        "judge_server.yaml must equal judge_local.yaml vllm.serve_config (port aside)"
    )

    assert shared.backend == "remote" and len(shared.api_pool) == 1
    endpoint = shared.api_pool[0]
    assert endpoint.base_url == f"http://{server['host']}:{server['port']}/v1"
    assert endpoint.extra_body is None
    for field in ("model", "batch_size", "max_retries", "request_timeout"):
        assert getattr(endpoint, field) == getattr(local.api, field), field
    assert shared.parse_retry_max_rounds == local.parse_retry_max_rounds


def test_qwen3_vl_judge_is_the_local_judge_with_another_model() -> None:
    """judge_local_qwen3vl8b.yaml (GenEval2's official judge) must not drift from judge_local.yaml."""
    local = load_yaml(EVAL_DIR / "judge_local.yaml")
    qwen3 = load_yaml(EVAL_DIR / "judge_local_qwen3vl8b.yaml")
    for cfg in (local, qwen3):
        cfg["api"].pop("model")
        cfg["vllm"]["serve_config"].pop("model")
    assert qwen3 == local
    assert _load_mllm_as_judge_config(EVAL_DIR / "judge_local_qwen3vl8b.yaml").api.model == "Qwen/Qwen3-VL-8B-Instruct"


def test_local_vllm_servers_hold_as_many_sequences_as_requests_in_flight() -> None:
    """Local vLLM configs bound max-num-seqs to in-flight requests, avoiding excessive warmup memory allocation."""
    for name in ("judge_local.yaml", "judge_local_qwen3vl8b.yaml", "probscore/local.yaml", "unifiedreward/local.yaml"):
        cfg = load_yaml(EVAL_DIR / name)
        assert cfg["vllm"]["serve_config"]["max-num-seqs"] == cfg["api"]["batch_size"], name
    server = load_yaml(EVAL_DIR / "judge_server.yaml")
    shared = load_yaml(EVAL_DIR / "judge_shared.yaml")
    assert server["max-num-seqs"] == shared["api_pool"][0]["batch_size"]


def test_unifiedreward_remote_is_the_local_model_on_a_server_the_user_runs() -> None:
    """unifiedreward/remote.yaml names the model local.yaml serves, at a placeholder host, with the key taken from
    the environment; local.yaml leaves vLLM's processor cache at its default size."""
    local = load_yaml(EVAL_DIR / "unifiedreward" / "local.yaml")
    remote = RewardOpenAIConfig.model_validate(load_yaml(EVAL_DIR / "unifiedreward" / "remote.yaml"))
    assert remote.backend == "remote"
    assert remote.api.model == local["api"]["model"] == local["vllm"]["serve_config"]["model"]
    assert remote.api.base_url == "http://YOUR_VLLM_HOST:8000/v1" and remote.api.api_key is None
    assert "mm-processor-cache-gb" not in local["vllm"]["serve_config"]


def test_judge_remote_is_a_template_that_takes_its_key_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A user copies judge_remote.yaml and fills in base_url and model: requests carry OPENAI_API_KEY and nothing
    the user did not ask for (no thinking switch), and without a key the judge says how to give one."""
    template = _load_mllm_as_judge_config(EVAL_DIR / "judge_remote.yaml").api_pool[0]
    shared = _load_mllm_as_judge_config(EVAL_DIR / "judge_shared.yaml").api_pool[0]
    assert template.api_key is None and template.extra_body is None
    assert (template.max_retries, template.request_timeout) == (shared.max_retries, shared.request_timeout)

    text = (EVAL_DIR / "judge_remote.yaml").read_text(encoding="utf-8")
    assert "http://YOUR_VLLM_HOST:8000/v1" in text and "model: Qwen/Qwen2.5-VL-7B-Instruct" in text
    filled = tmp_path / "judge_remote.yaml"
    payload = {"messages": [{"role": "user", "content": "Rate 1-5."}], "temperature": 0.0, "max_tokens": 8}
    with chat_server(lambda body: "4") as server:
        filled.write_text(
            text.replace("http://YOUR_VLLM_HOST:8000/v1", server.url, 1).replace(
                "model: Qwen/Qwen2.5-VL-7B-Instruct", "model: my-judge", 1
            ),
            encoding="utf-8",
        )
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        with pytest.raises(RuntimeError, match="OPENAI_API_KEY.*api_key: EMPTY"):
            OpenAIJudge(_load_mllm_as_judge_config(filled))

        monkeypatch.setenv("OPENAI_API_KEY", "key-from-the-environment")
        judge = OpenAIJudge(_load_mllm_as_judge_config(filled))
        try:
            (response,) = judge.generate_batch([ScoringRequest("r0", payload)])
        finally:
            judge.close()
    assert response.error is None and response.text == "4"
    (request,) = server.requests
    assert request.headers["authorization"] == "Bearer key-from-the-environment"
    assert request.body["model"] == "my-judge"
    assert "chat_template_kwargs" not in request.body
