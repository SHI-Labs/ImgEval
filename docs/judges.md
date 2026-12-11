# MLLM Judges

Benchmarks scored with `mllm_as_judge` send OpenAI-style chat requests to a vision-language model. The launch file
picks a judge config from `configs/eval/`:

```yaml
evaluation:
  evaluator_config:
    mllm_as_judge_config:
      config_path: judge_local.yaml
```

| Config | What it does | Use it when |
|---|---|---|
| `judge_local.yaml` | Starts a vLLM server (Qwen2.5-VL-7B-Instruct) after generation and stops it when evaluation ends | One-off runs; nothing to set up |
| `judge_shared.yaml` | Sends requests to a judge server that is already running on this machine (`127.0.0.1:8000`) | Many runs or benchmarks in a row ([below](#keep-one-judge-server-running-across-runs)) |
| `judge_remote.yaml` | Sends requests to any OpenAI-compatible endpoints listed in `api_pool` (load-balanced) | A judge on another host or a hosted API; set `base_url` and `model` first |
| `judge_local_qwen3vl8b.yaml` | `judge_local.yaml` with Qwen3-VL-8B-Instruct | GenEval2, whose official judge it is |

GenEval2 scores judged by Qwen2.5-VL-7B-Instruct are not comparable with the GenEval 2 paper's; use
`judge_local_qwen3vl8b.yaml` for them.

`judge_remote.yaml` is a template: it sets no `api_key`, so the key is read from the `OPENAI_API_KEY` environment
variable (an `api_key` in the config takes precedence over the variable). A server without authentication, such as a
vLLM server started without `--api-key`, accepts any value: set `api_key: EMPTY`, as `judge_shared.yaml` does. With
no key at all the judge does not start and evaluation fails with `Remote judge API key is required but not
configured`.

## Request settings

In every judge config, `batch_size` under `api` or `api_pool` is the number of requests in flight at once for that
endpoint (concurrency); it is not a batch. `extra_body` there is added to every request to that endpoint, for a local
judge too: e.g. `chat_template_kwargs: {enable_thinking: false}` turns off a Qwen3 or Qwen3.5 judge's thinking, which
their chat templates turn on by default.

Images are sent re-encoded as JPEG at `image_jpeg_quality` (a top-level judge config key, default 90): a 1024x1024
PNG is about 2 MB, its JPEG about 0.3 MB, so requests to a remote API upload much faster. `image_jpeg_quality: null`
sends each image file's own bytes (PNG for generated images), as the official evaluation scripts that send the image
file do; the judge then sees exactly the pixels they send. GEdit's and RISEBench's official scripts resize the images
first, which img_eval does not ([benchmarks.md](benchmarks.md#differences-from-the-official-scripts)). The tests that
compare img_eval with the official scripts use `null`.

Each benchmark sets the judge's decoding in its `benchmark_args` (`temperature`, `max_tokens` and any other sampling
field its requests send); a launch file's `evaluation.benchmark_args` overrides them key by key. The shipped servers
start with `generation-config: vllm`, so a field a request leaves out takes vLLM's neutral default, not the judge
model's `generation_config.json` (Qwen2.5-VL-7B-Instruct's would add `repetition_penalty: 1.05` to every request).
Start a server for `judge_remote.yaml` with `--generation-config vllm` too.

## Token limits and thinking judges

The built-in benchmarks set `max_tokens: 32768`, except GenEval2 and LPD-Bench (`1`). `max_tokens: -1` sets no limit:
requests leave `max_tokens` out and the server decides (vLLM: the rest of the context window).

A judge that thinks before it answers (Qwen3.5 by default) needs room for its reasoning, which is why the limit is
this high. The benchmarks read what comes after `</think>`; a server with a reasoning parser
(`reasoning-parser: qwen3`) returns the answer alone. GenEval2 cannot use a thinking judge: it scores the first token
of the reply (`max_tokens: 1`), which would be reasoning, so every question would score about 0. Turn the thinking
off as above; GenEval2 and LPD-Bench fail when half of their replies or more do not start with an answer, and count
such replies below that (`num_questions_not_answered_first`).

Now and then a judge repeats itself until it reaches its limit, thinking or not. Such a reply takes several minutes
(about 8 minutes at 32,768 tokens for Qwen3.5-27B on 2 H100s), and its benchmark waits for it. A reply that reaches
its limit counts as no reply: the benchmark asks again for it or leaves it out, as for a reply it cannot parse, and
the log says how many there were. (A thinking judge's reply cut off this way is reasoning that never reached its
answer; a parser could still find a "yes" or "no" in it.) Replies to requests that ask for logprobs are kept:
GenEval2 reads its replies of 1 token by them.

For a thinking judge, set `api.request_timeout` above the time a reply of 32,768 tokens takes. The shipped
`judge_local.yaml` and `judge_shared.yaml` allow 300 s, which even a thinking judge's normal replies can exceed. A
request that times out is sent again, up to `max_retries` attempts in total.

A server refuses a request whose `max_tokens` it cannot give: vLLM when the prompt and `max_tokens` exceed its
`max-model-len`, an API when `max_tokens` is above the model's output limit (GPT-4o: 16,384). The judge then sends the
request again without `max_tokens`, so the server's own limit bounds the reply; the log says so once. When the refusal
does not depend on the prompt (`max_tokens` above `max-model-len`, or an output limit), that endpoint's later requests
for as many tokens go without `max_tokens` at once. So a judge served with a context shorter than the prompt plus
32,768 tokens works, with that context as its limit.

## Failed requests and unusable replies

A request that still fails after `max_retries` attempts reaches its benchmark as an empty reply and is handled like a
reply the benchmark cannot parse: left out of the scores, or counted the way the official script counts it
(T2I-CompBench scores it 0). Both count in `num_judge_parse_failed`; DPG-Bench counts an empty reply in
`num_judge_requests_failed` and leaves its image out, as the official script drops an image whose request raised, and
GenEval2 and LPD-Bench count a failed request in `num_questions_failed_request`. The log warns when a tenth of a
benchmark's replies could not be used.

If every request of a benchmark fails, the judge is unreachable or misconfigured (`base_url`, `api_key`, `model`) and
the benchmark fails with the first error. Its images are kept: with `overwrite_existing: false`, a rerun with the
judge fixed only evaluates.

A doc whose replies the benchmark cannot use (its `process_results` reports `num_parse_failed` or raises, or a request
failed) is sent again up to `judge_parse_retry_max_rounds` times: a `benchmark.yaml` key, set where the official script
asks the judge again (default 0). All its requests are sent again, unless its row lists the replies to ask for again in
`retry_request_indices` (positions in `results`; a failed request's reply is empty): then exactly those are, and the
other replies are kept. `process_results` can take `num_attempts`, how many times each reply's request has been sent,
to stop where the official script does (SpatialGenEval: 25 attempts per image). `parse_retry_max_rounds` in a judge
config overrides the rounds for every benchmark of the run; `0` turns asking again off.

## Local judge server: port and address

`judge_local.yaml` serves on a free port of `127.0.0.1` picked at each start, so runs on one machine never compete
for one. With a `port` in `serve_config`, the judge uses it unless another run's judge has claimed it or something
already listens there (the shared server below, a vLLM left over from a killed run); then it takes a free port and
logs it. Either way a judge only talks to its own server: it checks a name unique to that launch before scoring.
With no `host`, it binds `127.0.0.1`; any other address than loopback needs `IMG_EVAL_ALLOW_PUBLIC_VLLM_BIND=1`,
since the server has no authentication.

The server is started with the Python interpreter that runs `img_eval`, so vLLM has to be installed in that
environment (the default install does that). No `vllm` command on `PATH` is needed: `path/to/env/bin/img_eval` starts
its judge without the environment being activated.

vLLM sends usage statistics to its developers (`stats.vllm.ai`) unless it is told not to. A server that img_eval
starts does not send them: it runs with `VLLM_NO_USAGE_STATS=1`, unless your environment sets that variable
(`VLLM_NO_USAGE_STATS=0` lets vLLM report). A server you start yourself follows vLLM's default.

Ctrl-C or SIGTERM while the judge scores cancels the requests in flight, stops the server img_eval started and ends
the run with exit status 130 or 143; the requests that were cancelled are not reported one by one.

## Keep one judge server running across runs

`judge_local.yaml` loads the judge again for every run (once for all the benchmarks a launch file lists). That takes
minutes each time. To pay it once, start the same server yourself and leave it running, e.g. in `tmux`:

```bash
vllm serve --config configs/eval/judge_server.yaml
```

When it logs `Application startup complete`, switch launch files to the shared config:

```yaml
    mllm_as_judge_config:
      config_path: judge_shared.yaml
```

`judge_server.yaml` holds the vLLM settings `judge_local.yaml` uses, and `judge_shared.yaml` its request settings
(concurrency, retries, timeout), so scores are comparable with `judge_local.yaml`. Change the three files together;
`tests/test_judge_configs_e2e.py` checks that they agree.

- **GPUs**: the server keeps its GPU memory (`gpu-memory-utilization: 0.8`) while it runs, whereas `judge_local.yaml`
  starts the judge only after the generation model is unloaded. Give the server its own GPU(s) and generate on the
  others, e.g. `CUDA_VISIBLE_DEVICES=7 vllm serve ...` and `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6` with `num_gpu: 7`.
- **Qwen3-VL judges on transformers 5**: start the server with the launcher `judge_local.yaml` uses, which patches a
  transformers config bug first:
  `python -m img_eval.evaluators.mllm._vllm_compat_launcher serve --config <server config>`.
- **Another model or port**: change `model` / `port` in `judge_server.yaml`, `model` in `vllm.serve_config` of
  `judge_local.yaml`, and `model` / `base_url` in `judge_shared.yaml`.
- The server listens on `127.0.0.1` without authentication. Do not bind it to a public address.
- **Usage statistics**: started this way, vLLM reports them. `VLLM_NO_USAGE_STATS=1 vllm serve ...` turns them off,
  as img_eval does for the servers it starts.
