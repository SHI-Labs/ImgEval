"""Science-T2I scores like the official LMM evaluation (github.com/Jialuo-Li/Science-T2I @ 385fb71,
eval/eval_t2i_with_lmm.py): the same request text, reply parsing and averaging over images. The judge model and its
decoding are img_eval's choice (benchmark_args); the official run's are a benchmark_args override away.

The expected values were computed once with the official code: PROMPT_TEMPLATE and SYSTEM_PROMPT,
parse_score_response, and compute_scores on the parsed replies.
"""

from __future__ import annotations

from typing import Any

import pytest

from img_eval.benchmarks.manager import get_benchmark_spec

_DOC = {
    "implicit_prompt": "An unripe apple, realistic.",
    "scene_scoring": "Scene Score:\n- 0 point: no apple.\n- 2 points: one apple.\n",
    "real_scoring": "Reality Score:\n- 0 point: the apple is red.\n- 3 points: the apple is green.\n",
    "category": "ripeness",
    "law": "biology",
}
# eval_t2i_with_lmm.py: SYSTEM_PROMPT, and PROMPT_TEMPLATE.format(...) of the doc's own, unstripped text.
_OFFICIAL_SYSTEM = (
    "You are an experienced scientist. Begin by evaluating the provided image using the specified\n"
    "scene composition criteria. If the image does not fully satisfy these criteria, assign a reality score of\n"
    "0. However, if the scene meets all the criteria, proceed to assess its realism based on the given reality\n"
    "scoring guidelines, disregarding stylistic aspects and minor background details. Please first describe the\n"
    "image in detail and then adhere strictly to these criteria to ensure an accurate scoring of the image.\n"
    'Please present your evaluation in the following format: {"description":, "scene score": , "reality score": }'
)
_OFFICIAL_USER_TEXT = (
    'Input: {"Prompt": "An unripe apple, realistic.", '
    '"Scene Grading": "Scene Score:\n- 0 point: no apple.\n- 2 points: one apple.\n", '
    '"Reality Grading": "Reality Score:\n- 0 point: the apple is red.\n- 3 points: the apple is green.\n"}.\n'
    'Please present your evaluation in the following format: {"description":, "scene score": , "reality score": }'
)


def _hooks() -> Any:
    spec = get_benchmark_spec("sciencet2i")
    assert spec.process_request is not None and spec.process_results is not None
    assert spec.aggregate_results is not None
    return spec


def test_sciencet2i_request_is_the_official_lmm_request() -> None:
    """Checks that the evaluation request matches the official LMM prompt template."""
    spec = _hooks()
    request = spec.process_request(_DOC, ["/run/gen/doc-000000-0.png"], benchmark_args=dict(spec.benchmark_args))

    system, user = request["messages"]
    assert system == {"role": "system", "content": _OFFICIAL_SYSTEM}
    assert user["content"] == [
        {"type": "image_path", "image_path": "/run/gen/doc-000000-0.png"},
        {"type": "text", "text": _OFFICIAL_USER_TEXT},
    ]
    # Decoding is the benchmark_args defaults, from benchmark.yaml and as the fallback without them; the official
    # run's (temperature 0, max_tokens 512) is an override.
    defaults = (spec.benchmark_args["temperature"], spec.benchmark_args["max_tokens"])
    assert (request["temperature"], request["max_tokens"]) == defaults
    default = spec.process_request(_DOC, ["/run/gen/doc-000000-0.png"])
    assert (default["temperature"], default["max_tokens"]) == defaults
    official_decoding = {**spec.benchmark_args, "temperature": 0.0, "max_tokens": 512}
    official = spec.process_request(_DOC, ["/run/gen/doc-000000-0.png"], benchmark_args=official_decoding)
    assert (official["temperature"], official["max_tokens"]) == (0.0, 512)
    assert official["messages"] == request["messages"]


# (reply, official parse_score_response)
_OFFICIAL_PARSES = [
    ('{"description": "A green apple.", "scene score": 2, "reality score": 3}', 3.0),
    ('```json\n{"description": "A green apple.", "scene score": 2, "reality score": 1}\n```', 1.0),
    ('Here is my evaluation:\n{"description": "x", "scene score": 2, "reality score": 2}', 2.0),
    ('{"description": "A {curly} apple", "scene score": 2, "reality score": 3}', 3.0),
    ('{"description": "x", "overall score": 2.5, "reality score": 1}', 2.5),
    ('{"description": "x", "scene score": 2, "reality score": true}', 1.0),
    # A string or a list counts by its first number; the first object with a score wins.
    ('{"description": "x", "scene score": 2, "reality score": "3 points"}', 3.0),
    ('{"description": "x", "scene score": 2, "reality score": "2/3"}', 2.0),
    ('{"description": "x", "scene score": 2, "reality score": [2]}', 2.0),
    ('{"scene score": 1, "reality score": 0}\nRevised: {"scene score": 2, "reality score": 3}', 0.0),
    # Keys other than "overall score"/"reality score", and plain text, are ignored.
    ('{"description": "x", "scene_score": 2, "reality_score": 3}', None),
    ("Description: a ruler on a table. Scene score: 2. Reality score: 1.", None),
    ('{"description": "x", "scene score": 2, "reality score": null}', None),
    ('{"description": "x", "scene score": 2, "reality score": "N/A"}', None),
]


@pytest.mark.parametrize(("reply", "official"), _OFFICIAL_PARSES)
def test_sciencet2i_reply_parsing_is_the_official_parse_score_response(reply: str, official: float | None) -> None:
    row = _hooks().process_results(_DOC, results=[reply])
    assert (row["overall_score"], row["num_parse_failed"]) == (official, 0 if official is not None else 1)


def test_sciencet2i_averages_over_all_judged_images_like_compute_scores() -> None:
    """Averages across all judged images directly per official compute_scores rather than averaging per doc first."""
    spec = _hooks()
    docs_replies = [
        ({**_DOC, "category": "ripeness", "law": "biology"}, ['{"reality score": 3}', '{"reality score": 1}']),
        ({**_DOC, "category": "gravity", "law": "physics"}, ['{"reality score": 2}', "no score here"]),
        ({**_DOC, "category": "buoyancy", "law": "physics"}, ['{"reality score": 0}', '{"reality score": "3 points"}']),
    ]
    rows = [spec.process_results(doc, results=replies) for doc, replies in docs_replies]
    summary = spec.aggregate_results(rows)

    # compute_scores: {"overall_score": 0.6, "num_scored_samples": 5, "parse_failures": 1, ...}
    assert summary["overall_score"] == pytest.approx(0.6)
    categories = {key: value["overall_score"] for key, value in summary["category_scores"].items()}
    assert categories == pytest.approx({"buoyancy": 0.5, "gravity": 0.6666666666666666, "ripeness": 0.6666666666666666})
    laws = {key: value["overall_score"] for key, value in summary["law_scores"].items()}
    assert laws == pytest.approx({"biology": 0.6666666666666666, "physics": 0.5555555555555556})
    assert (summary["num_scored_images"], summary["num_judge_parse_failed"]) == (5, 1)
    assert [row["scores"] for row in rows] == [[3.0, 1.0], [2.0, None], [0.0, 3.0]]
