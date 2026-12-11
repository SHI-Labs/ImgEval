"""T2I-CompBench scores like its official MLLM evaluation, MLLM_eval/gpt4v_eval.py
(github.com/Karine-Huang/T2I-CompBench @ 4aa4042), the judge model aside (GPT-4V there): one request per image with
every noun-phrase question, '"score": N,' parsing (0 when a reply has none) and per-category averages. Its prompts are
sent as they are meant: each category its own, without the defects of the official text (see utils.py).
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from img_eval.benchmarks.manager import get_benchmark_spec
from tests.golden_support import chat_server, image_bytes, run_cli, write_launch

_NOUN_PHRASES = [  # shi-labs/T2I_CompBench's noun_phrases of "a green bench and a blue bowl"
    {"chunk": "a green bench", "noun": "bench", "adj": "green"},
    {"chunk": "a blue bowl", "noun": "bowl", "adj": "blue"},
]
_BENCH_TEXT = (
    "You are my assistant to identify any objects and their color in the image. According to the image, evaluate if "
    "there is a green bench in the image. Give a score according to the following criteria:\n"
    "4: there is bench, and color is green.\n3: there is bench, color is mostly green.\n"
    "2: there is bench, but it is not green.\n1: no bench in the image.\n"
    "Provide your analysis and explanation in JSON format with the following keys: score (e.g., 1), explanation "
    "(within 20 words)."
)
# Each category's own prompt (gpt4v_eval.py:155-215), which the official always-true `elif category == "spatial" or
# "3d_spatial":` (:154) never reached for non-spatial ("action" there), numeracy and complex.
_HEADS = {
    "spatial": "You are my assistant to identify objects and their spatial layout in the image. According to the "
               'image, evaluate if the text "{prompt}" is correctly portrayed in the image. ',
    "3d_spatial": "You are my assistant to identify objects and their spatial layout in the image. According to the "
                  'image, evaluate if the text "{prompt}" is correctly portrayed in the image. ',
    "non_spatial": "You are my assistant to identify the actions, events, objects and their relationships in the "
                   'image. According to the image, evaluate if the text "{prompt}" is correctly portrayed in the '
                   "image. ",
    "numeracy": "You are my assistant to identify objects and their quantities in the image. According to the image, "
                'evaluate how well the image aligns with the text prompt: "{prompt}" ',
    "complex": "You are my assistant to evaluate the correspondence of the image to a given text prompt. focus on the "
               "objects in the image and their attributes (such as color, shape, texture), spatial layout and action "
               'relationships. According to the image, evaluate how well the image aligns with the text prompt: '
               '"{prompt}" ',
}


def _texts(request: dict[str, Any]) -> list[str]:
    (message,) = request["messages"]
    image, *texts = message["content"]
    assert image == {"type": "image_path", "image_path": "/run/gen/doc-000000-0.png"}  # the image first
    return [part["text"] for part in texts]


def test_t2icompbench_attribute_request_asks_every_noun_phrase_of_the_dataset() -> None:
    """Evaluates with one request per image containing a question per noun phrase, following cleaned official
    prompt criteria. Decoding settings are passed via benchmark_args."""
    spec = get_benchmark_spec("t2icompbench")
    assert spec.process_request is not None
    doc = {"prompt": "a green bench and a blue bowl", "category": "color", "noun_phrases": _NOUN_PHRASES}
    request = spec.process_request(doc, ["/run/gen/doc-000000-0.png"], benchmark_args=dict(spec.benchmark_args))
    texts = _texts(request)
    assert texts == [_BENCH_TEXT, _BENCH_TEXT.replace("a green bench", "a blue bowl").replace("bench", "bowl")
                     .replace("green", "blue")]
    official = spec.process_request(doc, ["/run/gen/doc-000000-0.png"], {"temperature": 1.0, "max_tokens": 300})
    assert (official["temperature"], official["max_tokens"], _texts(official)) == (1.0, 300, texts)


@pytest.mark.parametrize("category", sorted(_HEADS))
def test_t2icompbench_each_category_gets_its_own_prompt(category: str) -> None:
    """Verifies each category uses its corresponding prompt template with the prompt text interpolated."""
    spec = get_benchmark_spec("t2icompbench")
    assert spec.process_request is not None
    prompt = "two boys next to a red car"
    (text,) = _texts(spec.process_request({"prompt": prompt, "category": category}, ["/run/gen/doc-000000-0.png"]))
    head = _HEADS[category].format(prompt=prompt)
    assert text.startswith(head + "Give a score according to the following criteria:\n")
    assert "5: " in text and "1: " in text and text.endswith("explanation (within 20 words).")
    for defect in ("0 to 100", "previous answer", "{prompt_name}", "  "):
        assert defect not in text


def test_t2icompbench_rejects_an_unknown_category() -> None:
    spec = get_benchmark_spec("t2icompbench")
    assert spec.process_request is not None
    with pytest.raises(ValueError, match="unknown T2I-CompBench category 'action'"):
        spec.process_request({"prompt": "a dog", "category": "action"}, ["/run/gen/doc-000000-0.png"])


def test_t2icompbench_attribute_row_without_noun_phrases_is_an_error() -> None:
    """The questions of a color/shape/texture prompt come from the dataset's noun_phrases (extracted with the
    official spaCy pins); a row without them is not parsed with whatever spaCy is installed."""
    spec = get_benchmark_spec("t2icompbench")
    assert spec.process_request is not None
    doc = {"prompt": "yellow bananas and a canary which sings", "category": "color"}
    with pytest.raises(ValueError, match="one question per noun phrase of a color prompt.*no noun_phrases"):
        spec.process_request(doc, ["/run/gen/doc-000000-0.png"])


# (reply, the image score gpt4v_eval.py:258-269 gives it, unparsed)
_OFFICIAL_PARSES = [
    ('{"score": 3, "explanation": "the bench is green"}', 3.0, 0),
    ('```json\n{\n  "score": 2,\n  "explanation": "mostly blue"\n}\n```', 2.0, 0),
    ('[{"score": 4, "explanation": "a"}, {"score": 1, "explanation": "b"}]', 2.5, 0),
    # The pattern requires one space and a comma after the number: these replies score 0.
    ('{"explanation": "the bench is green", "score": 3}', 0.0, 1),
    ('{"score":4, "explanation": "no space"}', 0.0, 1),
    # A failed request reaches process_results as an empty reply: 0, as after the official three attempts.
    ("", 0.0, 1),
]


@pytest.mark.parametrize(("reply", "official_score", "unparsed"), _OFFICIAL_PARSES)
def test_t2icompbench_reply_parsing_is_the_official_pattern(reply: str, official_score: float, unparsed: int) -> None:
    spec = get_benchmark_spec("t2icompbench")
    assert spec.process_results is not None
    row = spec.process_results({"prompt": "p", "category": "color", "sub_split": "seen"}, results=[reply])
    assert row["image_scores"] == [official_score]
    assert (row["overall_score"], row["num_parse_failed"]) == (official_score, unparsed)


def test_t2icompbench_categories_average_images_and_overall_averages_categories() -> None:
    """Each category averages scores across its images, and overall_score is the unweighted mean across categories."""
    spec = get_benchmark_spec("t2icompbench")
    assert spec.process_results is not None and spec.aggregate_results is not None
    replies = [
        ("color", ['{"score": 4, "explanation": "a"}', '{"explanation": "b", "score": 2}']),
        ("color", ['{"score": 2, "explanation": "c"}', '{"score": 3, "explanation": "d"}']),
        ("numeracy", ['{"score": 5, "explanation": "e"}', '{"score": 4, "explanation": "f"}']),
    ]
    rows = [
        spec.process_results({"prompt": "p", "category": category, "sub_split": ""}, results=results)
        for category, results in replies
    ]
    summary = spec.aggregate_results(rows)
    assert summary["category_scores"] == {
        "color": {"overall_score": 2.25, "num_images": 4},
        "numeracy": {"overall_score": 4.5, "num_images": 2},
    }
    assert summary["overall_score"] == pytest.approx(3.375)
    assert (summary["num_images"], summary["num_judge_requests"], summary["num_judge_parse_failed"]) == (6, 6, 1)


_RED, _BLUE = (255, 0, 0), (0, 0, 255)


def _t2i_judge(body: dict[str, Any]) -> str:
    """One JSON object per text part: on the red (first) image 5 for a single question, 4, 3, ... for several; 2 on
    the blue (second) image, where "two boys" is answered with the score as the last key."""
    (message,) = body["messages"]
    image_part, *text_parts = message["content"]
    red = Image.open(io.BytesIO(image_bytes(image_part))).convert("RGB").getpixel((0, 0)) == _RED
    texts = [part["text"] for part in text_parts]
    if not red and '"two boys"' in texts[0]:
        return '{"explanation": "two boys", "score": 2}'
    scores = [(5 if len(texts) == 1 else 4 - j) if red else 2 for j in range(len(texts))]
    objects = [f'{{"score": {score}, "explanation": "fake"}}' for score in scores]
    return objects[0] if len(objects) == 1 else "[" + ", ".join(objects) + "]"


def test_t2icompbench_two_images_per_prompt_end_to_end(tmp_path: Path) -> None:
    """Two images per prompt: one request per image with every question, the image scored by the official mean of
    its reply's scores, 0 for the reply the official pattern cannot read (counted)."""
    builtin = get_benchmark_spec("t2icompbench").yaml_path.parent
    bench = tmp_path / "benchmarks" / "t2icompbench_fixture"
    bench.mkdir(parents=True)
    (bench / "utils.py").write_text((builtin / "utils.py").read_text(encoding="utf-8"), encoding="utf-8")
    yaml_text = (builtin / "benchmark.yaml").read_text(encoding="utf-8")
    assert yaml_text.startswith("benchmark: t2icompbench\n")
    yaml_text = yaml_text.replace("benchmark: t2icompbench\n", "benchmark: t2icompbench_fixture\n", 1)
    start = yaml_text.index("dataset:\n")
    end = yaml_text.index("\n\n", start)
    assert "path: shi-labs/T2I_CompBench" in yaml_text[start:end]
    (bench / "benchmark.yaml").write_text(yaml_text[:start] + "dataset:\n  path: data.jsonl" + yaml_text[end:],
                                          encoding="utf-8")
    phrases = [{"chunk": "a red apple", "noun": "apple", "adj": "red"},
               {"chunk": "yellow bananas", "noun": "banana", "adj": "yellow"}]
    docs = [
        {"prompt": "a red apple and yellow bananas", "category": "color", "sub_split": "seen", "noun_phrases": phrases},
        {"prompt": "two boys", "category": "numeracy", "sub_split": "", "noun_phrases": []},
        {"prompt": "The red hat was on top of the brown coat rack.", "category": "complex", "sub_split": "spatial",
         "noun_phrases": []},
    ]
    (bench / "data.jsonl").write_text("".join(json.dumps(doc) + "\n" for doc in docs), encoding="utf-8")
    gen = tmp_path / "out" / "runs" / "dummy" / "none" / "t2icompbench_fixture" / "gen"
    gen.mkdir(parents=True)
    for doc_index in range(len(docs)):
        for sample, color in enumerate((_RED, _BLUE)):
            Image.new("RGB", (16, 16), color).save(gen / f"doc-{doc_index:06d}-{sample}.png")

    with chat_server(_t2i_judge) as judge:
        # The official scripts send each image file as it is.
        judge_config = judge.write_judge_config(tmp_path / "judge.yaml", image_jpeg_quality=None)
        launch = write_launch(
            tmp_path,
            ["    mllm_as_judge_config:", f"      config_path: {judge_config}"],
            benchmarks="t2icompbench_fixture",
            images_per_prompt=2,
        )
        run_cli(launch, {"IMG_EVAL_BENCHMARK_PATHS": str(bench.parent)})

    texts = [[part["text"] for part in body["messages"][0]["content"][1:]] for body in judge.bodies]
    assert sorted(len(request) for request in texts) == [1, 1, 1, 1, 2, 2]
    single = [request[0] for request in texts if len(request) == 1]
    assert sum(text.startswith(_HEADS["numeracy"].format(prompt="two boys")) for text in single) == 2
    assert sum(text.startswith(_HEADS["complex"].format(prompt="The red hat was on top of the brown coat rack."))
               for text in single) == 2
    summary = json.loads((gen.parent / "eval" / "summary.json").read_text())
    # color: (mean(4, 3) + 2) / 2; numeracy: (5 + 0) / 2, its second reply unreadable; complex: (5 + 2) / 2
    assert summary["category_scores"] == {
        "color": {"overall_score": 2.75, "num_images": 2},
        "complex": {"overall_score": 3.5, "num_images": 2},
        "numeracy": {"overall_score": 2.5, "num_images": 2},
    }
    assert summary["overall_score"] == pytest.approx((2.75 + 3.5 + 2.5) / 3)
    assert (summary["num_judge_requests"], summary["num_judge_parse_failed"]) == (6, 1)
