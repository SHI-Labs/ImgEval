"""DPG-Bench scores like the official ELLA evaluation (github.com/TencentQQGYLab/ELLA @ 3c228f1,
dpg_bench/compute_dpg_bench.py), the VQA model aside (mPLUG-large there, a chat judge here): the same questions, yes/no
scoring, parent/child zero-out, per-image and per-prompt averaging, L1/L2 categories and dropped images.

The expected image and prompt scores were computed once with the official functions: prepare_dpg_data and
compute_dpg_one_sample on a two-cell grid (--pic-num 2) answered by a stub VQA model. The categories pool every
image's answers before the zero-out under the csv's tuple categories (compute_dpg_bench.py:207-249); the official
main() pools only the last grid cell's, as qid2scores_orig is overwritten in the loop over the cells.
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

# dpg_bench.csv rows: (proposition_id, dependency, category_broad, category_detailed, question), with their tuple in
# _TUPLES. partiprompts87 question 11 is "relation - non-spatial" by its tuple (spatial in the columns), partiprompts105
# question 4 is "other - count" (no detailed category), partiprompts161 has two "global -" questions.
_ITEMS = {
    "partiprompts87": [
        (1, "0", "entity", "whole", "Are there geometric shapes?"),
        (2, "1", "attribute", "texture", "Is the surface dark and matte black?"),
        (3, "1", "other", "count", "Are there ten triangles?"),
        (4, "1", "other", "count", "Are there five squares?"),
        (5, "1", "attribute", "shape", "Are the triangles geometric shapes?"),
        (6, "1", "attribute", "shape", "Are the squares geometric shapes?"),
        (7, "3", "attribute", "color", "Are the triangles vibrant red?"),
        (8, "3", "attribute", "color", "Are the triangles deep blue?"),
        (9, "4", "attribute", "color", "Are the squares white?"),
        (10, "1,2", "relation", "spatial", "Are the geometric shapes on the surface?"),
        (11, "3,4", "relation", "spatial", "Do the triangles and squares create a contrast?"),
    ],
    "partiprompts161": [
        (1, "0", "global", "", "Is this a detailed painting?"),
        (2, "0", "global", "", "Is this an oil painting?"),
        (3, "0", "entity", "whole", "Is there a raccoon?"),
        (4, "3", "entity", "part", "Does the raccoon have a top hat?"),
        (5, "3", "entity", "part", "Is the raccoon's fur textured?"),
        (6, "3", "entity", "part", "Are the raccoon's paws holding an apple?"),
        (7, "0", "entity", "whole", "Is there an apple?"),
        (8, "4", "attribute", "color", "Is the top hat black?"),
        (9, "5", "attribute", "color", "Is the fur of the raccoon varied in color?"),
        (10, "5", "attribute", "texture", "Is the fur of the raccoon textured?"),
        (11, "5", "attribute", "texture", "Is the background swirling?"),
        (12, "5", "attribute", "texture", "Is the background vibrant?"),
        (13, "5", "attribute", "texture", "Does the background give the impression of movement?"),
        (14, "3,7", "relation", "spatial", "Is the raccoon clutching the apple?"),
        (15, "3,11", "relation", "spatial", "Is the raccoon in the background?"),
        (16, "3", "entity", "state", "Is the raccoon elderly?"),
        (17, "3", "entity", "state", "Is the raccoon adorned?"),
        (18, "3", "entity", "state", "Is the raccoon distinguished?"),
    ],
    "partiprompts105": [
        (1, "0", "entity", "whole", "Is there a family?"),
        (2, "1", "other", "count", "Are there four family members?"),
        (3, "1", "entity", "whole", "Are there adults?"),
        (4, "3", "other", "", "Are there two adults?"),
        (5, "1", "entity", "whole", "Are there children?"),
        (6, "3", "other", "count", "Are there two children?"),
        (7, "0", "entity", "whole", "Is there a beach?"),
        (8, "0", "entity", "whole", "Are there waves?"),
        (9, "0", "entity", "whole", "Are there feet?"),
        (10, "0", "entity", "whole", "Is there a sky?"),
        (11, "0", "entity", "whole", "Are there seagulls?"),
        (12, "0", "entity", "whole", "Is there a lighthouse?"),
        (13, "1", "attribute", "size", "Is the family size four?"),
        (14, "7", "attribute", "texture", "Is the beach sandy?"),
        (15, "7", "attribute", "texture", "Are the waves gentle?"),
        (16, "9", "attribute", "texture", "Are their feet bare?"),
        (17, "10", "attribute", "color", "Is the sky clear blue?"),
        (18, "3,4", "relation", "spatial", "Are the adults holding hands?"),
        (19, "5,7", "relation", "spatial", "Are the children skipping ahead on the beach?"),
        (20, "11,7", "relation", "spatial", "Are the seagulls flying near the water's edge?"),
        (21, "12,7", "relation", "spatial", "Is the lighthouse standing tall on a rocky outcrop?"),
    ],
}
_TUPLES = {
    "partiprompts87": [
        "entity - whole (geometric shapes)", "attribute - texture (surface, matte black)",
        "other - count (triangles, ==10)", "other - count (squares, ==5)", "attribute - shape (triangles, geometric)",
        "attribute - shape (squares, geometric)", "attribute - color (triangles, vibrant red)",
        "attribute - color (triangles, deep blue)", "attribute - color (squares, white)",
        "relation - spatial (geometric shapes, surface, on)", "relation - non-spatial (triangles, squares, contrast)",
    ],
    "partiprompts161": [
        "global - (detailed)", "global - (oil painting)", "entity - whole (raccoon)",
        "entity - part (raccoon's top hat)",
        "entity - part (raccoon's fur)", "entity - part (raccoon's paws)", "entity - whole (apple)",
        "attribute - color (top hat, black)", "attribute - color (fur, varied)", "attribute - texture (fur, textured)",
        "attribute - texture (background, swirling)", "attribute - texture (background, vibrant)",
        "attribute - texture (background, movement)", "relation - spatial (raccoon, apple, clutch)",
        "relation - spatial (raccoon, background, in)", "entity - state (raccoon, elderly)",
        "entity - state (raccoon, adorned)", "entity - state (raccoon, distinguished)",
    ],
    "partiprompts105": [
        "entity - whole (family)", "other - count (family members, ==4)", "entity - whole (adults)",
        "other - count (adults, ==2)", "entity - whole (children)", "other - count (children, ==2)",
        "entity - whole (beach)", "entity - whole (waves)", "entity - whole (feet)", "entity - whole (sky)",
        "entity - whole (seagulls)", "entity - whole (lighthouse)", "attribute - size (family, four)",
        "attribute - texture (beach, sandy)", "attribute - texture (waves, gentle)", "attribute - texture (feet, bare)",
        "attribute - color (sky, clear blue)", "relation - spatial (adults, children, hold hands)",
        "relation - spatial (children, beach, skip ahead)", "relation - spatial (seagulls, water's edge, fly)",
        "relation - spatial (lighthouse, rocky outcrop, stand tall)",
    ],
}
# The questions answered "no" on the first and on the second image of every prompt; all others are "yes".
_NO = (
    {"Are there ten triangles?", "Is the surface dark and matte black?", "Is there a raccoon?",
     "Is this an oil painting?", "Are there two adults?"},
    {"Are there geometric shapes?", "Is the top hat black?", "Is the background swirling?",
     "Are there four family members?", "Is there a beach?"},
)
# compute_dpg_one_sample: the per-image scores and their mean (x100), and the "DPG-Bench score" over the three prompts.
_OFFICIAL_IMAGE_SCORES = {
    "partiprompts87": [45.45454545454545, 0.0],
    "partiprompts161": [11.11111111111111, 83.33333333333334],
    "partiprompts105": [90.47619047619048, 66.66666666666666],
}
_OFFICIAL_PROMPT_SCORES = {
    "partiprompts87": 22.727272727272727,
    "partiprompts161": 47.22222222222222,
    "partiprompts105": 78.57142857142857,
}
_OFFICIAL_DPG_SCORE = 49.50697450697451
# The answers before the zero-out of both images of every prompt, pooled by L1 / L2 (x100, number of answers).
_L1 = {
    "attribute": (91.17647058823529, 34),
    "entity": (91.66666666666667, 36),
    "global": (75.0, 4),
    "other": (70.0, 10),
    "relation": (100.0, 16),
}
_L2 = {
    "attribute - color": (91.66666666666667, 12),
    "attribute - shape": (100.0, 4),
    "attribute - size": (100.0, 2),
    "attribute - texture": (87.5, 16),
    "entity - part": (100.0, 6),
    "entity - state": (100.0, 6),
    "entity - whole": (87.5, 24),
    "global -": (75.0, 4),
    "other - count": (70.0, 10),
    "relation - non-spatial": (100.0, 2),
    "relation - spatial": (100.0, 14),
}
_FAIL_QUESTION = "Is the judge reachable?"
_FAIL_DOC = {
    "item_id": "judge_failure",
    "prompt": "a doc whose second question never gets an answer",
    "questions": [
        {"proposition_id": 1, "dependency": "0", "category_broad": "entity", "category_detailed": "whole",
         "question": "Is there a judge?", "tuple": "entity - whole (judge)"},
        {"proposition_id": 2, "dependency": "1", "category_broad": "entity", "category_detailed": "state",
         "question": _FAIL_QUESTION, "tuple": "entity - state (judge, reachable)"},
    ],
}


def _doc(item_id: str) -> dict[str, Any]:
    return {
        "item_id": item_id,
        "prompt": f"the prompt of {item_id}",
        "questions": [
            {"proposition_id": pid, "dependency": dep, "category_broad": broad, "category_detailed": detailed,
             "question": question, "tuple": tuple_}
            for (pid, dep, broad, detailed, question), tuple_ in zip(_ITEMS[item_id], _TUPLES[item_id], strict=True)
        ],
    }


def _replies(item_id: str) -> list[str]:
    """Two images' replies, in the order the framework passes them: image by image, questions by proposition_id."""
    questions = [row[4] for row in sorted(_ITEMS[item_id])]
    return ["No." if question in _NO[image] else "Yes, there is." for image in (0, 1) for question in questions]


def _assert_categories(summary: dict[str, Any]) -> None:
    for key, official in (("l1_category_scores", _L1), ("l2_category_scores", _L2)):
        got = {name: (value["accuracy"], value["num_questions"]) for name, value in summary[key].items()}
        assert got.keys() == official.keys()
        for name, (accuracy, count) in official.items():
            assert got[name] == (pytest.approx(accuracy), count), name


def test_dpgbench_scores_two_images_like_the_official_grid() -> None:
    """Two images per prompt score like two cells of the official grid: each image is zeroed and averaged
    individually, the prompt averages its images, and L1/L2 pool answers under tuple categories."""
    spec = get_benchmark_spec("dpgbench")
    assert spec.process_results is not None and spec.aggregate_results is not None
    rows = []
    for item_id in _ITEMS:
        row = spec.process_results(
            _doc(item_id), results=_replies(item_id), image_paths_by_sample=[["cell0.png"], ["cell1.png"]]
        )
        assert row["image_scores"] == pytest.approx(_OFFICIAL_IMAGE_SCORES[item_id])
        assert row["overall_score"] == pytest.approx(_OFFICIAL_PROMPT_SCORES[item_id])
        assert (row["num_requests"], row["num_parse_failed"]) == (2 * len(_ITEMS[item_id]), 0)
        rows.append(row)

    summary = spec.aggregate_results(rows)
    assert summary["overall_score"] == pytest.approx(_OFFICIAL_DPG_SCORE)
    _assert_categories(summary)
    assert (summary["num_scored"], summary["num_images"]) == (3, 6)


def test_dpgbench_failed_request_drops_the_image_and_is_counted() -> None:
    """compute_dpg_bench.py:213-215 excludes an image when a judge request fails. A reply that is neither yes nor
    no scores 0, matching official float(answer == 'yes')."""
    spec = get_benchmark_spec("dpgbench")
    assert spec.process_results is not None and spec.aggregate_results is not None
    dropped = spec.process_results(_FAIL_DOC, results=["Yes.", ""])
    assert (dropped["overall_score"], dropped["skipped"], dropped["num_requests_failed"]) == (
        None, "judge_request_failed", 1
    )
    garbled = spec.process_results(_FAIL_DOC, results=["Yes.", "I cannot tell."])
    assert (garbled["overall_score"], garbled["num_parse_failed"]) == (50.0, 1)

    one_image = spec.process_results(_doc("partiprompts87"), results=_replies("partiprompts87")[:11])
    summary = spec.aggregate_results([one_image, dropped])
    assert summary["overall_score"] == pytest.approx(45.45454545454545)
    assert (summary["num_evaluated"], summary["num_scored"]) == (2, 1)
    assert (summary["num_skipped_judge_request_failed"], summary["num_judge_requests_failed"]) == (1, 1)


def _dpg_judge(body: dict[str, Any]) -> str | int:
    """Answers from the image (red: first image, blue: second) and the question; one question always fails."""
    (image_part, text_part) = body["messages"][0]["content"]
    first_pixel = Image.open(io.BytesIO(image_bytes(image_part))).convert("RGB").getpixel((0, 0))
    image_index = 0 if first_pixel == (255, 0, 0) else 1
    question = text_part["text"].removesuffix(" Please answer yes or no.")
    if question == _FAIL_QUESTION:
        return 500
    return "No." if question in _NO[image_index] else "Yes."


def test_dpgbench_two_images_per_prompt_end_to_end(tmp_path: Path) -> None:
    """A run with images_per_prompt 2 matches official two-cell scoring; prompts with failed questions are
    excluded and counted."""
    builtin = get_benchmark_spec("dpgbench").yaml_path.parent
    bench = tmp_path / "benchmarks" / "dpgbench_fixture"
    bench.mkdir(parents=True)
    for path in builtin.iterdir():
        if path.suffix == ".py":
            (bench / path.name).write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    yaml_text = (builtin / "benchmark.yaml").read_text(encoding="utf-8")
    assert yaml_text.startswith("benchmark: dpgbench\n")
    yaml_text = yaml_text.replace("benchmark: dpgbench\n", "benchmark: dpgbench_fixture\n", 1)
    start = yaml_text.index("dataset:\n")
    end = yaml_text.index("\n\n", start)
    assert "path: shi-labs/DPG-Bench" in yaml_text[start:end]
    yaml_text = yaml_text[:start] + "dataset:\n  path: data.jsonl" + yaml_text[end:]
    (bench / "benchmark.yaml").write_text(yaml_text, encoding="utf-8")
    docs = [_doc(item_id) for item_id in _ITEMS] + [_FAIL_DOC]
    (bench / "data.jsonl").write_text("".join(json.dumps(doc) + "\n" for doc in docs), encoding="utf-8")
    # The images the judge sees: red for every prompt's first image, blue for its second.
    gen = tmp_path / "out" / "runs" / "dummy" / "none" / "dpgbench_fixture" / "gen"
    gen.mkdir(parents=True)
    for doc_index in range(len(docs)):
        for sample, color in enumerate(((255, 0, 0), (0, 0, 255))):
            Image.new("RGB", (16, 16), color).save(gen / f"doc-{doc_index:06d}-{sample}.png")

    with chat_server(_dpg_judge) as judge:
        # The official scripts send each image file as it is.
        judge_config = judge.write_judge_config(tmp_path / "judge.yaml", batch_size=8, image_jpeg_quality=None)
        launch = write_launch(
            tmp_path,
            ["    mllm_as_judge_config:", f"      config_path: {judge_config}"],
            benchmarks="dpgbench_fixture",
            images_per_prompt=2,
        )
        run_cli(launch, {"IMG_EVAL_BENCHMARK_PATHS": str(bench.parent)})

    assert len(judge.requests) == 2 * (11 + 18 + 21 + 2)
    summary = json.loads((gen.parent / "eval" / "summary.json").read_text())
    assert summary["overall_score"] == pytest.approx(_OFFICIAL_DPG_SCORE)
    _assert_categories(summary)
    assert (summary["num_evaluated"], summary["num_scored"], summary["num_images"]) == (4, 3, 6)
    assert (summary["num_skipped_judge_request_failed"], summary["num_judge_requests_failed"]) == (1, 2)
    rows = [json.loads(line) for line in (gen.parent / "eval" / "results.jsonl").read_text().splitlines()]
    assert {row["item_id"]: row["overall_score"] for row in rows} == pytest.approx(
        {**_OFFICIAL_PROMPT_SCORES, "judge_failure": None}
    )
