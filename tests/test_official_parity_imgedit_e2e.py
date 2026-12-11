"""ImgEdit-Bench scores like the official scripts in PKU-YuanGroup/ImgEdit (@ b798481, Benchmark/): basic_bench.py's
question (the prompt as the dataset has it, the original image, the edited image), step1_get_avgscore.py's parsing
and rounding, step2_typescore.py's type scores, the ImgEdit paper's Overall (Table 6: the mean of the type scores)
and UGE's get_average_score.py on its own. The judge and its decoding are img_eval's choice and are not checked here.

Three things differ from upstream on purpose. The UGE question (UGE_bench.py) gets one more line in its response
format, the score line that get_average_score.py reads: without it a judge that follows the format gives no score.
A reply in which the official parser finds no score is read once more for score lines whose number is followed by a
remark in parentheses or a closing period ("Score: 4 (Good)"); a reply the official parser scores keeps its value.
The multi-turn suite has no official script (Multiturn_readme.md: judged by hand): its documents are generated and
not judged.

The expected values were computed once with those official functions.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from img_eval.benchmarks.manager import get_benchmark_spec
from tests.golden_support import chat_server, run_cli, write_launch

# Shaped like prompts.json's templates: a newline at both ends.
_BASIC_TEMPLATE = (
    "\nYou are a data rater specializing in grading image addition edits.\n"
    "Prompt Compliance: A number from 1 to 5.\n"
    "editing instruction is : <edit_prompt>.\n\nBelow are the images before and after editing:\n"
)
# Shaped like UGE_bench.py's prompt (lines 10-31): it ends with its response format, a "Brief reasoning" line only.
_UGE_TEMPLATE = (
    "\nTask: Evaluation of Image Editing Process\n\n"
    "5 (Excellent): Perfect adherence to instructions.\n\n"
    "Editing Instruction: <edit_prompt>.\n\nBelow are the images before and after editing:\n\n"
    "Example Response Format:\n"
    "Brief reasoning: A short explanation of the score based on the criteria above, no more than 20 words.\n"
)
# What img_eval adds to that format.
_UGE_SCORE_LINE = "Score: A number from 1 to 5.\n"


def _image(color: tuple[int, int, int]) -> Image.Image:
    image = Image.new("RGB", (48, 32), color)
    image.paste((255 - color[0], color[1], 255 - color[2]), (0, 0, 24, 10))
    return image


def test_imgedit_asks_the_official_basic_bench_question(tmp_path: Path) -> None:
    spec = get_benchmark_spec("imgedit")
    assert spec.process_request is not None
    edited = tmp_path / "doc-000634-0.png"
    _image((10, 20, 30)).save(edited)
    # basic_edit.json key 634, trailing space included.
    prompt = "Replace the dragon made of pipe cleaners in the image with a bright yellow rubber duck. "
    doc = {
        "suite": "basic",
        "subset": "replace",
        "turn_prompts": [prompt],
        "judge_prompt_template": _BASIC_TEMPLATE,
        "source_image": _image((200, 100, 50)),
    }

    request = spec.process_request(doc, [str(edited)], benchmark_args=dict(spec.benchmark_args))

    (message,) = request["messages"]
    text, original, edited_part = message["content"]
    # basic_bench.py:36-37: template and instruction preserved without stripping.
    assert text == {"type": "text", "text": _BASIC_TEMPLATE.replace("<edit_prompt>", prompt)}
    assert original == {"type": "image", "image": doc["source_image"]}
    assert edited_part == {"type": "image_path", "image_path": str(edited)}


def test_imgedit_uge_question_is_the_official_one_plus_the_score_line(tmp_path: Path) -> None:
    spec = get_benchmark_spec("imgedit")
    assert spec.process_request is not None and spec.process_results is not None
    edited = tmp_path / "doc-000737-0.png"
    _image((10, 20, 30)).save(edited)
    # UGE_edit.json key 1.
    prompt = "Remove the lemon slice inside the glass, and turn the slice on the rim into an orange slice."
    doc = {
        "suite": "uge",
        "subset": "uge",
        "turn_prompts": [prompt],
        "judge_prompt_template": _UGE_TEMPLATE,
        "source_image": _image((200, 100, 50)),
    }

    request = spec.process_request(doc, [str(edited)], benchmark_args=dict(spec.benchmark_args))

    (message,) = request["messages"]
    text, original, edited_part = message["content"]
    # UGE_bench.py:55 with the score line after the format's last line; the images as for the basic suite.
    assert text == {"type": "text", "text": _UGE_TEMPLATE.replace("<edit_prompt>", prompt) + _UGE_SCORE_LINE}
    assert text["text"].endswith("no more than 20 words.\nScore: A number from 1 to 5.\n")
    assert original == {"type": "image", "image": doc["source_image"]}
    assert edited_part == {"type": "image_path", "image_path": str(edited)}

    # A reply in the official format alone has no score for get_average_score.py; one in the completed format has.
    literal = spec.process_results(doc, results=["Brief reasoning: The lemon slice is removed; the edit is natural."])
    assert (literal["overall_score"], literal["num_parse_failed"]) == (None, 1)
    completed = spec.process_results(doc, results=["Brief reasoning: The lemon slice is removed.\nScore: 4"])
    assert (completed["overall_score"], completed["num_parse_failed"]) == (4.0, 0)


# (reply, the score of step1_get_avgscore.py and get_average_score.py, which parse alike, or None where they find
# no score, img_eval's score). The two differ only where the official score is None.
_ITEM_SCORES = [
    # Rounded to 2 decimals for the item.
    ("Brief reasoning: ok.\nPrompt Compliance: 4\nVisual Naturalness: 3\nPhysical & Detail Coherence: 3", 3.33, 3.33),
    ("Brief reasoning: ok.\n**Prompt Compliance**: 5\n**Visual Naturalness**: 2\n**Physical & Detail Coherence**: 2",
     3.0, 3.0),
    ("Prompt Compliance: 10\nVisual Naturalness: 0\nPhysical & Detail Coherence: 5", 5.0, 5.0),  # no range check
    ("Prompt Compliance: 4\nPrompt Compliance: 5\nVisual Naturalness: 1", 3.33, 3.33),  # every line counts
    ("  Prompt Compliance: 4  \nVisual Naturalness:3\nNote: see: above\nPhysical & Detail Coherence: 2", 3.0, 3.0),
    ("Brief reasoning: fine.\nScore: 3", 3.0, 3.0),
    # A reply the official scripts score keeps their value: its lines with a remark or a period stay unread.
    ("Prompt Compliance: 4\nVisual Naturalness: 5 (excellent)\nPhysical & Detail Coherence: 3", 3.5, 3.5),
    ("Brief reasoning: fine.\nScore: 2\nScore: 5 (Excellent).", 2.0, 2.0),
    ("Prompt Compliance: 4.\nVisual Naturalness: 3.\nPhysical & Detail Coherence: 1", 1.0, 1.0),
    # No score for the official scripts, which read "<label>: <digits>" only. img_eval reads the number when a
    # remark in parentheses without a digit, a closing period, or both follow it.
    ("Brief reasoning: fine.\nScore: 3 (Acceptable)", None, 3.0),  # as in UGE_bench_readme.md:131
    # The shipped judge's reply to one UGE document of a real run: the second line is the score line.
    ("Brief reasoning: Door appears open as instructed, natural transition with no unnatural elements. "
     "Score: 4 (Good).\n\nScore: 4 (Good)", None, 4.0),
    ("Brief reasoning: fine.\nScore: 4 (Good).", None, 4.0),
    ("Brief reasoning: fine.\nScore: 4.", None, 4.0),
    ("Score: 5(Excellent)", None, 5.0),
    ("Score: 2 (Fair, the edit is visible)  ", None, 2.0),
    ("Brief reasoning: ok.\nPrompt Compliance: 4.\nVisual Naturalness: 3.\nPhysical & Detail Coherence: 3.", None,
     3.33),
    ("Prompt Compliance: 4 (good)\nVisual Naturalness: 3 (fair).\nPhysical & Detail Coherence: 2.", None, 3.0),
    # No score for either. A second number, in or outside a remark:
    ("Brief reasoning: fine.\nScore: 4 5", None, None),
    ("Brief reasoning: fine.\nScore: 4, 5", None, None),
    ("Brief reasoning: fine.\nScore: 4 (out of 5)", None, None),
    ("Brief reasoning: fine.\nScore: 4 (4/5)", None, None),
    # A fraction, a range, a decimal:
    ("Brief reasoning: ok.\nPrompt Compliance: 4/5\nVisual Naturalness: 3/5\nPhysical & Detail Coherence: 3/5", None,
     None),
    ("Brief reasoning: fine.\nScore: 4 / 5", None, None),
    ("Brief reasoning: fine.\nScore: 4-5", None, None),
    ("Brief reasoning: fine.\nScore: 3 to 4", None, None),
    ("Brief reasoning: fine.\nScore: 4.5", None, None),
    ("Brief reasoning: fine.\nScore: 4.0", None, None),
    # Words outside parentheses, two remarks, a period before the remark, emphasis, other punctuation:
    ("Brief reasoning: fine.\nScore: 4 Good", None, None),
    ("Brief reasoning: fine.\nScore: 4 - Good", None, None),
    ("Brief reasoning: fine.\nScore: 4 (Good) (really)", None, None),
    ("Brief reasoning: fine.\nScore: 4 ((Good))", None, None),
    ("Brief reasoning: fine.\nScore: 4. (Good)", None, None),
    ("Brief reasoning: fine.\nScore: **4**", None, None),
    ("Brief reasoning: fine.\nScore: 4?", None, None),
    ("Brief reasoning: fine.\nScore: (Good) 4", None, None),
    # Not a line of a label, one ": " and the value: a score inside the reasoning line (UGE_bench_readme.md:130-131
    # shows such replies; the official parser does not read them, and a number after the last of several ": " could
    # be anything), a list on one line.
    ("Brief reasoning: Instructions partially followed. Score: 2.", None, None),
    ("Brief reasoning: Ferrari logos replaced, edits slightly unnatural. Score: 3 (Acceptable)", None, None),
    ("Brief reasoning: 4 (Good). The person in the front seat is removed, but the editing is noticeable.", None, None),
    ("Brief reasoning: the ratio is now 16: 9 (wide).", None, None),
    ("Brief reasoning: ok. Prompt Compliance: 4, Visual Naturalness: 3, Physical & Detail Coherence: 3", None, None),
    ("", None, None),
]


def test_imgedit_reply_parsing_is_the_official_one_plus_remarks_for_both_suites() -> None:
    spec = get_benchmark_spec("imgedit")
    assert spec.process_results is not None
    mismatches = []
    for suite, subset in (("basic", "add"), ("uge", "uge")):
        doc = {"suite": suite, "subset": subset, "turn_prompts": ["add a cup"]}
        for reply, official, expected in _ITEM_SCORES:
            assert official is None or official == expected, reply  # what the official scripts score keeps its value
            row = spec.process_results(doc, results=[reply])
            if (row["overall_score"], row["num_parse_failed"]) != (expected, int(expected is None)):
                mismatches.append((suite, reply, row["overall_score"], expected))
    assert mismatches == []


# The E2E fixture: (suite, subset, instruction, image color, reply)
_LEMON = (240, 200, 40)
_DOCS = [
    ("basic", "add", "Add a red cup on the table. ", (90, 30, 30),
     "Brief reasoning: fine.\nPrompt Compliance: 4\nVisual Naturalness: 3\nPhysical & Detail Coherence: 3"),
    ("basic", "add", "Add a small dog", (30, 90, 30),
     "Brief reasoning: fine.\nPrompt Compliance: 5\nVisual Naturalness: 4\nPhysical & Detail Coherence: 4"),
    ("basic", "style", "Make it an ukiyo-e print", (30, 30, 90),
     "Brief reasoning: fine.\n**Style Fidelity**: 2\n**Content Preservation**: 3\n**Rendering Quality**: 3"),
    ("basic", "extract", "Extract the cat", (90, 90, 30),
     "Brief reasoning: fine.\nObject Identity: 4/5\nMask Precision: 3/5\nVisual Quality: 3/5"),
    ("uge", "uge", "Remove the lemon slice", _LEMON, "Brief reasoning: fine.\nScore: 4"),
    ("uge", "uge", "Remove the person in the front seat", (60, 60, 60),
     "Brief reasoning: fine. Score: 3 (Acceptable).\n\nScore: 3 (Acceptable)"),
    ("uge", "uge", "Change the logo", (120, 10, 160), "Brief reasoning: fine.\nScore: 2"),
    ("multiturn", "content_memory", "Add a hat", (10, 160, 120), ""),
]


def _fixture_benchmark(tmp_path: Path) -> Path:
    """The built-in imgedit hooks and benchmark.yaml over a local copy of _DOCS (Dataset.save_to_disk)."""
    import datasets

    builtin = get_benchmark_spec("imgedit").yaml_path.parent
    bench = tmp_path / "benchmarks" / "imgedit_fixture"
    bench.mkdir(parents=True)
    (bench / "utils.py").write_text((builtin / "utils.py").read_text(encoding="utf-8"), encoding="utf-8")
    yaml_text = (builtin / "benchmark.yaml").read_text(encoding="utf-8")
    assert yaml_text.startswith("benchmark: imgedit\n") and "  path: shi-labs/ImgEdit\n" in yaml_text
    yaml_text = yaml_text.replace("benchmark: imgedit\n", "benchmark: imgedit_fixture\n", 1)
    yaml_text = re.sub(r"  kwargs:\n    revision: \S+[^\n]*\n", "", yaml_text)  # the hub dataset's pinned revision
    (bench / "benchmark.yaml").write_text(yaml_text.replace("  path: shi-labs/ImgEdit\n", "  path: data\n"), "utf-8")
    rows = [
        {
            "subset": subset,
            "turn_prompts": [instruction] if suite != "multiturn" else [instruction, "Make it blue"],
            "source_image": _image(color),
            "suite": suite,
            "judge_prompt_template": {"basic": _BASIC_TEMPLATE, "uge": _UGE_TEMPLATE}.get(suite, ""),
        }
        for suite, subset, instruction, color, _ in _DOCS
    ]
    features = datasets.Features(
        {
            "subset": datasets.Value("string"),
            "turn_prompts": datasets.Sequence(datasets.Value("string")),
            "source_image": datasets.Image(),
            "suite": datasets.Value("string"),
            "judge_prompt_template": datasets.Value("string"),
        }
    )
    datasets.DatasetDict({"test": datasets.Dataset.from_list(rows, features=features)}).save_to_disk(bench / "data")
    return bench


def test_imgedit_scores_types_overall_and_uge_like_the_official_scripts(tmp_path: Path) -> None:
    """Overall is the mean of the basic edit types' scores (each 2 decimals, as step2_typescore.py rounds), not the
    mean over every basic and UGE item; a reply without a score is left out (the fractions), one whose score line
    carries a remark is scored; a multi-turn document is generated turn by turn and not judged."""
    bench = _fixture_benchmark(tmp_path)
    replies = {instruction: reply for *_, instruction, _, reply in _DOCS}

    def reply(body: dict[str, Any]) -> str:
        text = body["messages"][0]["content"][0]["text"]
        match = re.search(r"(?:editing instruction is :|Editing Instruction:) (.*)\.\n", text)
        assert match is not None, text
        return replies[match.group(1)]

    with chat_server(reply) as judge:
        judge_config = judge.write_judge_config(tmp_path / "judge.yaml")
        launch = write_launch(
            tmp_path,
            ["    mllm_as_judge_config:", f"      config_path: {judge_config}"],
            benchmarks="imgedit_fixture",
            images_per_prompt=1,
        )
        run_cli(launch, {"IMG_EVAL_BENCHMARK_PATHS": str(bench.parent)})

    run = tmp_path / "out" / "runs" / "dummy" / "none" / "imgedit_fixture"
    summary = json.loads((run / "eval" / "summary.json").read_text())
    # step2_typescore.py: add (3.33 + 4.33) / 2 = 3.83, style 2.67; Overall (3.83 + 2.67) / 2 = 3.25; UGE
    # (4 + 3 + 2) / 3 (get_average_score.py, with the "3 (Acceptable)" it does not read).
    assert summary["overall_score"] == 3.25
    assert summary["type_scores"] == {"add": 3.83, "style": 2.67}
    assert summary["uge_score"] == 3.0
    assert (summary["num_basic_scored"], summary["num_uge_scored"], summary["num_unscored"]) == (3, 3, 1)
    assert summary["num_multiturn_not_judged"] == 1
    assert (summary["num_judge_requests"], summary["num_judge_parse_failed"]) == (7, 1)
    # Coverage is over the seven documents that were to be scored: the multi-turn document is not one of them.
    assert (summary["coverage"], summary["num_not_judged"]) == (pytest.approx(6 / 7), 1)

    # On the wire: the prompt unstripped, then the original and the edited image.
    body = next(b for b in judge.bodies if "Add a red cup" in b["messages"][0]["content"][0]["text"])
    text, original, edited = body["messages"][0]["content"]
    assert text["text"] == _BASIC_TEMPLATE.replace("<edit_prompt>", "Add a red cup on the table. ")
    assert original["type"] == edited["type"] == "image_url"
    # The UGE question ends with the score line.
    uge_body = next(b for b in judge.bodies if "Remove the lemon slice" in b["messages"][0]["content"][0]["text"])
    assert uge_body["messages"][0]["content"][0]["text"] == (
        _UGE_TEMPLATE.replace("<edit_prompt>", "Remove the lemon slice") + _UGE_SCORE_LINE
    )

    # The multi-turn document: one image per turn, no request, no score; the run says so.
    assert len(judge.bodies) == 7
    rows = [json.loads(line) for line in (run / "eval" / "results.jsonl").read_text().splitlines()]
    (multiturn,) = [row for row in rows if row["suite"] == "multiturn"]
    assert multiturn["manual_review_required"] is True
    assert (multiturn["overall_score"], multiturn["num_requests"]) == (None, 0)
    assert sorted(path.name for path in (run / "gen").glob("doc-000007*")) == [
        "doc-000007_p00-0.png",
        "doc-000007_p01-0.png",
    ]
    log = (run / "run.log").read_text()
    assert "multi-turn documents are generated turn by turn and not judged, 1 in this run" in log
