from __future__ import annotations

from typing import Any

import pytest

from img_eval.benchmarks.manager import get_benchmark_spec
from img_eval.benchmarks.reward_utils import reward_aggregate_results, reward_process_results


def test_wise_process_results_supports_text_payloads() -> None:
    spec = get_benchmark_spec("wise")
    assert spec.process_results is not None

    doc = {
        "prompt_id": 1,
        "Prompt": "a photo of a cat",
        "Subcategory": "animals",
        "bucket": "CULTURE",
    }
    row = spec.process_results(doc, results=["Consistency: 2\nRealism: 1\nAesthetic Quality: 0"])
    assert row["num_requests"] == 1
    assert row["num_parse_failed"] == 0
    assert row["overall_score"] == pytest.approx(0.8)


def test_drawbench_is_reward_only() -> None:
    spec = get_benchmark_spec("drawbench")
    assert spec.process_request is None
    assert spec.process_results is None
    assert spec.aggregate_results is None
    assert callable(spec.doc_to_generation_plan)


def test_gedit_process_results_rejects_malformed_scores() -> None:
    spec = get_benchmark_spec("gedit")
    assert spec.process_results is not None

    doc = {"task_type": "color_alter", "instruction_language": "en", "Intersection_exist": True}
    row = spec.process_results(doc, results=['{"score": [9, 4]}', "score = [8, 9]"])
    assert row["overall_score"] == pytest.approx((4 * 8) ** 0.5)

    # A negative score (math domain error) or one that is not a number: a parse failure, never an exception.
    for sc_reply in ('{"score": [-1, 3]}', "[1..0, 2]", '{"score": ["N/A", 3]}'):
        row = spec.process_results(doc, results=[sc_reply, '{"score": [8, 8]}'])
        assert (row["overall_score"], row["num_parse_failed"]) == (None, 1), sc_reply

    # VIEScore checks no range: a bare "[11, 3]" scores min(11, 3) = 3 (viescore/utils.py:194, __init__.py:92).
    row = spec.process_results(doc, results=["[11, 3]", '{"score": [8, 8]}'])
    assert row["overall_score"] == pytest.approx((3 * 8) ** 0.5)


def test_t2icorebench_process_results_supports_grouped_text() -> None:
    spec = get_benchmark_spec("t2icorebench")
    assert spec.process_results is not None

    doc = {
        "ID": "C-MI-0001",
        "Prompt": "prompt",
        "Checklist": [{"question": "q1", "tags": []}, {"question": "q2", "tags": []}],
        "task": "C-MI",
    }
    text_row = spec.process_results(doc, results=["yes", "no"])
    assert text_row["overall_score"] == pytest.approx(0.5)


def test_imgedit_process_results_preserves_manual_flow_and_text_scoring() -> None:
    spec = get_benchmark_spec("imgedit")
    assert spec.process_results is not None

    single_turn_doc = {
        "subset": "add",
        "suite": "basic",
        "turn_prompts": ["add a cup"],
    }
    text_row = spec.process_results(single_turn_doc, results=["Final Score: 4"])
    assert text_row["overall_score"] == pytest.approx(4.0)

    multi_turn_doc = {
        "subset": "content_memory",
        "suite": "multiturn",
        "turn_prompts": ["add a cup", "remove it"],
    }
    multiturn_row = spec.process_results(multi_turn_doc, results=[2.0])
    assert multiturn_row["manual_review_required"] is True
    assert multiturn_row["overall_score"] is None


def test_risebench_process_results_supports_text_for_temporal_and_logical() -> None:
    spec = get_benchmark_spec("risebench")
    assert spec.process_results is not None

    temporal_doc = {
        "subset": "temporal_reasoning",
        "prompt": "prompt",
        "reference": "reference",
        "consistency_prompt": "consistency",
        "reasoning_prompt": "reasoning",
        "quality_prompt": "quality",
        "consistency_weight": 0.3,
        "reasoning_weight": 0.5,
        "quality_weight": 0.2,
        "is_binary_score": False,
    }
    text_row = spec.process_results(temporal_doc, results=["Final Score: 5", "Final Score: 4", "Final Score: 3"])
    # gpt_eval.py:287-299: 0.3 * consistency + 0.5 * reasoning + 0.2 * plausibility.
    assert text_row["score"] == pytest.approx(0.3 * 5 + 0.5 * 4 + 0.2 * 3)

    logical_doc = {
        "subset": "logical_reasoning",
        "prompt": "prompt",
        "reference_image": "reference.png",
        "consistency_prompt": "consistency",
        "reasoning_prompt": "reasoning",
        "quality_prompt": "",
        "consistency_weight": 0.3,
        "reasoning_weight": 0.7,
        "quality_weight": 0.0,
        "is_binary_score": True,
    }
    logical_text_row = spec.process_results(logical_doc, results=["Final Score: 5", "Final Score: 5"])
    assert logical_text_row["score"] == pytest.approx(5.0)


def test_shared_reward_process_results_averages_the_scored_samples() -> None:
    """reward_utils process_results averages a doc's scored samples, for one image or several."""
    t2i_row = reward_process_results(results=[0.25, 0.75])
    assert t2i_row["overall_score"] == pytest.approx(0.5)
    assert t2i_row["num_samples_scored"] == 2

    edit_row = reward_process_results(results=[3.0])
    assert edit_row["overall_score"] == pytest.approx(3.0)

    empty_row = reward_process_results(results=[])
    assert empty_row["overall_score"] is None
    assert empty_row["num_samples_scored"] == 0

    # None is a sample whose scoring failed: counted, not averaged.
    partial_row = reward_process_results(results=[0.5, None])
    assert partial_row["overall_score"] == pytest.approx(0.5)
    assert (partial_row["num_samples_scored"], partial_row["num_samples_failed"]) == (1, 1)
    assert reward_process_results(results=[None])["overall_score"] is None


def test_shared_reward_process_results_includes_group_by_fields() -> None:
    doc = {"category": "Colors", "prompts": "a red cube"}
    row = reward_process_results(results=[0.5], doc=doc, group_by=("category",))
    assert row["category"] == "Colors"
    assert row["overall_score"] == pytest.approx(0.5)


def test_shared_reward_aggregate_results_with_group_by() -> None:
    results = [
        {"overall_score": 0.8, "category": "Colors"},
        {"overall_score": 0.6, "category": "Colors"},
        {"overall_score": 0.4, "category": "Counting"},
    ]
    summary = reward_aggregate_results(results, group_by=("category",))
    assert summary["overall_score"] == pytest.approx(0.6)
    assert summary["num_evaluated"] == 3
    assert "category_scores" in summary
    assert summary["category_scores"]["Colors"]["overall_score"] == pytest.approx(0.7)
    assert summary["category_scores"]["Colors"]["num_evaluated"] == 2
    assert summary["category_scores"]["Counting"]["overall_score"] == pytest.approx(0.4)
    assert summary["category_scores"]["Counting"]["num_evaluated"] == 1


def test_shared_reward_aggregate_results_without_group_by() -> None:
    results = [
        {"overall_score": 0.5},
        {"overall_score": 1.0},
        {"overall_score": 0.75},
    ]
    summary = reward_aggregate_results(results)
    assert summary["overall_score"] == pytest.approx(0.75)
    assert summary["num_evaluated"] == 3
    assert "category_scores" not in summary
    assert "num_samples_failed" not in summary

    failed = reward_aggregate_results([*results, {"overall_score": None, "num_samples_failed": 2}])
    assert failed["overall_score"] == pytest.approx(0.75)
    assert (failed["num_evaluated"], failed["num_samples_failed"]) == (3, 2)

    empty_summary = reward_aggregate_results([])
    assert empty_summary["overall_score"] is None  # nothing scored
    assert empty_summary["num_evaluated"] == 0


def test_geneval_overall_score_is_the_mean_over_tasks() -> None:
    """GenEval's official overall score (evaluation/summary_scores.py) averages the six task accuracies; the tasks
    have 80-100 prompts each, so averaging all prompts instead gives another number."""
    spec = get_benchmark_spec("geneval")
    prompts_per_task = {
        "single_object": 80, "two_object": 99, "counting": 80, "colors": 94, "position": 100, "color_attr": 100,
    }
    rows = [
        {"overall_score": 1.0 if tag in {"single_object", "counting"} else 0.0, "tag": tag}
        for tag, count in prompts_per_task.items()
        for _ in range(count)
    ]
    summary = reward_aggregate_results(rows, group_by=spec.reward_group_by, overall_by=spec.reward_overall_by)
    assert summary["overall_score"] == pytest.approx(2 / 6)  # not 160/553 = 0.2893
    assert summary["num_evaluated"] == 553
    assert summary["tag_scores"]["counting"] == {"overall_score": 1.0, "num_evaluated": 80}


def test_gedit_language_scores_average_task_types_like_the_official_script() -> None:
    """GEdit-Bench-EN / -CN (calculate_statistics.py) average within each task type, then across task types; a task
    with more samples does not weigh more."""
    aggregate = get_benchmark_spec("gedit").aggregate_results
    assert aggregate is not None

    def row(task: str, language: str, score: float, intersection: bool = False) -> dict:
        return {
            "task_type": task,
            "instruction_language": language,
            "Intersection_exist": intersection,
            "sc_score": score,
            "pq_score": score,
            "overall_score": score,
        }

    rows = [*[row("color_alter", "en", 9.0, True)] * 3, row("style_change", "en", 3.0), row("color_alter", "cn", 5.0)]
    summary = aggregate(rows)
    assert summary["language_scores"]["en"]["overall_score"] == pytest.approx(6.0)  # not (27 + 3) / 4
    assert summary["language_scores"]["en"]["intersection"]["overall_score"] == pytest.approx(9.0)
    assert summary["language_scores"]["cn"]["overall_score"] == pytest.approx(5.0)
    assert summary["overall_score"] == pytest.approx(6.0)  # GEdit-Bench-EN, the headline of the official EVAL.md


def test_tiifbench_overall_skips_categories_without_results() -> None:
    """The official summary averages the nine categories with mean(skipna=True): a run that covers some categories
    (`dimensions`, `levels`, `dataset_limit`) is not divided by nine."""
    aggregate = get_benchmark_spec("tiifbench").aggregate_results
    assert aggregate is not None
    row = {
        "dimension": "shape+color",
        "category": "Attribute",
        "overall_score": 1.0,
        "variant_details": [{"variant": "short", "num_correct": 3, "num_total": 3}],
    }
    summary = aggregate([row])
    assert summary["overall_score"] == pytest.approx(1.0)
    assert summary["category_scores"]["Attribute"]["short"] == pytest.approx(1.0)
    assert summary["category_scores"]["Relation"]["short"] is None


def test_wise_overall_needs_every_category_like_the_official_script() -> None:
    """Calculate.py reports only categories with samples, and computes overall WiScore only when all six
    categories are present, so partial runs do not deflate the overall score."""
    aggregate = get_benchmark_spec("wise").aggregate_results
    assert aggregate is not None
    weights = {"CULTURE": 0.4, "TIME": 0.167, "SPACE": 0.133, "BIOLOGY": 0.1, "PHYSICS": 0.1, "CHEMISTRY": 0.1}

    partial = aggregate([{"bucket": "CULTURE", "overall_score": 0.8}, {"bucket": "TIME", "overall_score": None}])
    assert partial["CULTURE"] == pytest.approx(0.8)
    assert partial["TIME"] is None and partial["CHEMISTRY"] is None
    assert partial["overall_score"] is None

    full = aggregate([{"bucket": bucket, "overall_score": 0.5 + i / 10} for i, bucket in enumerate(weights)])
    expected = sum(weight * (0.5 + i / 10) for i, weight in enumerate(weights.values()))
    assert full["overall_score"] == pytest.approx(expected)


def test_benchmark_task_type_field() -> None:
    """Verify task_type is correctly set from benchmark YAML."""
    assert get_benchmark_spec("drawbench").task_type == "t2i"
    assert get_benchmark_spec("wise").task_type == "t2i"
    assert get_benchmark_spec("t2icorebench").task_type == "t2i"
    assert get_benchmark_spec("sciencet2i").task_type == "t2i"
    assert get_benchmark_spec("commonsenset2i").task_type == "t2i"
    assert get_benchmark_spec("imgedit").task_type == "image_edit"
    assert get_benchmark_spec("risebench").task_type == "image_edit"


def test_benchmark_reward_group_by_field() -> None:
    """Verify reward_group_by is correctly set from benchmark YAML."""
    assert get_benchmark_spec("drawbench").reward_group_by == ("category",)
    assert get_benchmark_spec("wise").reward_group_by == ("bucket",)
    assert get_benchmark_spec("t2icorebench").reward_group_by == ("task",)
    assert get_benchmark_spec("sciencet2i").reward_group_by == ("category", "law")
    assert get_benchmark_spec("commonsenset2i").reward_group_by == ("category",)
    assert get_benchmark_spec("imgedit").reward_group_by == ("suite", "subset")
    assert get_benchmark_spec("risebench").reward_group_by == ("subset",)


# (benchmark, a doc, judge replies none of which can be scored)
_NOTHING_SCORED = [
    ("commonsenset2i", {"category": "Animal Behaviors", "likelihood": 5}, []),  # neither image of the pair is judged
    ("sciencet2i", {"implicit_prompt": "p", "category": "Physics", "law": "L", "real_scoring": "r",
                    "scene_scoring": "s"}, ["no score here"]),
    ("longbencht2i", {"prompt": "p", "categories": [{"name": "Object", "description": "the objects"}]}, [""]),
    ("t2icorebench", {"Prompt": "p", "Checklist": [{"question": "Is there a cat?", "tags": []}], "task": "C-MI"},
     ["maybe"]),
    ("tiifbench", {"dimension": "2d_spatial_relation", "level": "basic", "category": "Relation",
                   "short_description": "s", "long_description": "l", "yn_question_list": ["Is there a cat?"],
                   "yn_answer_list": ["yes"], "testmini": True}, ["garbage", "garbage"]),
    ("spatialgeneval", {"prompt": "p", "scene": "indoor", "questions": [f"Q{i}?" for i in range(10)],
                        "answers": ["A"] * 10, "question_type": [f"type{i}" for i in range(10)]}, ["no idea"] * 5),
]


@pytest.mark.parametrize(("benchmark", "doc", "replies"), _NOTHING_SCORED, ids=[case[0] for case in _NOTHING_SCORED])
def test_judge_benchmarks_report_no_overall_score_when_nothing_was_scored(
    benchmark: str, doc: dict[str, Any], replies: list[str]
) -> None:
    """When no judge reply can be scored, overall_score is None rather than 0.0."""
    spec = get_benchmark_spec(benchmark)
    assert spec.process_results is not None and spec.aggregate_results is not None
    row = spec.process_results(doc, results=replies)
    assert row["overall_score"] is None
    assert spec.aggregate_results([row])["overall_score"] is None


def test_longbencht2i_attribute_without_scores_is_null() -> None:
    """An attribute whose judge calls all failed (or that no image has) reports None in per_category rather than 0.0."""
    spec = get_benchmark_spec("longbencht2i")
    assert spec.process_results is not None and spec.aggregate_results is not None
    categories = [{"name": "Object", "description": "the objects"}, {"name": "Color and Tone", "description": "c"}]
    row = spec.process_results({"prompt": "p", "categories": categories}, results=["**Score**: 4", ""])
    per_category = spec.aggregate_results([row])["per_category"]
    assert per_category["Object"] == {"overall_score": 4.0, "num_scored": 1}
    assert per_category["Color and Tone"] == {"overall_score": None, "num_scored": 0}
    assert per_category["Special Effects"] == {"overall_score": None, "num_scored": 0}


def test_wise_asks_again_only_for_the_image_whose_reply_did_not_parse() -> None:
    """When a prompt produces multiple images, retry requests are sent only for the individual image whose
    reply failed to parse."""
    spec = get_benchmark_spec("wise")
    assert spec.process_results is not None
    doc = {"prompt_id": 1, "Prompt": "p", "Subcategory": "s", "bucket": "CULTURE"}
    row = spec.process_results(doc, results=["Consistency: 2\nRealism: 1\nAesthetic Quality: 0", "Consistency: 2"])
    assert (row["num_parse_failed"], row["retry_request_indices"]) == (1, [1])


def test_t2icorebench_asks_again_for_a_reasoning_reply_without_an_answer() -> None:
    """A reasoning judge reply with empty content after thoughts is treated as an empty reply and retried
    per evaluate.py (:207-210, :82)."""
    spec = get_benchmark_spec("t2icorebench")
    assert spec.process_results is not None
    doc = {"Prompt": "p", "Checklist": [{"question": "q1", "tags": []}, {"question": "q2", "tags": []}], "task": "C-MI"}
    row = spec.process_results(doc, results=["<think>Look at the image.</think>\n\n", "<think>ok</think> yes"])
    assert (row["retry_request_indices"], row["num_parse_failed"], row["num_invalid_answers"]) == ([0], 1, 0)


def test_reward_aggregate_reports_no_overall_score_when_nothing_was_scored() -> None:
    """When no documents are scored, reward aggregation reports overall_score as None rather than 0.0."""
    assert reward_aggregate_results([])["overall_score"] is None
    unscored = {"overall_score": None, "tag": "counting"}
    assert reward_aggregate_results([unscored], group_by=("tag",), overall_by="tag")["overall_score"] is None
