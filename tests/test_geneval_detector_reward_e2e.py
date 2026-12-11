"""geneval_detector checks each image against the rubric of its GenEval prompt, so it scores GenEval's prompts only:
any other prompt is an error that names it, not a score of 0 (which would read as a real GenEval result on another
benchmark)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from datasets import Dataset
from PIL import Image

from img_eval.config import RewardConfig
from img_eval.evaluators.backends.accelerate_backend import AccelerateBackend
from img_eval.evaluators.mllm.base import ScoringRequest
from img_eval.evaluators.reward_adapter import RewardModelEvaluator
from img_eval.evaluators.rewards import geneval_detector
from img_eval.evaluators.rewards.geneval_detector import GenEvalDetectorRewardModel

BENCH = "a photo of a bench"
COW = "a photo of a cow"


def _detector(monkeypatch: pytest.MonkeyPatch) -> tuple[GenEvalDetectorRewardModel, list[str]]:
    """The backend with GenEval metadata for two prompts and a stub for the detector (no weights on CPU)."""
    model = object.__new__(GenEvalDetectorRewardModel)
    model._metadata_source = "shi-labs/GenEval, split test"
    model._prompt_lookup = {prompt: {"tag": "single_object", "prompt": prompt} for prompt in (BENCH, COW)}
    checked: list[str] = []

    def evaluate_single(image: Image.Image, meta: dict) -> bool:
        checked.append(meta["prompt"])
        return meta["prompt"] == BENCH

    monkeypatch.setattr(model, "_evaluate_single", evaluate_single)
    return model, checked


def test_geneval_prompts_score_zero_or_one(monkeypatch: pytest.MonkeyPatch) -> None:
    model, checked = _detector(monkeypatch)
    image = Image.new("RGB", (8, 8))
    assert model.score([BENCH, COW, f"  {BENCH} "], [image, image, image]) == [1.0, 0.0, 1.0]
    assert checked == [BENCH, COW, BENCH]


def test_a_prompt_outside_geneval_is_an_error_that_names_it(monkeypatch: pytest.MonkeyPatch) -> None:
    model, checked = _detector(monkeypatch)
    image = Image.new("RGB", (8, 8))
    with pytest.raises(ValueError, match="scores GenEval prompts only") as error:
        model.score([BENCH, "A red colored car.", COW], [image, image, image])
    assert "'A red colored car.'" in str(error.value) and "shi-labs/GenEval" in str(error.value)
    assert checked == [], "no image is scored once a prompt has no rubric"


def test_the_error_reaches_the_evaluation_instead_of_a_score(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Through the reward evaluator the unknown prompt is neither a 0 nor a failed sample: scoring stops."""
    model, _ = _detector(monkeypatch)
    image_path = tmp_path / "image.png"
    Image.new("RGB", (8, 8)).save(image_path)
    config = RewardConfig.model_validate({"backend": "dummy", "inference_backend": "accelerate"})
    scorer = RewardModelEvaluator(backend=AccelerateBackend(config), reward_model=model)

    def request(index: int, prompt: str) -> ScoringRequest:
        content = [{"type": "image_path", "image_path": str(image_path)}, {"type": "text", "text": prompt}]
        return ScoringRequest(f"drawbench:{index:06d}:000:000", {"messages": [{"role": "user", "content": content}]})

    assert [r.score for r in scorer.generate_batch([request(0, BENCH), request(1, COW)])] == [1.0, 0.0]
    with pytest.raises(ValueError, match="scores GenEval prompts only.*'A red colored car.'"):
        scorer.generate_batch([request(0, BENCH), request(1, "A red colored car.")])


def test_the_rubrics_are_those_of_the_pinned_revision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The backend loads GenEval's rubrics by itself, at the revision the benchmark pins. When the Hub cannot serve
    it, `datasets` loads whatever revision its cache holds: another one does not stand in for the pinned one."""
    import datasets
    import open_clip
    import transformers

    class Stub:  # the detector and CLIP, which are not loaded on CPU
        config = SimpleNamespace(id2label={})

        def to(self, device: str) -> Stub:
            return self

        def eval(self) -> Stub:
            return self

    monkeypatch.setattr(transformers.Mask2FormerImageProcessor, "from_pretrained", lambda *args, **kwargs: Stub())
    monkeypatch.setattr(
        transformers.Mask2FormerForUniversalSegmentation, "from_pretrained", lambda *args, **kwargs: Stub()
    )
    monkeypatch.setattr(open_clip, "create_model_and_transforms", lambda *args, **kwargs: (Stub(), None, None))
    monkeypatch.setattr(open_clip, "get_tokenizer", lambda name: None)

    def cached(commit: str) -> Dataset:
        """The rubrics as read from the cache entry of ``commit``."""
        directory = tmp_path / "shi-labs___gen_eval" / "default" / "0.0.0" / commit
        rows = [{"prompt": BENCH, "tag": "single_object", "include_json": "[]", "exclude_json": "[]"}]
        Dataset.from_list(rows).save_to_disk(directory)
        return Dataset.from_file(str(next(directory.glob("*.arrow"))))

    pinned, other = geneval_detector._METADATA_REVISION, "a" * 40
    asked: list[dict] = []

    def load_dataset(path: str, **kwargs: object) -> Dataset:
        asked.append({"path": path, **kwargs})
        return cached(other if len(asked) == 1 else pinned)

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    with pytest.raises(RuntimeError, match=f"shi-labs/GenEval is pinned to revision {pinned}, but revision {other}"):
        GenEvalDetectorRewardModel(device="cpu")
    assert list(GenEvalDetectorRewardModel(device="cpu")._prompt_lookup) == [BENCH]
    assert asked[0] == {"path": "shi-labs/GenEval", "split": "test", "revision": pinned, "keep_in_memory": False}
