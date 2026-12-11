"""GenEval detector-based reward backend (djghosh13/geneval).

Uses HF Mask2Former and open_clip ViT-L-14 to score the official include/exclude rubric without
the upstream mmdet/mmcv stack. Each image scores 0 or 1: include clauses require matching class,
count and optional color/position; exclude clauses reject matching detections.

Prompt metadata comes from shi-labs/GenEval and is keyed by unique prompt text, so the backend scores GenEval's
prompts only: a prompt without metadata is an error. Detector changes can produce scores different from the official
mmdet model.

The rubric, color prompts, thresholds and position rule follow evaluation/evaluate_images.py of
https://github.com/djghosh13/geneval, under the MIT License: Copyright (c) 2023 Dhruba Ghosh. The license text is in
THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from PIL import Image

from img_eval.evaluators.reward_base import BaseRewardModel
from img_eval.evaluators.reward_registry import register_reward_model

if TYPE_CHECKING:
    from img_eval.config import RewardConfig
    from img_eval.evaluators.backends.base import BaseBackend


_DETECTOR_MODEL_ID = "facebook/mask2former-swin-small-coco-instance"
_CLIP_MODEL = "ViT-L-14"
_CLIP_PRETRAINED = "openai"
_METADATA_DATASET = "shi-labs/GenEval"
_METADATA_SPLIT = "test"
# The revision benchmarks/geneval/benchmark.yaml pins: the rubrics must be those of the prompts it generates from.
_METADATA_REVISION = "3f4bac213fe8c9a4f2077b7cc28fd53c5d734441"

# Mask2Former COCO labels differ from GenEval's object_names.txt; map names before rubric lookups.
_HF_TO_UPSTREAM_LABEL: dict[str, str] = {
    "motorbike": "motorcycle",
    "aeroplane": "airplane",
    "sofa": "couch",
    "pottedplant": "potted plant",
    "diningtable": "dining table",
    "tvmonitor": "tv",
    "mouse": "computer mouse",
    "remote": "tv remote",
    "keyboard": "computer keyboard",
}

_COLORS = ["red", "orange", "yellow", "green", "blue", "purple", "pink", "brown", "black", "white"]
_COLOR_TEMPLATES = (
    "a photo of a {c} {n}",
    "a photo of a {c}-colored {n}",
    "a photo of a {c} object",
)
_BG_RGB = (153, 153, 153)  # upstream default bgcolor "#999"


@register_reward_model("geneval_detector", supported_inference_backends=("accelerate",))
class GenEvalDetectorRewardModel(BaseRewardModel):
    """Detector-based GenEval scorer (HF Mask2Former + open_clip)."""

    def __init__(
        self,
        device: str = "auto",
        dtype: str = "float32",
        detector_model_id: str = _DETECTOR_MODEL_ID,
        clip_model: str = _CLIP_MODEL,
        clip_pretrained: str = _CLIP_PRETRAINED,
        threshold: float = 0.3,
        counting_threshold: float = 0.9,
        max_objects: int = 16,
        position_threshold: float = 0.1,
        metadata_dataset: str = _METADATA_DATASET,
        metadata_split: str = _METADATA_SPLIT,
    ) -> None:
        self.device = self._resolve_device(device)
        self.dtype = str(dtype).strip()
        self.threshold = float(threshold)
        self.counting_threshold = float(counting_threshold)
        self.max_objects = int(max_objects)
        self.position_threshold = float(position_threshold)

        from transformers import Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessor

        self._detector_processor = Mask2FormerImageProcessor.from_pretrained(detector_model_id)
        torch_dtype = self._DTYPE_MAP.get(self.dtype, torch.float32)
        detector = Mask2FormerForUniversalSegmentation.from_pretrained(
            detector_model_id, dtype=torch_dtype
        ).to(self.device)
        detector.eval()
        self._detector = detector
        self._id2label: dict[int, str] = {
            i: _HF_TO_UPSTREAM_LABEL.get(label, label) for i, label in detector.config.id2label.items()
        }

        # OpenAI CLIP weights expect QuickGELU; open_clip 3.x defaults to GELU for this config.
        clip_model_obj, _, clip_preprocess = open_clip.create_model_and_transforms(
            clip_model, pretrained=clip_pretrained, device=self.device, force_quick_gelu=True
        )
        clip_model_obj.eval()
        self._clip = clip_model_obj
        self._clip_preprocess = clip_preprocess
        self._clip_tokenizer = open_clip.get_tokenizer(clip_model)
        self._color_text_cache: dict[str, torch.Tensor] = {}

        from datasets import load_dataset

        from img_eval.benchmarks.dataset_io import check_pinned_revision

        self._metadata_source = f"{metadata_dataset}, split {metadata_split}"
        revision = _METADATA_REVISION if metadata_dataset == _METADATA_DATASET else None
        # When the Hub cannot serve the pinned revision, the library loads whatever its cache holds: the check reads
        # the revision that was loaded from the split's cache files, hence keep_in_memory=False.
        ds = load_dataset(metadata_dataset, split=metadata_split, revision=revision, keep_in_memory=False)
        check_pinned_revision(ds, dataset_id=metadata_dataset, revision=revision)
        self._prompt_lookup: dict[str, dict] = {}
        for row in ds:
            self._prompt_lookup[str(row["prompt"]).strip()] = {
                "tag": row["tag"],
                "prompt": row["prompt"],
                "include": json.loads(row["include_json"]),
                "exclude": json.loads(row["exclude_json"]),
            }

    @classmethod
    def from_config(cls, cfg: RewardConfig, backend: BaseBackend) -> GenEvalDetectorRewardModel:
        kwargs = cfg.backend_kwargs
        return cls(
            device=str(kwargs.get("device", cfg.device)),
            dtype=str(kwargs.get("dtype", cfg.dtype)),
            detector_model_id=str(kwargs.get("detector_model_id", _DETECTOR_MODEL_ID)),
            clip_model=str(kwargs.get("clip_model", _CLIP_MODEL)),
            clip_pretrained=str(kwargs.get("clip_pretrained", _CLIP_PRETRAINED)),
            threshold=float(kwargs.get("threshold", 0.3)),
            counting_threshold=float(kwargs.get("counting_threshold", 0.9)),
            max_objects=int(kwargs.get("max_objects", 16)),
            position_threshold=float(kwargs.get("position_threshold", 0.1)),
            metadata_dataset=str(kwargs.get("metadata_dataset", _METADATA_DATASET)),
            metadata_split=str(kwargs.get("metadata_split", _METADATA_SPLIT)),
        )

    def score(self, prompts: list[str], images: list[Image.Image]) -> list[float]:
        # The rubric of a prompt (objects, counts, colors, positions) exists for GenEval's prompts only: any other
        # prompt is an error, raised before an image is scored, not a score of 0.
        metas = []
        for prompt in prompts:
            meta = self._prompt_lookup.get(str(prompt).strip())
            if meta is None:
                raise ValueError(
                    f"geneval_detector scores GenEval prompts only (benchmark: geneval): the prompt {str(prompt)!r} "
                    f"is not in the GenEval metadata ({self._metadata_source}), so it has no rubric to check"
                )
            metas.append(meta)
        return [
            1.0 if self._evaluate_single(image.convert("RGB"), meta) else 0.0 for image, meta in zip(images, metas)
        ]

    # ------------------------------------------------------------------ detection

    def _detect(self, image: Image.Image, threshold: float) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
        """Return scored Mask2Former detections by class, sorted by confidence.

        Apply the threshold during postprocessing; low-confidence queries can otherwise steal pixels from
        valid masks and reduce their detection scores.
        """
        inputs = self._detector_processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self._detector(**inputs)
        h, w = image.size[1], image.size[0]
        result = self._detector_processor.post_process_instance_segmentation(
            outputs, target_sizes=[(h, w)], threshold=threshold
        )[0]
        segmentation: torch.Tensor = result["segmentation"].to("cpu")
        segments_info: list[dict] = result["segments_info"]

        by_class: dict[str, list[tuple[np.ndarray, np.ndarray, float]]] = {}
        for seg in segments_info:
            seg_id = int(seg["id"])
            label_id = int(seg["label_id"])
            score = float(seg["score"])
            label = self._id2label.get(label_id)
            if label is None:
                continue
            mask = (segmentation == seg_id).numpy()
            if not mask.any():
                continue
            ys, xs = np.where(mask)
            x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            bbox = np.array([x1, y1, x2, y2, score], dtype=np.float32)
            by_class.setdefault(label, []).append((bbox, mask, score))

        detected: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        for cls, items in by_class.items():
            items.sort(key=lambda t: t[2], reverse=True)
            detected[cls] = [(b, m) for b, m, _ in items[: self.max_objects]]
        return detected

    # ------------------------------------------------------------------ rubric

    def _evaluate_single(self, image: Image.Image, meta: dict) -> bool:
        tag = meta["tag"]
        thr = self.counting_threshold if tag == "counting" else self.threshold
        detected = self._detect(image, threshold=thr)

        matched_groups: list[list[tuple[np.ndarray, np.ndarray]] | None] = []
        for req in meta.get("include", []):
            classname = req["class"]
            count = int(req["count"])
            found = detected.get(classname, [])[:count]
            matched = True
            if len(found) < count:
                matched = False
            else:
                if "color" in req:
                    colors_pred = self._classify_colors(image, found, classname)
                    if colors_pred.count(req["color"]) < count:
                        matched = False
                if matched and "position" in req:
                    expected_rel, target_group = req["position"]
                    target = matched_groups[int(target_group)] if int(target_group) < len(matched_groups) else None
                    if target is None:
                        matched = False
                    else:
                        for obj in found:
                            for tgt in target:
                                if expected_rel not in self._relative_position(obj, tgt):
                                    matched = False
                                    break
                            if not matched:
                                break
            matched_groups.append(found if matched else None)
            if not matched:
                return False

        for req in meta.get("exclude", []):
            classname = req["class"]
            if len(detected.get(classname, [])) >= int(req["count"]):
                return False

        return True

    def _relative_position(
        self,
        obj_a: tuple[np.ndarray, np.ndarray],
        obj_b: tuple[np.ndarray, np.ndarray],
    ) -> set[str]:
        boxes = np.array([obj_a[0][:4], obj_b[0][:4]]).reshape(2, 2, 2)
        center_a, center_b = boxes.mean(axis=-2)
        dim_a, dim_b = np.abs(np.diff(boxes, axis=-2))[..., 0, :]
        offset = center_a - center_b
        revised = np.maximum(np.abs(offset) - self.position_threshold * (dim_a + dim_b), 0) * np.sign(offset)
        if np.all(np.abs(revised) < 1e-3):
            return set()
        norm = np.linalg.norm(offset)
        if norm < 1e-6:
            return set()
        dx, dy = revised / norm
        relations: set[str] = set()
        if dx < -0.5:
            relations.add("left of")
        if dx > 0.5:
            relations.add("right of")
        if dy < -0.5:
            relations.add("above")
        if dy > 0.5:
            relations.add("below")
        return relations

    # ------------------------------------------------------------------ color

    def _color_text_features(self, classname: str) -> torch.Tensor:
        cached = self._color_text_cache.get(classname)
        if cached is not None:
            return cached
        all_texts = [tmpl.format(c=color, n=classname) for color in _COLORS for tmpl in _COLOR_TEMPLATES]
        with torch.no_grad():
            tokens = self._clip_tokenizer(all_texts).to(self.device)
            feats = self._clip.encode_text(tokens)
            feats = F.normalize(feats, dim=-1)
            feats = feats.view(len(_COLORS), len(_COLOR_TEMPLATES), -1).mean(dim=1)
            feats = F.normalize(feats, dim=-1)
        self._color_text_cache[classname] = feats
        return feats

    def _classify_colors(
        self,
        image: Image.Image,
        found_objects: list[tuple[np.ndarray, np.ndarray]],
        classname: str,
    ) -> list[str]:
        bg = Image.new("RGB", image.size, _BG_RGB)
        crops: list[Image.Image] = []
        for bbox, mask in found_objects:
            mask_pil = Image.fromarray(mask.astype(np.uint8) * 255)
            composed = Image.composite(image, bg, mask_pil)
            x1, y1, x2, y2 = bbox[:4].astype(int).tolist()
            x2 = max(x2, x1 + 1)
            y2 = max(y2, y1 + 1)
            crops.append(composed.crop((x1, y1, x2, y2)))
        with torch.no_grad():
            pixel_batch = torch.stack([self._clip_preprocess(c) for c in crops]).to(self.device)
            image_feats = self._clip.encode_image(pixel_batch)
            image_feats = F.normalize(image_feats, dim=-1)
            text_feats = self._color_text_features(classname)
            logits = image_feats @ text_feats.T
            preds = logits.argmax(dim=-1).cpu().tolist()
        return [_COLORS[i] for i in preds]
