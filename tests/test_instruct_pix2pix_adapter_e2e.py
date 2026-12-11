"""instruct_pix2pix edits each source at its own size, capped at 1 megapixel.

Processing images individually prevents batched resizing from distorting aspect ratios across varied input
dimensions and caps memory usage on high-resolution source images.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import Any

from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion_instruct_pix2pix import (
    StableDiffusionInstructPix2PixPipeline,
)
from PIL import Image

from img_eval.inference.base import Instance
from img_eval.models.instruct_pix2pix import InstructPix2PixModel
from img_eval.runtime_types import ConditioningImage


class _RecordingPipeline:
    """Takes the real pipeline's arguments; like it, gives every image the size of the batch's first image."""

    def __init__(self) -> None:
        self.signature = inspect.signature(StableDiffusionInstructPix2PixPipeline.__call__)
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.signature.bind(self, **kwargs)
        self.calls.append(kwargs)
        size = kwargs["image"][0].size
        return SimpleNamespace(images=[Image.new("RGB", size, (int(prompt[1:]), 0, 0)) for prompt in kwargs["prompt"]])


def test_each_source_is_edited_at_its_own_size_up_to_a_megapixel() -> None:
    model = InstructPix2PixModel.__new__(InstructPix2PixModel)
    model.device = "cpu"  # set by __init__ (_setup_distributed)
    model.pipeline = _RecordingPipeline()
    model._pipeline_call_params = set(inspect.signature(StableDiffusionInstructPix2PixPipeline.__call__).parameters)
    model.num_inference_steps, model.guidance_scale, model.image_guidance_scale = 10, 7.5, 1.0
    model.negative_prompt, model.max_pixels, model.diffusers_kwargs = None, 1024 * 1024, {}
    sizes = [(1024, 1024), (4000, 3000), (640, 480), (1024, 1024)]
    requests = [
        Instance(arguments=(f"p{index}", f"/tmp/{index}.png", f"id-{index}", index, "default"),
                 conditioning_images=(ConditioningImage(role="source", image=Image.new("RGB", size)),))
        for index, size in enumerate(sizes)
    ]

    outputs = model.generate(requests)

    assert [call["prompt"] for call in model.pipeline.calls] == [["p0", "p3"], ["p1"], ["p2"]]
    for call in model.pipeline.calls:
        assert len({image.size for image in call["image"]}) == 1, "one size per pipeline call"
    assert [output.getpixel((0, 0))[0] for output in outputs] == [0, 1, 2, 3], "outputs in request order"
    assert [output.size for output in outputs] == [(1024, 1024), (1176, 880), (640, 480), (1024, 1024)]
