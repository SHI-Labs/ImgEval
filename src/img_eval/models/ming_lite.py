"""Ming-Lite-Uni (inclusionAI) — unified MM model via vendored MingUniInference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image

from img_eval.inference.base import BaseImageModel, Instance, load_rgb_image
from img_eval.inference.registry import register_image_model


def _patch_ming_lite_runtime() -> None:
    """Runtime patches for Ming-Lite-Uni's vendored Qwen2.5-VL pieces."""
    from img_eval.models._transformers5_compat import patch_vendored_rope_class
    # isort: split
    from Ming_Uni.qwen2_5_vit import Qwen2_5_VisionTransformer  # type: ignore

    if not getattr(Qwen2_5_VisionTransformer, "_img_eval_post_init_patched", False):
        _vit_orig_init = Qwen2_5_VisionTransformer.__init__

        def _vit_patched_init(self, config, *args, _orig=_vit_orig_init, **kwargs):
            _orig(self, config, *args, **kwargs)
            if hasattr(self, "post_init"):
                self.post_init()

        Qwen2_5_VisionTransformer.__init__ = _vit_patched_init
        Qwen2_5_VisionTransformer._img_eval_post_init_patched = True

    import Ming_Uni.modeling_rope_utils as _rope_utils_mod  # type: ignore

    if not getattr(_rope_utils_mod, "_img_eval_rope_theta_fallback", False):
        _orig_def_rope = _rope_utils_mod.ROPE_INIT_FUNCTIONS["default"]

        def _wrapped_def_rope(config=None, device=None, seq_len=None, **rope_kwargs):
            if config is not None and getattr(config, "rope_theta", None) is None:
                rp = getattr(config, "rope_parameters", None) or {}
                config.rope_theta = rp.get("rope_theta") or 10000.0
            return _orig_def_rope(config, device, seq_len, **rope_kwargs)

        _rope_utils_mod.ROPE_INIT_FUNCTIONS["default"] = _wrapped_def_rope
        _rope_utils_mod._img_eval_rope_theta_fallback = True

    from Ming_Uni.modeling_qwen2_native import Qwen2_5_VLRotaryEmbedding  # type: ignore
    patch_vendored_rope_class(Qwen2_5_VLRotaryEmbedding)

    import Ming_Uni.process as _ming_proc_mod  # type: ignore

    if not getattr(_ming_proc_mod, "_img_eval_init_tokenizer_patched", False):
        _orig_init_tokenizer = _ming_proc_mod.init_tokenizer

        def _wrapped_init_tokenizer(llm_model, interleave_tokens=[], _orig=_orig_init_tokenizer):
            override = getattr(_ming_proc_mod, "_img_eval_glm_model_override", None)
            return _orig(override if override else llm_model, interleave_tokens)

        _ming_proc_mod.init_tokenizer = _wrapped_init_tokenizer
        _ming_proc_mod._img_eval_init_tokenizer_patched = True

    from Ming_Uni.process import MyProcessor  # type: ignore

    if not getattr(MyProcessor, "_img_eval_glm_model_patched", False):
        _proc_orig_init = MyProcessor.__init__

        def _proc_patched_init(self, glm_model, *args, _orig=_proc_orig_init, **kwargs):
            _ming_proc_mod._img_eval_glm_model_override = glm_model
            try:
                _orig(self, glm_model, *args, **kwargs)
            finally:
                _ming_proc_mod._img_eval_glm_model_override = None
            self.glm_model = glm_model

        MyProcessor.__init__ = _proc_patched_init
        MyProcessor._img_eval_glm_model_patched = True

    import Ming_Uni.qwen2_5_vit as _vit_mod  # type: ignore

    cls_map = getattr(_vit_mod, "QWEN2_5_VL_VISION_ATTENTION_CLASSES", None)
    if isinstance(cls_map, dict) and "sdpa" in cls_map:
        cls_map["flash_attention_2"] = cls_map["sdpa"]

    from Ming_Uni.MingUniInference import Ming_Uni_Inference  # type: ignore

    if not getattr(Ming_Uni_Inference, "_img_eval_sdpa_patched", False):
        _inf_orig_init = Ming_Uni_Inference.__init__

        def _inf_patched_init(self, inference_model_path, *args, _orig=_inf_orig_init, **kwargs):
            import unittest.mock as _mock

            from transformers.modeling_utils import PreTrainedModel as _PTM

            _orig_fp = _PTM.from_pretrained.__func__

            def _wrapped_from_pretrained(cls, *fa, **fk):
                if fk.get("attn_implementation") == "flash_attention_2":
                    fk["attn_implementation"] = "sdpa"
                cfg = fk.get("config")
                if cfg is not None and getattr(cfg, "_attn_implementation", None) == "flash_attention_2":
                    cfg._attn_implementation = "sdpa"
                return _orig_fp(cls, *fa, **fk)

            with _mock.patch.object(_PTM, "from_pretrained", classmethod(_wrapped_from_pretrained)):
                return _orig(self, inference_model_path, *args, **kwargs)

        Ming_Uni_Inference.__init__ = _inf_patched_init
        Ming_Uni_Inference._img_eval_sdpa_patched = True


@register_image_model("ming_lite")
class MingLiteModel(BaseImageModel):
    """Ming-Lite-Uni T2I / edit adapter."""

    def __init__(
        self,
        model_name: str,
        model_path: str,
        repo_path: str,
        device: str = "auto",
        dtype: str = "bfloat16",
        steps: int = 30,
        cfg: float = 5.0,
        height: int = 512,
        width: int = 512,
        diffusers_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model_name, model_path)

        self._setup_distributed(device)

        from img_eval.models._transformers5_compat import install_all, keep_init_buffers, restore_init_buffers
        install_all()

        repo_dir = Path(repo_path).expanduser().resolve()
        if not repo_dir.is_dir():
            raise ValueError(
                f"ming_lite.repo_path must be an existing directory: {repo_dir}. "
                "Setup: hf download inclusionAI/Ming-Lite-Uni --local-dir <repo_path> (code and weights load from "
                "repo_path; a git clone needs git-lfs)."
            )
        from img_eval.models._repo_path import inject_repo_path
        inject_repo_path("ming_lite", repo_dir)

        from Ming_Uni.MingUniInference import Ming_Uni_Inference  # type: ignore
        from Ming_Uni.process import MyProcessor  # type: ignore
        from Ming_Uni.qwen2_5_vit import Qwen2_5_VisionRotaryEmbedding  # type: ignore

        _patch_ming_lite_runtime()
        # Transformers 5 leaves vendored image-encoder rotary buffers uninitialized during meta loading.
        # Recompute them to keep edit conditioning deterministic.
        keep_init_buffers(Qwen2_5_VisionRotaryEmbedding)

        torch_dtype = self._DTYPE_MAP.get(dtype, torch.bfloat16)
        torch_device = torch.device(self.device)

        self._model = Ming_Uni_Inference(str(repo_dir))
        restore_init_buffers(self._model, torch_dtype)
        self._model.to(torch_dtype).to(torch_device).eval()
        self._processor = MyProcessor(str(repo_dir / "qwen2_5_llm"))

        self.steps = int(steps)
        self.cfg = float(cfg)
        self.height = int(height)
        self.width = int(width)
        self.gen_kwargs = dict(diffusers_kwargs or {})

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        if not requests:
            return []
        if len(requests) != 1:
            raise ValueError(f"ming_lite supports batch_size=1, got {len(requests)} requests")

        request = requests[0]
        image_input: Any = None
        if request.conditioning_images:
            source = request.primary_conditioning_image
            if source is None:
                raise ValueError(
                    f"Edit request missing conditioning image for prompt_id={request.prompt_id or request.idx}"
                )
            image_input = load_rgb_image(source)

        image_path = None
        if isinstance(image_input, Image.Image):
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                image_input.save(tmp.name)
                image_path = tmp.name

        inputs = self._processor.process(
            image_file=image_path,
            prompt=request.prompt,
            device=torch.device(self.device),
        )
        result = self._model.image_gen_generate(
            inputs,
            steps=self.steps,
            seed=request.seed or 0,
            cfg=self.cfg,
            height=self.height,
            width=self.width,
            **self.gen_kwargs,
        )
        pil = result[1] if isinstance(result, (list, tuple)) and len(result) > 1 else (
            result[0] if isinstance(result, (list, tuple)) else result
        )

        if image_path is not None:
            Path(image_path).unlink(missing_ok=True)

        return [pil]
