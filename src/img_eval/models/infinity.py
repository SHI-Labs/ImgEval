"""Infinity bit-wise autoregressive T2I model (FoundationVision)."""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from typing import Any

from PIL import Image

from img_eval.inference.base import BaseImageModel, Instance
from img_eval.inference.registry import register_image_model


@register_image_model("infinity")
class InfinityModel(BaseImageModel):
    """Infinity adapter via tools/run_infinity.py helpers."""

    def __init__(
        self,
        model_name: str,
        model_path: str,
        repo_path: str,
        vae_path: str,
        text_encoder_path: str = "google/flan-t5-xl",
        device: str = "auto",
        model_type: str = "infinity_2b",
        vae_type: int = 32,
        pn: str = "1M",
        h_div_w_template: str = "1.000",
        cfg_default: float = 3.0,
        tau_default: float = 0.5,
        top_k: int = 900,
        top_p: float = 0.97,
        cfg_sc: float = 3.0,
        cfg_insertion_layer: int = -5,
        sampling_per_bits: int = 1,
        diffusers_kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(model_name, model_path)

        self._setup_distributed(device)

        repo_dir = Path(repo_path).expanduser().resolve()
        if not repo_dir.is_dir():
            raise ValueError(
                f"infinity.repo_path must be an existing directory: {repo_dir}. "
                "Setup: git clone https://github.com/FoundationVision/Infinity to this path, "
                "then download model + VAE weights from HuggingFace into <repo_path>/weights/."
            )
        from img_eval.models._repo_path import inject_repo_path
        inject_repo_path("infinity", repo_dir)

        from infinity.utils.dynamic_resolution import dynamic_resolution_h_w  # type: ignore
        from tools.run_infinity import (  # type: ignore
            gen_one_img,
            load_tokenizer,
            load_transformer,
            load_visual_tokenizer,
        )

        args = Namespace(
            vae_type=int(vae_type),
            vae_path=str(Path(vae_path).expanduser().resolve()),
            model_type=str(model_type),
            model_path=str(Path(model_path).expanduser().resolve()),
            pn=str(pn),
            cfg_insertion_layer=int(cfg_insertion_layer),
            checkpoint_type="torch",
            rope2d_each_sa_layer=1,
            rope2d_normalized_by_hw=2,
            use_scale_schedule_embedding=0,
            apply_spatial_patchify=0,
            use_bit_label=1,
            text_channels=2048,
            sampling_per_bits=int(sampling_per_bits),
            enable_model_cache=False,
            cache_dir=str(Path("/tmp/infinity_cache").resolve()),
            text_encoder_ckpt=str(text_encoder_path),
            device=self.device,
            add_lvl_embeding_only_first_block=1,
            use_flex_attn=0,
            bf16=1,
            enable_positive_prompt=0,
            seed=0,
            tau=0.5,
            cfg=3.0,
            prompt="",
            save_file="",
        )
        self._args = args

        self._text_tokenizer, self._text_encoder = load_tokenizer(t5_path=text_encoder_path)
        self._vae = load_visual_tokenizer(args)
        self._infinity = load_transformer(self._vae, args)
        self._gen_one_img = gen_one_img
        self._dynamic_resolution_h_w = dynamic_resolution_h_w

        self.cfg_default = float(cfg_default)
        self.tau_default = float(tau_default)
        self.top_k = int(top_k)
        self.top_p = float(top_p)
        self.cfg_sc = float(cfg_sc)
        self.cfg_insertion_layer = int(cfg_insertion_layer)
        self.sampling_per_bits = int(sampling_per_bits)
        self.gen_kwargs = dict(diffusers_kwargs or {})
        self.h_div_w_template = float(h_div_w_template)
        self.pn = str(pn)

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        if not requests:
            return []
        if any(r.conditioning_images for r in requests):
            raise ValueError("infinity does not support image editing (conditioning_images)")
        if len(requests) != 1:
            raise ValueError(f"infinity supports batch_size=1, got {len(requests)} requests")

        raw_schedule = self._dynamic_resolution_h_w[self.h_div_w_template][self.pn]["scales"]
        scale_schedule = [(1, h, w) for (_t, h, w) in raw_schedule]
        cfg_list = [self.cfg_default] * len(scale_schedule)
        tau_list = [self.tau_default] * len(scale_schedule)

        tensor = self._gen_one_img(
            self._infinity,
            self._vae,
            self._text_tokenizer,
            self._text_encoder,
            requests[0].prompt,
            cfg_list=cfg_list,
            tau_list=tau_list,
            scale_schedule=scale_schedule,
            top_k=self.top_k,
            top_p=self.top_p,
            cfg_sc=self.cfg_sc,
            cfg_insertion_layer=[self.cfg_insertion_layer],
            vae_type=self._args.vae_type,
            g_seed=requests[0].seed,
            sampling_per_bits=self.sampling_per_bits,
            **self.gen_kwargs,
        )
        # Upstream returns HxWx3 uint8 in BGR order (it saves with cv2.imwrite); PIL takes RGB.
        array = tensor.detach().flip(-1).cpu().numpy().astype("uint8")
        return [Image.fromarray(array)]
