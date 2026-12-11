"""Show-o2 (Show Lab) — T2I via Showo2Qwen2_5 + Wan2.1 VAE + transport sampler."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from img_eval.inference.base import BaseImageModel, Instance
from img_eval.inference.registry import register_image_model


def _patch_diffusers_load_utils() -> None:
    """Adapt vendored Show-o2 loading to diffusers' loader signatures and the removed Flax constant."""
    import diffusers.models.model_loading_utils as _m
    import diffusers.utils as _utils

    # Upstream models/modeling_utils.py still imports this constant at module level.
    if not hasattr(_utils, "FLAX_WEIGHTS_NAME"):
        _utils.FLAX_WEIGHTS_NAME = "diffusion_flax_model.msgpack"

    if not getattr(_m.load_state_dict, "_img_eval_wrapped", False):
        _orig = _m.load_state_dict

        def _wrapped(*args, variant=None, **kwargs):
            return _orig(*args, **kwargs)

        _wrapped._img_eval_wrapped = True  # type: ignore[attr-defined]
        _m.load_state_dict = _wrapped

    if not getattr(_m.load_model_dict_into_meta, "_img_eval_wrapped", False):
        _orig_lmdim = _m.load_model_dict_into_meta

        def _wrapped_lmdim(*args, device=None, **kwargs):
            if device is not None and "device_map" not in kwargs:
                kwargs["device_map"] = {"": device}
            unexpected_keys: list[str] = []
            kwargs.setdefault("unexpected_keys", unexpected_keys)
            _orig_lmdim(*args, **kwargs)
            return unexpected_keys

        _wrapped_lmdim._img_eval_wrapped = True  # type: ignore[attr-defined]
        _m.load_model_dict_into_meta = _wrapped_lmdim


# The sampler set-up in __init__ and generate() are adapted from show-o2/inference_t2i.py of
# https://github.com/showlab/Show-o (Apache-2.0), changed to take settings as arguments and one prompt per call.
# Copyright 2025 NUS Show Lab.
@register_image_model("show_o2")
class ShowO2Model(BaseImageModel):
    """Show-o2 T2I adapter via custom Showo2Qwen2_5 + transport sampler."""

    def __init__(
        self,
        model_name: str,
        model_path: str,
        repo_path: str,
        vae_path: str,
        # The checkpoint's tokenizer comes from the underlying Qwen2.5 Instruct model.
        llm_model_path: str = "Qwen/Qwen2.5-7B-Instruct",
        llm_name: str = "qwen2_5",
        device: str = "auto",
        dtype: str = "bfloat16",
        guidance_scale: float = 5.0,
        num_inference_steps: int = 50,
        # The latent grid sets the output size: 27 x 27 is 432 px (show-o2-7B), 64 x 64 is 1024 px; patch_size=2.
        image_latent_dim: int = 16,
        latent_height: int = 27,
        latent_width: int = 27,
        patch_size: int = 2,
        # max_seq_length covers prompt + image tokens + special-token framing.
        max_seq_length: int = 1024,
        num_t2i_image_tokens: int = 729,
        add_time_embeds: bool = True,
        # Transport sampler knobs match the upstream demo cfg.
        path_type: str = "Linear",
        prediction: str = "velocity",
        snr_type: str = "lognorm",
        sampling_method: str = "euler",
        do_shift: bool = True,
        time_shifting_factor: float = 3.0,
        atol: float = 1e-6,
        rtol: float = 1e-3,
        reverse: bool = False,
    ) -> None:
        super().__init__(model_name, model_path)

        self._setup_distributed(device)

        from img_eval.models._transformers5_compat import install_all
        install_all()
        _patch_diffusers_load_utils()

        repo_dir = Path(repo_path).expanduser().resolve()
        if not repo_dir.is_dir():
            raise ValueError(
                f"show_o2.repo_path must be an existing directory: {repo_dir}. "
                "Setup: git clone https://github.com/showlab/Show-o to <clone>; set repo_path to <clone>/show-o2."
            )
        from img_eval.models._repo_path import inject_repo_path
        inject_repo_path("show_o2", repo_dir)

        from transport import Sampler, create_transport  # type: ignore
        # isort: split

        from models import Showo2Qwen2_5, WanVAE  # type: ignore
        from models.misc import get_text_tokenizer, prepare_gen_input  # type: ignore
        from models.omni_attention import omni_attn_mask_naive  # type: ignore

        torch_dtype = self._DTYPE_MAP.get(dtype, torch.bfloat16)
        self.weight_type = torch_dtype

        # VAE (Wan2.1) — required for latent → pixel decode.
        vae_path_resolved = Path(vae_path).expanduser().resolve()
        if not vae_path_resolved.exists():
            raise FileNotFoundError(
                f"Show-o2 requires the Wan2.1 VAE checkpoint at: {vae_path_resolved}. "
                "Download from huggingface.co/Wan-AI/Wan2.1-T2V-14B"
            )
        self._vae_path = str(vae_path_resolved)
        self._vae_model = WanVAE(vae_pth=self._vae_path, dtype=torch_dtype, device=self.device)

        tokenizer, showo_token_ids = get_text_tokenizer(
            llm_model_path, add_showo_tokens=True, return_showo_token_ids=True, llm_name=llm_name,
        )
        self._tokenizer = tokenizer

        self._model = Showo2Qwen2_5.from_pretrained(model_path, use_safetensors=False)

        # HQ sampling needs image_position_ids sized to the latent grid for positional interpolation.
        _expected_grid = int(latent_height) * int(latent_width)
        if _expected_grid != self._model.image_position_ids.shape[-1]:
            new_ids = torch.arange(_expected_grid).to(self._model.image_position_ids.device).unsqueeze(0)
            self._model.image_position_ids = new_ids

        self._model = self._model.to(self.device, torch_dtype).eval()

        if add_time_embeds:
            # Upstream prepends a time-embed token to the image tokens.
            num_t2i_image_tokens = int(num_t2i_image_tokens) + 1

        max_text_len = int(max_seq_length) - int(num_t2i_image_tokens) - 4
        if max_text_len <= 0:
            raise ValueError(
                f"max_seq_length={max_seq_length} too small for {num_t2i_image_tokens} image tokens"
            )

        self._num_t2i_image_tokens = int(num_t2i_image_tokens)
        self._max_seq_len = int(max_seq_length)
        self._max_text_len = int(max_text_len)
        self._image_latent_dim = int(image_latent_dim)
        self._latent_height = int(latent_height)
        self._latent_width = int(latent_width)
        self._patch_size = int(patch_size)

        self._pad_id = tokenizer.pad_token_id
        self._bos_id = showo_token_ids["bos_id"]
        self._eos_id = showo_token_ids["eos_id"]
        self._boi_id = showo_token_ids["boi_id"]
        self._eoi_id = showo_token_ids["eoi_id"]
        self._img_pad_id = showo_token_ids["img_pad_id"]

        self._prepare_gen_input = prepare_gen_input
        self._omni_attn_mask_naive = omni_attn_mask_naive

        transport = create_transport(
            path_type=path_type,
            prediction=prediction,
            loss_weight=None,
            train_eps=None,
            sample_eps=None,
            snr_type=snr_type,
            do_shift=do_shift,
            seq_len=num_t2i_image_tokens,
        )
        self._sampler = Sampler(transport)
        self._sample_fn = self._sampler.sample_ode(
            sampling_method=sampling_method,
            num_steps=int(num_inference_steps),
            atol=float(atol),
            rtol=float(rtol),
            reverse=bool(reverse),
            time_shifting_factor=float(time_shifting_factor),
        )

        self.guidance_scale = float(guidance_scale)
        self.num_inference_steps = int(num_inference_steps)

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        if not requests:
            return []
        if any(r.conditioning_images for r in requests):
            raise ValueError("show_o2 does not support image editing (conditioning_images)")
        if len(requests) != 1:
            raise ValueError(f"show_o2 supports batch_size=1, got {len(requests)} requests")

        prompts = [requests[0].prompt]

        # Build conditional + null-conditional text-token batches.
        batch_text_tokens, batch_text_tokens_null, batch_modality_positions, batch_modality_positions_null = (
            self._prepare_gen_input(
                prompts,
                self._tokenizer,
                self._num_t2i_image_tokens,
                self._bos_id,
                self._eos_id,
                self._boi_id,
                self._eoi_id,
                self._pad_id,
                self._img_pad_id,
                self._max_text_len,
                self.device,
            )
        )

        z = torch.randn(
            (len(prompts), self._image_latent_dim,
             self._latent_height * self._patch_size,
             self._latent_width * self._patch_size),
        ).to(self.weight_type).to(self.device)

        # CFG path: double the batch so the sampler can use unconditional logits.
        if self.guidance_scale > 0:
            z = torch.cat([z, z], dim=0)
            text_tokens = torch.cat([batch_text_tokens, batch_text_tokens_null], dim=0)
            modality_positions = torch.cat(
                [batch_modality_positions, batch_modality_positions_null], dim=0
            )
        else:
            text_tokens = batch_text_tokens
            modality_positions = batch_modality_positions

        block_mask = self._omni_attn_mask_naive(
            text_tokens.size(0), self._max_seq_len, modality_positions, self.device,
        ).to(self.weight_type)

        model_kwargs = dict(
            text_tokens=text_tokens,
            attention_mask=block_mask,
            modality_positions=modality_positions,
            output_hidden_states=True,
            max_seq_len=self._max_seq_len,
            guidance_scale=self.guidance_scale,
        )

        with torch.no_grad():
            samples = self._sample_fn(z, self._model.t2i_generate, **model_kwargs)[-1]
        # Drop the null-cond half from the CFG-doubled batch.
        if self.guidance_scale > 0:
            samples = torch.chunk(samples, 2)[0]

        # WanVAE decodes (B, C, T, H, W) — single image so T=1.
        samples = samples.unsqueeze(2)
        images = self._vae_model.batch_decode(samples)
        images = images.squeeze(2)

        # Match upstream denorm: (x.clamp(-1, 1) + 1) * 127.5 → uint8.
        images = images.detach().clamp(-1, 1).cpu().float()
        images = ((images + 1.0) * 127.5).to(torch.uint8)
        # (B, C, H, W) → (H, W, C)
        first = images[0].permute(1, 2, 0).numpy()
        return [Image.fromarray(first)]
