"""BAGEL image generation model."""

from __future__ import annotations

import functools
import logging
import os
import secrets
import shutil
import socket
import warnings
import weakref
from pathlib import Path
from typing import Any

import torch
from accelerate import infer_auto_device_map, init_empty_weights, load_checkpoint_and_dispatch
from PIL import Image

from img_eval.inference.base import BaseImageModel, Instance, load_rgb_image
from img_eval.inference.registry import register_image_model

try:
    import fcntl
except ImportError:  # no file locks on this platform: what a killed run leaves in the offload folder stays there
    fcntl = None  # type: ignore[assignment]

_DEFAULT_BAGEL_OFFLOAD_ROOT = Path.home() / ".cache" / "img_eval" / "offload" / "bagel"
_VAE_TRANSFORM_SIZE = (1024, 512, 16)
_VIT_TRANSFORM_SIZE = (980, 224, 14)


logger = logging.getLogger(__name__)

# The model construction in BagelModel.__init__ and _build_runtime_device_map follow app.py of
# https://github.com/ByteDance-Seed/Bagel (Apache-2.0), changed for this adapter's interface. That repository ships
# the Apache-2.0 text without a copyright line (THIRD_PARTY_NOTICES.md).


def _ensure_bagel_qwen2_config_compat(llm_config: Any) -> None:
    """Ensure special-token fields expected by BAGEL fork exist on Qwen2 config."""
    pad_token_id = getattr(llm_config, "pad_token_id", None)
    if pad_token_id is not None:
        return

    pad_token_id = getattr(llm_config, "eos_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(llm_config, "bos_token_id", None)
    if pad_token_id is None:
        raise ValueError("BAGEL llm_config is missing pad_token_id and cannot infer from eos_token_id/bos_token_id")
    llm_config.pad_token_id = int(pad_token_id)


def _patch_bagel_internal_tqdm(bagel_core: Any) -> None:
    """Disable BAGEL's internal tqdm to avoid multi-rank terminal thrashing."""
    sentinel = "_img_eval_internal_tqdm_patched"
    if bool(getattr(bagel_core, sentinel, False)):
        return

    original_tqdm = getattr(bagel_core, "tqdm", None)
    if original_tqdm is None:
        return

    def _quiet_tqdm(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("disable", True)
        return original_tqdm(*args, **kwargs)

    setattr(bagel_core, "tqdm", _quiet_tqdm)
    setattr(bagel_core, sentinel, True)


def _suppress_bagel_runtime_warnings() -> None:
    logging.getLogger("accelerate.utils.modeling").setLevel(logging.ERROR)
    warnings.filterwarnings(
        "ignore",
        message=r"`rope_config_validation` is deprecated and has been removed\..*",
        category=FutureWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=r"The safetensors archive passed at .* does not contain metadata\..*",
        category=UserWarning,
    )


def _configure_vae_runtime(vae_model: Any, target_device: str) -> Any:
    device_token = str(target_device).strip().lower()
    runtime_device = (
        torch.device(target_device)
        if device_token.startswith("cuda") and torch.cuda.is_available()
        else torch.device("cpu")
    )
    vae_model = vae_model.to(device=runtime_device, dtype=torch.float32).eval()

    sentinel = "_img_eval_wrapped_vae_float32"
    if bool(getattr(vae_model, sentinel, False)):
        return vae_model

    for method_name in ("decode", "encode"):
        original = getattr(vae_model, method_name, None)
        if original is None or not callable(original):
            continue

        @functools.wraps(original)
        def _wrapped(input_tensor: Any, *args: Any, _orig: Any = original, **kwargs: Any) -> Any:
            with torch.autocast(device_type="cuda", enabled=False):
                if torch.is_tensor(input_tensor):
                    if input_tensor.device != runtime_device:
                        input_tensor = input_tensor.to(device=runtime_device, non_blocking=True)
                    if input_tensor.dtype != torch.float32:
                        input_tensor = input_tensor.to(dtype=torch.float32)
                return _orig(input_tensor, *args, **kwargs)

        setattr(vae_model, method_name, _wrapped)

    setattr(vae_model, sentinel, True)
    return vae_model


# Memory a `device_map: auto` run keeps free of weights on each GPU. Measured at 1024x1024, the largest size the
# model draws, an edit allocates up to 5.0 GiB on the GPU that runs the autoencoder and holds the first layers, and
# 1.0 GiB on a GPU that holds 12 GiB of the later ones; the rest is room for the CUDA context and fragmentation.
_WORKING_GPU_RESERVE_GIB = 8
_GPU_RESERVE_GIB = 3


def _build_runtime_device_map(
    model: Any,
    runtime_device: str,
    world_size: int,
    device_map_mode: str,
    dtype: torch.dtype,
) -> dict[str, Any]:
    if world_size > 1:
        return {"": runtime_device}

    if device_map_mode != "auto" or torch.cuda.device_count() <= 1:
        return {"": runtime_device}

    # What the map may put on a GPU: its memory less what a run needs there besides the weights. The first GPU and
    # the runtime device also hold the autoencoder (float32) and what generation allocates around it.
    working_gpus = {0, torch.device(runtime_device).index or 0}
    max_memory: dict[int | str, int | str] = {}
    for idx in range(torch.cuda.device_count()):
        total_gib = int(torch.cuda.get_device_properties(idx).total_memory / (1024**3))
        reserve_gib = _WORKING_GPU_RESERVE_GIB if idx in working_gpus else _GPU_RESERVE_GIB
        max_memory[idx] = f"{max(4, total_gib - reserve_gib)}GiB"

    # The empty model is float32: without `dtype`, accelerate sizes every module at twice what a bfloat16 load takes
    # and sends layers to the next GPU, or to disk, while the GPUs still have room.
    runtime_device_map = infer_auto_device_map(
        model,
        max_memory=max_memory,
        no_split_module_classes=["Bagel", "Qwen2MoTDecoderLayer"],
        dtype=dtype,
    )
    same_device_modules = [
        "language_model.model.embed_tokens",
        "time_embedder",
        "latent_pos_embed",
        "vae2llm",
        "llm2vae",
        "connector",
        "vit_pos_embed",
    ]
    first_device = runtime_device_map.get(same_device_modules[0], "cuda:0")
    for module_name in same_device_modules:
        if module_name in runtime_device_map:
            runtime_device_map[module_name] = first_device
    placed = sorted({str(target) for target in runtime_device_map.values()})
    logger.info("bagel device_map auto: %d modules over devices %s", len(runtime_device_map), placed)
    return runtime_device_map


class _OffloadDir:
    """A directory of this process's own, under ``root``, for the weights that do not fit on the GPUs.

    Runs that shared one folder overwrote each other's files. The directory is removed when the model is closed or
    the process exits. A killed process leaves its directory behind: beside every directory lies a lock file that
    its process keeps locked for as long as it lives, and a later run on the same machine removes the directories
    whose lock it can take. Directories of other machines (a shared home) are left alone: their locks may not be
    visible from here.
    """

    def __init__(self, root: Path) -> None:
        root.mkdir(parents=True, exist_ok=True)
        _remove_abandoned_offload_dirs(root)
        name = f"{os.getpid()}-{secrets.token_hex(4)}"
        self.path = root / name
        lock_path = root / f"{name}.lock"
        # Locked before the host name is written and before the directory exists: a lock file that names a host is
        # held by a living process, or its process is gone.
        lock = open(lock_path, "x", encoding="utf-8")  # noqa: SIM115 (kept open: the lock lives with it)
        if fcntl is not None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        lock.write(socket.gethostname())
        lock.flush()
        self.path.mkdir()
        self.remove = weakref.finalize(self, _remove_offload_dir, self.path, lock_path, lock)


def _remove_offload_dir(path: Path, lock_path: Path, lock: Any) -> None:
    shutil.rmtree(path, ignore_errors=True)
    lock_path.unlink(missing_ok=True)
    lock.close()


def _remove_abandoned_offload_dirs(root: Path) -> None:
    if fcntl is None:
        return
    host = socket.gethostname()
    for lock_path in root.glob("*.lock"):
        try:
            with open(lock_path, "r+", encoding="utf-8") as lock:
                if lock.read() != host:
                    continue
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # fails while the process that holds it lives
                logger.info("bagel removes the offload folder a killed run left: %s", lock_path.with_suffix(""))
                shutil.rmtree(lock_path.with_suffix(""), ignore_errors=True)
                lock_path.unlink(missing_ok=True)
        except OSError:
            continue


def _device_map_requires_offload(runtime_device_map: dict[str, Any]) -> bool:
    return any(str(target).strip().lower() in {"cpu", "disk"} for target in runtime_device_map.values())


@register_image_model("bagel")
class BagelModel(BaseImageModel):
    """BAGEL in-process model adapter."""

    def __init__(
        self,
        model_name: str,
        model_path: str,
        repo_path: str,
        device: str = "auto",
        dtype: str = "bfloat16",
        device_map: str = "single",
        width: int = 1024,
        height: int = 1024,
        num_inference_steps: int = 50,
        guidance_scale: float = 4.0,
        think: bool = False,
        max_think_token_n: int = 1000,
        do_sample: bool = False,
        text_temperature: float = 0.3,
        cfg_text_scale: float | None = None,
        cfg_img_scale: float = 1.0,
        cfg_interval: list[float] | tuple[float, float] | None = None,
        timestep_shift: float = 3.0,
        num_timesteps: int | None = None,
        cfg_renorm_min: float = 0.0,
        cfg_renorm_type: str = "global",
    ) -> None:
        super().__init__(model_name=model_name, model_path=model_path)

        accelerator = self._setup_distributed(device)
        self.world_size = int(accelerator.num_processes)
        # BAGEL's device map and offload need ``cuda:N``; the base helper uses ``cuda`` for one GPU.
        if self.world_size == 1 and isinstance(self.device, str) and self.device == "cuda":
            self.device = "cuda:0"

        self._dtype = self._DTYPE_MAP.get(str(dtype).strip().lower(), torch.bfloat16)
        self._device_map_mode = str(device_map).strip().lower() or "single"

        repo_dir = Path(str(repo_path).strip()).expanduser().resolve()
        model_dir = Path(str(model_path).strip()).expanduser().resolve()
        if not repo_dir.is_dir():
            raise ValueError(
                f"bagel.repo_path must be an existing directory: {repo_dir}. "
                "Setup: git clone https://github.com/ByteDance-Seed/Bagel to this path."
            )
        if not model_dir.is_dir():
            raise ValueError(
                f"bagel.model_path must be an existing directory: {model_dir}. "
                "Setup: huggingface-cli download ByteDance-Seed/BAGEL-7B-MoT --local-dir to this path."
            )

        from img_eval.models._repo_path import inject_repo_path
        inject_repo_path("bagel", repo_dir)
        import modeling.bagel.bagel as bagel_core  # type: ignore
        from data.data_utils import add_special_tokens  # type: ignore
        from data.transforms import ImageTransform  # type: ignore
        from inferencer import InterleaveInferencer  # type: ignore
        from modeling.autoencoder import load_ae  # type: ignore
        from modeling.bagel import (  # type: ignore
            Bagel,
            BagelConfig,
            Qwen2Config,
            Qwen2ForCausalLM,
            SiglipVisionConfig,
            SiglipVisionModel,
        )
        from modeling.qwen2 import Qwen2Tokenizer  # type: ignore

        _suppress_bagel_runtime_warnings()
        _patch_bagel_internal_tqdm(bagel_core)
        from img_eval.models._transformers5_compat import install_all
        install_all()

        llm_config = Qwen2Config.from_json_file(str(model_dir / "llm_config.json"))
        _ensure_bagel_qwen2_config_compat(llm_config)
        llm_config.qk_norm = True
        llm_config.tie_word_embeddings = False
        llm_config.layer_module = "Qwen2MoTDecoderLayer"

        vit_config = SiglipVisionConfig.from_json_file(str(model_dir / "vit_config.json"))
        vit_config.rope = False
        vit_config.num_hidden_layers -= 1

        vae_model, vae_config = load_ae(local_path=str(model_dir / "ae.safetensors"))
        vae_model = _configure_vae_runtime(vae_model=vae_model, target_device=self.device)

        config = BagelConfig(
            visual_gen=True,
            visual_und=True,
            llm_config=llm_config,
            vit_config=vit_config,
            vae_config=vae_config,
            vit_max_num_patch_per_side=70,
            connector_act="gelu_pytorch_tanh",
            latent_patch_size=2,
            max_latent_size=64,
        )

        with init_empty_weights():
            language_model = Qwen2ForCausalLM(llm_config)
            vit_model = SiglipVisionModel(vit_config)
            model = Bagel(language_model, vit_model, config)
            model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)

        tokenizer = Qwen2Tokenizer.from_pretrained(str(model_dir))
        tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)

        vae_transform = ImageTransform(*_VAE_TRANSFORM_SIZE)
        vit_transform = ImageTransform(*_VIT_TRANSFORM_SIZE)

        runtime_device_map = _build_runtime_device_map(
            model=model,
            runtime_device=self.device,
            world_size=self.world_size,
            device_map_mode=self._device_map_mode,
            dtype=self._dtype,
        )
        dispatch_kwargs: dict[str, Any] = {
            "checkpoint": str(model_dir / "ema.safetensors"),
            "device_map": runtime_device_map,
            "dtype": self._dtype,
            "force_hooks": True,
        }
        if _device_map_requires_offload(runtime_device_map):
            self._offload = _OffloadDir(_DEFAULT_BAGEL_OFFLOAD_ROOT)
            logger.info("bagel offloads to %s (removed when the run ends)", self._offload.path)
            dispatch_kwargs["offload_buffers"] = True
            dispatch_kwargs["offload_folder"] = str(self._offload.path)

        model = load_checkpoint_and_dispatch(model, **dispatch_kwargs).eval()

        self.inferencer = InterleaveInferencer(
            model=model,
            vae_model=vae_model,
            tokenizer=tokenizer,
            vae_transform=vae_transform,
            vit_transform=vit_transform,
            new_token_ids=new_token_ids,
        )

        self._inferencer_kwargs = {
            "think": think,
            "max_think_token_n": max_think_token_n,
            "do_sample": do_sample,
            "text_temperature": text_temperature,
            "cfg_text_scale": guidance_scale if cfg_text_scale is None else cfg_text_scale,
            "cfg_img_scale": cfg_img_scale,
            "cfg_interval": [0.4, 1.0] if cfg_interval is None else [float(cfg_interval[0]), float(cfg_interval[1])],
            "timestep_shift": timestep_shift,
            "num_timesteps": num_inference_steps if num_timesteps is None else num_timesteps,
            "cfg_renorm_min": cfg_renorm_min,
            "cfg_renorm_type": cfg_renorm_type,
            "image_shapes": (height, width),
        }

    def close(self) -> None:
        offload = getattr(self, "_offload", None)
        if offload is not None:
            offload.remove()

    def generate(self, requests: list[Instance]) -> list[Image.Image]:
        if not requests:
            return []
        if len(requests) != 1:
            raise ValueError(f"bagel only supports batch_size=1, got {len(requests)} requests")

        request = requests[0]
        kwargs = dict(self._inferencer_kwargs)
        kwargs["text"] = request.prompt

        if request.conditioning_images:
            source = request.primary_conditioning_image
            if source is None:
                raise ValueError(
                    f"Edit request missing conditioning image for prompt_id={request.prompt_id or request.idx}"
                )
            ref = load_rgb_image(source)
            kwargs["image"] = ref
            # Upstream BAGEL edit-mode hyperparams; override the T2I defaults.
            kwargs["cfg_img_scale"] = 2.0
            kwargs["cfg_interval"] = [0.0, 1.0]
            kwargs["cfg_renorm_type"] = "text_channel"
            kwargs["image_shapes"] = (ref.height, ref.width)

        result = self.inferencer(**kwargs)
        image = result["image"]
        output = image.copy()
        image.close()
        return [output]
