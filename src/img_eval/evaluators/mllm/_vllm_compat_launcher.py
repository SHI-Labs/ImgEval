"""Launch vLLM with transformers 5.x compatibility patches.

Run as ``python -m img_eval.evaluators.mllm._vllm_compat_launcher serve --config <path>``
so patches apply inside vLLM before it reads model configs.
"""

from __future__ import annotations


def _apply_transformers_compat_patches() -> None:
    """Patch transformers config classes that are missing attributes expected by vLLM."""
    try:
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig

        # Qwen3-VL stores tie_word_embeddings at the root, but vLLM reads it from text_config.
        # Transformers 5.x raises on the missing attribute unless it is copied across.
        if not hasattr(Qwen3VLTextConfig, "tie_word_embeddings"):
            Qwen3VLTextConfig.tie_word_embeddings = False
    except ImportError:
        pass


def main() -> None:
    _apply_transformers_compat_patches()

    from vllm.entrypoints.cli.main import main as vllm_main

    vllm_main()


if __name__ == "__main__":
    main()
