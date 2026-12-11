from __future__ import annotations

import huggingface_hub

from img_eval.models import emu35


def test_emu35_vision_tokenizer_is_loaded_without_hub_remote_code(monkeypatch, tmp_path) -> None:
    downloads: list[dict[str, object]] = []

    def _fake_snapshot_download(**kwargs):
        downloads.append(kwargs)
        return str(tmp_path / "snapshot")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot_download)
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "vq").mkdir()

    # A Hub id resolves to a local snapshot holding only the IBQ config + weights, so the repo's own IBQ class loads it
    # instead of the Hub repo's trust_remote_code modeling files.
    assert emu35._local_vq_dir("BAAI/Emu3.5-VisionTokenizer") == str(tmp_path / "snapshot")
    assert downloads == [{"repo_id": "BAAI/Emu3.5-VisionTokenizer", "allow_patterns": ["config.yaml", "model.ckpt"]}]

    # Local directories (including ~ paths) are used as-is.
    assert emu35._local_vq_dir("~/vq") == str(tmp_path / "vq")
    assert len(downloads) == 1
