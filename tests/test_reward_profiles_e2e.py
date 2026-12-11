"""What is wrong with a reward profile is said when the launch file is loaded, before an image is generated.

A reward backend has only options that do something, and a profile's `backend_kwargs` holds only options its backend
has: any other key is an error. ImageReward and the GenEval detector score one image per call (no batch size);
CLIPScore, HPSv3 and DreamSim never cast their model (no dtype). A key that nothing reads would look like a setting.
A backend that needs a package the environment lacks (ImageReward, HPSv3, DreamSim) is an error too, with the
command that installs it.
"""

from __future__ import annotations

import importlib.util
import inspect
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml
from PIL import Image

from img_eval.config import RewardConfig, load_launch_config
from img_eval.evaluators.backends.accelerate_backend import AccelerateBackend
from img_eval.evaluators.reward_registry import get_reward_manifest
from img_eval.evaluators.rewards import clipscore, dreamsim, geneval_detector, hpsv3, imagereward
from img_eval.utils.io import load_yaml
from tests.golden_support import CONFIG_ROOT, REPO_ROOT, run_cli, write_launch

PROFILES: dict[str, Any] = load_yaml(CONFIG_ROOT / "eval" / "reward.yaml")
LOCAL_BACKENDS = sorted(name for name, profile in PROFILES.items() if profile["inference_backend"] == "accelerate")


def _options(model_type: type) -> set[str]:
    return set(inspect.signature(model_type.__init__).parameters) - {"self"}


@pytest.mark.parametrize("backend", LOCAL_BACKENDS)
def test_a_profile_sets_only_options_its_backend_has(backend: str) -> None:
    model_type = get_reward_manifest(backend).model_type
    unread = set(PROFILES[backend].get("backend_kwargs", {})) - _options(model_type)
    assert not unread, f"configs/eval/reward.yaml sets {sorted(unread)} for {backend}, which the backend does not have"


def test_options_without_an_effect_are_not_options() -> None:
    assert "batch_size" not in _options(imagereward.ImageRewardModel)
    assert "batch_size" not in _options(geneval_detector.GenEvalDetectorRewardModel)
    assert "dtype" not in _options(clipscore.CLIPScoreRewardModel)
    assert "dtype" not in _options(hpsv3.HPSv3RewardModel)
    assert "dtype" not in _options(dreamsim.DreamSimRewardModel)


class _OneImageScorer(torch.nn.Module):
    """ImageReward's interface: score(prompt, image) -> float, one image per call."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(1, 1)
        self.calls: list[tuple[str, tuple[int, int]]] = []

    def score(self, prompt: str, image: Image.Image) -> float:
        self.calls.append((prompt, image.size))
        return float(len(prompt) + image.size[0])


def _launch_with_profile(tmp_path: Path, backend: str, profile: dict[str, Any]) -> Path:
    """A launch file scored by ``backend`` with ``profile`` as its reward profile (a copy of a shipped one keeps the
    server config its ``config_path`` names)."""
    profile = dict(profile)
    if "config_path" in profile:
        profile["config_path"] = str(CONFIG_ROOT / "eval" / profile["config_path"])
    profiles = tmp_path / "reward.yaml"
    profiles.write_text(yaml.safe_dump({backend: profile}), encoding="utf-8")
    return write_launch(
        tmp_path,
        ["    reward_model_config:", f"      backend: {backend}", f"      config_path: {profiles}"],
        benchmarks="drawbench",
    )


def _load(launch: Path) -> RewardConfig:
    (run,) = load_launch_config(launch, config_root=CONFIG_ROOT).runs
    assert run.reward_model is not None
    return run.reward_model


@pytest.mark.parametrize("backend", sorted(PROFILES))
def test_every_shipped_profile_loads(tmp_path: Path, backend: str) -> None:
    """Where the backend's packages are installed. The CI environment has none of ImageReward's, HPSv3's and
    DreamSim's: there the profile is refused for that reason alone."""
    launch = _launch_with_profile(tmp_path, backend, PROFILES[backend])
    if get_reward_manifest(backend).missing_packages():
        with pytest.raises(ValueError, match=f"Reward backend '{backend}' needs the package"):
            _load(launch)
    else:
        assert _load(launch).backend_kwargs == PROFILES[backend].get("backend_kwargs", {})


@pytest.mark.parametrize("backend", sorted(PROFILES))
def test_a_key_the_backend_does_not_take_is_an_error_when_the_profile_is_loaded(tmp_path: Path, backend: str) -> None:
    """Every backend, the API-served ones and `dummy` included: the error names the key, the backend and the keys
    the backend takes."""
    shipped = PROFILES[backend].get("backend_kwargs", {})
    profile = {**PROFILES[backend], "backend_kwargs": {**shipped, "bach_size": 4}}
    takes = ", ".join(sorted(_backend_keys(backend))) or "none"
    with pytest.raises(ValueError) as error:
        _load(_launch_with_profile(tmp_path, backend, profile))
    assert f"unknown key 'bach_size' for backend '{backend}'. Keys it takes: {takes}." in str(error.value)


def _backend_keys(backend: str) -> frozenset[str]:
    keys = get_reward_manifest(backend).backend_kwargs_keys()
    assert keys is not None and set(PROFILES[backend].get("backend_kwargs", {})) <= keys
    return keys


def test_a_misspelt_reward_option_stops_img_eval_before_it_generates(tmp_path: Path) -> None:
    profile = {"inference_backend": "accelerate", "backend_kwargs": {"device": "cpu", "batchsize": 16, "dtpye": "x"}}
    proc = run_cli(_launch_with_profile(tmp_path, "pickscore", profile), expect_success=False)
    assert proc.returncode == 2
    assert (
        "reward_model.backend_kwargs: unknown keys 'batchsize', 'dtpye' for backend 'pickscore'. "
        "Keys it takes: batch_size, device, dtype."
    ) in proc.stderr
    assert not (tmp_path / "out").exists(), "nothing is generated for a profile that cannot be used"


def test_a_backend_whose_constructor_takes_any_keyword_takes_any_key() -> None:
    """A plugin that hands its options on (``def __init__(self, **kwargs)``) is not checked."""
    from img_eval.evaluators.reward_base import BaseRewardModel
    from img_eval.evaluators.reward_registry import register_reward_model

    @register_reward_model("test_any_option", supported_inference_backends=("accelerate",))
    class _AnyOption(BaseRewardModel):
        def __init__(self, device: str = "auto", **options: Any) -> None:
            self.options = options

        @classmethod
        def from_config(cls, cfg: RewardConfig, backend: object) -> _AnyOption:
            return cls(**cfg.backend_kwargs)

    cfg = RewardConfig.model_validate(
        {"backend": "test_any_option", "inference_backend": "accelerate", "backend_kwargs": {"anything": 1}}
    )
    assert _AnyOption.from_config(cfg, object()).options == {"anything": 1}


def _hide(monkeypatch: pytest.MonkeyPatch, packages: tuple[str, ...]) -> None:
    """Make ``packages`` impossible to find, as in an environment without them."""
    find_spec = importlib.util.find_spec
    for name in packages:
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *args: None if name in packages else find_spec(name, *args)
    )


@pytest.mark.parametrize("backend", ["imagereward", "hpsv3", "dreamsim"])
def test_a_backend_without_its_package_is_refused_with_the_command_that_installs_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    """The backend's own declaration, checked when the launch file is loaded: the error names the packages that
    cannot be imported and gives the install command of the README."""
    model_type = get_reward_manifest(backend).model_type
    assert model_type.required_packages and model_type.install_command
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for command in model_type.install_command.split("#")[0].split("&&"):
        assert command.strip() in readme, f"README.md does not give {command.strip()!r}"

    _hide(monkeypatch, model_type.required_packages)
    with pytest.raises(ValueError) as error:
        _load(_launch_with_profile(tmp_path, backend, PROFILES[backend]))
    message = str(error.value)
    assert f"Reward backend '{backend}' needs the package" in message
    assert ", ".join(model_type.required_packages) in message
    assert f"Install with: {model_type.install_command}" in message


def test_the_package_of_a_backend_is_found_not_imported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Loading a launch file that names HPSv3 does not import hpsv3 (seconds, and a GPU library start-up): a package
    that cannot even be imported passes, as long as it is installed."""
    (tmp_path / "site" / "hpsv3").mkdir(parents=True)
    (tmp_path / "site" / "hpsv3" / "__init__.py").write_text("raise AssertionError('imported')\n", encoding="utf-8")
    monkeypatch.delitem(sys.modules, "hpsv3", raising=False)
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    assert _load(_launch_with_profile(tmp_path, "hpsv3", PROFILES["hpsv3"])).backend == "hpsv3"
    assert "hpsv3" not in sys.modules


def test_img_eval_says_how_to_install_a_missing_backend_before_it_generates(tmp_path: Path) -> None:
    if importlib.util.find_spec("dreamsim") is not None:
        pytest.skip("dreamsim is installed here; the CI environment is without it")
    proc = run_cli(_launch_with_profile(tmp_path, "dreamsim", PROFILES["dreamsim"]), expect_success=False)
    assert proc.returncode == 2
    assert "Reward backend 'dreamsim' needs the package dreamsim, which this Python environment" in proc.stderr
    assert "Install with: python -m pip install -e ." in proc.stderr
    assert not (tmp_path / "out").exists(), "nothing is generated for a backend that cannot be loaded"


def test_imagereward_scores_one_image_per_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """`from_config` takes `device`, `dtype` and `download_root` from a profile's `backend_kwargs`, and every image
    is scored in its own call."""
    scorer = _OneImageScorer()
    monkeypatch.setattr(imagereward, "_load_imagereward_model", lambda device, download_root: scorer)
    for package in imagereward.ImageRewardModel.required_packages:  # stood in for by the scorer above
        monkeypatch.setitem(sys.modules, package, types.ModuleType(package))
    cfg = RewardConfig.model_validate({
        "backend": "imagereward", "inference_backend": "accelerate",
        "backend_kwargs": {"device": "cpu", "dtype": "float32"},
    })
    model = imagereward.ImageRewardModel.from_config(cfg, AccelerateBackend(cfg))
    images = [Image.new("RGB", (width, 8)) for width in (10, 20, 30)]
    assert model.score(["a", "bb", "ccc"], images) == [11.0, 22.0, 33.0]
    assert scorer.calls == [("a", (10, 8)), ("bb", (20, 8)), ("ccc", (30, 8))]
