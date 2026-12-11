"""Adapter contracts: adapters expose only `__init__` and `generate`; a run imports only the adapter it uses."""

from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest

from img_eval.inference.base import BaseImageModel
from img_eval.inference.registry import _MODEL_MANIFESTS
from tests.golden_support import CONFIG_ROOT, REPO_ROOT


@pytest.fixture(scope="module", autouse=True)
def _discover_adapters() -> None:
    from img_eval.models import discover_model_plugins
    discover_model_plugins()


def test_adapter_registry_nonempty() -> None:
    assert _MODEL_MANIFESTS, "no image model adapters were discovered"


def test_adapter_public_methods_limited_to_generate() -> None:
    """Per docs/models.md, adapters must expose only __init__ and generate."""
    base_attrs = set(dir(BaseImageModel))
    violations: dict[str, set[str]] = {}
    for name, manifest in _MODEL_MANIFESTS.items():
        target = manifest.target
        if not isinstance(target, type):
            continue  # registered builder funcs are not subject to the class contract
        public = {
            attr for attr in dir(target)
            if not attr.startswith("_")
            and callable(getattr(target, attr, None))
            and attr not in base_attrs
        }
        extra = public - {"generate"}
        if extra:
            violations[name] = extra
    assert not violations, f"adapters with extra public methods: {violations}"


@pytest.mark.parametrize(
    ("adapter", "option", "required"),
    [
        ("janus_pro", "diffusers_kwargs", {"repo_path": "/nowhere"}),
        ("show_o2", "diffusers_kwargs", {"repo_path": "/nowhere", "vae_path": "/nowhere"}),
        ("hidream", "trust_remote_code", {}),
        ("z_image", "true_cfg_scale", {}),
        ("stable_diffusion", "true_cfg_scale", {}),
    ],
)
def test_adapters_reject_options_that_would_have_no_effect(adapter: str, option: str, required: dict[str, str]) -> None:
    """Janus-Pro and Show-o2 have no pipeline call to hand `diffusers_kwargs` to, HiDream loads no remote code, and
    no Z-Image or Stable Diffusion pipeline takes `true_cfg_scale`: the adapters do not have these options. A launch
    file that sets one stops when the model is built, before anything is loaded; the manifest never records a
    setting that changed nothing."""
    from img_eval.config import RunConfig
    from img_eval.inference.factory import build_t2i_model

    run = RunConfig(model_name=adapter, model_path="org/model", benchmark="b", adapter_kwargs={**required, option: 1})
    with pytest.raises(TypeError, match=f"unexpected keyword argument '{option}'"):
        build_t2i_model(run)


def test_install_all_returns_status_dict() -> None:
    """install_all() reports each shim's outcome by name, and every shim installs on the installed transformers."""
    from img_eval.models._transformers5_compat import install_all
    status = install_all()
    assert isinstance(status, dict), f"install_all returned {type(status).__name__}, expected dict"
    assert status, "install_all returned no shims"
    failed = sorted(k for k, v in status.items() if not v)
    assert not failed, f"transformers compat shims failed to install: {failed}"


def test_compat_shims_keep_defaults_transformers_fills_in() -> None:
    """With the shims installed, `getattr(config, "rope_theta", default)` returns the default when config has no
    rope_theta, preventing Qwen2.5-VL vision tower initialization failures in adapters that load it."""
    from transformers import LlamaConfig, Qwen2_5_VLConfig
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel

    from img_eval.models._transformers5_compat import install_all

    install_all()
    tiny = {"depth": 1, "hidden_size": 32, "num_heads": 2, "intermediate_size": 64, "out_hidden_size": 32,
            "fullatt_block_indexes": [0]}
    vision = Qwen2_5_VLConfig(vision_config=tiny).vision_config
    assert getattr(vision, "rope_theta", 10000.0) == 10000.0
    Qwen2_5_VisionTransformerPretrainedModel(vision)  # the vision tower, by the class name every 5.x release has
    assert LlamaConfig(rope_theta=1e6).rope_theta == 1e6  # a real value still wins


def test_instruct_pix2pix_returns_the_model_s_edits_not_safety_checker_black_images(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The SD safety checker replaces flagged images with black images, which benchmarks score as model output.
    The adapter loads without it."""
    from img_eval.config import RunConfig
    from img_eval.inference.factory import build_t2i_model
    from img_eval.models import instruct_pix2pix

    loaded: dict[str, object] = {}

    class FakePipeline:
        def __call__(self, prompt=None, image=None, num_inference_steps=None):
            raise AssertionError("not called")

        def to(self, *args: object, **kwargs: object) -> FakePipeline:
            return self

        def set_progress_bar_config(self, **kwargs: object) -> None:
            pass

    def from_pretrained(model_path: str, **kwargs: object) -> FakePipeline:
        loaded.update(kwargs)
        return FakePipeline()

    monkeypatch.setattr(instruct_pix2pix.StableDiffusionInstructPix2PixPipeline, "from_pretrained", from_pretrained)
    build_t2i_model(RunConfig(model_name="instruct_pix2pix", model_path="timbrooks/instruct-pix2pix", benchmark="b",
                              adapter_kwargs={"device": "cpu"}))
    assert loaded["safety_checker"] is None and loaded["requires_safety_checker"] is False


def test_start_up_imports_only_the_requested_adapter() -> None:
    """`import img_eval.cli` stays torch-free, and building one adapter imports no other adapter module."""
    code = textwrap.dedent(
        """
        import sys

        import img_eval.cli

        assert "torch" not in sys.modules, "import img_eval.cli must not import torch"
        from img_eval.config import RunConfig
        from img_eval.inference.factory import build_t2i_model

        build_t2i_model(RunConfig(model_name="dummy", model_path="none", benchmark="b"))
        adapters = sorted(
            name for name in sys.modules
            if name.startswith("img_eval.models.") and not name.rsplit(".", 1)[-1].startswith("_")
        )
        assert adapters == ["img_eval.models.dummy"], adapters
        """
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stderr[-2000:]


class _SeedRecorder:
    """Stands in for whatever an adapter's ``__init__`` would have loaded; the seeded call records its seed."""

    def __init__(self, seeds: list[int]) -> None:
        self._seeds = seeds

    def __getattr__(self, name: str) -> _SeedRecorder:
        if name.startswith("__"):  # protocols torch and the copy module probe for
            raise AttributeError(name)
        return self

    def __getitem__(self, key: object) -> _SeedRecorder:
        return self

    def __iter__(self):
        return iter(())

    def __int__(self) -> int:
        return 1

    def __float__(self) -> float:
        return 1.0

    def __call__(self, *args: object, **kwargs: object) -> _SeedRecorder:
        if "seed" in kwargs or "g_seed" in kwargs:
            self._seeds.append(int(kwargs.get("seed", kwargs.get("g_seed"))))  # type: ignore[arg-type]
            raise RuntimeError("stop after the seeded call")
        return self


@pytest.mark.parametrize(
    ("adapter", "attrs"),
    [
        ("step1x_edit", {"gen_kwargs": {}}),
        ("ming_lite", {"gen_kwargs": {}, "device": "cpu"}),
        ("hidream", {"_variant": "o1", "diffusers_kwargs": {}}),
        ("infinity", {"gen_kwargs": {}}),
    ],
)
def test_adapters_with_their_own_sampler_seed_it_with_the_request_seed(
    adapter: str, attrs: dict[str, object]
) -> None:
    """Adapters whose upstream sampler takes a seed pass `request.seed` (`generation.seed + sample_index`): the
    samples of a prompt differ, and every run of a config draws the same ones."""
    from img_eval.inference.base import Instance

    seeds: list[int] = []

    class Probe(_MODEL_MANIFESTS[adapter].target):  # type: ignore[misc, valid-type]
        def __init__(self) -> None:  # nothing is loaded
            pass

        def __getattr__(self, name: str) -> _SeedRecorder:
            if name.startswith("__"):
                raise AttributeError(name)
            return _SeedRecorder(seeds)

    probe = Probe()
    for name, value in attrs.items():
        setattr(probe, name, value)
    for sample_index in (0, 1):
        request = Instance.from_generation(
            prompt="a prompt", save_path="out.png", prompt_id="p0", sample_index=sample_index, subset=None, idx=0,
            benchmark="b", seed=7 + sample_index,
        )
        try:
            probe.generate([request])
        except Exception:
            pass
    assert seeds == [7, 8]


def test_step1x_edit_runs_beside_other_runs_on_one_machine(monkeypatch: pytest.MonkeyPatch) -> None:
    """Step1X creates a process group at import. When running a single process, it requires no network port,
    avoiding port collisions with concurrent runs."""
    import socket

    import torch.distributed as dist

    from img_eval.models import step1x_edit

    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
        monkeypatch.setenv("MASTER_PORT", str(busy.getsockname()[1]))
        monkeypatch.setenv("WORLD_SIZE", "1")
        monkeypatch.setenv("RANK", "0")
        original = step1x_edit._wrap_init_process_group_idempotent()
        try:
            dist.init_process_group("gloo")  # what Step1X's modules/multigpu.py does at import
            assert dist.is_initialized() and dist.get_world_size() == 1
            dist.init_process_group("gloo")  # a second call is a no-op
        finally:
            dist.init_process_group = original
            if dist.is_initialized():
                dist.destroy_process_group()


@pytest.mark.parametrize(
    ("adapter", "option"),
    [("show_o2", "width"), ("show_o2", "height"), ("infinity", "dtype")],
)
def test_show_o2_takes_no_size_and_infinity_no_dtype(adapter: str, option: str) -> None:
    """Show-o2's output size is its latent grid (`latent_height`, `latent_width`), and Infinity runs in the bfloat16
    of upstream's loader: the adapters have no `width`, `height` or `dtype` option to ignore."""
    from img_eval.config import RunConfig
    from img_eval.inference.factory import build_t2i_model

    settings = {"repo_path": "/nowhere", "vae_path": "/nowhere", option: 432}
    run = RunConfig(model_name=adapter, model_path="org/model", benchmark="b", adapter_kwargs=settings)
    with pytest.raises(TypeError, match=f"unexpected keyword argument '{option}'"):
        build_t2i_model(run)


def test_shipped_configs_set_only_options_their_adapter_takes() -> None:
    """Every key a launch config under configs/models passes to its adapter is a parameter of that adapter (for a
    preset function, of the adapter class it returns), so no shipped setting is rejected or silently unused."""
    import inspect
    import typing

    from img_eval.config import load_launch_config
    from img_eval.inference.factory import resolve_adapter

    problems = []
    for path in sorted((CONFIG_ROOT / "models").glob("*.yaml")):
        if path.stem == "template":
            continue
        run = load_launch_config(path, config_root=CONFIG_ROOT).runs[0]
        target = resolve_adapter(run.adapter or run.model_name)
        settings = {"model_name": run.model_name, "model_path": run.model_path, **run.adapter_kwargs}
        signature = inspect.signature(target)
        if not isinstance(target, type):  # a preset: its own options, the rest goes to the class it returns
            own = {name for name, p in signature.parameters.items() if p.kind is not p.VAR_KEYWORD}
            target = typing.get_type_hints(target)["return"]
            signature = inspect.signature(target)
            settings = {key: value for key, value in settings.items() if key not in own or key in ("model_path",)}
        try:
            signature.bind(**settings)
        except TypeError as exc:
            problems.append(f"{path.name}: {target.__name__} {exc}")
    assert not problems, "\n".join(problems)


def test_every_constructor_option_of_an_adapter_is_used() -> None:
    """A launch file's keys become constructor arguments, and the run manifest records them: an option the adapter
    accepts and never uses is recorded as a setting that changed nothing. Every parameter of a registered adapter
    class must be read in `__init__`, and not only stored in an attribute that nothing reads."""
    import ast

    def attribute_reads(tree: ast.AST) -> set[str]:
        return {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Load)}

    modules = sorted((REPO_ROOT / "src" / "img_eval" / "models").glob("*.py"))
    trees = {path: ast.parse(path.read_text(encoding="utf-8")) for path in modules}
    shared_reads = set().union(*(attribute_reads(tree) for path, tree in trees.items() if path.name.startswith("_")))
    unused = []
    for path, tree in trees.items():
        read_attributes = attribute_reads(tree) | shared_reads
        for cls in (node for node in tree.body if isinstance(node, ast.ClassDef)):
            registered = any(
                isinstance(d, ast.Call) and getattr(d.func, "id", "") == "register_image_model"
                for d in cls.decorator_list
            )
            init = next((n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
            if not registered or init is None:
                continue
            stored_only = {
                id(node)
                for assign in ast.walk(init)
                if isinstance(assign, ast.Assign) and all(
                    isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self"
                    and t.attr not in read_attributes
                    for t in assign.targets
                )
                for node in ast.walk(assign)
            }
            read = {
                node.id for node in ast.walk(init)
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and id(node) not in stored_only
            }
            unused += [
                f"{path.name}: {cls.name} takes `{arg.arg}` and never uses it"
                for arg in init.args.args[1:] + init.args.kwonlyargs
                if arg.arg not in read
            ]
    assert not unused, "\n".join(unused)


def test_transport_settings_name_constructor_options() -> None:
    """`BaseImageModel.transport_settings` is the set of options that carry requests and cannot change an image; it is
    empty unless an adapter says otherwise, and what an adapter names are options of its own constructor."""
    import inspect

    assert BaseImageModel.transport_settings == frozenset()
    declared = {}
    for name, manifest in _MODEL_MANIFESTS.items():
        target = manifest.target
        if isinstance(target, type) and target.transport_settings:
            assert target.transport_settings <= set(inspect.signature(target).parameters), name
            declared[name] = target.transport_settings
    assert set(declared) == {"gemini", "openai_compatible"}
