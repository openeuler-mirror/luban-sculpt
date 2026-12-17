"""Observer defaults for llm-compressor presets with missing observers."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from luban_sculpt.backends.compress_spec import _ABSTRACT_TO_SCHEME, resolve_compress_spec
from luban_sculpt.backends.llm_compressor import base_modifiers as modifiers
from luban_sculpt.backends.llm_compressor.runner import _render_oneshot_script


def _args(observer=None, dynamic=False):
    return SimpleNamespace(observer=observer, dynamic=dynamic)


@pytest.fixture
def preset(monkeypatch):
    scheme = SimpleNamespace(
        weights=_args(), input_activations=_args(), output_activations=None
    )
    monkeypatch.setattr(modifiers, "_get_preset", lambda name: scheme)
    return scheme


def test_static_defaults_and_explicit_fields(preset):
    assert modifiers.resolve_observer_overrides({}, "FP8") == {
        "weight_observer": "memoryless_minmax",
        "input_observer": "minmax",
    }
    preset.output_activations = _args()
    opts = {"weight_observer": "mse", "input_observer": "luban_percentile"}
    assert modifiers.resolve_observer_overrides(opts, "FP8") == {
        **opts, "output_observer": "minmax"
    }


def test_partial_observer_dict_does_not_mutate_recipe(preset):
    opts = {"observer": {"input": "luban_ema_absmax"}}
    assert modifiers.resolve_observer_overrides(opts, "FP8") == {
        "observer": {"weights": "memoryless_minmax", "input": "luban_ema_absmax"}
    }
    assert opts == {"observer": {"input": "luban_ema_absmax"}}
    with pytest.raises(ValueError, match="不能同时配置"):
        modifiers.resolve_observer_overrides({**opts, "weight_observer": "mse"}, "FP8")


@pytest.mark.parametrize("blank", [None, "", "  \t "])
def test_blank_observers_are_equivalent_to_omission(preset, blank):
    preset.input_activations = _args("static_minmax")
    preset.output_activations = _args(dynamic=True)
    expected = {"weight_observer": "memoryless_minmax"}
    fields = dict(weight_observer=blank, input_observer=blank, output_observer=blank)
    nested = dict(weights=blank, input=blank, output=blank)
    assert modifiers.resolve_observer_overrides(fields, "FP8") == expected
    assert modifiers.resolve_observer_overrides({"observer": nested}, "FP8") == expected
    assert modifiers.resolve_observer_overrides({"observer": blank}, "FP8") == expected


def test_blank_fields_do_not_conflict_with_custom_observers(preset):
    opts = {"observer": {"weights": None, "input": "luban_percentile"}, "weight_observer": " "}
    assert modifiers.resolve_observer_overrides(opts, "FP8") == {
        "observer": {"weights": "memoryless_minmax", "input": "luban_percentile"}
    }
    assert opts["observer"]["weights"] is None
    opts = {"observer": {"input": ""}, "weight_observer": "mse"}
    assert modifiers.resolve_observer_overrides(opts, "FP8") == {
        "weight_observer": "mse", "input_observer": "minmax"
    }


def test_only_injected_defaults_are_logged(preset):
    with patch.object(modifiers.logger, "info") as info:
        modifiers.resolve_observer_overrides({"input_observer": "minmax"}, "FP8")
    info.assert_called_once()
    fmt, *args = info.call_args.args
    message = fmt % tuple(args)
    assert "FP8" in message and "weight_observer=memoryless_minmax" in message


@pytest.mark.parametrize("invalid", [False, 0, "unknown_observer"])
def test_nonblank_invalid_values_reach_backend_validation(preset, invalid):
    opts = {"observer": {"weights": invalid}}
    assert modifiers.resolve_observer_overrides(opts, "FP8")["observer"]["weights"] is invalid
    opts = {"weight_observer": invalid}
    assert modifiers.resolve_observer_overrides(opts, "FP8")["weight_observer"] is invalid


def test_no_preset_skips_blanks_and_keeps_explicit_names(monkeypatch):
    monkeypatch.setattr(modifiers, "_get_preset", lambda name: None)
    opts = {"observer": {"weights": " ", "input": "minmax"}}
    assert modifiers.resolve_observer_overrides(opts, "FP8") == {"observer": {"input": "minmax"}}
    with pytest.raises(TypeError, match="必须是字典"):
        modifiers.resolve_observer_overrides({"observer": "mse"}, "FP8")


@pytest.mark.parametrize("activation", [None, _args("static_minmax"), _args(dynamic=True)])
def test_preserve_preset_and_skip_dynamic_or_absent_args(preset, activation):
    preset.weights = _args("memoryless_mse")
    preset.input_activations = activation
    assert modifiers.resolve_observer_overrides({}, "FP8") == {}


@pytest.mark.parametrize("algorithm", ["quantization", "gptq", "awq"])
def test_dry_run_observers(preset, algorithm, tmp_path):
    opts = {"algorithm": algorithm, "scheme": "W4A16"}
    preset.input_activations = None
    spec = resolve_compress_spec("w4a16", compressor_options=opts)
    intent = SimpleNamespace(
        abstract_scheme="w4a16", model_id="test", backend_options=opts, ignore=[]
    )
    plan = SimpleNamespace(intent=intent)
    recipe = modifiers._build_base_modifiers_dry_run(spec, "Linear", [], opts)
    key = "GPTQModifier" if algorithm == "gptq" else "QuantizationModifier"
    assert recipe[-1][key]["weight_observer"] == "memoryless_minmax"
    script = _render_oneshot_script(plan, recipe, tmp_path, spec)
    compile(script, "llm_compressor_oneshot.py", "exec")
    assert "memoryless_minmax" in script


@pytest.mark.parametrize(
    "abstract,opts",
    [(name, {}) for name in sorted(_ABSTRACT_TO_SCHEME)]
    + [
        ("w8a8_int8", {"algorithm": "quantization", "weight_observer": ""}),
        ("fp8_dynamic", {"observer": {"weights": None, "input": " "}}),
        ("w4a16", {"weight_observer": "  "}),
    ],
)
def test_initialize_observers_on_cpu(abstract, opts):
    if not modifiers.is_llm_compressor_available():
        pytest.skip("requires llmcompressor")
    import torch
    from llmcompressor.modifiers.quantization.calibration import initialize_observer

    intent = SimpleNamespace(abstract_scheme=abstract, backend_options=opts, ignore=[])
    modifier = modifiers.build_base_modifiers(SimpleNamespace(intent=intent))[0]
    config = modifier.resolve_quantization_config()
    layer = torch.nn.Linear(128, 128, bias=False, device="cpu")
    layer.quantization_scheme = next(iter(config.config_groups.values()))
    initialize_observer(layer, "weight")
    assert layer.weight_observer is not None
    if abstract == "fp8_static":
        initialize_observer(layer, "input")
        assert layer.input_observer is not None
