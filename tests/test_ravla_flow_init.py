"""Flow-source ablation: targets, conditioning, inference and checkpoint mode."""

import copy
from dataclasses import asdict
import json

import pytest
import torch

from gr00t.model.gr00t_n1 import GR00T_N1_5_Config
from gr00t.rag.ravla import RAVLA, RAVLAActionHead
from test_history_policy import sample, tiny_head
from test_libero_mem_infrastructure import TinyBackbone
from test_modulation_policy import head as modulation_head


def head(mode, history="none"):
    module = modulation_head() if history == "modulation" else tiny_head(history == "concat")
    module.flow_init = mode
    return module


def batch(history="none"):
    context, inputs = sample()
    if history == "none":
        for name in list(inputs):
            if name.startswith("static_"):
                inputs.pop(name)
    return context, inputs


def test_sources_preserve_legacy_rng_and_gaussian_ignores_retrieved_values():
    module = head("retrieved")
    retrieved = torch.randn(4, 4, 3)
    before = torch.get_rng_state().clone()
    actual = module.initial_flow_state(retrieved, 2)
    assert torch.equal(actual, retrieved.reshape(2, 2, 4, 3).mean(1))
    assert torch.equal(before, torch.get_rng_state())
    module.flow_init = "gaussian"
    torch.manual_seed(42)
    expected = torch.randn(2, 4, 3)
    torch.manual_seed(42)
    assert torch.equal(module.initial_flow_state(retrieved, 2), expected)
    torch.manual_seed(42)
    assert torch.equal(module.initial_flow_state(retrieved + 1000, 2), expected)


@pytest.mark.parametrize("mode", ["retrieved", "gaussian"])
def test_training_interpolation_target_and_shared_adherence_inputs(monkeypatch, mode):
    module = head(mode)
    context, inputs = batch()
    ground_truth, retrieved = inputs.action.clone(), inputs.ret_actions.clone()
    monkeypatch.setattr(module, "sample_time", lambda size, **kw: torch.full((size,), 0.25, **kw))
    # Zero predictions make MSE identify the actual flow target exactly.
    monkeypatch.setattr(
        module.action_decoder, "forward", lambda hidden, ids: hidden.new_zeros(hidden.shape[0], hidden.shape[1], 3)
    )
    encoded, branches = [], []
    module.action_encoder.register_forward_pre_hook(lambda m, args: encoded.append(args[0].detach().clone()))
    module.model.register_forward_pre_hook(lambda m, args, kw: branches.append(kw), with_kwargs=True)
    torch.manual_seed(9)
    source = torch.randn_like(ground_truth) if mode == "gaussian" else retrieved
    torch.manual_seed(9)
    result = module(context, inputs)
    torch.testing.assert_close(encoded[0], 0.25 * ground_truth + 0.75 * source, rtol=0, atol=0)
    torch.testing.assert_close(result.mse_loss, (ground_truth - source).square().mean())
    assert len(branches) == 2 and branches[1]["ret_random"] is True
    assert branches[0]["hidden_states"] is branches[1]["hidden_states"]
    assert branches[0]["ret_action_features"] is branches[1]["ret_action_features"]
    torch.testing.assert_close(result.loss, result.mse_loss + 0.1 * result.margin_loss)


@pytest.mark.parametrize("mode", ["retrieved", "gaussian"])
def test_inference_initial_state_with_zero_correction(monkeypatch, mode):
    module = head(mode)
    context, inputs = batch()
    retrieved = inputs.ret_actions.clone()
    monkeypatch.setattr(
        module.action_decoder, "forward", lambda hidden, ids: hidden.new_zeros(hidden.shape[0], hidden.shape[1], 3)
    )
    torch.manual_seed(7)
    expected = torch.randn(2, 4, 3) if mode == "gaussian" else retrieved
    torch.manual_seed(7)
    assert torch.equal(module.get_action(context, inputs).action_pred, expected)


@pytest.mark.parametrize("history", ["none", "concat", "modulation"])
@pytest.mark.parametrize("mixed_precision", [False, True])
def test_gaussian_keeps_retrieval_and_history_trainable_and_conditioning_effective(history, mixed_precision):
    module = head("gaussian", history)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=mixed_precision):
        loss = module(*batch(history)).loss
    assert torch.isfinite(loss)
    loss.backward()
    grad = module.ret_action_encoder.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    if history != "none":
        layer = (
            module.history_context.image_projection
            if history == "concat"
            else module.memory_encoder.encoder_static
        )
        assert layer.weight.grad.abs().sum() > 0
    torch.manual_seed(27)
    first = module.get_action(*batch(history)).action_pred
    context, inputs = batch(history)
    inputs.ret_actions += 10
    torch.manual_seed(27)
    other = module.get_action(context, inputs).action_pred
    assert (first - other).abs().max() > 1e-6


@pytest.mark.parametrize("mode", ["retrieved", "gaussian"])
def test_saved_mode_is_automatic_and_legacy_checkpoint_defaults_to_retrieved(monkeypatch, tmp_path, mode):
    import gr00t.model.gr00t_n1 as model_module

    monkeypatch.setattr(model_module, "EagleBackbone", TinyBackbone)
    head_config = tiny_head(False).config
    config = GR00T_N1_5_Config(
        backbone_cfg={},
        action_head_cfg={**asdict(head_config), **head_config.to_dict()},
        action_horizon=4,
        action_dim=3,
    )
    model = RAVLA(config, local_model_path=str(tmp_path), mask_padding=True, flow_init=mode).eval()
    torch.manual_seed(11)
    expected = model.action_head.get_action(*batch()).action_pred
    model.save_pretrained(tmp_path)
    if mode == "retrieved":
        path = tmp_path / "config.json"
        saved = json.loads(path.read_text())
        saved.pop("ravla_flow_init")
        path.write_text(json.dumps(saved))
    restored = RAVLA.from_pretrained(tmp_path).eval()
    assert restored.action_head.flow_init == restored.config.ravla_flow_init == mode
    torch.manual_seed(11)
    torch.testing.assert_close(restored.action_head.get_action(*batch()).action_pred, expected, rtol=0, atol=0)
    if mode == "gaussian":
        with pytest.raises(ValueError, match="initialization differ"):
            RAVLA.from_pretrained(tmp_path, flow_init="retrieved")


def test_bad_mode_fails_before_model_initialization():
    with pytest.raises(ValueError, match="flow_init"):
        RAVLAActionHead(copy.deepcopy(tiny_head(False).config), flow_init="invalid")
