"""History concatenation, action gradients, padding and standalone inference."""

import copy
from types import SimpleNamespace

import pytest
import torch
from transformers.feature_extraction_utils import BatchFeature

from gr00t.data.memory_config import load_memory_config
from gr00t.model.history_context import FrameSampContext
from gr00t.model.action_head.flow_matching_action_head import FlowmatchingActionHeadConfig
from gr00t.rag.ravla import RAVLA, RAVLAActionHead


def memory_config():
    config = load_memory_config()
    config["budget"] = 32
    config["memory_feature"]["img"]["input_dim"] = 6
    config["memory_feature"]["pos"]["input_dim"] = 12
    return config


def sample():
    generator = torch.Generator().manual_seed(19)

    def rand(*shape):
        return torch.randn(*shape, generator=generator)

    context = BatchFeature(
        {"backbone_features": rand(2, 3, 8), "backbone_attention_mask": torch.tensor([[1, 1, 1], [0, 1, 1]])}
    )
    inputs = BatchFeature(
        {
            "state": rand(2, 1, 5),
            "action": rand(2, 4, 3),
            "action_mask": torch.ones(2, 4, 3, dtype=torch.bool),
            "embodiment_id": torch.zeros(2, dtype=torch.long),
            "ret_actions": rand(2, 4, 3),
            "ret_backbone_output": BatchFeature(
                {"backbone_features": rand(2, 3, 8), "backbone_attention_mask": torch.ones(2, 3, dtype=torch.bool)}
            ),
            "static_image_emb": rand(2, 32, 6),
            "static_pos_emb": rand(2, 32, 12),
            "static_mask": torch.arange(32)[None].expand(2, -1) < 16,
        }
    )
    return context, inputs


def tiny_head(history=True):
    config = FlowmatchingActionHeadConfig(
        action_dim=3,
        action_horizon=4,
        input_embedding_dim=8,
        backbone_embedding_dim=8,
        hidden_size=8,
        max_state_dim=5,
        max_num_embodiments=2,
        max_seq_len=16,
        num_target_vision_tokens=2,
        num_inference_timesteps=2,
        add_pos_embed=True,
        diffusion_model_cfg={
            "num_attention_heads": 2,
            "attention_head_dim": 4,
            "output_dim": 8,
            "num_layers": 2,
            "dropout": 0.0,
            "final_dropout": False,
            "positional_embeddings": None,
            "cross_attention_dim": 8,
            "interleave_self_attention": True,
        },
        vl_self_attention_cfg={
            "num_attention_heads": 2,
            "attention_head_dim": 4,
            "num_layers": 1,
            "dropout": 0.0,
            "final_dropout": False,
            "positional_embeddings": None,
        },
    )
    head = RAVLAActionHead(config, margin=0.01, lambda_=0.1, history_config=memory_config() if history else None)
    head.model.mask_padding = True
    return head.eval()


def test_history_padding_is_inert_and_current_tokens_are_preserved():
    module = FrameSampContext(memory_config(), 8)
    context, inputs = sample()
    features, mask = module(context.backbone_features, context.backbone_attention_mask, inputs)
    assert features.shape == (2, 35, 8) and mask.shape == (2, 35)
    torch.testing.assert_close(features[:, :3], context.backbone_features, rtol=0, atol=0)
    changed = copy.deepcopy(inputs)
    for key in ("static_image_emb", "static_pos_emb"):
        changed[key][~inputs.static_mask] = float("nan")
    other, other_mask = module(context.backbone_features, context.backbone_attention_mask, changed)
    torch.testing.assert_close(features, other, rtol=0, atol=0)
    assert torch.equal(mask, other_mask) and features[:, 19:].count_nonzero() == 0


def test_projection_trains_and_cached_features_remain_detached():
    module = FrameSampContext(memory_config(), 8)
    context, inputs = sample()
    inputs.static_image_emb.requires_grad_()
    inputs.static_pos_emb.requires_grad_()
    result, _ = module(context.backbone_features, context.backbone_attention_mask, inputs)
    (result * torch.randn_like(result)).sum().backward()
    for parameter in module.parameters():
        assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0
    assert inputs.static_image_emb.grad is None and inputs.static_pos_emb.grad is None


def test_action_loss_reaches_history_and_padding_does_not_change_loss():
    head = tiny_head()
    context, inputs = sample()
    torch.manual_seed(7)
    losses = head(context, inputs)
    assert torch.isfinite(losses.loss)
    losses.loss.backward()
    for module in (head.history_context.image_projection, head.history_context.position_projection):
        assert module.weight.grad.abs().sum() > 0 and torch.isfinite(module.weight.grad).all()
    context, inputs = sample()
    for key in ("static_image_emb", "static_pos_emb"):
        inputs[key][~inputs.static_mask] = float("nan")
    torch.manual_seed(7)
    changed = head(context, inputs)
    torch.testing.assert_close(changed.loss, losses.loss, rtol=0, atol=0)


def test_inference_uses_history_and_reload_preserves_actions(tmp_path):
    head = tiny_head()
    first = head.get_action(*sample()).action_pred
    context, inputs = sample()
    inputs["static_image_emb"][:, :16] = torch.flip(inputs["static_image_emb"][:, :16], dims=[-1])
    inputs.static_pos_emb[:, :16] += 2
    changed = head.get_action(context, inputs).action_pred
    assert (first - changed).abs().max() > 1e-5
    path = tmp_path / "head.pt"
    torch.save(head.state_dict(), path)
    restored = tiny_head()
    restored.load_state_dict(torch.load(path, weights_only=True), strict=True)
    torch.testing.assert_close(restored.get_action(*sample()).action_pred, first, rtol=0, atol=0)


def test_legacy_head_has_no_extra_weights_and_rejects_history_inputs():
    head = tiny_head(False)
    assert not any("history" in name for name in head.state_dict())
    context, inputs = sample()
    with pytest.raises(ValueError, match="Current-only"):
        head(context, inputs)
    context, inputs = sample()
    inputs = BatchFeature({k: v for k, v in inputs.items() if not k.startswith("static_")})
    assert torch.isfinite(head(context, inputs).loss)


def test_policy_retriever_history_mismatch_is_rejected():
    model = RAVLA.__new__(RAVLA)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(ravla_history_config=memory_config())
    with pytest.raises(ValueError, match="history configurations"):
        model.set_retrieval_components(SimpleNamespace(history_config=None), {}, 1)


@pytest.mark.parametrize("bad", ["empty", "missing", "width", "nonfinite"])
def test_invalid_history_is_rejected(bad):
    module = FrameSampContext(memory_config(), 8)
    context, inputs = sample()
    if bad == "empty":
        inputs.static_mask[:] = False
    elif bad == "missing":
        inputs.pop("static_pos_emb")
    elif bad == "width":
        inputs["static_image_emb"] = inputs["static_image_emb"][:, :, :-1]
    else:
        inputs.static_image_emb[0, 0] = float("nan")
    with pytest.raises(ValueError):
        module(context.backbone_features, context.backbone_attention_mask, inputs)
