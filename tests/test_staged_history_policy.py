"""History-first routing, causal context isolation and unchanged naive weights."""

import copy

import pytest
import torch

from gr00t.rag.history import policy_history_spec, staged_cross_attention_split
from gr00t.rag.ravla import RAVLAActionHead
from test_history_policy import memory_config, sample, tiny_head


def staged_head(mode="staged"):
    config = copy.deepcopy(tiny_head().config)
    config.diffusion_model_cfg["num_layers"] = 16
    head = RAVLAActionHead(
        config,
        margin=0.01,
        lambda_=0.1,
        history_config=memory_config(),
        history_integration=mode,
        flow_init="gaussian",
    ).eval()
    head.model.mask_padding = True
    return head


def test_routing_and_masks_are_exact_in_both_adherence_passes():
    head = staged_head()
    calls = []

    def capture(index):
        def hook(module, args, kwargs):
            calls.append((index, kwargs))

        return hook

    hooks = [
        b.register_forward_pre_hook(capture(i), with_kwargs=True)
        for i, b in enumerate(head.model.transformer_blocks)
    ]
    context, inputs = sample()
    inputs.static_image_emb.requires_grad_()
    inputs.static_pos_emb.requires_grad_()
    result = head(context, inputs)
    for hook in hooks:
        hook.remove()
    assert len(calls) == 32
    for offset in (0, 16):
        for index, kw in calls[offset : offset + 16]:
            if index % 2:
                assert "encoder_hidden_states" not in kw
                continue
            ctx, mask = kw["encoder_hidden_states"], kw["attention_mask"][:, 0]
            assert ctx.shape[1] == (35 if index < 8 else 10)
            assert torch.equal(mask[:, :3], context.backbone_attention_mask.bool())
            if index < 8:
                assert torch.equal(mask[:, 3:], inputs.static_mask)
                # Counterfactual retrieval must leave current/history untouched.
                torch.testing.assert_close(ctx, calls[index][1]["encoder_hidden_states"], rtol=0, atol=0)
            else:
                assert mask[:, 3:].all()
    first_ret = calls[8][1]["encoder_hidden_states"][:, 3:]
    wrong_ret = calls[24][1]["encoder_hidden_states"][:, 3:]
    torch.testing.assert_close(wrong_ret, first_ret.roll(1, dims=0), rtol=0, atol=0)
    torch.testing.assert_close(result.loss, result.mse_loss + 0.1 * result.margin_loss, rtol=0, atol=0)
    result.loss.backward()
    for parameter in (head.history_context.image_projection.weight, head.ret_action_encoder.weight):
        assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0
    assert inputs.static_image_emb.grad is None and inputs.static_pos_emb.grad is None


def test_retrieved_context_cannot_affect_early_blocks_and_history_survives_into_late_blocks():
    head = staged_head()
    kwargs = dict(
        hidden_states=torch.randn(2, 7, 8),
        encoder_hidden_states=torch.randn(2, 3, 8),
        encoder_attention_mask=torch.ones(2, 3, dtype=torch.bool),
        history_hidden_states=torch.randn(2, 5, 8),
        history_attention_mask=torch.ones(2, 5, dtype=torch.bool),
        ret_encoder_hidden_states=torch.randn(2, 3, 8),
        ret_encoder_attention_mask=torch.ones(2, 3, dtype=torch.bool),
        ret_action_features=torch.randn(2, 4, 8),
        timestep=torch.zeros(2, dtype=torch.long),
        return_all_hidden_states=True,
    )
    with torch.no_grad():
        original, states = head.model(**kwargs)
        changed = {**kwargs, "ret_action_features": -3 * kwargs["ret_action_features"]}
        other, other_states = head.model(**changed)
        for i in range(9):  # Input and all eight early transformer blocks.
            torch.testing.assert_close(states[i], other_states[i], rtol=0, atol=0)
        assert not torch.equal(states[9], other_states[9]) and not torch.equal(original, other)
        changed = {**kwargs, "history_hidden_states": -3 * kwargs["history_hidden_states"]}
        history_other, history_states = head.model(**changed)
        assert not torch.equal(states[1], history_states[1]) and not torch.equal(original, history_other)


def test_history_and_retrieved_padding_are_inert_and_staged_adds_no_parameters():
    torch.manual_seed(11)
    head = staged_head()
    torch.manual_seed(11)
    mixed = staged_head("concat")
    assert {n: p.shape for n, p in head.state_dict().items()} == {
        n: p.shape for n, p in mixed.state_dict().items()
    }
    for name, parameter in head.state_dict().items():
        torch.testing.assert_close(parameter, mixed.state_dict()[name], rtol=0, atol=0)
    assert head.memory_encoder is None and all(b.memory_modulation is None for b in head.model.transformer_blocks)
    context, inputs = sample()
    inputs.ret_backbone_output.backbone_attention_mask[:, 0] = False
    torch.manual_seed(5)
    expected_loss = head(copy.deepcopy(context), copy.deepcopy(inputs)).loss
    torch.manual_seed(5)
    expected = head.get_action(copy.deepcopy(context), copy.deepcopy(inputs)).action_pred
    inputs.static_image_emb[~inputs.static_mask] = float("nan")
    inputs.static_pos_emb[~inputs.static_mask] = float("inf")
    inputs.ret_backbone_output.backbone_features[:, 0] = 1e6
    context.backbone_features[~context.backbone_attention_mask.bool()] = 1e6
    torch.manual_seed(5)
    torch.testing.assert_close(
        head(copy.deepcopy(context), copy.deepcopy(inputs)).loss, expected_loss, rtol=0, atol=0
    )
    torch.manual_seed(5)
    torch.testing.assert_close(head.get_action(context, inputs).action_pred, expected, rtol=0, atol=0)


@pytest.mark.parametrize("layers,interleave", [(2, True), (6, True), (16, False)])
def test_invalid_layer_layout_rejected(layers, interleave):
    with pytest.raises(ValueError, match="divisible by 4"):
        staged_cross_attention_split({"num_layers": layers, "interleave_self_attention": interleave})


def test_staged_requires_history_and_is_distinct_from_concat_protocol():
    with pytest.raises(ValueError, match="requires a history"):
        policy_history_spec(None, "staged")
    cfg = memory_config()
    staged = policy_history_spec(cfg, "staged")
    assert staged["config"] == policy_history_spec(cfg, "concat")["config"]
    assert staged["mode"] != policy_history_spec(cfg, "concat")["mode"]
    assert staged_cross_attention_split({"num_layers": 16, "interleave_self_attention": True}) == 4
