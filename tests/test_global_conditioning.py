"""Check opt-in global conditioning through the existing RA-VLA action path."""

from copy import deepcopy

import pytest
import torch
from torch import nn
from transformers.feature_extraction_utils import BatchFeature

from gr00t.model import gr00t_n1
from gr00t.model.action_head.flow_matching_action_head import FlowmatchingActionHeadConfig
from gr00t.rag.global_conditioning import GatedGlobalCrossAttention
from gr00t.rag.ravla import RAVLA, RAVLAActionHead


def head_config():
    return FlowmatchingActionHeadConfig(
        input_embedding_dim=16,
        hidden_size=16,
        backbone_embedding_dim=12,
        max_state_dim=5,
        action_dim=3,
        action_horizon=4,
        max_num_embodiments=2,
        num_target_vision_tokens=2,
        max_seq_len=8,
        num_inference_timesteps=4,
        use_vlln=False,
        diffusion_model_cfg={
            "num_attention_heads": 2,
            "attention_head_dim": 8,
            "output_dim": 16,
            "num_layers": 16,
            "dropout": 0.0,
            "final_dropout": False,
            "interleave_self_attention": True,
            "cross_attention_dim": 12,
            "positional_embeddings": None,
        },
    )


def enable_global(model):
    model.enable_global_context(
        perceiver_config={"dim": 16, "num_latents": 3, "depth": 1, "heads": 2},
        attention_dim=16,
        attention_heads=2,
    )


def head_inputs():
    generator = torch.Generator().manual_seed(29)

    def rand(*shape):
        return torch.randn(*shape, generator=generator)

    backbone = BatchFeature({"backbone_features": rand(2, 6, 12), "backbone_attention_mask": torch.ones(2, 6)})
    inputs = BatchFeature(
        {
            "state": rand(2, 1, 5),
            "action": rand(2, 4, 3),
            "action_mask": torch.ones(2, 4, 3),
            "embodiment_id": torch.tensor([0, 1]),
            "ret_actions": rand(2, 4, 3),
            "ret_backbone_output": BatchFeature(
                {
                    "backbone_features": rand(2, 7, 12),
                    "backbone_attention_mask": torch.ones(2, 7),
                }
            ),
        }
    )
    context = {
        "features": rand(2, 5, 2, 12),
        "frame_progress": torch.tensor([[0, 0.2, 0.3, 0.7, 1], [0, 0.5, 1, 0, 0]]),
        "frame_mask": torch.tensor([[True] * 5, [True, True, True, False, False]]),
    }
    return backbone, inputs, context


def test_closed_residual_preserves_hidden_states_but_gate_can_learn():
    torch.manual_seed(0)
    layer = GatedGlobalCrossAttention(16, context_dim=8, attention_dim=8, heads=2)
    hidden = torch.randn(2, 7, 16)
    tokens = torch.randn(2, 3, 8, requires_grad=True)
    actual = layer(hidden, tokens)
    assert torch.equal(actual, hidden)
    (actual * torch.randn_like(actual)).sum().backward()
    assert torch.isfinite(layer.gate.grad) and layer.gate.grad.abs() > 0
    assert torch.count_nonzero(tokens.grad) == 0
    assert torch.count_nonzero(layer.to_out.weight) > 0


def test_warm_start_keeps_all_local_weights_and_exact_actions_and_losses():
    torch.manual_seed(10)
    local = RAVLAActionHead(head_config(), margin=0.01, lambda_=0.1).eval()
    augmented = deepcopy(local)
    enable_global(augmented)
    assert list(augmented.model.global_attentions) == [str(i) for i in range(0, 16, 2)]
    for name, value in local.state_dict().items():
        assert torch.equal(value, augmented.state_dict()[name]), name
    backbone, inputs, context = head_inputs()
    expected = local.get_action(deepcopy(backbone), deepcopy(inputs)).action_pred
    actual = augmented.get_action(
        deepcopy(backbone), BatchFeature({**deepcopy(inputs), "global_context": context})
    ).action_pred
    assert torch.equal(actual, expected)
    torch.manual_seed(30)
    expected_losses = local(deepcopy(backbone), deepcopy(inputs))
    torch.manual_seed(30)
    actual_losses = augmented(deepcopy(backbone), BatchFeature({**deepcopy(inputs), "global_context": context}))
    for name in expected_losses:
        assert torch.equal(expected_losses[name], actual_losses[name]), name


def test_open_gates_allow_action_loss_to_train_perceiver_and_global_attention():
    torch.manual_seed(10)
    head = RAVLAActionHead(head_config(), margin=0.01, lambda_=0.1)
    enable_global(head)
    backbone, inputs, context = head_inputs()
    # At initialization action loss opens the gates; the auxiliary objective
    # in the next step will provide a separate signal to the Perceiver.
    head(deepcopy(backbone), BatchFeature({**deepcopy(inputs), "global_context": context})).loss.backward()
    assert any(layer.gate.grad.abs() > 0 for layer in head.model.global_attentions.values())
    assert head.global_perceiver.input_projection.weight.grad.count_nonzero() == 0
    head.zero_grad(set_to_none=True)
    with torch.no_grad():
        for layer in head.model.global_attentions.values():
            layer.gate.fill_(0.2)
    head(deepcopy(backbone), BatchFeature({**deepcopy(inputs), "global_context": context})).loss.backward()
    for module in (head.global_perceiver, head.model.global_attentions):
        for name, parameter in module.named_parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
            assert parameter.grad.abs().sum() > 0, name


def test_global_context_follows_inherited_irrelevant_local_pairing():
    head = RAVLAActionHead(head_config())
    enable_global(head)
    backbone, inputs, context = head_inputs()
    seen = []
    handle = head.model.global_attentions["0"].register_forward_pre_hook(
        lambda module, args: seen.append(args[1].detach())
    )
    head(backbone, BatchFeature({**inputs, "global_context": context}))
    handle.remove()
    assert len(seen) == 2
    assert torch.equal(seen[1], seen[0].roll(1, dims=0))


def test_precomputed_tokens_match_raw_context_and_flow_starts_from_retrieved_actions():
    head = RAVLAActionHead(head_config()).eval()
    enable_global(head)
    with torch.no_grad():
        for layer in head.model.global_attentions.values():
            layer.gate.fill_(0.2)
    backbone, inputs, context = head_inputs()
    tokens = head.global_perceiver(**context).detach()
    expected = head.get_action(
        deepcopy(backbone), BatchFeature({**deepcopy(inputs), "global_context": context})
    ).action_pred
    starts = []
    calls = []
    hook = head.action_encoder.register_forward_pre_hook(
        lambda module, args: starts.append(args[0].detach().clone())
    )
    p_hook = head.global_perceiver.register_forward_hook(lambda *args: calls.append(1))
    actual = head.get_action(
        deepcopy(backbone), BatchFeature({**deepcopy(inputs), "global_tokens": tokens})
    ).action_pred
    hook.remove()
    p_hook.remove()
    assert not calls
    assert len(starts) == 4
    assert torch.equal(starts[0], inputs["ret_actions"])
    assert torch.equal(actual, expected)
    other = head.get_action(
        deepcopy(backbone), BatchFeature({**deepcopy(inputs), "global_tokens": tokens.flip(0)})
    ).action_pred
    assert not torch.allclose(actual, other, atol=1e-8, rtol=1e-7)


def test_explicit_enable_and_unambiguous_global_inputs_are_required():
    head = RAVLAActionHead(head_config())
    backbone, inputs, context = head_inputs()
    with pytest.raises(ValueError, match="Enable global context"):
        head(backbone, BatchFeature({**inputs, "global_context": context}))
    enable_global(head)
    with pytest.raises(ValueError, match="exactly one"):
        head(deepcopy(backbone), deepcopy(inputs))
    with pytest.raises(ValueError, match="exactly one"):
        head(
            deepcopy(backbone),
            BatchFeature({**deepcopy(inputs), "global_context": context, "global_tokens": torch.zeros(2, 3, 16)}),
        )
    with pytest.raises(ValueError, match="already enabled"):
        enable_global(head)


class TinyBackbone(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))

    def prepare_input(self, inputs):
        return BatchFeature(inputs)

    def forward(self, inputs):
        return BatchFeature(
            {
                "backbone_features": inputs["test_features"],
                "backbone_attention_mask": torch.ones(inputs["test_features"].shape[:2]),
            }
        )

    def set_trainable_parameters(self, **kwargs):
        self.requires_grad_(False)


def tiny_vla(monkeypatch):
    monkeypatch.setattr(gr00t_n1, "EagleBackbone", TinyBackbone)
    config = gr00t_n1.GR00T_N1_5_Config(
        backbone_cfg={},
        action_head_cfg=head_config().to_dict(),
        action_horizon=4,
        action_dim=3,
    )
    return RAVLA(config, local_model_path="unused")


def test_global_checkpoint_round_trip_restores_configuration_weights_and_actions(monkeypatch, tmp_path):
    model = tiny_vla(monkeypatch).eval()
    enable_global(model)
    with torch.no_grad():
        for layer in model.action_head.model.global_attentions.values():
            layer.gate.fill_(0.2)
    model.save_pretrained(tmp_path)
    restored = RAVLA.from_pretrained(str(tmp_path)).eval()
    assert restored.config.global_context_cfg == model.config.global_context_cfg
    for name, value in model.state_dict().items():
        assert torch.equal(value, restored.state_dict()[name]), name
    backbone, inputs, context = head_inputs()
    expected = model.action_head.get_action(
        deepcopy(backbone), BatchFeature({**deepcopy(inputs), "global_context": context})
    )
    actual = restored.action_head.get_action(
        deepcopy(backbone), BatchFeature({**deepcopy(inputs), "global_context": context})
    )
    assert torch.equal(expected.action_pred, actual.action_pred)


def test_full_forward_keeps_global_gradients_outside_retrieval_no_grad(monkeypatch):
    model = tiny_vla(monkeypatch)
    enable_global(model)
    with torch.no_grad():
        for layer in model.action_head.model.global_attentions.values():
            layer.gate.fill_(0.2)
    backbone, inputs, context = head_inputs()

    def retriever(vla, batch):
        vla.prepare_input(batch)  # Like the real retriever, called under no_grad.
        return torch.eye(2)

    memory = {
        "task": {
            "keys": torch.eye(2),
            "pixel_values": torch.zeros(2, 2, 3, 1, 1),
            "action": inputs["ret_actions"],
            "backbone_features": inputs["ret_backbone_output"].backbone_features,
            "backbone_attention_mask": inputs["ret_backbone_output"].backbone_attention_mask,
        }
    }
    model.set_retrieval_components(retriever, memory, 1)
    model(
        {
            "tasks": ["task", "task"],
            "test_features": backbone.backbone_features,
            "state": inputs.state,
            "action": inputs.action,
            "action_mask": inputs.action_mask,
            "embodiment_id": inputs.embodiment_id,
            "global_context": context,
        }
    ).loss.backward()
    assert model.action_head.global_perceiver.input_projection.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="top-k=1"):
        model.set_retrieval_components(retriever, memory, 2)


def test_prepare_input_preserves_original_progress_precision(monkeypatch):
    model = tiny_vla(monkeypatch).to(torch.bfloat16)
    context = {
        "features": torch.randn(1, 3, 2, 12).bfloat16(),
        "frame_progress": torch.tensor([[0.0, 0.1234567, 1.0]]),
        "frame_mask": torch.ones(1, 3, dtype=torch.bool),
    }
    backbone_inputs, action_inputs = model.prepare_input(
        {"state": torch.zeros(1, 1, 5), "global_context": context}
    )
    assert "global_context" not in backbone_inputs
    assert action_inputs.global_context["frame_progress"].dtype == torch.float32
    assert torch.equal(action_inputs.global_context["frame_progress"], context["frame_progress"])


def test_delta_objective_trains_perceiver_even_with_closed_action_gates():
    head = RAVLAActionHead(head_config(), margin=0.01, lambda_=0.1)
    enable_global(head)
    backbone, inputs, context = head_inputs()
    torch.manual_seed(14)
    original = head(deepcopy(backbone), BatchFeature({**deepcopy(inputs), "global_context": context}))
    head.enable_delta_reconstruction(weight=0.3, heads=2)
    torch.manual_seed(14)
    losses = head(deepcopy(backbone), BatchFeature({**deepcopy(inputs), "global_context": context}))
    assert torch.equal(losses.action_loss, original.loss)
    torch.testing.assert_close(losses.loss, losses.action_loss + 0.3 * losses.delta_loss)
    losses.loss.backward()
    assert head.global_perceiver.input_projection.weight.grad.abs().sum() > 0
    assert head.feature_delta_decoder.previous_projection.weight.grad.abs().sum() > 0
    assert all(layer.gate.item() == 0 for layer in head.model.global_attentions.values())


def test_delta_checkpoint_reload_and_decoder_is_unused_at_inference(monkeypatch, tmp_path):
    model = tiny_vla(monkeypatch).eval()
    enable_global(model)
    model.enable_delta_reconstruction(weight=0.2, heads=2)
    model.save_pretrained(tmp_path)
    restored = RAVLA.from_pretrained(str(tmp_path)).eval()
    assert restored.config.delta_reconstruction_cfg == {"weight": 0.2, "heads": 2}
    for name, value in model.state_dict().items():
        assert torch.equal(value, restored.state_dict()[name]), name
    calls = []
    handle = restored.action_head.feature_delta_decoder.register_forward_hook(lambda *args: calls.append(1))
    backbone, inputs, context = head_inputs()
    restored.action_head.get_action(backbone, BatchFeature({**inputs, "global_context": context}))
    handle.remove()
    assert not calls


def test_automatic_lookup_uses_the_same_retrieved_rows_and_preserves_gradients(monkeypatch):
    from gr00t.rag.support_memory import SCHEMA_VERSION, VIEW_KEYS

    model = tiny_vla(monkeypatch)
    enable_global(model)
    model.enable_delta_reconstruction(heads=2)
    backbone, inputs, context = head_inputs()
    calls = []

    def retriever(vla, batch):
        calls.append(1)
        return torch.eye(2).flip(0)

    local = {
        "keys": torch.eye(2),
        "pixel_values": torch.zeros(2, 2, 3, 1, 1),
        "action": inputs.ret_actions,
        "backbone_features": inputs.ret_backbone_output.backbone_features,
        "backbone_attention_mask": inputs.ret_backbone_output.backbone_attention_mask,
        "demo_ids": torch.tensor([6, 2]),
        "dataset_ids": torch.tensor([0, 0]),
        "trajectory_ids": torch.tensor([7, 9]),
    }
    records = {
        demo_id: {
            "demo_id": demo_id,
            "dataset_id": 0,
            "trajectory_id": trajectory,
            "task": "task",
            "features": context["features"][i, :length],
            "frame_progress": context["frame_progress"][i, :length],
        }
        for i, (demo_id, trajectory, length) in enumerate([(6, 7, 5), (2, 9, 3)])
    }
    model.set_retrieval_components(retriever, {"task": local}, 1)
    model.set_global_memory(
        {"schema_version": SCHEMA_VERSION, "view_keys": list(VIEW_KEYS), "demonstrations": records}
    )
    augmented = model.augment_inputs({"tasks": ["task", "task"]})
    assert len(calls) == 1
    assert torch.equal(augmented["ret_actions"], inputs.ret_actions.flip(0))
    assert torch.equal(augmented["global_context"]["features"][0, :3], records[2]["features"])
    assert torch.equal(augmented["global_context"]["features"][1], records[6]["features"])
    model(
        {
            "tasks": ["task", "task"],
            "test_features": backbone.backbone_features,
            "state": inputs.state,
            "action": inputs.action,
            "action_mask": inputs.action_mask,
            "embodiment_id": inputs.embodiment_id,
        }
    ).loss.backward()
    assert model.action_head.global_perceiver.input_projection.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="manual global"):
        model.augment_inputs({"tasks": ["task", "task"], "global_context": context})
    local["trajectory_ids"][0] = 88
    with pytest.raises(ValueError, match="provenance differ"):
        model.augment_inputs({"tasks": ["task", "task"]})


def test_cached_tokens_skip_perceiver_and_preserve_raw_context_actions(monkeypatch):
    from gr00t.rag.global_context import collate_global_demonstrations
    from gr00t.rag.support_memory import SCHEMA_VERSION, VIEW_KEYS

    model = tiny_vla(monkeypatch).eval()
    enable_global(model)
    with torch.no_grad():
        for layer in model.action_head.model.global_attentions.values():
            layer.gate.fill_(0.2)
    backbone, inputs, context = head_inputs()
    local = {
        "keys": torch.eye(2),
        "pixel_values": torch.zeros(2, 2, 3, 1, 1),
        "action": inputs.ret_actions,
        "backbone_features": inputs.ret_backbone_output.backbone_features,
        "backbone_attention_mask": inputs.ret_backbone_output.backbone_attention_mask,
        "demo_ids": torch.tensor([6, 2]),
        "dataset_ids": torch.tensor([0, 0]),
        "trajectory_ids": torch.tensor([7, 9]),
    }
    records = {
        demo_id: {
            "demo_id": demo_id,
            "dataset_id": 0,
            "trajectory_id": trajectory,
            "task": "task",
            "num_frames": length,
            "features": context["features"][i, :length],
            "frame_progress": context["frame_progress"][i, :length],
        }
        for i, (demo_id, trajectory, length) in enumerate([(6, 7, 5), (2, 9, 3)])
    }
    model.set_retrieval_components(lambda vla, batch: torch.eye(2).flip(0), {"task": local}, 1)
    model.set_global_memory(
        {"schema_version": SCHEMA_VERSION, "view_keys": list(VIEW_KEYS), "demonstrations": records}
    )
    batch = {
        "tasks": ["task", "task"],
        "test_features": backbone.backbone_features,
        "state": inputs.state,
        "embodiment_id": inputs.embodiment_id,
    }
    expected = model.get_action(deepcopy(batch)).action_pred
    encoded = {}
    with torch.no_grad():
        for demo_id, record in records.items():
            encoded[demo_id] = {
                key: value for key, value in record.items() if key not in ("features", "frame_progress")
            }
            encoded[demo_id]["tokens"] = model.action_head.global_perceiver(
                **collate_global_demonstrations([record])
            )[0]
    model.set_global_token_memory(
        {
            "schema_version": 1,
            "kind": "gl_vla_global_tokens",
            "global_context_cfg": model.config.global_context_cfg,
            "view_keys": list(VIEW_KEYS),
            "demonstrations": encoded,
        }
    )

    def unexpected(*args):
        raise AssertionError("Cached inference must not run the Perceiver")

    handle = model.action_head.global_perceiver.register_forward_pre_hook(unexpected)
    actual = model.get_action(deepcopy(batch)).action_pred
    handle.remove()
    torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)
    augmented = model.augment_inputs({"tasks": ["task", "task"]})
    assert torch.equal(augmented["global_tokens"][0], encoded[2]["tokens"])
    assert torch.equal(augmented["global_tokens"][1], encoded[6]["tokens"])
    model.train()
    with pytest.raises(ValueError, match="inference-only"):
        model.get_action(deepcopy(batch))


def test_inference_loader_keeps_saved_fp32_head_without_rounding_it_to_bf16(monkeypatch, tmp_path):
    from gr00t.rag.deployment import load_gl_vla_for_inference

    model = tiny_vla(monkeypatch).eval()
    enable_global(model)
    with torch.no_grad():
        model.action_head.ret_action_encoder.weight.fill_(0.1234567)
    model.save_pretrained(tmp_path)
    restored = load_gl_vla_for_inference(tmp_path, torch.device("cpu"))
    assert not any(p.requires_grad for p in restored.parameters())
    assert restored.backbone.anchor.dtype == torch.bfloat16
    for name, value in model.action_head.state_dict().items():
        assert torch.equal(value, restored.action_head.state_dict()[name]), name
