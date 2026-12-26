"""Matched policy fusion, raw-cache detachment, checkpoint mode and loss parity."""

import copy
from dataclasses import asdict, replace
import json

import pytest
import torch

from gr00t.rag.history import policy_history_spec, serving_history_spec
from gr00t.rag.ravla import RAVLA, RAVLAActionHead
from gr00t.model.gr00t_n1 import GR00T_N1_5_Config
from examples.Libero_Mem.policy_training import policy_training_plan
from gr00t.rag.training import resolve_training_history
from test_history_policy import tiny_head, memory_config, sample
from test_libero_mem_infrastructure import TinyBackbone
import test_libero_mem_policy_training as recipes

training_template = recipes.training_template
canonical_template = recipes.canonical_template
config = recipes.config
inputs = recipes.inputs


def config_for_modulation():
    config = memory_config()
    config["memory_token_dim"] = 8
    config["attention"].update(num_heads=2, head_dim=4)
    return config


def head():
    result = RAVLAActionHead(
        copy.deepcopy(tiny_head().config),
        margin=0.01,
        lambda_=0.1,
        history_config=config_for_modulation(),
        history_integration="modulation",
    ).eval()
    result.model.mask_padding = True
    return result


def test_policy_uses_memory_once_and_keeps_retrieval_loss_and_context_layout():
    module = head()
    counts, memories, lengths = [], [], []
    module.memory_encoder.register_forward_hook(lambda *args: counts.append(1))
    module.model.register_forward_pre_hook(
        lambda m, a, k: lengths.append(k["encoder_hidden_states"].shape[1]), with_kwargs=True
    )
    for block in module.model.transformer_blocks:
        block.memory_modulation.register_forward_pre_hook(lambda m, a: memories.append(a[1]))
    context, inputs = sample()
    inputs.static_image_emb.requires_grad_()
    inputs.static_pos_emb.requires_grad_()
    result = module(context, inputs)
    torch.testing.assert_close(result.loss, result.mse_loss + 0.1 * result.margin_loss, atol=0, rtol=0)
    assert set(result) == {"loss", "mse_loss", "margin_loss"}
    assert counts == [1] and lengths == [3, 3] and len(memories) == 4
    assert all(m is memories[0] for m in memories)
    result.loss.backward()
    assert module.memory_encoder.encoder_static.weight.grad.abs().sum() > 0
    for block in module.model.transformer_blocks:
        assert block.memory_modulation.modulation.weight.grad.abs().sum() > 0
    assert inputs.static_image_emb.grad is None and inputs.static_pos_emb.grad is None


def test_padding_is_inert_in_loss_and_inference_and_history_has_effect():
    module = head()
    torch.manual_seed(9)
    expected = module(*sample()).loss
    context, inputs = sample()
    inputs.static_image_emb[~inputs.static_mask] = float("nan")
    inputs.static_pos_emb[~inputs.static_mask] = float("inf")
    torch.manual_seed(9)
    torch.testing.assert_close(module(context, inputs).loss, expected, atol=0, rtol=0)
    first = module.get_action(*sample()).action_pred
    context, inputs = sample()
    inputs.static_image_emb[~inputs.static_mask] = float("nan")
    inputs.static_pos_emb[~inputs.static_mask] = float("nan")
    torch.testing.assert_close(module.get_action(context, inputs).action_pred, first, atol=0, rtol=0)
    context, inputs = sample()
    inputs.static_image_emb[:, :16] *= -3
    assert (module.get_action(context, inputs).action_pred - first).abs().max() > 1e-6


def test_inference_reuses_encoded_memory_across_denoising_steps():
    module = head()
    calls = []
    module.memory_encoder.register_forward_hook(lambda *args: calls.append("encode"))
    module.model.register_forward_pre_hook(lambda *args: calls.append("denoise"))
    assert torch.isfinite(module.get_action(*sample()).action_pred).all()
    assert calls == ["encode", "denoise", "denoise"]
    module.set_trainable_parameters(True, False)
    assert not any(p.requires_grad for p in module.memory_encoder.parameters())
    assert not any(p.requires_grad for p in module.model.parameters())
    module.set_trainable_parameters(True, True)
    assert all(p.requires_grad for p in module.memory_encoder.parameters())


@pytest.mark.parametrize("bad", ["missing", "shape", "empty", "nan", "float_mask"])
@pytest.mark.parametrize("method", ["forward", "get_action"])
def test_invalid_history_rejected(bad, method):
    module = head()
    context, inputs = sample()
    if bad == "missing":
        inputs.pop("static_mask")
    elif bad == "shape":
        inputs["static_image_emb"] = inputs.static_image_emb[:, :16]
    elif bad == "empty":
        inputs["static_mask"] = inputs.static_mask.clone()
        inputs.static_mask[0] = False
    elif bad == "nan":
        inputs.static_image_emb[0, 0, 0] = float("nan")
    else:
        inputs["static_mask"] = inputs.static_mask.float()
    with pytest.raises(ValueError):
        getattr(module, method)(context, inputs)


@pytest.mark.parametrize("mode", ["concat", "modulation", "staged"])
def test_full_checkpoint_reconstructs_mode_and_rejects_switch(monkeypatch, tmp_path, mode):
    import gr00t.model.gr00t_n1 as model_module

    monkeypatch.setattr(model_module, "EagleBackbone", TinyBackbone)
    head_cfg = tiny_head().config
    if mode == "staged":
        head_cfg.diffusion_model_cfg["num_layers"] = 4
    model = RAVLA(
        GR00T_N1_5_Config(
            backbone_cfg={},
            action_head_cfg={**asdict(head_cfg), **head_cfg.to_dict()},
            action_horizon=4,
            action_dim=3,
        ),
        local_model_path=str(tmp_path),
        mask_padding=True,
        history_config=config_for_modulation(),
        history_integration=mode,
    ).eval()
    model.init_new_weights()
    first = model.action_head.get_action(*sample()).action_pred
    model.save_pretrained(tmp_path)
    if mode == "concat":
        # Legacy checkpoints predate the mode field and must still load as concat.
        path = tmp_path / "config.json"
        old = json.loads(path.read_text())
        old.pop("ravla_history_integration")
        path.write_text(json.dumps(old))
    restored = RAVLA.from_pretrained(tmp_path).eval()
    assert restored.action_head.history_integration == mode
    assert restored.config.ravla_history_config["integration_type"] == "context"
    torch.testing.assert_close(restored.action_head.get_action(*sample()).action_pred, first, atol=0, rtol=0)
    with pytest.raises(ValueError, match="integration differ"):
        RAVLA.from_pretrained(tmp_path, history_integration="modulation" if mode == "concat" else "concat")


def test_new_modulation_weights_reset_without_touching_pretrained_dit():
    module = head()
    old = {n: p.detach().clone() for n, p in module.model.named_parameters() if ".memory_modulation." not in n}
    with torch.no_grad():
        for p in module.memory_encoder.parameters():
            p.fill_(float("nan"))
        for block in module.model.transformer_blocks:
            for p in block.memory_modulation.parameters():
                p.fill_(float("nan"))
    holder = RAVLA.__new__(RAVLA)
    torch.nn.Module.__init__(holder)
    holder.action_head = module
    holder.init_new_weights()
    assert all(torch.isfinite(p).all() for p in module.parameters())
    for n, p in module.model.named_parameters():
        if n in old:
            torch.testing.assert_close(p, old[n], atol=0, rtol=0)


def test_policy_mode_is_separate_from_retriever_geometry_and_requires_history():
    config = config_for_modulation()
    before = copy.deepcopy(config)
    spec = policy_history_spec(config, "modulation", inner_dim=8)
    assert config == before and spec["config"] == before
    assert spec["fusion_config"]["integration_type"] == "modulation"
    with pytest.raises(ValueError, match="requires a history"):
        policy_history_spec(None, "modulation")


@pytest.mark.parametrize("mode,version", [("modulation", 3), ("staged", 4)])
def test_fusion_recipe_keeps_bank_history_and_binds_resume_mode(inputs, mode, version):
    config, manifest, direct = recipes.history_policy_inputs(inputs)
    # Fixture base has no action head; add the same N1.5 DiT width as the real recipe.
    base = json.loads((config.base_model / "config.json").read_text())
    base["action_head_cfg"] = {
        "diffusion_model_cfg": {
            "num_attention_heads": 32,
            "attention_head_dim": 48,
            "num_layers": 16,
            "interleave_self_attention": True,
        }
    }
    (config.base_model / "config.json").write_text(json.dumps(base))
    config = replace(config, history_integration=mode)
    plan = policy_training_plan(config)
    assert plan["protocol"]["version"] == version
    spec = plan["protocol"]["history_policy"]
    assert spec["mode"] == {"modulation": "framesamp_modulation_v1", "staged": "framesamp_context_staged_v1"}[mode]
    assert spec["config"] == manifest["history"]["config"]
    assert plan["command"][plan["command"].index("--history-integration") + 1] == mode
    direct.history_integration = mode
    assert resolve_training_history(direct, manifest) == manifest["history"]
    checkpoint = config.output_dir / "checkpoint-1"
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text(json.dumps({"ravla_history_integration": mode}))
    (checkpoint / "model.safetensors").write_bytes(b"weights")
    (checkpoint / "training_state.pt").write_bytes(b"state")
    (checkpoint / "trainer_state.json").write_text("{}")
    (config.output_dir / "policy_protocol.json").write_text(json.dumps(plan["protocol"]))
    resumed = replace(config, resume_from_checkpoint=checkpoint, history_integration=None)
    assert policy_training_plan(resumed)["protocol"] == plan["protocol"]
    with pytest.raises(ValueError, match="protocol changed"):
        policy_training_plan(replace(resumed, history_integration="concat"))


@pytest.mark.parametrize("mode", ["modulation", "staged"])
def test_serving_binds_fusion_mode_and_keeps_cache_spec_unchanged(tmp_path, mode):
    from gr00t.data.memory_cache import file_sha256
    from gr00t.rag.history import history_rpc_contract

    root, checkpoint, cache = tmp_path / "retriever", tmp_path / "policy/checkpoint-1", tmp_path / "cache"
    for folder in (root, checkpoint, cache):
        folder.mkdir(parents=True)
    cfg = config_for_modulation()
    fusion = policy_history_spec(cfg, mode)
    (cache / "manifest.json").write_text(
        json.dumps(
            {"status": "complete", "encoder": {"weights": "frozen"}, "feature_spec": {"storage_dtype": "float16"}}
        )
    )
    trained = {
        "mode": "framesamp_concat_v1",
        "config": cfg,
        "encoder": {"weights": "frozen"},
        "caches": [{"path": str(cache), "manifest_sha256": file_sha256(cache / "manifest.json")}],
    }
    (root / "config.json").write_text(json.dumps({"history_config": cfg}))
    saved = {
        "ravla_history_config": cfg,
        "ravla_history_integration": mode,
    }
    if mode == "modulation":
        saved["ravla_history_fusion_config"] = fusion["fusion_config"]
    (checkpoint / "config.json").write_text(json.dumps(saved))
    for folder in (root, checkpoint.parent):
        (folder / "history_training.json").write_text(json.dumps(trained))
    (checkpoint.parent / "policy_protocol.json").write_text(json.dumps({"history_policy": fusion}))
    bank = root / "support.pt"
    bank.with_suffix(".json").write_text(json.dumps({"history": trained}))
    actual = serving_history_spec(checkpoint, root, bank)
    assert actual["config"] == cfg and actual["config"]["integration_type"] == "context"
    assert history_rpc_contract(actual)["policy_history"] == fusion
    saved["ravla_history_integration"] = "concat"
    (checkpoint / "config.json").write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="configurations differ"):
        serving_history_spec(checkpoint, root, bank)


def test_optimizer_resume_binds_mode_and_accepts_legacy_concat(tmp_path):
    import importlib
    from gr00t.rag.policy_checkpoint import read_resume_state

    trainer = importlib.import_module("scripts.rag.3_train_ravla")
    checkpoint = tmp_path / "checkpoint-1"
    checkpoint.mkdir()
    for name in ("config.json", "trainer_state.json"):
        (checkpoint / name).write_text("{}")
    (checkpoint / "model.safetensors").write_bytes(b"fixture weights")
    cfg = trainer.ArgsConfig(max_steps=3, resume_from_checkpoint=str(checkpoint))
    state = {"version": 1, "config": asdict(cfg), "total_steps": 3, "global_step": 1}
    state["config"].pop("history_integration")
    torch.save(state, checkpoint / "training_state.pt")
    assert read_resume_state(cfg)["global_step"] == 1
    cfg.history_integration = "modulation"
    with pytest.raises(ValueError, match="history_integration"):
        read_resume_state(cfg)
    state["config"]["history_integration"] = "modulation"
    torch.save(state, checkpoint / "training_state.pt")
    assert read_resume_state(cfg)["global_step"] == 1
    cfg.history_integration = "concat"
    with pytest.raises(ValueError, match="history_integration"):
        read_resume_state(cfg)
