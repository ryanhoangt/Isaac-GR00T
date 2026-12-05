"""Prior-guided flow integration, score gating, legacy parity and mode provenance."""

import copy
from collections.abc import Mapping
import json
from pathlib import Path

import pytest
import torch

from gr00t.rag.prior_guidance import PriorGuidance, prior_guidance_spec
from gr00t.rag.retriever import retrieve_from_memory
from gr00t.rag.ravla import RAVLA
from test_ravla_flow_init import head, batch
import test_libero_mem_ravla as protocols

training_template = protocols.training_template
canonical_template = protocols.canonical_template
config = protocols.config
inputs = protocols.inputs


def cast(value, dtype):
    if torch.is_tensor(value):
        return value.to(dtype) if value.is_floating_point() else value
    if isinstance(value, Mapping):
        return type(value)({k: cast(v, dtype) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return type(value)(cast(v, dtype) for v in value)
    return value


@pytest.mark.parametrize("mode", ["fixed", "raw_sim"])
def test_guided_sampler_uses_correct_start_times_and_remaining_interval(monkeypatch, mode):
    module = head("gaussian")
    module.num_inference_timesteps = 4
    module.prior_guidance = PriorGuidance(prior_guidance_spec(mode))
    context, values = batch()
    values["retrieval_similarity"] = torch.tensor([0.0, 0.8])
    prior = values.ret_actions.clone()
    monkeypatch.setattr(
        module.action_decoder, "forward", lambda hidden, ids: hidden.new_full((len(ids), hidden.shape[1], 3), 2.0)
    )
    timesteps = []
    module.action_encoder.register_forward_pre_hook(lambda m, args: timesteps.append(args[1].clone()))
    torch.manual_seed(123)
    noise = torch.randn(2, 4, 3)
    torch.manual_seed(123)
    actual = module.get_action(context, values).action_pred
    start = torch.tensor([0.5, 0.5]) if mode == "fixed" else torch.tensor([0.0, 0.4])
    weight = start[:, None, None]
    expected = (1 - weight) * noise + weight * prior + (1 - weight) * 2
    torch.testing.assert_close(actual, expected)
    assert len(timesteps) == 4
    for step, observed in enumerate(timesteps):
        expected_time = ((start + (1 - start) * step / 4) * module.num_timestep_buckets).long()
        assert torch.equal(observed, expected_time)
    status = module.prior_guidance.status()
    assert status["requests"] == 1 and status["samples"] == 2
    assert status["start_time"]["mean"] == pytest.approx(float(start.mean()))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("steps", [3, 4])
@pytest.mark.parametrize("mode", ["fixed", "raw_sim"])
def test_zero_strength_is_bitwise_baseline_and_weights_remain_frozen(dtype, steps, mode):
    module = head("gaussian").to(dtype)
    module.num_inference_timesteps = steps
    before = copy.deepcopy(module.state_dict())
    torch.manual_seed(16)
    baseline = module.get_action(*cast(batch(), dtype)).action_pred
    module.prior_guidance = PriorGuidance(prior_guidance_spec(mode, prior_strength=0))
    context, values = cast(batch(), dtype)
    values["retrieval_similarity"] = torch.tensor([0.2, 0.9])
    torch.manual_seed(16)
    guided = module.get_action(context, values).action_pred
    torch.testing.assert_close(guided, baseline, rtol=0, atol=0)
    assert guided.dtype == dtype
    assert not guided.requires_grad
    for key, value in module.state_dict().items():
        assert torch.equal(value, before[key]), key


def test_raw_score_gate_clips_and_optional_remapping_is_explicit():
    noise = torch.zeros(4, 2, 1)
    prior = torch.ones_like(noise)
    module = PriorGuidance(prior_guidance_spec("raw_sim", prior_sim_low=0.8, prior_sim_high=1.0))
    actual, start = module.initialize(noise, prior, torch.tensor([-0.2, 0.8, 0.9, 1.0]))
    torch.testing.assert_close(start, torch.tensor([0.0, 0.0, 0.25, 0.5]))
    torch.testing.assert_close(actual[:, 0, 0], start)
    with pytest.raises(ValueError, match="finite"):
        module.initialize(noise, prior, torch.tensor([float("nan"), 0, 0, 0]))


@pytest.mark.parametrize("history", ["concat", "modulation"])
def test_guidance_preserves_history_inference(history):
    module = head("gaussian", history)
    module.prior_guidance = PriorGuidance(prior_guidance_spec("raw_sim"))
    context, values = batch(history)
    values["retrieval_similarity"] = torch.tensor([0.5, 0.8])
    assert torch.isfinite(module.get_action(context, values).action_pred).all()
    with pytest.raises(ValueError, match="inference-only"):
        module(*batch(history))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"prior_guidance": "bad"},
        {"prior_strength": -1},
        {"prior_strength": 1},
        {"prior_strength": float("nan")},
        {"prior_sim_low": 1},
        {"prior_sim_high": float("inf")},
        {"prior_guidance": "fixed", "flow_init": "retrieved"},
    ],
)
def test_bad_guidance_is_rejected(kwargs):
    with pytest.raises(ValueError):
        prior_guidance_spec(**kwargs)


def test_optional_cosine_scores_preserve_candidate_ranking():
    keys = torch.tensor([[1.0, 0.0], [0.707, 0.707], [0.0, 1.0]], dtype=torch.bfloat16)
    memory = {
        "task": {
            "keys": keys,
            "action": torch.arange(3.0).view(3, 1, 1).expand(3, 4, 3),
            "pixel_values": torch.zeros(3, 2, 3, 1, 1),
            "backbone_features": torch.zeros(3, 2, 8),
            "backbone_attention_mask": torch.ones(3, 2, dtype=torch.bool),
        }
    }
    query = torch.tensor([[1.0, 0.2]], dtype=torch.bfloat16)
    baseline = retrieve_from_memory(memory, 1, ["task"], query)
    result, similarities = retrieve_from_memory(memory, 1, ["task"], query, return_similarities=True)
    for first, second in zip(baseline, result):
        for a, b in zip(first, second):
            assert torch.equal(a, b)
    assert similarities.dtype == torch.float32 and similarities.shape == (1, 1)
    assert 0.97 < similarities.item() < 0.99  # A top-1 cosine score, not a one-item softmax.


def test_preparing_bf16_policy_inputs_preserves_fp32_similarity(monkeypatch):
    from gr00t.model.gr00t_n1 import GR00T_N1_5

    scores = torch.tensor([0.9905, 0.9910])
    assert scores.to(torch.bfloat16)[0] == scores.to(torch.bfloat16)[1]
    model = RAVLA.__new__(RAVLA)
    torch.nn.Module.__init__(model)
    model.action_head = torch.nn.Linear(1, 1).bfloat16()
    monkeypatch.setattr(
        GR00T_N1_5, "prepare_input", lambda self, inputs: ({}, {"retrieval_similarity": scores.bfloat16()})
    )
    _, prepared = model.prepare_input({"retrieval_similarity": scores})
    assert prepared["retrieval_similarity"].dtype == torch.float32
    assert torch.equal(prepared["retrieval_similarity"], scores)


@pytest.mark.parametrize("mode", ["fixed", "raw_sim"])
def test_guidance_contract_binds_mode_and_strength_and_leaves_legacy_stable(inputs, mode):
    cfg, _, _ = protocols.support_inputs(inputs, "A")
    from examples.Libero_Mem.ravla_protocol import support_contract

    args = (cfg.checkpoint_path, cfg.retriever_path, cfg.memory_path, cfg.libero_mem_fold, cfg.source_audit)
    opts = {"support_demos_per_task": 2}
    legacy = support_contract(*args, **opts)
    assert support_contract(*args, **opts, prior_guidance="none") == legacy
    with pytest.raises(ValueError, match="Gaussian"):
        support_contract(*args, **opts, prior_guidance=mode)
    path = Path(cfg.checkpoint_path) / "config.json"
    saved = json.loads(path.read_text())
    saved["ravla_flow_init"] = "gaussian"
    path.write_text(json.dumps(saved))
    path = path.parent.parent / "policy_protocol.json"
    saved = json.loads(path.read_text())
    saved["flow_init"] = "gaussian"
    path.write_text(json.dumps(saved))
    base = support_contract(*args, **opts)
    guided = support_contract(*args, **opts, prior_guidance=mode)
    assert guided["fingerprint"] != base["fingerprint"]
    assert guided["prior_guidance"]["mode"] == mode
    assert (
        support_contract(*args, **opts, prior_guidance=mode, prior_strength=0.3)["fingerprint"]
        != guided["fingerprint"]
    )
