"""Sensitivity formula, common noise, source isolation and audit sampling."""

import copy
import pytest
import torch
from transformers.feature_extraction_utils import BatchFeature

from examples.Libero_Mem.context_sensitivity import select_queries, summarize
from gr00t.rag.context_sensitivity import (
    paired_context_predictions,
    random_context_rows,
    relative_contextual_sensitivity,
)
from gr00t.rag.prior_guidance import PriorGuidance, prior_guidance_spec
from test_ravla_flow_init import head, batch


def test_equation_8_is_mean_of_per_chunk_norm_ratios_not_ratio_of_means():
    a = torch.tensor([[[3.0, 4.0]], [[30.0, 40.0]]])
    b = torch.tensor([[[0.0, 0.0]], [[30.0, 40.0]]])
    metric = relative_contextual_sensitivity(a, b)
    assert metric["relative"].tolist() == [1.0, 0.0]
    assert metric["relative"].mean() == 0.5
    assert metric["difference_norm"].mean() / metric["reference_norm"].mean() != 0.5
    zero = relative_contextual_sensitivity(torch.zeros_like(a), b)
    assert zero["denominator_clamped"].all() and torch.isfinite(zero["relative"]).all()


@pytest.mark.parametrize("epsilon", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_metric_settings_rejected(epsilon):
    with pytest.raises(ValueError):
        relative_contextual_sensitivity(torch.ones(1, 2, 3), torch.ones(1, 2, 3), epsilon=epsilon)


def test_random_contexts_are_reproducible_and_respect_scope():
    memory = {name: {"keys": torch.ones(5, 2)} for name in ("a", "b", "c")}
    for scope in ("same_task", "other_task"):
        first = random_context_rows(memory, "a", [0, 1], scope=scope, seed=23)
        assert first == random_context_rows(memory, "a", [0, 1], scope=scope, seed=23)
        task, indices = first
        assert len(set(indices)) == 2
        if scope == "same_task":
            assert task == "a" and not set(indices) & {0, 1}
        else:
            assert task in ("b", "c")
    with pytest.raises(ValueError):
        random_context_rows({"a": memory["a"]}, "a", [0], scope="other_task", seed=0)


class SourceOnlyHead(torch.nn.Module):
    def __init__(self, mode, guidance=False):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.flow_init = mode
        self.prior_guidance = (
            PriorGuidance(prior_guidance_spec("raw_sim", flow_init="gaussian")) if guidance else None
        )
        self.eval()

    def initial_flow_state(self, actions, batch_size):
        return torch.randn_like(actions) if self.flow_init == "gaussian" else actions.clone()

    def get_action(self, backbone, inputs):
        actions = inputs.pop("ret_actions")
        source = self.initial_flow_state(actions, len(actions))
        if self.prior_guidance:
            source, _ = self.prior_guidance.initialize(source, actions, inputs["retrieval_similarity"])
        # Deliberately ignore attention context: total retrieved-init/guidance
        # sensitivity can be large even with zero actual attention dependence.
        return BatchFeature({"action_pred": source})


@pytest.mark.parametrize("mode,guidance", [("gaussian", False), ("retrieved", False), ("gaussian", True)])
def test_source_control_separates_mechanical_prior_from_context_and_preserves_rng(mode, guidance):
    module = SourceOnlyHead(mode, guidance)
    relevant = {"ret_actions": torch.ones(1, 4, 3), "retrieval_similarity": torch.tensor([0.9])}
    other = {"ret_actions": torch.full((1, 4, 3), 3.0), "retrieval_similarity": torch.tensor([0.7])}
    before = torch.get_rng_state().clone()
    results = paired_context_predictions(module, BatchFeature({}), BatchFeature({}), relevant, other, seed=37)
    assert torch.equal(torch.get_rng_state(), before)
    assert torch.equal(results["reference"], results["fixed_source_alternative"])
    total = relative_contextual_sensitivity(results["reference"], results["alternative"])["relative"].item()
    assert (total == 0) if mode == "gaussian" and not guidance else total > 0
    assert "initial_flow_state" not in module.__dict__
    assert "ret_actions" in relevant
    if guidance:
        assert "initialize" not in module.prior_guidance.__dict__


@pytest.mark.parametrize("mode", ["retrieved", "gaussian"])
@pytest.mark.parametrize("history", ["none", "concat", "modulation"])
@pytest.mark.parametrize("guided", [False, True])
def test_real_head_same_context_is_zero_and_different_context_changes_attention(mode, history, guided):
    if guided and mode != "gaussian":
        pytest.skip("Guidance requires Gaussian training")
    module = head(mode, history).eval()
    if guided:
        module.prior_guidance = PriorGuidance(prior_guidance_spec("fixed", flow_init="gaussian"))
    backbone, inputs = batch(history)
    relevant = {key: inputs.pop(key) for key in ("ret_actions", "ret_backbone_output")}
    relevant["retrieval_similarity"] = torch.tensor([0.9, 0.9])
    before = {k: v.clone() for k, v in module.state_dict().items()}
    same = paired_context_predictions(module, backbone, inputs, relevant, relevant, seed=91)
    torch.testing.assert_close(same["reference"], same["alternative"], rtol=0, atol=0)
    torch.testing.assert_close(same["reference"], same["fixed_source_alternative"], rtol=0, atol=0)
    other = copy.deepcopy(relevant)
    other["ret_actions"] += 3
    changed = paired_context_predictions(module, backbone, inputs, relevant, other, seed=91)
    assert (changed["reference"] - changed["fixed_source_alternative"]).abs().max() > 0
    assert "ret_actions" not in inputs and "ret_backbone_output" in relevant
    for key, value in module.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)


def test_query_cohort_has_1000_unique_complete_chunks_and_balanced_smoke():
    plan = {"horizon": 16, "tasks": [], "episodes": {}}
    for t in range(5):
        ids = list(range(t * 5, t * 5 + 5))
        plan["tasks"].append({"task_number": t, "instruction": str(t), "query_episodes": ids})
        plan["episodes"].update({str(e): {"progress": [0] * 100} for e in ids})
    rows = select_queries(plan)
    assert len(rows) == len({(q["episode_index"], q["frame_index"]) for q in rows}) == 1000
    assert all(0 <= q["frame_index"] <= 84 for q in rows)
    smoke = select_queries(plan, max_queries=15)
    assert all(sum(q["task_number"] == t for q in smoke) == 3 for t in range(5))


def test_summary_averages_query_ratios_and_counts_tasks_and_clamped_denominators():
    rows = [
        {
            "task_number": task,
            "metrics": {
                "test": {
                    "relative": value,
                    "difference_norm": value,
                    "reference_norm": 1.0,
                    "denominator_clamped": False,
                }
            },
        }
        for task, value in [(2, 0.0), (2, 1.0), (4, 3.0)]
    ]
    result = summarize(rows, expected=3)
    assert result["status"] == "completed" and result["metrics"]["test"]["mean"] == pytest.approx(4 / 3)
    assert result["metrics"]["test"]["per_task"]["2"]["mean"] == 0.5
