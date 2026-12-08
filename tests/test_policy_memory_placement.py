"""Policy memory saves image VRAM without changing retrieval or gradients."""

import copy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import tree
from transformers.feature_extraction_utils import BatchFeature

from gr00t.rag.memory import load_policy_memory
from gr00t.rag.ravla import RAVLA
from gr00t.rag.retriever import retrieve_from_memory
from test_ravla_flow_init import batch, head
import test_libero_mem_policy_training as training_tests
from examples.Libero_Mem.policy_training import policy_training_plan

inputs = training_tests.inputs
config = training_tests.config
training_template = training_tests.training_template
canonical_template = training_tests.canonical_template


def memory():
    rng = torch.Generator().manual_seed(37)
    return {
        task: {
            "keys": torch.eye(3),
            "pixel_values": torch.randn(3, 2, 3, 2, 2, generator=rng),
            "action": torch.randn(3, 4, 3, generator=rng, dtype=torch.float64),
            "backbone_features": torch.randn(3, 3, 8, generator=rng),
            "backbone_attention_mask": torch.ones(3, 3, dtype=torch.bool),
            "episode_ids": torch.arange(3),
        }
        for task in ("first", "second")
    }


@pytest.mark.parametrize("zip_format", [True, False])
@pytest.mark.parametrize("offload_features", [False, True])
def test_loader_keeps_images_cpu_and_preserves_files_and_values(tmp_path, zip_format, offload_features):
    path = tmp_path / "memory.pt"
    source = memory()
    torch.save(source, path, _use_new_zipfile_serialization=zip_format)
    before = path.read_bytes()
    loaded = load_policy_memory(path, "cpu", offload_features=offload_features)
    moved = load_policy_memory(path, "meta", offload_features=offload_features)
    cpu_fields = {"pixel_values"}
    if offload_features:
        cpu_fields.update(("backbone_features", "backbone_attention_mask"))
    for task, bank in source.items():
        for name, value in bank.items():
            torch.testing.assert_close(loaded[task][name], value, rtol=0, atol=0)
            assert moved[task][name].device.type == ("cpu" if name in cpu_fields else "meta")
            assert moved[task][name].dtype == value.dtype
    assert path.read_bytes() == before


@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("similarities", [False, True])
def test_omitting_pixels_preserves_task_selection_scores_and_context(k, similarities):
    bank = memory()
    queries = torch.tensor([[0.1, 0.9, 0.3], [0.8, 0.2, 0.5], [0.2, 0.1, 0.7]])
    args = (bank, k, ["second", "first", "second"], queries)
    original = retrieve_from_memory(*args, return_similarities=similarities)
    optimized = retrieve_from_memory(*args, return_similarities=similarities, return_pixels=False)
    if similarities:
        original, scores = original
        optimized, optimized_scores = optimized
        torch.testing.assert_close(optimized_scores, scores, rtol=0, atol=0)
    assert optimized[0][1] is None and original[0][1].shape[0] == len(queries) * k * 2
    for first, second in (
        (original[0][0], optimized[0][0]),
        (original[0][2], optimized[0][2]),
        *zip(original[1], optimized[1]),
    ):
        torch.testing.assert_close(first, second, rtol=0, atol=0)


class UnreadablePixels:
    def __getitem__(self, index):
        raise AssertionError("Policy must not read source pixels")


@pytest.mark.parametrize("guided", [False, True])
def test_policy_augmentation_never_gathers_pixels(guided):
    bank = memory()
    for values in bank.values():
        values["pixel_values"] = UnreadablePixels()
    policy = SimpleNamespace(
        memory=bank,
        k=1,
        retriever=[lambda model, inputs: torch.eye(3)[:2]],
        action_head=SimpleNamespace(prior_guidance=object() if guided else None),
    )
    inputs = RAVLA.augment_inputs(policy, {"tasks": ["first", "second"]})
    assert inputs["ret_actions"].shape == (2, 4, 3)
    assert inputs["ret_backbone_output"].backbone_features.shape == (2, 3, 8)
    assert ("retrieval_similarity" in inputs) == guided


@pytest.mark.parametrize("mode", ["retrieved", "gaussian"])
@pytest.mark.parametrize("history", ["none", "concat", "modulation"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_policy_losses_actions_and_gradients_match_image_gathering(mode, history, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA parity is exercised separately in the GPU smoke")
    bank = memory()
    original_bank = {task: {k: v.to(device) for k, v in values.items()} for task, values in bank.items()}
    offloaded_bank = {
        task: {
            k: (v if k in ("pixel_values", "backbone_features", "backbone_attention_mask") else v.to(device))
            for k, v in values.items()
        }
        for task, values in bank.items()
    }
    tasks, queries = ["first", "second"], torch.eye(3)[:2]
    module = head(mode, history).to(device)
    context, inputs = batch(history)
    outputs, gradients = [], []
    for return_pixels in (True, False):
        (_, _, actions), (features, masks) = retrieve_from_memory(
            original_bank if return_pixels else offloaded_bank,
            1,
            tasks,
            queries.to(device),
            return_pixels=return_pixels,
        )
        data = copy.deepcopy(inputs)
        data["ret_actions"] = actions.float()
        data["ret_backbone_output"] = BatchFeature(
            {"backbone_features": features, "backbone_attention_mask": masks}
        )
        # Same transfer/cast boundary as GR00T.prepare_input, after retrieval.
        data = tree.map_structure(lambda v: v.to(device) if isinstance(v, torch.Tensor) else v, data)
        prepared_context = tree.map_structure(
            lambda v: v.to(device) if isinstance(v, torch.Tensor) else v, copy.deepcopy(context)
        )
        torch.manual_seed(91)
        losses = module(copy.deepcopy(prepared_context), copy.deepcopy(data))
        losses.loss.backward()
        gradients.append(
            {name: value.grad.clone() for name, value in module.named_parameters() if value.grad is not None}
        )
        module.zero_grad(set_to_none=True)
        torch.manual_seed(91)
        prediction = module.get_action(copy.deepcopy(prepared_context), data).action_pred
        outputs.append((losses, prediction))
    for name in ("loss", "mse_loss", "margin_loss"):
        torch.testing.assert_close(outputs[0][0][name], outputs[1][0][name], rtol=0, atol=0)
    torch.testing.assert_close(outputs[0][1], outputs[1][1], rtol=0, atol=0)
    assert gradients[0].keys() == gradients[1].keys()
    for name in gradients[0]:
        torch.testing.assert_close(gradients[0][name], gradients[1][name], rtol=0, atol=0)


def test_feature_offload_is_a_placement_option_not_a_new_training_protocol(inputs):
    config, _ = training_tests.policy_inputs(inputs, "A")
    original = policy_training_plan(config)
    offloaded = policy_training_plan(replace(config, offload_bank_features=True))
    assert original["protocol"] == offloaded["protocol"]
    assert "--offload-bank-features" not in original["command"]
    assert offloaded["command"].count("--offload-bank-features") == 1
