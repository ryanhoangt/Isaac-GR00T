"""Memory-only modulation math and RA-VLA's independent query-history stream."""

import copy

import pytest
import torch

from gr00t.data.memory_config import load_memory_config
from gr00t.model.action_head.cross_attention_dit import DiT
from gr00t.model.action_head.memory import MemoryFeatureEncoder, MemoryModulation, apply_rope
from gr00t.rag.ravla import RAVLADiT


def memory_config():
    config = copy.deepcopy(load_memory_config())
    config.update(integration_type="modulation", budget=32, memory_token_dim=8)
    config["memory_feature"]["img"]["input_dim"] = 5
    config["memory_feature"]["pos"] = {"input_dim": 12, "hidden_dim": 6}
    config["attention"].update(num_heads=2, head_dim=4)
    return config


def tiny_dit(cls=RAVLADiT, memory=True, interleave=True):
    model = cls(
        num_attention_heads=2,
        attention_head_dim=4,
        output_dim=8,
        num_layers=4,
        cross_attention_dim=8,
        interleave_self_attention=interleave,
        dropout=0,
        final_dropout=False,
        positional_embeddings=None,
        compute_dtype="float32",
        memory_config=memory_config() if memory else None,
    ).eval()
    model.mask_padding = True
    return model


def inputs(cls=RAVLADiT, k=1):
    rng = torch.Generator().manual_seed(42)

    def rand(*shape):
        return torch.randn(*shape, generator=rng)

    values = {
        "hidden_states": rand(2, 5, 8),
        "encoder_hidden_states": rand(2, 3, 8),
        "encoder_attention_mask": torch.tensor([[1, 1, 1], [0, 1, 1]], dtype=torch.bool),
        "timestep": torch.tensor([0, 500]),
        "memory_tokens": rand(2, 32, 8),
        "memory_mask": torch.arange(32)[None].expand(2, -1) < 16,
    }
    if cls is RAVLADiT:
        values.update(
            ret_encoder_hidden_states=rand(2 * k, 4, 8),
            ret_encoder_attention_mask=torch.ones(2 * k, 4, dtype=torch.bool),
            ret_action_features=rand(2 * k, 2, 8),
        )
    return values


def reference_rope(x, positions, base=10000):
    result = torch.empty_like(x)
    half = x.shape[-1] // 2
    for index, position in enumerate(positions):
        for channel in range(half):
            phase = torch.tensor(float(position) / base ** (2 * channel / x.shape[-1]))
            left, right = x[:, index, :, channel], x[:, index, :, channel + half]
            result[:, index, :, channel] = left * phase.cos() - right * phase.sin()
            result[:, index, :, channel + half] = right * phase.cos() + left * phase.sin()
    return result


def test_rope_and_modulation_match_memory_only_reference_math():
    torch.manual_seed(4)
    module = MemoryModulation(8, memory_config())
    x, memory = torch.randn(2, 3, 8), torch.randn(2, 32, 8)
    mask = torch.arange(32)[None].expand(2, -1) < 16

    def rms(x):
        return x / torch.sqrt(x.square().mean(-1, keepdim=True) + 1e-6)

    q = torch.nn.functional.linear(rms(x) * (1 + module.norm_scale), module.q.weight).reshape(2, 3, 2, 4)
    kv = torch.nn.functional.linear(rms(memory) * (1 + module.norm_scale), module.kv.weight).reshape(2, 32, 2, 4)
    torch.testing.assert_close(apply_rope(q, torch.arange(32, 35), 10000), reference_rope(q, range(32, 35)))
    q, k = reference_rope(q, range(32, 35)), reference_rope(kv[:, :, :1], range(32))
    scores = torch.einsum("bthd,bshd->bhts", q, k.expand(-1, -1, 2, -1)) / 2
    probabilities = scores.masked_fill(~mask[:, None, None], float("-inf")).softmax(-1)
    attended = torch.einsum("bhts,bsd->bthd", probabilities, kv[:, :, 1]).reshape(2, 3, 8)
    attended = torch.nn.functional.linear(attended, module.out.weight)
    scale, shift = torch.nn.functional.linear(attended, module.modulation.weight, module.modulation.bias).chunk(
        2, -1
    )
    torch.testing.assert_close(module(x, memory, mask), rms(x) * (1 + scale) + shift, atol=1e-6, rtol=1e-6)


def test_feature_encoder_positions_are_optional():
    config = memory_config()
    config["use_pos_emb"] = False
    module = MemoryFeatureEncoder(config)
    images = torch.randn(2, 32, 5)
    torch.testing.assert_close(module(images, torch.randn(2, 32, 12)), module(images, torch.zeros(2, 32, 12)))
    assert not hasattr(module, "pos_proj")


@pytest.mark.parametrize("interleave", [False, True])
@pytest.mark.parametrize("k", [1, 3])
@pytest.mark.parametrize("ret_random", [False, True])
def test_encoder_and_every_ravla_block_receive_gradients(interleave, k, ret_random):
    torch.manual_seed(9)
    encoder = MemoryFeatureEncoder(memory_config())
    model = tiny_dit(interleave=interleave)
    data = inputs(k=k)
    data["memory_tokens"] = encoder(torch.randn(2, 32, 5), torch.randn(2, 32, 12))
    data["memory_tokens"].retain_grad()
    output = model(**data, ret_random=ret_random)
    assert output.shape == (2, 5, 8) and torch.isfinite(output).all()
    output.square().mean().backward()
    named = list(encoder.named_parameters()) + [
        (n, p) for n, p in model.named_parameters() if ".memory_modulation." in n
    ]
    for name, p in named:
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name
    gradient = data["memory_tokens"].grad
    assert not gradient[~data["memory_mask"]].any() and gradient[data["memory_mask"]].abs().sum() > 0


@pytest.mark.parametrize("cls", [DiT, RAVLADiT])
def test_padding_is_inert_but_valid_history_changes_predictions(cls):
    torch.manual_seed(7)
    model, data = tiny_dit(cls), inputs(cls)
    expected = model(**data)
    padded = copy.deepcopy(data)
    padded["memory_tokens"][~data["memory_mask"]] = float("nan")
    torch.testing.assert_close(model(**padded), expected, atol=0, rtol=0)
    padded["memory_tokens"][~data["memory_mask"]] = float("inf")
    torch.testing.assert_close(model(**padded), expected, atol=0, rtol=0)
    changed = copy.deepcopy(data)
    changed["memory_tokens"][:, :16] *= -3
    assert (model(**changed) - expected).abs().max() > 1e-6


def test_retrieval_replacement_keeps_query_history_and_inputs_fixed():
    model, data = tiny_dit(), inputs(k=3)
    snapshots = {k: v.clone() for k, v in data.items()}
    calls = []
    for block in model.transformer_blocks:
        block.memory_modulation.register_forward_pre_hook(lambda module, args: calls.append((args[1], args[2])))
    normal, states = model(**data, return_all_hidden_states=True)
    replaced = model(**data, ret_random=True)
    assert (normal - replaced).abs().max() > 1e-6 and len(states) == 5
    assert len(calls) == 8
    for memory, mask in calls:
        assert memory is data["memory_tokens"] and mask is data["memory_mask"]
    for name, tensor in data.items():
        torch.testing.assert_close(tensor, snapshots[name], atol=0, rtol=0)


@pytest.mark.parametrize("cls", [DiT, RAVLADiT])
def test_late_enabling_preserves_pretrained_parameters_and_roundtrips(cls, tmp_path):
    model = tiny_dit(cls, memory=False)
    parameters = {n: (p, p.detach().clone()) for n, p in model.named_parameters()}
    assert not any("memory" in n for n in model.state_dict())
    config = memory_config()
    model.enable_memory(config)
    first = model.transformer_blocks[0].memory_modulation
    model.enable_memory(config)
    assert model.transformer_blocks[0].memory_modulation is first
    for name, (original, value) in parameters.items():
        assert dict(model.named_parameters())[name] is original
        torch.testing.assert_close(original, value, atol=0, rtol=0)
    config["budget"] = 64
    assert model.memory_config["budget"] == 32
    with pytest.raises(ValueError, match="different configuration"):
        model.enable_memory(config)
    restored = cls.from_config(model.config).eval()
    restored.mask_padding = True
    restored.load_state_dict(model.state_dict(), strict=True)
    data = inputs(cls)
    torch.testing.assert_close(restored(**data), model(**data), atol=0, rtol=0)
    model.save_pretrained(tmp_path)
    restored = cls.from_pretrained(tmp_path).eval()
    restored.mask_padding = True
    torch.testing.assert_close(restored(**data), model(**data), atol=0, rtol=0)


@pytest.mark.parametrize("cls", [DiT, RAVLADiT])
@pytest.mark.parametrize("bad", ["missing", "mask_missing", "shape", "float_mask", "empty", "nan", "dtype"])
def test_invalid_memory_fails_before_attention(cls, bad):
    model, data = tiny_dit(cls), inputs(cls)
    if bad == "missing":
        data.pop("memory_tokens")
    elif bad == "mask_missing":
        data.pop("memory_mask")
    elif bad == "shape":
        data["memory_tokens"] = data["memory_tokens"][:, :16]
    elif bad == "float_mask":
        data["memory_mask"] = data["memory_mask"].float()
    elif bad == "empty":
        data["memory_mask"] = data["memory_mask"].clone()
        data["memory_mask"][0] = False
    elif bad == "nan":
        data["memory_tokens"][0, 0, 0] = float("nan")
    else:
        data["memory_tokens"] = data["memory_tokens"].double()
    with pytest.raises(ValueError):
        model(**data)


@pytest.mark.parametrize("cls", [DiT, RAVLADiT])
def test_disabled_memory_rejects_accidental_inputs(cls):
    model, data = tiny_dit(cls, memory=False), inputs(cls)
    with pytest.raises(ValueError, match="memory disabled"):
        model(**data)
    data.pop("memory_tokens")
    data.pop("memory_mask")
    assert torch.isfinite(model(**data)).all()


@pytest.mark.parametrize("bad", ["context", "width", "heads", "budget"])
def test_invalid_fusion_config_does_not_mutate_model_or_input_config(bad):
    model = tiny_dit(memory=False)
    config = memory_config()
    if bad == "context":
        config["integration_type"] = "context"
    elif bad == "width":
        config["memory_token_dim"] = 16
        config["attention"]["num_heads"] = 4
    elif bad == "heads":
        config["attention"]["num_heads"] = 3
    else:
        config["budget"] = 0
    before = copy.deepcopy(config)
    with pytest.raises(ValueError):
        model.enable_memory(config)
    assert model.memory_config is None and all(b.memory_modulation is None for b in model.transformer_blocks)
    assert config == before
