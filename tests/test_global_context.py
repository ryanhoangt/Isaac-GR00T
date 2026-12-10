"""Behavioral checks for full-demo compression, masking and trainable gradients."""

import io

import pytest
import torch

from gr00t.rag.global_context import GlobalTaskPerceiver, collate_global_demonstrations


def perceiver():
    torch.manual_seed(42)
    return GlobalTaskPerceiver(input_dim=6, dim=32, num_latents=4, depth=2, heads=4)


def demos():
    generator = torch.Generator().manual_seed(17)
    return [
        {"features": torch.randn(3, 2, 6, generator=generator), "frame_progress": torch.tensor([0.0, 0.2, 1.0])},
        {"features": torch.randn(1, 2, 6, generator=generator), "frame_progress": torch.tensor([0.0])},
    ]


def test_one_token_set_per_demo_and_independent_batch_results():
    model = perceiver().eval()
    records = demos()
    batch = collate_global_demonstrations(records)
    assert batch["features"].shape == (2, 3, 2, 6)
    assert batch["frame_mask"].tolist() == [[True, True, True], [True, False, False]]
    assert batch["frame_progress"][0].tolist() == pytest.approx([0, 0.2, 1])
    result = model(**batch)
    assert result.shape == (2, 4, 32)  # Not [batch, time, latents, dim].
    for i, record in enumerate(records):
        individual = model(**collate_global_demonstrations([record]))
        torch.testing.assert_close(result[i], individual[0], atol=1e-6, rtol=1e-5)


def test_padding_nan_values_do_not_affect_outputs_or_gradients():
    model = perceiver()
    batch = collate_global_demonstrations(demos())
    baseline = model(**batch).detach()
    mask = batch["frame_mask"]
    batch["features"][~mask] = float("nan")
    batch["frame_progress"][~mask] = float("nan")
    batch["features"].requires_grad_()
    result = model(**batch)
    torch.testing.assert_close(result, baseline)
    (result * torch.randn_like(result)).sum().backward()
    assert torch.isfinite(batch["features"].grad).all()
    assert (batch["features"].grad[~mask] == 0).all()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name


def test_time_and_view_associations_matter_and_final_frame_is_used():
    model = perceiver().eval()
    batch = collate_global_demonstrations(demos()[:1])
    original = model(**batch)
    x, p = batch["features"], batch["frame_progress"]
    # Reordering descriptors together with their time labels preserves meaning.
    torch.testing.assert_close(original, model(x.flip(1), p.flip(1)), atol=1e-6, rtol=1e-5)
    # Giving the same observations different time/view labels changes meaning.
    assert not torch.allclose(original, model(x.flip(1), p), atol=1e-6, rtol=1e-6)
    assert not torch.allclose(original, model(x.flip(2), p), atol=1e-6, rtol=1e-6)
    changed = x.clone()
    changed[:, -1] += 5
    assert not torch.allclose(original, model(changed, p), atol=1e-6, rtol=1e-6)


def test_temporal_encoding_distinguishes_demo_endpoints_even_in_bf16():
    model = perceiver().to(torch.bfloat16)
    progress = torch.tensor([[0.0, 1.0]])
    encoded = model.temporal_encoding(progress)
    assert encoded.dtype == torch.float32
    assert not torch.allclose(encoded[:, 0], encoded[:, 1])
    batch = collate_global_demonstrations(demos())
    # Step-1 BF16 inputs work both with FP32 modules and fully BF16 modules.
    batch["features"] = batch["features"].to(torch.bfloat16)
    for candidate in (perceiver(), model):
        result = candidate(**batch)
        assert torch.isfinite(result).all()
        (result.float() * torch.randn_like(result.float())).sum().backward()
        for parameter in candidate.parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


def test_state_dict_round_trip_preserves_global_tokens():
    model = perceiver().eval()
    batch = collate_global_demonstrations(demos())
    expected = model(**batch)
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    restored = perceiver().eval()
    restored.load_state_dict(torch.load(buffer, weights_only=True))
    torch.testing.assert_close(restored(**batch), expected, atol=0, rtol=0)


def test_invalid_masks_positions_and_feature_shapes_are_rejected():
    model = perceiver()
    batch = collate_global_demonstrations(demos())
    with pytest.raises(ValueError, match="at least one valid frame"):
        model(**{**batch, "frame_mask": torch.zeros_like(batch["frame_mask"])})
    with pytest.raises(ValueError, match="boolean"):
        model(**{**batch, "frame_mask": batch["frame_mask"].long()})
    for position in [float("nan"), float("inf"), -0.1, 1.1]:
        invalid = batch["frame_progress"].clone()
        invalid[0, 0] = position
        with pytest.raises(ValueError, match="finite and in"):
            model(**{**batch, "frame_progress": invalid})
    with pytest.raises(ValueError, match="Features must have shape"):
        model(batch["features"][:, :, 0], batch["frame_progress"])
    with pytest.raises(ValueError, match="Frame progress must have shape"):
        model(batch["features"], batch["frame_progress"][:, :1])


def test_collation_rejects_empty_or_incompatible_demos():
    with pytest.raises(ValueError, match="At least one"):
        collate_global_demonstrations([])
    with pytest.raises(ValueError, match="Nonempty"):
        collate_global_demonstrations([{"features": torch.empty(0, 2, 6), "frame_progress": torch.empty(0)}])
    records = demos()
    records[1]["features"] = torch.zeros(1, 1, 6)
    with pytest.raises(ValueError, match="camera count"):
        collate_global_demonstrations(records)


@pytest.mark.parametrize("kwargs", [{"dim": 31}, {"dim": 32, "heads": 3}, {"depth": 0}, {"temporal_scale": 0}])
def test_invalid_architecture_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        GlobalTaskPerceiver(**kwargs)
