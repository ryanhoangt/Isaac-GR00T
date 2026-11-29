"""Frozen visual preprocessing, pooling and selective checkpoint loading."""

import copy
import numpy as np
import pytest
import torch
from torch import nn
from gr00t.data.memory_config import load_memory_config
from gr00t.data.visual_features import (
    FrozenMemoryVisionEncoder,
    load_frozen_eagle_vision,
    preprocess_memory_images,
    pool_visual_tokens,
    vision_weights_sha256,
)


def config():
    value = load_memory_config()
    value["memory_feature"]["img"]["input_dim"] = 4
    return value


def test_preprocessing_rgb_normalization_aspect_and_padding():
    images = np.zeros((2, 112, 224, 3), np.uint8)
    images[0, :, :, 0] = 255
    pixels = preprocess_memory_images(images)
    assert pixels.shape == (2, 3, 224, 224) and pixels.dtype == torch.float32
    assert (pixels[:, :, :56] == -1).all() and (pixels[:, :, 168:] == -1).all()
    assert (pixels[0, 0, 56:168] == 1).all()
    assert (pixels[0, 1:] == -1).all()
    assert (pixels[1] == -1).all()
    with pytest.raises(ValueError, match="uint8"):
        preprocess_memory_images(images.astype(np.float32))


@pytest.mark.parametrize("method", ["mean", "max"])
def test_pooling_matches_nonoverlapping_spatial_cells(method):
    tokens = torch.arange(16 * 16 * 2).reshape(1, 256, 2).float()
    pooled = pool_visual_tokens(tokens, method)
    grid = tokens.numpy().reshape(16, 16, 2)
    expected = []
    for row in range(4):
        for col in range(4):
            cell = grid[row * 4 : (row + 1) * 4, col * 4 : (col + 1) * 4]
            expected.append(cell.mean((0, 1)) if method == "mean" else cell.max((0, 1)))
    np.testing.assert_array_equal(pooled.numpy()[0], expected)


def tiny_eagle():
    from transformers.models.siglip.modeling_siglip import SiglipVisionModel

    from gr00t.model.backbone.eagle2_hg_model.configuration_eagle2_5_vl import Eagle2_5_VLConfig
    from gr00t.model.backbone.eagle2_hg_model.modeling_eagle2_5_vl import Eagle2_5_VLForConditionalGeneration

    config = Eagle2_5_VLConfig(
        vision_config={
            "model_type": "siglip_vision_model",
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "image_size": 224,
            "patch_size": 14,
        },
        text_config={
            "architectures": ["Qwen3ForCausalLM"],
            "hidden_size": 4,
            "num_attention_heads": 1,
            "num_hidden_layers": 1,
            "num_key_value_heads": 1,
        },
        use_pixel_shuffle=False,
        mlp_connector_layers=1,
        force_image_size=224,
        select_layer=-1,
        _attn_implementation="sdpa",
    )
    config.vision_config._attn_implementation = "sdpa"
    return (
        Eagle2_5_VLForConditionalGeneration(
            config, vision_model=SiglipVisionModel(config.vision_config), language_model=nn.Identity()
        )
        .eval()
        .requires_grad_(False)
    )


def test_selective_loader_uses_existing_eagle_path_and_materializes_buffers(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    eagle = tiny_eagle()
    (tmp_path / "config.json").write_text('{"model_type":"gr00t_n1_5"}')
    state = {"backbone.eagle_model." + key: value for key, value in eagle.state_dict().items()}
    # A language tensor is present in the checkpoint but must not be loaded.
    state["backbone.eagle_model.language_model.unused"] = torch.ones(1)
    save_file(state, tmp_path / "model.safetensors")
    model_config = copy.deepcopy(eagle.config)
    monkeypatch.setattr(
        "gr00t.model.backbone.eagle2_hg_model.configuration_eagle2_5_vl.Eagle2_5_VLConfig",
        lambda **kwargs: copy.deepcopy(model_config),
    )
    loaded = load_frozen_eagle_vision(tmp_path, "sdpa")
    assert not any(buffer.is_meta for buffer in loaded.buffers())
    assert not any(parameter.requires_grad for parameter in loaded.parameters())
    assert vision_weights_sha256(loaded) == vision_weights_sha256(eagle)
    images = np.full((2, 32, 32, 3), 83, np.uint8)
    original = FrozenMemoryVisionEncoder(eagle, config(), device="cpu", compute_dtype="float32")
    restored = FrozenMemoryVisionEncoder(loaded, config(), device="cpu", compute_dtype="float32")
    np.testing.assert_array_equal(original.encode(images), restored.encode(images))
    assert original.signature == restored.signature
    state.pop(next(key for key in state if "vision_model" in key))
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(RuntimeError, match="Missing key"):
        load_frozen_eagle_vision(tmp_path, "sdpa")


def test_live_encoder_rejects_trainable_vision_and_fingerprint_changes():
    eagle = tiny_eagle()
    before = vision_weights_sha256(eagle)
    with torch.no_grad():
        eagle.mlp1[0].bias.add_(1)
    assert vision_weights_sha256(eagle) != before
    eagle.vision_model.requires_grad_(True)
    with pytest.raises(ValueError, match="frozen"):
        FrozenMemoryVisionEncoder(eagle, config(), device="cpu", compute_dtype="float32")
