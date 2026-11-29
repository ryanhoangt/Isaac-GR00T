"""History conditioning, padding isolation and legacy checkpoint compatibility."""

from types import SimpleNamespace

import pytest
import torch

from gr00t.data.memory_config import load_memory_config
from gr00t.rag.retriever import RetrieverWrapperWithHead, get_config


def model(history=True):
    config = load_memory_config()
    config["budget"] = 32
    config["memory_feature"]["img"]["input_dim"] = 6
    config["memory_feature"]["pos"]["input_dim"] = 12
    args = dict(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        llm_hidden_size=8,
        history_config=config if history else None,
    )
    bert_config = get_config(args)
    bert_config.hidden_dropout_prob = 0
    bert_config.attention_probs_dropout_prob = 0
    return RetrieverWrapperWithHead(bert_config).eval()


def inputs():
    torch.manual_seed(42)
    current = torch.randn(4, 3, 8)
    current_mask = torch.tensor([[False, True, True]] * 4)
    history = {
        "static_image_emb": torch.randn(4, 32, 6),
        "static_pos_emb": torch.randn(4, 32, 12),
        "static_mask": torch.arange(32)[None].expand(4, -1) < 16,
    }
    return current, current_mask, history


def test_padding_has_no_effect_on_embedding_or_valid_gradients():
    retriever = model()
    current, mask, history = inputs()
    expected = retriever.encode_tokens(current, mask, history)
    current[~mask] = float("nan")
    for key in ("static_image_emb", "static_pos_emb"):
        history[key][~history["static_mask"]] = float("nan")
    actual = retriever.encode_tokens(current, mask, history)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    retriever.compute_simclr_loss(actual, 0.1).backward()
    assert all(torch.isfinite(p.grad).all() for p in retriever.parameters() if p.grad is not None)


def test_history_content_and_temporal_positions_both_condition_z():
    retriever = model()
    current, mask, history = inputs()
    original = retriever.encode_tokens(current, mask, history)
    for key in ("static_image_emb", "static_pos_emb"):
        changed = {k: v.clone() for k, v in history.items()}
        changed[key][:, :16] += 2
        assert (retriever.encode_tokens(current, mask, changed) - original).abs().max() > 0.01
    torch.testing.assert_close(original.norm(dim=-1), torch.ones(4))
    retriever.compute_simclr_loss(original, 0.1).backward()
    for module in (
        retriever.linear,
        retriever.history_image_projection,
        retriever.history_position_projection,
        retriever.history_stream_embedding,
    ):
        assert module.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("history_enabled", [False, True])
def test_save_reload_and_old_checkpoint_without_history_config(tmp_path, history_enabled):
    retriever = model(history_enabled)
    current, mask, history = inputs()
    if not history_enabled:
        del retriever.config.history_config  # exactly the original checkpoint schema
        assert not any("history" in name for name in retriever.state_dict())
    history = history if history_enabled else None
    expected = retriever.encode_tokens(current, mask, history)
    retriever.save_pretrained(tmp_path)
    loaded = RetrieverWrapperWithHead.from_pretrained(tmp_path).eval()
    torch.testing.assert_close(loaded.encode_tokens(current, mask, history), expected, rtol=0, atol=0)
    if not history_enabled:
        states = retriever.linear(current)
        ext_mask = retriever.get_extended_attention_mask(mask, mask.shape)
        legacy = retriever.encoder(states, ext_mask)[0]
        legacy[~mask] = 0
        legacy = torch.nn.functional.normalize(legacy.sum(1) / mask.sum(1)[:, None], dim=-1)
        torch.testing.assert_close(expected, legacy, rtol=0, atol=0)


def test_invalid_or_missing_history_fails_before_loading_backbone():
    current, mask, history = inputs()
    retriever = model()
    with pytest.raises(ValueError, match="Missing history"):
        retriever(None, {})
    with pytest.raises(ValueError, match="Current-only"):
        model(False)(None, history)
    with pytest.raises(ValueError, match="history_config"):
        retriever.encode_tokens(current, mask)
    bad = {**history, "static_mask": torch.zeros_like(history["static_mask"])}
    with pytest.raises(ValueError, match="valid history"):
        retriever.encode_tokens(current, mask, bad)
    with pytest.raises(ValueError, match="shapes or dtype"):
        retriever.encode_tokens(current, mask, {**history, "static_mask": history["static_mask"].float()})
    history["static_image_emb"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        retriever.encode_tokens(current, mask, history)


def test_forward_freezes_eagle_and_attaches_each_rows_history():
    retriever = model()
    current, mask, history = inputs()
    embedding = torch.nn.Embedding(10, 8)
    vision = torch.nn.Linear(8, 8)
    ids = torch.tensor([[0, 1, 9]] * 4)
    pixels = torch.randn(4, 8)
    eagle = SimpleNamespace(extract_feature=vision, get_input_embeddings=lambda: embedding, image_token_index=9)
    vla = SimpleNamespace(
        backbone=SimpleNamespace(eagle_model=eagle),
        prepare_input=lambda _: (
            {"eagle_pixel_values": pixels, "eagle_input_ids": ids, "eagle_attention_mask": mask},
            None,
        ),
    )
    with torch.no_grad():
        current = embedding(ids)
        current[:, -1] = vision(pixels)
    expected = retriever.encode_tokens(current, mask, history)
    actual = retriever(vla, history)
    torch.testing.assert_close(actual, expected)
    retriever.compute_simclr_loss(actual, 0.1).backward()
    assert embedding.weight.grad is None and vision.weight.grad is None


def test_ranking_diagnostic_reports_near_tie_changes():
    from scripts.rag.diagnose_history_retriever import ranking_comparison

    first = torch.tensor([[1.0, 1.001], [1.0, 0.0]])
    second = torch.tensor([[1.001, 1.0], [1.0, 0.0]])
    report = ranking_comparison(first, second, torch.eye(2))
    assert report["top1_agreement"] == 0.5
    assert report["z_relative_l2"] < 0.001
    assert report["first_top1_margins"][0] < 0.001


def test_history_cache_count_cannot_silently_drop_auxiliary_datasets():
    from gr00t.rag.history import history_training_spec

    assert history_training_spec(None, "unused", dataset_count=5) is None
    with pytest.raises(ValueError, match="one history cache per dataset"):
        history_training_spec(["unused"], "unused", dataset_count=5)
