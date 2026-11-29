"""Offline/online FrameSamp parity and reset/atomic-prefix behavior."""

import copy
import numpy as np
import pytest

from gr00t.data.memory_config import OnlineFrameMemory, load_memory_config, prepare_frame_sampling


def small_config():
    config = load_memory_config()
    config["budget"] = 64
    config["memory_feature"]["img"]["input_dim"] = 2
    config["memory_feature"]["pos"]["input_dim"] = 12
    return config


class Encoder:
    def __init__(self):
        self.calls = 0
        self.fail_on = None

    def encode(self, frames):
        self.calls += 1
        if self.calls == self.fail_on:
            raise RuntimeError("encoder interrupted")
        values = np.asarray(frames, np.float32).reshape(-1, 1, 1) + 0.1234
        return np.broadcast_to(values, (len(frames), 16, 2)).copy()


def test_online_prefix_matches_offline_storage_quantization_and_timestamps():
    encoder = Encoder()
    config = small_config()
    memory = OnlineFrameMemory(encoder, config, "float16", batch_size=2, max_frames=128)
    frames = np.arange(101)
    full = encoder.encode(frames).astype(np.float16)
    for begin, end in ((0, 1), (1, 3), (3, 32), (32, 101)):
        memory.append(frames[begin:end])
        actual = memory.prepare()
        expected = prepare_frame_sampling(full, end - 1, config)
        for name in actual:
            np.testing.assert_array_equal(actual[name], expected[name])
    assert memory.length == 101
    np.testing.assert_allclose(memory.prepare()["static_pos_emb"][::16, 0], np.sin([0, 33, 66, 100]), atol=1e-7)
    memory.reset()
    with pytest.raises(ValueError, match="No observed"):
        memory.prepare()
    memory.append(np.array([7]))
    assert memory.length == 1 and memory.prepare()["static_mask"].sum() == 16
    np.testing.assert_array_equal(memory.prepare()["static_image_emb"][:16], full[7])


def test_failed_online_append_and_capacity_do_not_publish_partial_prefix():
    encoder = Encoder()
    memory = OnlineFrameMemory(encoder, small_config(), "float16", batch_size=2, max_frames=5)
    memory.append(np.array([0]))
    before = memory.prepare()
    encoder.fail_on = encoder.calls + 2
    with pytest.raises(RuntimeError, match="interrupted"):
        memory.append(np.arange(1, 5))
    assert memory.length == 1
    for name in before:
        np.testing.assert_array_equal(memory.prepare()[name], before[name])
    encoder.fail_on = None
    memory.append(np.arange(1, 5))
    calls = encoder.calls
    with pytest.raises(ValueError, match="exceeds"):
        memory.append(np.array([5]))
    assert memory.length == 5 and encoder.calls == calls


def test_future_values_and_total_episode_length_do_not_affect_history():
    config = small_config()
    prefix = np.arange(35 * 16 * 2, dtype=np.float32).reshape(35, 16, 2)
    extended = np.concatenate([prefix, np.full((100, 16, 2), np.nan)], axis=0)
    short = prepare_frame_sampling(prefix, 34, config)
    long = prepare_frame_sampling(extended, 34, config)
    for name in short:
        np.testing.assert_array_equal(short[name], long[name])
    legacy = copy.deepcopy(config)
    legacy["integration_type"] = "modulation"
    for name, value in prepare_frame_sampling(prefix, 34, legacy).items():
        np.testing.assert_array_equal(short[name], value)


def test_overflowed_online_storage_is_rejected_without_mutation():
    memory = OnlineFrameMemory(Encoder(), small_config(), "float16", max_frames=3)
    with pytest.raises(ValueError, match="overflow"):
        memory.append(np.array([1e10]))
    assert memory.length == 0
