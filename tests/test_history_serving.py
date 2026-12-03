"""Online causal prefixes, episode isolation, chunk transport and provenance."""

import json
import socket
from threading import Event, Thread
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from examples.Libero.adapter import ACTION_KEYS
from examples.Libero_Mem.policy import LiberoMemPolicy, LiberoMemRAVLAClient
from gr00t.data.memory_config import OnlineFrameMemory, load_memory_config, prepare_frame_sampling
from gr00t.data.memory_transform import MEMORY_KEYS
from gr00t.rag.history import history_rpc_contract, serving_history_spec
from gr00t.rag.history_policy import HistoryVLAPolicy


class Encoder:
    def encode(self, frames):
        return np.broadcast_to(frames[:, 0, 0, :1, None].astype(np.float32), (len(frames), 16, 6)).copy()


class Transform:
    def __call__(self, data):
        return data

    def unapply(self, actions):
        return {f"action.{name}": actions["action"][:, i : i + 1].numpy() for i, name in enumerate(ACTION_KEYS)}


def controller():
    config = load_memory_config()
    config["budget"] = 64
    config["memory_feature"]["img"]["input_dim"] = 6
    config["memory_feature"]["pos"]["input_dim"] = 12
    calls = []

    def predict(inputs):
        if "state.x" in inputs and inputs["state.x"][0, 0] < 0:
            raise ValueError("injected inference failure")
        calls.append(inputs)
        return SimpleNamespace(action_pred=torch.zeros(1, 16, 7))

    policy = HistoryVLAPolicy(
        {},
        Transform(),
        "new_embodiment",
        lambda rows: rows[0],
        SimpleNamespace(get_action=predict),
        memory=OnlineFrameMemory(Encoder(), config, "float16", batch_size=1, max_frames=64),
    )
    return policy, calls, config


def observation(value=0):
    return {
        "video.image": np.full((1, 256, 256, 3), value, np.uint8),
        "annotation.human.action.task_description": ["task"],
    }


def request(start, values, episode="first"):
    return {
        **observation(values[-1]),
        "history_request": {
            "episode_id": episode,
            "start_step": start,
            "front_frames": np.stack([observation(v)["video.image"][0] for v in values]),
        },
    }


def test_online_prefix_matches_offline_sampling_and_reset():
    policy, calls, config = controller()
    policy.reset_episode({"episode_id": "first"})
    policy.get_action(request(0, [0]))
    policy.get_action(request(1, [1, 2, 3]))
    policy.get_action(request(4, list(range(4, 10))))
    encoded = Encoder().encode(np.stack([observation(i)["video.image"][0] for i in range(10)]))
    expected = prepare_frame_sampling(encoded.astype(np.float16), 9, config)
    for key in MEMORY_KEYS:
        np.testing.assert_array_equal(calls[-1][key], expected[key])
    assert policy.history_status()["observed_frames"] == 10
    policy.reset_episode({"episode_id": "second"})
    policy.get_action(request(0, [33], "second"))
    assert calls[-1]["static_mask"].sum() == 16
    assert np.all(calls[-1]["static_image_emb"][:16] == 33)


@pytest.mark.parametrize(
    "problem", ["duplicate", "gap", "stale", "mismatched_current", "external_features", "language"]
)
def test_bad_requests_do_not_advance_history(problem):
    policy, _, _ = controller()
    policy.reset_episode({"episode_id": "first"})
    policy.get_action(request(0, [0]))
    data = request(1, [1])
    if problem == "duplicate":
        data["history_request"]["start_step"] = 0
    elif problem == "gap":
        data["history_request"]["start_step"] = 2
    elif problem == "stale":
        data["history_request"]["episode_id"] = "old"
    elif problem == "mismatched_current":
        data["video.image"][:] = 2
    elif problem == "external_features":
        data["static_mask"] = np.ones(64, bool)
    else:
        data["annotation.human.action.task_description"] = ["changed task"]
    with pytest.raises(ValueError):
        policy.get_action(data)
    assert policy.history_status()["observed_frames"] == 1


def test_inference_failure_rolls_back_prefix_and_requires_explicit_reset():
    policy, _, _ = controller()
    policy.reset_episode({"episode_id": "first"})
    data = request(0, [1])
    data["state.x"] = np.array([[-1.0]])
    with pytest.raises(ValueError, match="injected"):
        policy.get_action(data)
    assert policy.history_status()["observed_frames"] == 0 and policy.history_status()["failed"]
    with pytest.raises(ValueError, match="reset_episode"):
        policy.get_action(request(0, [1]))
    policy.reset_episode({"episode_id": "second"})
    policy.get_action(request(0, [1], "second"))


@pytest.fixture
def endpoint():
    from gr00t.eval.service import BaseInferenceServer, BaseInferenceClient

    policy, calls, config = controller()
    contract = {
        "memory_tasks": ["task"],
        "support_demos_per_task": 3,
        "k": 1,
        "denoising_steps": 4,
        "history": {"protocol": "test_history", "config": config},
        "fingerprint": "x" * 64,
    }
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    ready = Event()

    def serve():
        server = BaseInferenceServer("127.0.0.1", port)
        info = {
            "protocol": "ravla",
            "memory_key_type": "instruction",
            "libero_mem": contract,
            "memory_tasks": ["task"],
            "memory_demo_counts": {"task": 3},
            "action_horizon": 16,
            "padded_action_dim": 32,
            "action_keys": [f"action.{k}" for k in ACTION_KEYS],
            "padding_mask_enabled": True,
            "k": 1,
            "denoising_steps": 4,
            "source_fingerprint": "a" * 64,
            "history": contract["history"],
        }
        server.register_endpoint("server_info", lambda: info, requires_input=False)
        server.register_endpoint("get_action", policy.get_action)
        server.register_endpoint("reset_episode", policy.reset_episode)
        server.register_endpoint("history_status", policy.history_status, requires_input=False)
        ready.set()
        try:
            server.run()
        finally:
            server.socket.close(linger=0)
            server.context.term()

    thread = Thread(target=serve, daemon=True)
    thread.start()
    assert ready.wait(10)
    url = f"tcp://127.0.0.1:{port}"
    try:
        yield url, contract, calls
    finally:
        transport = BaseInferenceClient.from_url(url, timeout=5)
        try:
            transport.call_endpoint("kill", requires_input=False)
        finally:
            transport.close()
        thread.join(5)
        assert not thread.is_alive()


@pytest.mark.parametrize("chunk_size", [1, 3, 16])
def test_real_zmq_retains_intermediate_chunk_frames_and_resets(endpoint, chunk_size):
    url, contract, calls = endpoint
    client = LiberoMemRAVLAClient(url, contract=contract, timeout=5)
    policy = LiberoMemPolicy(n_action_steps=chunk_size, client=client)
    obs = {
        "robot0_eef_pos": np.zeros(3),
        "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
        "robot0_gripper_qpos": np.zeros(2),
        "agentview_image": np.zeros((256, 256, 3), np.uint8),
        "robot0_eye_in_hand_image": np.zeros((256, 256, 3), np.uint8),
    }
    try:
        for i in range(2 * chunk_size + 2):
            obs["agentview_image"][:] = i
            policy.get_action(obs, "task")
        status = client._transport.call_endpoint("history_status", requires_input=False)
        expected_requests = 4 if chunk_size == 1 else 3
        assert status["observed_frames"] == (expected_requests - 1) * chunk_size + 1
        assert status["requests"] == expected_requests
        assert len(calls) == policy.requests == expected_requests
        assert len(client._pending_frames) == (0 if chunk_size == 1 else 1)
        frames = np.stack([observation(i)["video.image"][0] for i in range(status["observed_frames"])])
        config = contract["history"]["config"]
        expected = prepare_frame_sampling(
            Encoder().encode(frames).astype(np.float16), status["observed_frames"] - 1, config
        )
        for key in MEMORY_KEYS:
            np.testing.assert_array_equal(calls[-1][key], expected[key])
        policy.reset()
        status = client._transport.call_endpoint("history_status", requires_input=False)
        assert status["observed_frames"] == 0
        policy.get_action(obs, "task")
        assert calls[-1]["static_mask"].sum() == 16
        client.validate_server()
    finally:
        policy.close()


def test_client_failure_requires_reset_and_stale_client_cannot_append(endpoint):
    url, contract, _ = endpoint
    a = LiberoMemRAVLAClient(url, contract=contract, timeout=5)
    b = LiberoMemRAVLAClient(url, contract=contract, timeout=5)
    try:
        a.reset_episode()
        b.reset_episode()
        a.observe(observation(0))
        with pytest.raises(RuntimeError, match="stale"):
            a.get_action(observation(0))
        with pytest.raises(ValueError, match="Reset"):
            a.observe(observation(1))
        a.reset_episode()
        a.observe(observation(1))
        a.get_action(observation(1))
    finally:
        a.close()
        b.close()


def test_history_contract_binds_geometry_encoder_storage_and_manifests(tmp_path):
    from gr00t.data.memory_cache import file_sha256

    root, checkpoint = tmp_path / "retriever", tmp_path / "policy/checkpoint-2"
    root.mkdir()
    checkpoint.mkdir(parents=True)
    _, _, config = controller()
    cache = tmp_path / "features"
    cache.mkdir()
    manifest_path = cache / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {"status": "complete", "encoder": {"weights": "frozen"}, "feature_spec": {"storage_dtype": "float16"}}
        )
    )
    spec = {
        "mode": "framesamp_concat_v1",
        "config": config,
        "encoder": {"weights": "frozen"},
        "caches": [{"path": str(cache), "manifest_sha256": file_sha256(manifest_path)}],
    }
    (root / "config.json").write_text(json.dumps({"history_config": config}))
    (checkpoint / "config.json").write_text(json.dumps({"ravla_history_config": config}))
    for directory in (root, checkpoint.parent):
        (directory / "history_training.json").write_text(json.dumps(spec))
    (checkpoint.parent / "policy_protocol.json").write_text(
        json.dumps({"history_policy": {"mode": "framesamp_context_concat_v1", "config": config}})
    )
    bank = root / "support.pt"
    bank.with_suffix(".json").write_text(json.dumps({"history": spec}))
    actual = serving_history_spec(checkpoint, root, bank)
    assert actual["storage_dtype"] == "float16"
    assert history_rpc_contract(actual)["encoder_batch_size"] == 1
    manifest_path.write_text(manifest_path.read_text() + "\n")
    with pytest.raises(ValueError, match="manifest changed"):
        serving_history_spec(checkpoint, root, bank)
