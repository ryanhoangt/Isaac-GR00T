"""Real HTTP episode reset, LIBERO mapping and history parity across action chunks."""

import copy
import socket
import threading
import time

import numpy as np
import pytest
import requests
import uvicorn

from examples.Libero.adapter import ACTION_KEYS, to_gr00t_observation
from examples.Libero_Mem.memory_policy import LiberoMemMemoryClient, LiberoMemMemoryPolicy, PROTOCOL
from examples.Libero_Mem.serve_memory import make_controller, validate_observation
from examples.RoboMME.memory_config import load_memory_config, prepare_frame_sampling
from examples.RoboMME.memory_policy import EpisodeConflict
from examples.RoboMME.memory_server import create_memory_app
import test_libero_mem_evaluation as evaluation_tests


observation = evaluation_tests.observation


class Policy:
    def __init__(self):
        self.memory_config = load_memory_config()
        self.memory_config["budget"] = 64
        self.memory_config["memory_feature"]["img"]["input_dim"] = 4
        self.cache_spec = {"feature_spec": {"storage_dtype": "float16"}}
        self.model_path = "tiny-memory-checkpoint"
        self.observations = []

    def encode(self, frames):
        return np.broadcast_to(frames[:, :1, :1, :1].reshape(-1, 1, 1) / 7.0, (len(frames), 16, 4)).copy()

    def get_action(self, observation):
        self.observations.append(copy.deepcopy(observation))
        result = {f"action.{key}": np.zeros((4, 1), np.float32) for key in ACTION_KEYS}
        result["action.gripper"] = np.array([[0], [1], [0], [1]], np.float32)
        return result


@pytest.fixture
def server():
    policy = Policy()
    controller = make_controller(policy, max_frames=20, batch_size=2)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        service = uvicorn.Server(uvicorn.Config(create_memory_app(controller), log_level="error"))
        thread = threading.Thread(target=service.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while True:
                try:
                    if requests.get(url + "/health", timeout=0.2).status_code == 200:
                        break
                except requests.RequestException:
                    pass
                if time.monotonic() > deadline:
                    pytest.fail("Memory HTTP server failed to start")
                time.sleep(0.02)
            yield url, controller, policy
        finally:
            service.should_exit = True
            thread.join(5)


def test_http_chunk_history_matches_offline_and_resets_between_episodes(server, observation):
    url, controller, model = server
    assert requests.get(url + "/health", timeout=2).json()["protocol"] == PROTOCOL
    policy = LiberoMemMemoryPolicy(url, n_action_steps=3)
    frames = []
    for step in range(7):
        observation["agentview_image"][:] = step + 9
        frames.append(to_gr00t_observation(observation, "Task")["video.image"][0])
        action = policy.get_action(observation, "Task")
        assert action.shape == (7,)
        assert action[-1] == (1 if step % 3 in (0, 2) else -1)
    assert policy.requests == 3 and policy.prediction_horizon == 4
    assert controller.memory.length == 7
    assert model.observations[0]["static_mask"].sum() == 16
    assert model.observations[1]["static_mask"].sum() == 64
    expected = prepare_frame_sampling(model.encode(np.stack(frames)).astype("float16"), 6, model.memory_config)
    for key, value in expected.items():
        np.testing.assert_array_equal(model.observations[-1][key], value)
    previous_id = controller._episode_id
    policy.reset()
    assert controller.memory.length == 0 and controller._episode_id != previous_id
    policy.get_action(observation, "Different task")
    assert controller.memory.length == 1 and policy.requests == 1
    assert model.observations[-1]["static_mask"].sum() == 16
    policy.close()


@pytest.mark.parametrize("defect", ["state", "gripper", "image", "goal", "future", "oracle"])
def test_server_rejects_invalid_libero_observations_before_appending(observation, defect):
    current = to_gr00t_observation(observation, "Task")
    frames = current["video.image"].copy()
    if defect == "state":
        current["state.x"] = [[float("nan")]]
    elif defect == "gripper":
        current["state.gripper"] = np.zeros((1, 1))
    elif defect == "image":
        current["video.image"] = current["video.image"].astype("float32")
    elif defect == "goal":
        current["annotation.human.action.task_description"] = [""]
    elif defect == "future":
        frames[-1] = 0
    else:
        current["oracle_subgoal"] = "private"
    with pytest.raises(ValueError):
        validate_observation(current, frames)


def test_stale_episode_and_failed_action_request_require_reset(server, observation, monkeypatch):
    url, controller, model = server
    policy = LiberoMemMemoryPolicy(url)
    policy.get_action(observation, "Task")
    old_id = controller._episode_id
    policy.reset()
    current = to_gr00t_observation(observation, "Task")
    with pytest.raises(EpisodeConflict):
        controller.infer(
            {
                "episode_id": old_id,
                "request_id": 0,
                "start_frame_index": 0,
                "is_first_step": True,
                "observation": current,
                "front_frames": current["video.image"],
            }
        )
    assert controller.memory.length == 0
    monkeypatch.setattr(model, "get_action", lambda obs: {"action.x": np.zeros((4, 1))})
    with pytest.raises(requests.HTTPError):
        policy.get_action(observation, "Task")
    assert policy.client._episode_id is None
    with pytest.raises(RuntimeError, match="reset"):
        policy.get_action(observation, "Task")
    policy.close()


def test_libero_client_rejects_wrong_protocol(server):
    url, _, _ = server
    with LiberoMemMemoryClient(url) as client:
        client.protocol = "wrong"
        with pytest.raises(ValueError, match="reset response"):
            client.reset()
