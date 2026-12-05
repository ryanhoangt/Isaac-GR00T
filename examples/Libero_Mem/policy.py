"""Shared LIBERO policy mapping with HTTP and validated RA-VLA ZeroMQ transports."""

from collections import deque
import uuid

import numpy as np

from examples.Libero.adapter import to_gr00t_observation, to_libero_actions
from gr00t.eval.http_client import HTTPInferenceClient


class LiberoMemPolicy:
    def __init__(self, server_url="http://127.0.0.1:5555", *, timeout=60.0, n_action_steps=1, client=None):
        if type(n_action_steps) is not int or n_action_steps < 1:
            raise ValueError("n_action_steps must be a positive integer")
        self.client = client if client is not None else HTTPInferenceClient(server_url, timeout=timeout)
        self.n_action_steps = n_action_steps
        self.reset()

    def reset(self):
        self._actions = deque()
        self.requests = 0
        self.prediction_horizon = None
        self._language = None
        if getattr(self.client, "history_enabled", False):
            self.client.reset_episode()

    def get_action(self, observation, language):
        if self._language is not None and language != self._language:
            raise ValueError("Instruction changed within an episode; call reset() first")
        self._language = language
        converted = None
        if getattr(self.client, "history_enabled", False):
            converted = to_gr00t_observation(observation, language)
            self.client.observe(converted)
        if not self._actions:
            prediction = self.client.get_action(
                converted if converted is not None else to_gr00t_observation(observation, language)
            )
            self.requests += 1
            actions = to_libero_actions(prediction)
            if len(actions) < self.n_action_steps:
                raise ValueError("n_action_steps exceeds the server's prediction horizon")
            self.prediction_horizon = len(actions)
            self._actions.extend(actions[: self.n_action_steps])
        return self._actions.popleft().copy()

    def close(self):
        self._actions.clear()
        self.client.close()


class LiberoMemRAVLAClient:
    """Validated ZeroMQ transport; reuse LiberoMemPolicy's mapping and action queue."""

    def __init__(self, server_url, *, contract, timeout=60.0):
        from gr00t.eval.service import BaseInferenceClient

        self.contract = contract
        self._transport = BaseInferenceClient.from_url(server_url, timeout=timeout)
        self._closed = False
        self.info = None
        self.history_enabled = contract.get("history") is not None
        self._episode_id = None
        self._sent_frames = 0
        self._pending_frames = []
        self._history_failed = False
        try:
            self.validate_server()
        except BaseException:
            self.close()
            raise

    def validate_server(self):
        from examples.Libero.adapter import ACTION_KEYS

        info = self._transport.call_endpoint("server_info", requires_input=False)
        if (
            not isinstance(info, dict)
            or info.get("protocol") != "ravla"
            or info.get("memory_key_type") != "instruction"
        ):
            raise ValueError("Expected an instruction-keyed RA-VLA server")
        if info.get("libero_mem") != self.contract:
            raise ValueError("RA-VLA server checkpoint/support protocol differs from evaluation")
        if info.get("history") != self.contract.get("history"):
            raise ValueError("Server online history protocol differs from evaluation")
        if info.get("prior_guidance") != self.contract.get("prior_guidance"):
            raise ValueError("Server prior guidance differs from evaluation")
        if set(info.get("memory_tasks", [])) != set(self.contract["memory_tasks"]):
            raise ValueError("Server support task coverage differs from evaluation")
        if any(
            info.get("memory_demo_counts", {}).get(task) != self.contract["support_demos_per_task"]
            for task in self.contract["memory_tasks"]
        ):
            raise ValueError("Server support demonstration budget differs from evaluation")
        if (
            info.get("action_horizon") != 16
            or info.get("padded_action_dim") != 32
            or set(info.get("action_keys", [])) != {f"action.{key}" for key in ACTION_KEYS}
            or not info.get("padding_mask_enabled")
            or info.get("k") != self.contract["k"]
            or info.get("denoising_steps") != self.contract["denoising_steps"]
        ):
            raise ValueError("Server LIBERO action/context configuration differs from evaluation")
        if not isinstance(info.get("source_fingerprint"), str) or len(info["source_fingerprint"]) != 64:
            raise ValueError("Server must expose stable model/memory provenance")
        if self.info and self.info["source_fingerprint"] != info["source_fingerprint"]:
            raise ValueError("RA-VLA server sources changed during evaluation")
        self.info = info
        return info

    def reset_episode(self):
        episode = uuid.uuid4().hex
        self._history_failed = True
        try:
            result = self._transport.call_endpoint("reset_episode", {"episode_id": episode})
        except Exception:
            self._transport._init_socket()
            raise
        if result != {"episode_id": episode, "observed_frames": 0}:
            raise ValueError("Server did not acknowledge a fresh history episode")
        self._episode_id = episode
        self._sent_frames = 0
        self._pending_frames.clear()
        self._history_failed = False

    def observe(self, observation):
        if self._episode_id is None or self._history_failed:
            raise ValueError("Reset online history before observing a new episode")
        frame = np.asarray(observation["video.image"])
        if frame.shape != (1, 256, 256, 3) or frame.dtype != np.uint8 or len(self._pending_frames) >= 16:
            raise ValueError("Invalid or excessive pending history frames")
        self._pending_frames.append(frame[0].copy())

    def get_action(self, observation):
        instruction = observation.get("annotation.human.action.task_description", [])
        if len(instruction) != 1 or instruction[0] not in self.contract["memory_tasks"]:
            raise ValueError("Instruction has no held-out support bank")
        data = observation
        if self.history_enabled:
            if self._history_failed or self._episode_id is None or not self._pending_frames:
                raise ValueError("Observe frames after resetting history before inference")
            frames = np.stack(self._pending_frames)
            if not np.array_equal(frames[-1], observation["video.image"][0]):
                raise ValueError("Pending history must end at the current observation")
            data = {
                **observation,
                "history_request": {
                    "episode_id": self._episode_id,
                    "start_step": self._sent_frames,
                    "front_frames": frames,
                },
            }
        try:
            result = self._transport.call_endpoint("get_action", data)
            if self.history_enabled:
                self._sent_frames += len(self._pending_frames)
                self._pending_frames.clear()
            return result
        except Exception:
            # Recover REQ state for a future explicit call without retrying inference.
            self._transport._init_socket()
            if self.history_enabled:
                self._history_failed = True
            raise

    def close(self):
        if not self._closed:
            self._transport.close()
            self._closed = True
