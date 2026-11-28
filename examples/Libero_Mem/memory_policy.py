"""LIBERO mapping and action chunks over the existing ordered memory transport."""

import numpy as np

from examples.Libero.adapter import to_gr00t_observation
from examples.Libero_Mem.policy import LiberoMemPolicy
from examples.RoboMME.memory_client import RoboMMEMemoryClient


PROTOCOL = "libero-mem-memory-v1"


class LiberoMemMemoryClient(RoboMMEMemoryClient):
    protocol = PROTOCOL
    action_dim = 7


class LiberoMemMemoryPolicy(LiberoMemPolicy):
    """Send every observed frame, including frames between action-chunk requests.

    Server actions are already mapped to LIBERO's physical gripper convention.
    One reset creates a fresh server episode and drops local actions/history.
    """

    def __init__(self, server_url="http://127.0.0.1:5556", *, timeout=60.0, n_action_steps=1, client=None):
        super().__init__(
            server_url,
            timeout=timeout,
            n_action_steps=n_action_steps,
            client=client if client is not None else LiberoMemMemoryClient(server_url, timeout=timeout),
        )

    def reset(self):
        super().reset()
        self._frames = []
        self._failed = False
        self.client.reset()

    def get_action(self, observation, language):
        if self._failed:
            raise RuntimeError("Memory inference failed; call reset() before continuing")
        if self._language is not None and language != self._language:
            raise ValueError("Instruction changed within an episode; call reset() first")
        current = to_gr00t_observation(observation, language)
        self._language = language
        self._frames.append(current["video.image"][0].copy())
        if not self._actions:
            try:
                prediction = self.client.infer_mapped(
                    {
                        "observation": current,
                        "front_frames": np.stack(self._frames),
                        "is_first_step": self.requests == 0,
                    }
                )
                actions = np.asarray(prediction["actions"], dtype=np.float32)
                if actions.ndim != 2 or actions.shape[1] != 7 or not np.isfinite(actions).all():
                    raise ValueError("Expected finite LIBERO actions [horizon,7]")
                if len(actions) < self.n_action_steps:
                    raise ValueError("n_action_steps exceeds the server's prediction horizon")
            except BaseException:
                self._failed = True
                raise
            self.requests += 1
            self.prediction_horizon = len(actions)
            self._frames.clear()
            self._actions.extend(actions[: self.n_action_steps])
        return self._actions.popleft().copy()

    def close(self):
        self._frames.clear()
        super().close()
