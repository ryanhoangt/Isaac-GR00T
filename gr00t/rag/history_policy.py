"""Single-episode online FrameSamp controller for RA-VLA ZeroMQ serving."""

from threading import Lock

import numpy as np

from gr00t.data.memory_transform import MEMORY_KEYS
from gr00t.rag.policy import VLAPolicy


class HistoryVLAPolicy(VLAPolicy):
    """Send the same causal history to query retrieval and policy inference.

    One server owns one active episode. Explicit IDs and contiguous frame
    offsets reject stale/interleaved requests; inference failures require reset.
    The RPC contains only new front-view frames, including the current one.
    """

    def __init__(self, *args, memory, **kwargs):
        super().__init__(*args, **kwargs)
        self.online_memory = memory
        self._lock = Lock()
        self._episode_id = None
        self._language = None
        self._failed = False
        self._requests = 0

    def reset_episode(self, request):
        episode = request.get("episode_id")
        if set(request) != {"episode_id"} or not isinstance(episode, str) or not 1 <= len(episode) <= 128:
            raise ValueError("reset_episode requires a nonempty episode_id")
        with self._lock:
            self.online_memory.reset()
            self._episode_id = episode
            self._language = None
            self._failed = False
            self._requests = 0
            return {"episode_id": episode, "observed_frames": 0}

    def history_status(self):
        with self._lock:
            return {
                "episode_id": self._episode_id,
                "observed_frames": self.online_memory.length,
                "requests": self._requests,
                "failed": self._failed,
                "max_episode_frames": self.online_memory.max_frames,
            }

    def get_action(self, observations):
        with self._lock:
            if self._failed:
                raise ValueError("Previous history inference failed; reset_episode before continuing")
            data = observations.copy()
            request = data.pop("history_request", None)
            if any(key in data for key in MEMORY_KEYS):
                raise ValueError("History features are computed by the server, not supplied by clients")
            if not isinstance(request, dict) or set(request) != {"episode_id", "start_step", "front_frames"}:
                raise ValueError("History policy requires episode_id, start_step and new front_frames")
            if self._episode_id is None or request["episode_id"] != self._episode_id:
                raise ValueError("Unknown/stale episode_id; call reset_episode")
            if type(request["start_step"]) is not int or request["start_step"] != self.online_memory.length:
                raise ValueError("History frames must be contiguous and supplied exactly once")
            frames = np.asarray(request["front_frames"])
            current = np.asarray(data.get("video.image"))
            if (
                frames.dtype != np.uint8
                or frames.ndim != 4
                or not 1 <= len(frames) <= 16
                or frames.shape[1:] != (256, 256, 3)
                or current.shape != (1, 256, 256, 3)
                or current.dtype != np.uint8
                or not np.array_equal(frames[-1], current[0])
            ):
                raise ValueError("Supply 1..16 canonical front RGB frames ending at the current observation")
            language = data.get("annotation.human.action.task_description")
            if (
                not isinstance(language, (list, tuple))
                or len(language) != 1
                or not isinstance(language[0], str)
                or not language[0].strip()
            ):
                raise ValueError("Expected one instruction per episode")
            if self._language is not None and language[0] != self._language:
                raise ValueError("Instruction changed within an episode; reset_episode")
            before = self.online_memory.length
            try:
                self.online_memory.append(frames)
                data.update(self.online_memory.prepare())
                result = super().get_action(data)
                if not result or any(not np.isfinite(value).all() for value in result.values()):
                    raise ValueError("Policy produced invalid physical actions")
            except BaseException:
                self.online_memory.length = before
                self._failed = True
                raise
            self._language = language[0]
            self._requests += 1
            return result
