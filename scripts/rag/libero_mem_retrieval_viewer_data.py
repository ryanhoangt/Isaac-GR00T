"""Read saved LIBERO-Mem audit rankings and selected source RGB frames on CPU."""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from examples.Libero_Mem.conversion import canonical_rgb
from gr00t.data.memory_config import frame_sampling_indices
from scripts.rag import retrieval_viewer_data as media
from scripts.rag.audit_libero_mem_retrieval import TOTALS


MODEL_LABELS = {
    "current": "Current-only",
    "history": "History",
    "hn_vt": "History + V+T",
    "hn_vta": "History + V+T+A",
    "elapsed_time": "Elapsed time",
}
FILTERS = (
    "All queries",
    "Current wrong → history correct",
    "Current correct → history wrong",
    "Different retrieved progress",
)


def model_label(name):
    for suffix, label in (("_repeated_current", "repeated current"), ("_reversed_past", "reversed past")):
        if name.endswith(suffix):
            return f"{MODEL_LABELS.get(name[: -len(suffix)], name[: -len(suffix)])} · {label}"
    return MODEL_LABELS.get(name, name)


def discover_audits(root):
    root = media.resolve_path(root)
    paths = [root] if (root / "plan.json").is_file() else sorted(root.glob("*"))
    return [str(p) for p in paths if (p / "plan.json").is_file() and (p / "observations").is_dir()]


def read_plan(directory):
    path = Path(directory) / "plan.json"
    raw = path.read_bytes()
    plan = json.loads(raw)
    if not plan.get("tasks") or not plan.get("episodes"):
        raise ValueError(f"Not a LIBERO-Mem retrieval audit: {directory}")
    return plan, hashlib.sha256(raw).hexdigest()


def candidate_record(plan, candidates, index):
    if not isinstance(index, (int, np.integer)) or not 0 <= index < len(candidates["frame_ids"]):
        raise ValueError(f"Candidate row outside audit bank: {index}")
    ep, frame = int(candidates["episode_ids"][index]), int(candidates["frame_ids"][index])
    record = plan["episodes"][str(ep)]
    return {
        "candidate_row": int(index),
        "episode_index": ep,
        "frame_index": frame,
        "source_demo": record["mapping"]["source_demo_id"],
        "progress": int(candidates["progress"][index]),
        "total": TOTALS[record["task_number"]],
        "chunk_valid": bool(candidates["chunk_valid"][index]),
    }


def read_candidates(directory, task, plan):
    path = Path(directory) / f"candidates_T{task}.npz"
    with np.load(path, allow_pickle=False) as arrays:
        candidates = {k: arrays[k] for k in ("episode_ids", "frame_ids", "progress", "chunk_valid")}
    count = len(candidates["frame_ids"])
    if not count or any(a.ndim != 1 or len(a) != count for a in candidates.values()):
        raise ValueError(f"Invalid candidate array shapes: {path}")
    if any(not np.issubdtype(candidates[k].dtype, np.integer) for k in ("episode_ids", "frame_ids", "progress")):
        raise ValueError(f"Candidate identities must be integers: {path}")
    support = next(t["support_episodes"] for t in plan["tasks"] if t["task_number"] == task)
    for index in range(count):
        ep, frame = int(candidates["episode_ids"][index]), int(candidates["frame_ids"][index])
        record = plan["episodes"].get(str(ep))
        if (
            ep not in support
            or record is None
            or record["task_number"] != task
            or not 0 <= frame < len(record["progress"])
            or record["progress"][frame] != candidates["progress"][index]
        ):
            raise ValueError(f"Candidate identity/progress differs from audit plan: {path}, row {index}")
    return candidates


def read_observations(directory, episode, plan, plan_sha256, candidates):
    path = Path(directory) / f"observations/episode_{episode:06d}.json"
    doc = json.loads(path.read_text())
    if doc["plan_sha256"] != plan_sha256:
        raise ValueError(f"Rankings belong to a different audit plan: {path}")
    query = plan["episodes"][str(episode)]
    grouped = {}
    for row in doc["rows"]:
        frame, model = row["frame_index"], row["model"]
        if (
            row["episode_index"] != episode
            or row["task_number"] != query["task_number"]
            or frame not in query["query_frames"]
            or row["progress"] != query["progress"][frame]
        ):
            raise ValueError(f"Query identity/progress differs from audit plan: {path}")
        rows = grouped.setdefault(frame, {})
        if model in rows:
            raise ValueError(f"Duplicate query/ranking: {path}, frame {frame}, {model}")
        scores, indices = np.asarray(row["top5_scores"]), row["top5"]
        if (
            not indices
            or len(indices) > 5
            or scores.shape != (len(indices),)
            or len(set(indices)) != len(indices)
            or not np.isfinite(scores).all()
            or np.any(np.diff(scores) > 1e-6)
        ):
            raise ValueError(f"Invalid saved top-5 ranking: {path}")
        for index in [*indices, row["deployment_bf16_top1"]]:
            candidate_record(plan, candidates, index)
        rows[model] = row
    models = set(next(iter(grouped.values()), {}))
    if (
        set(grouped) != set(query["query_frames"])
        or not {"current", "history"} <= models
        or any(set(rows) != models for rows in grouped.values())
    ):
        raise ValueError(f"Incomplete query/model rankings: {path}")
    return grouped


def ranking(plan, candidates, row, serving=False):
    indices = [row["deployment_bf16_top1"]] if serving else row["top5"]
    scores = [None] if serving else row["top5_scores"]
    return [
        {
            "model": row["model"],
            "rank": rank,
            **candidate_record(plan, candidates, index),
            "score": score,
            "progress_match": int(candidates["progress"][index]) == row["progress"],
        }
        for rank, (index, score) in enumerate(zip(indices, scores), 1)
    ]


def filter_frames(grouped, candidates, models, selection, serving=False):
    key = "deployment_bf16_top1" if serving else "top5"

    def progress(row):
        index = row[key] if serving else row[key][0]
        return int(candidates["progress"][index])

    selected = []
    for frame, rows in sorted(grouped.items()):
        target = rows["current"]["progress"]
        current, history = (progress(rows[m]) == target for m in ("current", "history"))
        matches = {
            "All queries": True,
            "Current wrong → history correct": not current and history,
            "Current correct → history wrong": current and not history,
            "Different retrieved progress": len({progress(rows[m]) for m in models}) > 1,
        }
        if selection not in matches:
            raise ValueError(f"Unknown query filter: {selection}")
        if matches[selection]:
            selected.append(frame)
    return selected


def read_source_frames(record, frames, camera):
    mapping = record["mapping"]
    frames = tuple(int(frame) for frame in frames)
    if not frames or min(frames) < 0 or max(frames) >= len(record["progress"]):
        raise ValueError("Requested frame outside source demonstration")
    cameras = {
        "Both": ("agentview_rgb", "eye_in_hand_rgb"),
        "External": ("agentview_rgb",),
        "Wrist": ("eye_in_hand_rgb",),
    }
    if camera not in cameras:
        raise ValueError(f"Unknown camera: {camera}")
    with h5py.File(mapping["source_file"], "r") as source:
        group = source[f"data/{mapping['source_demo_id']}/obs"]
        views = []
        for name in cameras[camera]:
            dataset = group[name]
            if len(dataset) != len(record["progress"]):
                raise ValueError("Source RGB length differs from audit progress annotations")
            views.append(np.stack([canonical_rgb(dataset[f]) for f in frames]))
    return np.concatenate(views, axis=2) if len(views) == 2 else views[0]


def history_indices(plan, frame):
    protocol = media.resolve_path(plan["history"]) / "libero_mem_protocol.json"
    config = json.loads(protocol.read_text())["history"]["config"]
    return frame_sampling_indices(frame, config["budget"] // config["token_per_image"]).tolist()
