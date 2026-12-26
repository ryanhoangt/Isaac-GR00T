"""Check audit provenance, source RGB alignment and interactive comparisons on CPU."""

import hashlib
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pytest

from scripts.rag import libero_mem_retrieval_viewer_data as data

# Reuse the LIBERO cache fixture for switching both modes in one app.
from tests.test_retrieval_viewer import viewer_cache  # noqa: F401


@pytest.fixture
def audit_cache(tmp_path):
    directory = tmp_path / "audit"
    (directory / "observations").mkdir(parents=True)
    history = tmp_path / "history"
    history.mkdir()
    (history / "libero_mem_protocol.json").write_text(
        json.dumps(
            {
                "history": {"config": {"budget": 64, "token_per_image": 16}},
            }
        )
    )
    source = tmp_path / "full.hdf5"
    plan = {"training_fold": "A", "evaluation_fold": "B", "history": str(history), "tasks": [], "episodes": {}}
    with h5py.File(source, "w") as handle:
        for task, support, query in ((6, 10, 20), (10, 30, 40)):
            plan["tasks"].append(
                {
                    "task_number": task,
                    "instruction": f"task {task}",
                    "support_episodes": [support],
                    "query_episodes": [query],
                }
            )
            for ep in (support, query):
                plan["episodes"][str(ep)] = {
                    "episode_index": ep,
                    "task_number": task,
                    "mapping": {"source_file": str(source), "source_demo_id": f"demo_{ep}"},
                    "progress": [0, 0, 1, 1, 2, 2],
                    "progress_descriptions": [str(i // 2) for i in range(6)],
                    "query_frames": [1, 4] if ep == query else [],
                }
                for camera, offset in (("agentview_rgb", 0), ("eye_in_hand_rgb", 100)):
                    images = np.zeros((6, 256, 256, 3), dtype=np.uint8)
                    images[:, :, :, 0] = np.arange(256)[None, None, :]
                    images[:, :, :, 1] = np.arange(6)[:, None, None] + offset
                    handle.create_dataset(f"data/demo_{ep}/obs/{camera}", data=images)
            np.savez(
                directory / f"candidates_T{task}.npz",
                episode_ids=[support] * 3,
                frame_ids=[0, 2, 4],
                progress=[0, 1, 2],
                chunk_valid=[True, True, False],
            )
    (directory / "plan.json").write_text(json.dumps(plan))
    digest = hashlib.sha256((directory / "plan.json").read_bytes()).hexdigest()
    for task, query in ((6, 20), (10, 40)):
        rows = []
        for frame in (1, 4):
            for model in ("current", "history", "hn_vt", "hn_vta"):
                indices = [2, 1, 0] if model == "current" else [0, 1, 2]
                rows.append(
                    {
                        "model": model,
                        "task_number": task,
                        "episode_index": query,
                        "frame_index": frame,
                        "progress": frame // 2,
                        "top5": indices,
                        "top5_scores": [0.9, 0.8, 0.7],
                        "deployment_bf16_top1": 0 if model == "current" else 2,
                    }
                )
        (directory / f"observations/episode_{query:06d}.json").write_text(
            json.dumps(
                {
                    "plan_sha256": digest,
                    "rows": rows,
                }
            )
        )
    return directory


def load(audit_cache):
    plan, digest = data.read_plan(audit_cache)
    candidates = data.read_candidates(audit_cache, 6, plan)
    grouped = data.read_observations(audit_cache, 20, plan, digest, candidates)
    return plan, candidates, grouped


def test_source_frames_orientation_cameras_and_bounds(audit_cache):
    plan, _, _ = load(audit_cache)
    record = plan["episodes"]["20"]
    rgb = data.read_source_frames(record, [4, 1], "Both")
    assert rgb.shape == (2, 256, 512, 3)
    # Compare directly to stored HDF5 pixels; undo only the converter's horizontal flip.
    with h5py.File(record["mapping"]["source_file"], "r") as source:
        for i, frame in enumerate((4, 1)):
            for camera, slc in (("agentview_rgb", slice(0, 256)), ("eye_in_hand_rgb", slice(256, 512))):
                expected = source[f"data/demo_20/obs/{camera}"][frame][:, ::-1]
                np.testing.assert_array_equal(rgb[i, :, slc], expected)
    np.testing.assert_array_equal(data.read_source_frames(record, [4], "External")[0], rgb[0, :, :256])
    np.testing.assert_array_equal(data.read_source_frames(record, [1], "Wrist")[0], rgb[1, :, 256:])
    with pytest.raises(ValueError, match="outside source"):
        data.read_source_frames(record, [6], "External")
    assert data.history_indices(plan, 4) == [0, 1, 2, 4]


def test_rankings_filters_and_serving_identity(audit_cache):
    plan, candidates, grouped = load(audit_cache)
    assert data.discover_audits(audit_cache.parent) == [str(audit_cache)]
    assert data.discover_audits(audit_cache) == [str(audit_cache)]
    assert data.filter_frames(grouped, candidates, ["current", "history"], data.FILTERS[1]) == [1]
    assert data.filter_frames(grouped, candidates, ["current", "history"], data.FILTERS[2]) == [4]
    assert data.filter_frames(grouped, candidates, ["current", "history"], data.FILTERS[1], serving=True) == [4]
    top = data.ranking(plan, candidates, grouped[1]["current"])[0]
    assert (top["source_demo"], top["frame_index"], top["progress"], top["total"]) == ("demo_10", 4, 2, 7)
    assert not top["progress_match"] and not top["chunk_valid"]
    serving = data.ranking(plan, candidates, grouped[1]["current"], serving=True)
    assert len(serving) == 1 and serving[0]["candidate_row"] == 0 and serving[0]["score"] is None


@pytest.mark.parametrize("fault", ["plan", "index", "progress", "duplicate", "missing", "scores"])
def test_reject_mismatched_or_incomplete_rankings(audit_cache, fault):
    plan, digest = data.read_plan(audit_cache)
    candidates = data.read_candidates(audit_cache, 6, plan)
    path = audit_cache / "observations/episode_000020.json"
    doc = json.loads(path.read_text())
    if fault == "plan":
        doc["plan_sha256"] = "different"
    elif fault == "index":
        doc["rows"][0]["top5"][0] = 3
    elif fault == "progress":
        doc["rows"][0]["progress"] = 7
    elif fault == "duplicate":
        doc["rows"].append(doc["rows"][0])
    elif fault == "missing":
        doc["rows"].pop()
    else:
        doc["rows"][0]["top5_scores"][0] = float("nan")
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        data.read_observations(audit_cache, 20, plan, digest, candidates)


def test_reject_candidate_progress_mismatch(audit_cache):
    plan, _ = data.read_plan(audit_cache)
    path = audit_cache / "candidates_T6.npz"
    with np.load(path) as f:
        arrays = dict(f)
    arrays["progress"][0] = 1
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="identity/progress"):
        data.read_candidates(audit_cache, 6, plan)


def widget(app, kind, label):
    return next(item for item in getattr(app, kind) if item.label == label)


def test_streamlit_audit_navigation_and_mode_switch(audit_cache, viewer_cache, monkeypatch):  # noqa: F811
    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    monkeypatch.setattr(
        sys,
        "argv",
        ["retrieval_viewer.py", "--audit-dir", str(audit_cache), "--cache-root", str(viewer_cache.parent)],
    )
    app_path = Path(__file__).resolve().parents[1] / "scripts/rag/retrieval_viewer.py"
    app = AppTest.from_file(str(app_path), default_timeout=30).run(timeout=45)
    assert not app.exception and not app.error
    assert app.session_state["audit_query"] == 0
    widget(app, "button", "Next →").click().run()
    assert not app.exception and not app.error and app.session_state["audit_query"] == 1
    widget(app, "radio", "Camera").set_value("Wrist").run()
    assert not app.exception and not app.error
    widget(app, "checkbox", "Show sampled query history").check().run()
    assert not app.exception and not app.error
    widget(app, "number_input", "Retrieved candidates shown").set_value(3).run()
    assert not app.exception and not app.error
    widget(app, "selectbox", "Query filter").select(data.FILTERS[1]).run()
    assert not app.exception and not app.error and app.session_state["audit_query"] == 0
    widget(app, "radio", "Ranking").set_value("Serving top-1").run()
    assert not app.exception and not app.error
    widget(app, "selectbox", "Task").select(10).run()
    assert not app.exception and not app.error
    widget(app, "selectbox", "Query filter").select(data.FILTERS[0]).run()
    widget(app, "multiselect", "Retrievers / controls").set_value([]).run()
    assert not app.exception and not app.error
    assert any("Select at least one" in item.value for item in app.info)
    widget(app, "radio", "Data source").set_value("LIBERO rollouts").run()
    assert not app.exception and not app.error
    assert app.session_state["query"] == 0
    widget(app, "button", "Next →").click().run()
    assert not app.exception and not app.error and app.session_state["query"] == 1
