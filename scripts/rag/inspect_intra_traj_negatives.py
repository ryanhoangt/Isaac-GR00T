"""Read-only pool audit and standalone review HTML; progress labels are optional.

Never rewrites the mining pools. Optional progress annotations score candidates
after selection and do not certify whether a pair is a semantic false negative.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import random

import numpy as np

from gr00t.data.memory_cache import file_sha256
from scripts.rag.precompute_retrieval import atomic_json
from scripts.rag.retrieval_viewer_data import decode_frames, file_token

POOLS = ("visual_time", "visual_time_action")


def load_export(directory):
    metadata = json.loads((directory / "metadata.json").read_text())
    if metadata["status"] != "complete":
        raise ValueError("Inspection requires a complete mining export")
    pools = {}
    for name in POOLS:
        path = directory / f"{name}.jsonl"
        if file_sha256(path) != metadata["pairs_sha256"][name]:
            raise ValueError("Mining pairs changed after export")
        pools[name] = [json.loads(line) for line in path.read_text().splitlines() if line]
        if len({p["id"] for p in pools[name]}) != len(pools[name]):
            raise ValueError("Duplicate pair IDs")
    episodes = {}
    for source in metadata["signature"]["sources"]:
        ep = source["episode_index"]
        record = json.loads((directory / "episodes" / f"episode_{ep:06d}.json").read_text())
        if record["fingerprint"] != metadata["fingerprint"]:
            raise ValueError("Episode provenance differs from export")
        episodes[ep] = record
    return metadata, pools, episodes


def progress_audit(metadata, pools, episodes, annotations, dtw_pairs_dir=None):
    from examples.Libero_Mem.retrieval import _mapping
    from examples.Libero_Mem.retrieval_audit import progress_labels
    from examples.Libero_Mem.source import vector_fingerprint
    from scripts.rag.audit_libero_mem_retrieval import TOTALS

    mapping = {r["episode_index"]: r for r in _mapping(metadata["signature"]["dataset"]["path"])}
    if annotations is None:
        roots = {Path(mapping[e]["source_file"]).parent for e in episodes}
        if len(roots) != 1:
            raise ValueError("Supply the Full metadata JSON explicitly")
        annotations = next(iter(roots)) / "metainfo.json"
    all_labels = json.loads(annotations.read_text())
    progress = {}
    for ep, record in episodes.items():
        row = mapping[ep]
        data = all_labels[row["task"]][row["source_demo_id"]]
        if (
            data["success"] is not True
            or data["task_description"] != record["instruction"]
            or vector_fingerprint(data["initial_state"]) != row["initial_state_sha256"]
        ):
            raise ValueError("Progress annotation/demo identity mismatch")
        labels, _ = progress_labels(data["exo_boxes"], data["ego_boxes"], total=TOTALS[record["task_number"]])
        if len(labels) != record["source"]["length"]:
            raise ValueError("Progress annotation/frame alignment mismatch")
        progress[ep] = labels
    del all_labels
    details, report = {}, {}
    for name, pairs in pools.items():
        tasks = {}
        for pair in pairs:
            labels = progress[pair["episode_index"]]
            a, b = int(labels[pair["anchor_frame"]]), int(labels[pair["negative_frame"]])
            details[pair["id"]] = {"anchor_progress": a, "negative_progress": b, "different_progress": a != b}
            tasks.setdefault(str(pair["task_number"]), []).append(a != b)
        report[name] = {
            "pairs": len(pairs),
            "different_progress_fraction": float(np.mean([details[p["id"]]["different_progress"] for p in pairs]))
            if pairs
            else None,
            "per_task": {
                task: {"pairs": len(v), "different_progress_fraction": float(np.mean(v))}
                for task, v in tasks.items()
            },
        }
    result = {
        "fingerprint": metadata["fingerprint"],
        "annotations_sha256": file_sha256(annotations),
        "scope": "Only selected TRAIN task annotations scored AFTER mining. Same ordinal does not prove semantic equivalence; different ordinal does not prove action conflict.",
        "pools": report,
        "pair_progress": details,
    }
    if dtw_pairs_dir is not None:
        from examples.Libero_Mem.tasks import TASK_BY_NUMBER

        dtw_meta = json.loads((dtw_pairs_dir / "metadata.json").read_text())
        if dtw_meta.get("training_fold") != metadata["signature"]["training_fold"]:
            raise ValueError("DTW audit must use the same training fold")
        counts = Counter()
        examples = []
        for line in (dtw_pairs_dir / "pairs.jsonl").read_text().splitlines():
            record = json.loads(line)
            if "canonical_task_number" not in record:
                continue
            if TASK_BY_NUMBER[record["canonical_task_number"]].fold != metadata["signature"]["training_fold"]:
                raise ValueError("Held-out DTW task cannot enter the training audit")
            a, b = record["episode_a"], record["episode_b"]
            counts["available_positive_pairs"] += len(record["frame_pairs"])
            if a not in progress or b not in progress:
                continue
            for first, second in record["frame_pairs"]:
                different = int(progress[a][first]) != int(progress[b][second])
                counts["scored_positive_pairs"] += 1
                counts["different_progress"] += int(different)
                if different and len(examples) < 20:
                    examples.append({"episode_a": a, "frame_a": first, "episode_b": b, "frame_b": second})
        result["dtw_positive_progress_audit"] = {
            **dict(counts),
            "examples": examples,
            "scope": "Finite existing raw-action DTW sample. Progress disagreement flags potentially competing objectives; it does not invalidate action-alignment positives.",
        }
    return result


def review(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw
    import av

    metadata, pools, episodes = load_export(args.export_dir)
    if args.output_dir.exists():
        raise FileExistsError("Choose a fresh inspection output")
    args.output_dir.mkdir(parents=True)
    assets = args.output_dir / "assets"
    assets.mkdir()
    audit = (
        progress_audit(metadata, pools, episodes, args.annotations, args.dtw_pairs_dir)
        if args.audit_progress
        else None
    )
    if audit:
        atomic_json(args.output_dir / "progress_audit.json", audit)
    overlap = set(p["id"] for p in pools[POOLS[0]]) & set(p["id"] for p in pools[POOLS[1]])
    summary = {
        "fingerprint": metadata["fingerprint"],
        "pools": {},
        "overlap_pairs": len(overlap),
        "mining_uses_progress_labels": False,
        "examples": [],
    }
    selected = []
    for name, pairs in pools.items():
        anchors = {(p["episode_index"], p["anchor_frame"]) for p in pairs}
        summary["pools"][name] = {
            "pairs": len(pairs),
            "anchors": len(anchors),
            "action_conflict_fraction": float(np.mean([p["action_conflict"] for p in pairs])) if pairs else None,
            "per_task_pairs": dict(Counter(str(p["task_number"]) for p in pairs)),
        }
        for task in sorted({p["task_number"] for p in pairs}):
            group = [p for p in pairs if p["task_number"] == task]
            rng = random.Random(f"{args.seed}:{name}:{task}")
            for pair in rng.sample(group, min(args.examples_per_task, len(group))):
                selected.append({**pair, "pool": name})
    # Decode each selected demonstration/camera only once, with exact frame IDs.
    wanted = {}
    horizon = metadata["signature"]["mining"]["horizon"]
    for pair in selected:
        ep = pair["episode_index"]
        length = episodes[ep]["source"]["length"]
        for frame in (pair["anchor_frame"], pair["negative_frame"]):
            offsets = range(horizon) if args.clips else (0,)
            wanted.setdefault(ep, set()).update(frame + k for k in offsets)
            wanted[ep].update(min(length - 1, max(0, frame + k)) for k in (-8, 0, 8, horizon - 1))
    frames = {}
    for ep, indices in wanted.items():
        source = episodes[ep]["source"]
        ids = sorted(indices)
        for camera in ("External", "Wrist"):
            video = source["videos"][camera]
            if file_token(video["path"]) != (video["bytes"], video["mtime_ns"]):
                raise ValueError("Video changed since mining")
            decoded = decode_frames(video["path"], ids, source["length"])
            frames[ep, camera] = dict(zip(ids, decoded))
    for ordinal, pair in enumerate(selected):
        ep = pair["episode_index"]
        source = episodes[ep]["source"]
        stem = f"pair_{ordinal:03d}"

        def image_at(frame):
            return np.concatenate([frames[ep, camera][frame] for camera in ("External", "Wrist")], axis=1)

        canvas = Image.new("RGB", (1024, 320), "white")
        draw = ImageDraw.Draw(canvas)
        for row, anchor in enumerate((pair["anchor_frame"], pair["negative_frame"])):
            for col, offset in enumerate((-8, 0, 8, horizon - 1)):
                frame = min(source["length"] - 1, max(0, anchor + offset))
                picture = Image.fromarray(image_at(frame)).resize((256, 128))
                x, y = col * 256, row * 160 + 24
                canvas.paste(picture, (x, y))
                draw.text(
                    (x + 4, y - 19),
                    f"{'Anchor' if row == 0 else 'Candidate'} frame {frame} ({offset:+d})",
                    fill="black",
                )
        # Keep the compact grid; rows show both cameras across time.
        canvas = canvas.crop((0, 0, 1024, 315))
        canvas.save(assets / f"{stem}.jpg", quality=88)
        with np.load(args.export_dir / "episodes" / f"episode_{ep:06d}.npz", allow_pickle=False) as data:
            if (
                file_sha256(args.export_dir / "episodes" / f"episode_{ep:06d}.npz")
                != episodes[ep]["descriptor_sha256"]
            ):
                raise ValueError("Descriptor/action artifact changed")
            actions = data["normalized_actions"]
        fig, axes = plt.subplots(1, 2, figsize=(10, 2.8), sharey=True, constrained_layout=True)
        for ax, frame, label in zip(axes, (pair["anchor_frame"], pair["negative_frame"]), ("Anchor", "Candidate")):
            for dim, channel in enumerate(("x", "y", "z", "roll", "pitch", "yaw", "gripper")):
                ax.plot(actions[frame : frame + horizon, dim], label=channel, linewidth=1)
            ax.set(
                title=f"{label}: frame {frame}", xlabel="Future action offset", ylabel="TRAIN normalized action"
            )
        axes[1].legend(ncol=4, fontsize=7, loc="upper right")
        fig.savefig(assets / f"{stem}_actions.png", dpi=120)
        plt.close(fig)
        pair.update(image=f"assets/{stem}.jpg", actions=f"assets/{stem}_actions.png")
        if args.clips:
            with av.open(str(assets / f"{stem}.mp4"), "w") as container:
                stream = container.add_stream("libx264", rate=10)
                stream.width, stream.height, stream.pix_fmt = 1024, 256, "yuv420p"
                stream.options = {"crf": "23"}
                for offset in range(horizon):
                    image = np.concatenate(
                        [image_at(pair[key] + offset) for key in ("anchor_frame", "negative_frame")], axis=1
                    )
                    for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
            pair["video"] = f"assets/{stem}.mp4"
        if audit:
            pair["progress_audit"] = audit["pair_progress"][pair["id"]]
        summary["examples"].append(pair)
    atomic_json(args.output_dir / "inspection.json", summary)
    payload = json.dumps(summary).replace("</", "<\\/")
    page = """<!doctype html><meta charset="utf-8"><title>Intra-trajectory candidate review</title>
<style>body{max-width:1080px;margin:30px auto;font:16px system-ui;color:#172333;background:#f6f8fa}img,video{width:100%;background:white}select,button,textarea{padding:9px;margin:6px}pre{white-space:pre-wrap}section{background:white;padding:18px;border-radius:10px}textarea{width:85%}</style>
<h1>Intra-trajectory candidate review</h1><p>Visual/time candidates and an independently capped action-conflict pool. No progress labels select either pool. Both remain unverified candidates.</p>
<pre id="stats"></pre><select id="choose"></select><button id="export">Download review JSON</button>
<section><h2 id="name"></h2><pre id="metrics"></pre><img id="images"><video id="clip" controls loop muted></video><img id="actions">
<p>Review: <select id="review"><option>unreviewed</option><option>accept</option><option>reject</option><option>uncertain</option></select><textarea id="notes" placeholder="Why is this a useful negative or a potential false negative?"></textarea></p></section>
<script>const data=PAYLOAD;const $=id=>document.getElementById(id);const key='intra-neg-review:'+data.fingerprint;let reviews=JSON.parse(localStorage.getItem(key)||'{}');
$('stats').textContent=JSON.stringify({pools:data.pools,overlap_pairs:data.overlap_pairs},null,2);
data.examples.forEach((p,i)=>{let o=document.createElement('option');o.value=i;o.textContent=p.pool+' | T'+p.task_number+' | ep'+p.episode_index+' '+p.anchor_frame+'→'+p.negative_frame;$('choose').appendChild(o)});
function show(){const p=data.examples[+$('choose').value];if(!p)return;$('name').textContent=p.pool+' — T'+p.task_number+' / '+p.id;$('metrics').textContent=JSON.stringify({cosine:p.visual_cosine,camera_cosines:p.camera_cosines,gap:p.frame_gap,action_rmse_min_shift:p.action_rmse_min_shift,action_conflict:p.action_conflict,progress_audit:p.progress_audit},null,2);$('images').src=p.image;$('actions').src=p.actions;$('clip').hidden=!p.video;if(p.video)$('clip').src=p.video;const r=reviews[p.id]||{};$('review').value=r.status||'unreviewed';$('notes').value=r.notes||''}
function save(){const p=data.examples[+$('choose').value];if(!p)return;reviews[p.id]={pair_id:p.id,status:$('review').value,notes:$('notes').value};localStorage.setItem(key,JSON.stringify(reviews))}
$('choose').onchange=show;$('review').onchange=save;$('notes').oninput=save;$('export').onclick=()=>{const blob=new Blob([JSON.stringify({fingerprint:data.fingerprint,reviews:Object.values(reviews)},null,2)],{type:'application/json'});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='candidate_reviews.json';a.click();URL.revokeObjectURL(a.href)};show();</script>"""
    (args.output_dir / "index.html").write_text(page.replace("PAYLOAD", payload))
    print(json.dumps({k: v for k, v in summary.items() if k != "examples"}, indent=2), flush=True)
    print(f"Review: {args.output_dir / 'index.html'}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--examples-per-task", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clips", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--audit-progress", action="store_true")
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--dtw-pairs-dir", type=Path)
    args = parser.parse_args()
    if args.examples_per_task < 1:
        parser.error("examples-per-task must be positive")
    review(args)


if __name__ == "__main__":
    main()
