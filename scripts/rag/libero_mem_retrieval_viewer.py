"""LIBERO-Mem audit mode for the shared Streamlit retrieval explorer."""

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from scripts.rag import libero_mem_retrieval_viewer_data as data
from scripts.rag import retrieval_viewer_data as media


@st.cache_data(max_entries=4, show_spinner=False)
def load_plan(path, token):
    return data.read_plan(path)


@st.cache_data(max_entries=8, show_spinner=False)
def load_candidates(path, token, task, plan):
    return data.read_candidates(path, task, plan)


@st.cache_data(max_entries=8, show_spinner=False)
def load_observations(path, token, episode, plan, digest, candidates):
    return data.read_observations(path, episode, plan, digest, candidates)


@st.cache_data(max_entries=64, show_spinner=False)
def load_frames(record, token, frames, camera):
    return data.read_source_frames(record, frames, camera)


def images(plan, episode, frames, camera):
    record = plan["episodes"][str(episode)]
    source = media.resolve_path(record["mapping"]["source_file"])
    return load_frames(record, media.file_token(source), tuple(frames), camera)


def move_query(delta, count):
    st.session_state.audit_query = min(max(st.session_state.audit_query + delta, 0), count - 1)


def progress_timeline(plan, candidates, grouped, models, serving, frame):
    rows = []
    for query_frame, records in sorted(grouped.items()):
        rows.append({"frame": query_frame, "progress": records["current"]["progress"], "source": "Query"})
        for model in models:
            candidate = data.ranking(plan, candidates, records[model], serving)[0]
            rows.append(
                {"frame": query_frame, "progress": candidate["progress"], "source": data.model_label(model)}
            )
    table = pd.DataFrame(rows)
    lines = (
        alt.Chart(table)
        .mark_line(point=True)
        .encode(
            x=alt.X("frame:Q", title="Query source frame"),
            y=alt.Y("progress:Q", title="Completed subgoals", axis=alt.Axis(tickMinStep=1)),
            color=alt.Color("source:N", title=None),
            tooltip=["frame:Q", "source:N", "progress:Q"],
        )
    )
    rule = alt.Chart(pd.DataFrame({"frame": [frame]})).mark_rule(color="#666666").encode(x="frame:Q")
    st.altair_chart((lines + rule).properties(height=220), use_container_width=True)
    st.caption(
        "Only audited query frames are shown. Lines connect these samples; intermediate retrievals were not measured."
    )


def audit_view(default_directory):
    st.caption("Compare saved retriever rankings on held-out LIBERO-Mem expert demonstrations.")
    with st.sidebar:
        st.header("Audit selection")
        root = st.text_input("Audit directory", default_directory)
        if st.button("Refresh audits"):
            load_plan.clear()
            load_candidates.clear()
            load_observations.clear()
            load_frames.clear()
        directories = data.discover_audits(root)
        if not directories:
            st.info(
                "No LIBERO-Mem audits found. Select an audit directory containing plan.json and observations/."
            )
            st.stop()
        directory = st.selectbox("Audit run", directories, format_func=lambda p: Path(p).name)
        directory = Path(directory)
        plan, digest = load_plan(str(directory), media.file_token(directory / "plan.json"))
        tasks = {t["task_number"]: t for t in plan["tasks"]}
        task = st.selectbox("Task", list(tasks), format_func=lambda t: f"T{t}: {tasks[t]['instruction']}")
        available = [
            ep
            for ep in tasks[task]["query_episodes"]
            if (directory / f"observations/episode_{ep:06d}.json").is_file()
        ]
        if not available:
            st.info("No saved query rankings for this task yet.")
            st.stop()
        episode = st.selectbox(
            "Query demonstration",
            available,
            format_func=lambda ep: f"{plan['episodes'][str(ep)]['mapping']['source_demo_id']} · episode {ep}",
        )
        candidate_path = directory / f"candidates_T{task}.npz"
        candidates = load_candidates(str(directory), media.file_token(candidate_path), task, plan)
        observations_path = directory / f"observations/episode_{episode:06d}.json"
        grouped = load_observations(
            str(directory), media.file_token(observations_path), episode, plan, digest, candidates
        )
        available_models = list(next(iter(grouped.values())))
        defaults = [m for m in ("current", "history", "hn_vt", "hn_vta") if m in available_models]
        models = st.multiselect(
            "Retrievers / controls", available_models, default=defaults, format_func=data.model_label
        )
        if not models:
            st.info("Select at least one retriever.")
            st.stop()
        serving = st.radio("Ranking", ["Audit top-5", "Serving top-1"], horizontal=True) == "Serving top-1"
        selection = st.selectbox("Query filter", data.FILTERS)
        frames = data.filter_frames(grouped, candidates, models, selection, serving)
        if not frames:
            st.info("No queries match this filter in the selected demonstration.")
            st.stop()
        camera = st.radio("Camera", ["Both", "External", "Wrist"], horizontal=True, key="audit_camera")
        max_k = min(len(grouped[f][m]["top5"]) for f in frames for m in models)
        display_k = 1 if serving else st.number_input("Retrieved candidates shown", 1, max_k, min(3, max_k))
        show_history = st.checkbox("Show sampled query history", value=False)

    context = (str(directory), digest, episode, tuple(frames), serving)
    if st.session_state.get("audit_query_context") != context:
        st.session_state.audit_query_context = context
        st.session_state.audit_query = 0
    count = len(frames)
    st.session_state.audit_query = min(st.session_state.audit_query, count - 1)
    navigation = st.columns([1, 7, 1])
    navigation[0].button(
        "← Previous",
        on_click=move_query,
        args=(-1, count),
        disabled=st.session_state.audit_query == 0,
        use_container_width=True,
    )
    with navigation[1]:
        if count > 1:
            st.slider("Audit query (zero-based)", 0, count - 1, key="audit_query")
        else:
            st.caption("One query matches the current selection")
    navigation[2].button(
        "Next →",
        on_click=move_query,
        args=(1, count),
        disabled=st.session_state.audit_query == count - 1,
        use_container_width=True,
    )
    frame = frames[st.session_state.audit_query]
    record = plan["episodes"][str(episode)]
    total, progress = data.TOTALS[task], record["progress"][frame]
    st.subheader(f"T{task} · {tasks[task]['instruction']}")
    st.info(
        "Teacher-forced Full-demo audit, not policy rollouts. Progress labels are used only for selection/scoring. "
        "Matching progress alone does not establish useful actions or successful control."
    )
    st.caption(
        f"Train {plan['training_fold']} → held-out {plan['evaluation_fold']} · "
        f"{len(tasks[task]['support_episodes'])} fixed support demos · {len(candidates['frame_ids'])} candidates"
    )
    left, right = st.columns([1, 2])
    with left:
        st.markdown("**Query observation**")
        st.image(images(plan, episode, [frame], camera)[0], use_container_width=True)
    with right:
        st.metric("Query progress", f"{progress}/{total} completed")
        st.caption(
            f"{record['mapping']['source_demo_id']} · episode {episode} · frame {frame} · query {st.session_state.audit_query + 1}/{count}"
        )
        st.caption(str(record["progress_descriptions"][frame]))
        if serving:
            st.caption(
                "Exact saved serving-style BF16 top-1 indices. Serving scores and the full serving top-5 were not saved."
            )
        else:
            st.caption(
                "Saved FP32 cosine top-5 with stable bank-row ties. Serving-style BF16 top-1 can differ; "
                "switch Ranking to inspect it. Scores are not calibrated confidence or directly comparable across retrievers."
            )
        if "elapsed_time" in models:
            st.caption("Elapsed-time scores are negative absolute frame distance, not cosine similarity.")

    if show_history:
        indices = data.history_indices(plan, frame)
        displayed = [
            indices[i] for i in np.unique(np.linspace(0, len(indices) - 1, min(8, len(indices)), dtype=int))
        ]
        st.markdown("**Observed query prefix**")
        st.caption(
            f"Showing {len(displayed)} of {len(indices)} sampled frames, all at or before the query. "
            "These are the uncorrupted front-view history frames; controls replace or reorder their content."
        )
        columns = st.columns(len(displayed))
        for column, f, rgb in zip(columns, displayed, images(plan, episode, displayed, "External")):
            column.image(rgb, caption=f"f{f} · {record['progress'][f]}/{total}", use_container_width=True)

    st.subheader("Retrieved support observations")
    all_rankings = []
    for start in range(0, len(models), 4):
        columns = st.columns(min(4, len(models) - start))
        for column, model in zip(columns, models[start : start + 4]):
            row = grouped[frame][model]
            ranked = data.ranking(plan, candidates, row, serving)
            all_rankings.extend(ranked)
            with column:
                st.markdown(f"**{data.model_label(model)}**")
                label = "Top-1 progress match" if ranked[0]["progress_match"] else "Top-1 progress mismatch"
                (st.success if ranked[0]["progress_match"] else st.warning)(label)
                for item in ranked[:display_k]:
                    with st.container(border=True):
                        st.markdown(f"**#{item['rank']} · {item['progress']}/{item['total']} completed**")
                        if item["score"] is not None:
                            st.caption(
                                f"{'Time score' if model == 'elapsed_time' else 'Cosine'} {item['score']:.5f}"
                            )
                        st.image(
                            images(plan, item["episode_index"], [item["frame_index"]], camera)[0],
                            use_container_width=True,
                        )
                        st.caption(
                            f"{item['source_demo']} · frame {item['frame_index']} · bank row {item['candidate_row']}"
                        )
                        if not item["chunk_valid"]:
                            st.caption("Near demo end: full future action chunk unavailable.")
                if not serving and row["deployment_bf16_top1"] != row["top5"][0]:
                    item = data.candidate_record(plan, candidates, row["deployment_bf16_top1"])
                    st.caption(
                        f"Serving top-1 differs: {item['source_demo']} f{item['frame_index']} "
                        f"({item['progress']}/{item['total']})."
                    )
    with st.expander("Retrieved progress across this demonstration"):
        progress_timeline(plan, candidates, grouped, models, serving, frame)
    with st.expander("Ranking table and provenance"):
        table = pd.DataFrame(all_rankings)
        st.dataframe(table, hide_index=True, use_container_width=True)
        st.download_button(
            "Download query rankings (CSV)",
            table.to_csv(index=False),
            file_name=f"T{task}_episode_{episode:06d}_frame_{frame}_rankings.csv",
            mime="text/csv",
        )
        st.json(
            {
                "audit": str(directory),
                "plan_sha256": digest,
                "query": record["mapping"],
                "frame": frame,
                "ranking": "serving_bf16_top1" if serving else "audit_fp32_cosine_top5",
                "rows": {model: grouped[frame][model] for model in models},
            },
            expanded=False,
        )
