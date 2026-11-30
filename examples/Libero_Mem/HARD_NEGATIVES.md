# Intra-trajectory candidate mining: unit 1

This unit exports two **unreviewed candidate** pools from LIBERO-Mem training
demonstrations. It does not change retriever/policy training, DTW positives,
existing feature caches, checkpoints or support banks. Unit 2 will integrate a
selected pool into a training objective after inspecting candidate quality.

## Two settings

Both settings use the same frozen descriptors, frame grid and per-anchor cap:

| Pool | Selection |
|---|---|
| `visual_time.jsonl` | Similar current images and distant frame indices within one demo |
| `visual_time_action.jsonl` | The same visual/time gates plus sustained action-continuation disagreement |

The default miner consumes **no phase/progress labels**. Action-compatible pairs
remain in the first pool. The second pool is independently capped after its
action gate; filtering the first pool's capped pairs would incorrectly discard
other available action-conflicting candidates.

Defaults are a stride-four frame grid, full 16-step action chunks, absolute
frame gap >=32 (1.6 seconds at 20 FPS), mean camera cosine >=0.98, and each
camera cosine >=0.95. Each pool retains at most two candidates per anchor,
ranked by visual similarity with stable frame-index ties. Only full future
chunks are eligible; repeated end padding never enters the action metric.

Current-image descriptors are camera-wise means of the 16 frozen memory-vision
tokens. Front tokens reuse the existing history feature cache. Wrist tokens use
the same frozen vision/connector, deterministic memory preprocessing and storage
rounding; no language model or learned retriever is run. Descriptor similarity
is a proxy for visual ambiguity, not proof that policy inputs are indistinguishable.
`--views front` supports a CPU diagnostic but does not verify the wrist view.

The action-gated pool uses **training-mixture normalization** from the saved
retriever `metadata.pt`, through the existing LIBERO action transforms. It
requires chunk RMSE >=0.35 and at least half the future steps to have per-step
RMSE >=0.25. Both inequalities must survive every valid +/-2-frame shift of the
candidate chunk, reducing negatives created solely by small timing offsets.
These thresholds are explicit configurable heuristics, not semantic labels.

The exporter reads the retriever's saved primary training dataset/fold/cache
protocol; held-out tasks, Raw query demonstrations and the retrieval-audit query
set are not mining inputs. All auxiliary LIBERO data remain unchanged. Saved
episode IDs, stable source keys, initial-state fingerprints, source stamps,
cache checksums, normalization and implementation fingerprints bind the export.
Changing settings/sources/code requires a new output directory. Repeating an
identical command resumes completed per-episode artifacts without extracting
wrist features again. One writer is allowed per output directory.

## Run mining

From the RA-VLA checkout, using the existing allocation:

```bash
cd /mnt/data/vhoangth2/repos/Isaac-GR00T-RA-VLA
GR00T_PY=/home/vhoangth2/miniconda3/envs/gr00t/bin/python
RETRIEVER=outputs/retriever/libero_mem_history_fold_a_s42
NEGATIVES=outputs/intra_traj_negatives/libero_mem_fold_a_s42

srun --jobid=67919 --overlap --ntasks=1 --cpus-per-task=3 --mem=32G \
  --chdir="$PWD" \
  env PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
      OPENBLAS_NUM_THREADS=1 USE_TF=0 USE_FLAX=0 HF_HUB_OFFLINE=1 \
      NO_ALBUMENTATIONS_UPDATE=1 TOKENIZERS_PARALLELISM=false \
  "$GR00T_PY" -u -m scripts.rag.mine_intra_traj_negatives \
    --retriever-path "$RETRIEVER" --training-fold A --output-dir "$NEGATIVES"
```

Add `--dry-run` to validate the recipe without creating outputs/loading a model.
For a small run, choose a fresh output and add `--demos-per-task 2`. The GPU cap
defaults to 4 GiB and only frozen wrist extraction uses the GPU. Fold B requires
a retriever trained on B; passing the opposite fold is rejected.

Outputs include per-episode JSON and compressed descriptor/action NPZ files,
the two JSONL pools, `metadata.json` and `summary.json`. IDs have the form
`<stable episode key>:<anchor frame>:<candidate frame>`; both endpoints are in
the same episode and each query's history remains its causal prefix. Per-task
gate counts, eligible/covered anchors, common anchors and pair metrics permit
later count-matched training ablations. These are not demonstration banks.

## Inspect and optionally audit progress

The inspector reuses the existing DTW viewer's exact frame decoder. It creates
a standalone local HTML review with both cameras, past/current/future strips,
16-frame continuation MP4s, TRAIN-normalized action plots, scores and notes.
Review states (accept/reject/uncertain) are stored in the browser and can be
downloaded as JSON carrying the mining fingerprint. They do not modify pools
or automatically enable training.

```bash
srun --jobid=67919 --overlap --ntasks=1 --cpus-per-task=2 --mem=24G \
  --chdir="$PWD" \
  env PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
      OPENBLAS_NUM_THREADS=1 USE_TF=0 USE_FLAX=0 NO_ALBUMENTATIONS_UPDATE=1 \
  "$GR00T_PY" -u -m scripts.rag.inspect_intra_traj_negatives \
    --export-dir "$NEGATIVES" --output-dir "$NEGATIVES/inspection" \
    --examples-per-task 2 --audit-progress \
    --dtw-pairs-dir outputs/dtw_pairs/libero_mem_fold_a_unit2_smoke
```

Use a fresh inspection output. Omit `--audit-progress` to avoid annotations
entirely; omit `--dtw-pairs-dir` if no training-fold DTW export exists. Progress
audit reads only selected training task/demo entries for scoring after mining.
The source JSON contains both folds, but held-out entries are not used. The
existing label validator checks camera agreement, monotonicity, lengths,
instruction and exact initial-state identity. Annotation labels do not select
examples either; example selection is seeded within each task/pool.

Open `inspection/index.html` alongside its `assets/` directory, or serve the
inspection directory with `python -m http.server 8510 --bind 127.0.0.1` and
forward that port. Artifacts are self-contained and need no Streamlit service.
Use `--no-clips` for lighter static inspection. The progress audit is a separate
JSON file; it never rewrites either pool. A shared ordinal is not sufficient to
call a pair a false negative: the labels omit lift/place and fine motion phases.
Different ordinals also do not guarantee different short action continuations.
The optional DTW audit reports cross-progress positives in the finite existing
export; such positives may remain valid for the original action-alignment goal.

## Interpretation before training

Visual/time negatives may separate repeated cycles while also separating
functionally equivalent states or learning elapsed-time shortcuts. Action-gated
negatives focus on immediate continuation conflicts, may omit useful counting
signals, and are still affected by speed/trajectory variation. Compare both
settings with the fixed retrieval audit, elapsed-time/repeated-current controls,
and eventually policy rollouts. Report candidate/anchor coverage and match extra
negative budgets/loss weights when comparing objectives. The miner does not yet
resolve potentially competing DTW positive and temporal-negative supervision.

## Fold-A mining result

The full run on allocation 67919 completed all 483 training demos in 7.48 minutes,
peaking at 0.951 GiB allocated GPU memory (1.038 GiB reserved). The output is
`outputs/intra_traj_negatives/libero_mem_fold_a_s42`.

| Pool | Candidate pairs | Covered sampled anchors |
|---|---:|---:|
| Visual + Temporal | 67,474 | 34,002 |
| Visual + Temporal + Action | 62,217 | 31,626 |

The pools share 31,177 pair IDs and 31,626 anchors. Only 46.21% of selected
visual/time pairs pass the action gate; the independently selected action pool
therefore differs substantially despite its similar size. There is no global
negative rebalancing or model optimization in this unit.

All exported pair constraints and descriptor checksums passed validation;
re-mining ten saved episode arrays reproduced both pools exactly. Eight CPU
regression tests cover identical-action candidates, independent caps, wrist
verification, temporal-shift tolerance, determinism, full chunks, resume,
source/pair corruption and held-out-fold rejection. Smoke review assets were
checked for media presence and correct 16-frame continuation lengths.

Post-hoc completed-progress disagreement rates on T3/T5 are 79.38%/87.02% for
visual/time and 70.20%/84.33% for action-gated candidates. These are not semantic
negative precision. The small existing DTW export had 0/100 primary positive
pairs with different annotated progress; it does not cover all online DTW pairs.

See `RESULTS.md`, `validation.json`, `mining_summary.{png,pdf}` and
`inspection/index.html` for the aggregate report, checks, distribution plot and
20 seeded review examples with clips/action curves. Optional labels are stored
only in `inspection/progress_audit.json`; the two candidate pools are label-free.
