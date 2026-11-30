# Intra-trajectory hard negatives

This unit exports two **unreviewed candidate** pools from LIBERO-Mem training
demonstrations. Mining (unit 1) leaves training untouched. Opt-in retriever
training (unit 2, below) consumes either pool beside the original DTW loss.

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
negative budgets/loss weights when comparing objectives. The extra objective
can compete with DTW supervision; mining does not establish semantic negatives.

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
therefore differs substantially despite its similar size. Mining alone does
not rebalance negatives or optimize a model.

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

## Unit 2: opt-in retriever training

The existing retriever architecture and causal FrameSamp inputs are reused.
Training still reads both current cameras and the language instruction. Start
each ablation from the same frozen GR00T base and retriever seed as the naive
history baseline. This is a fresh 1,000-step retriever run, not policy training
or continued optimization of the existing history-retriever checkpoint.

The original sampler supplies the same ordered DTW positive batch and original
SimCLR denominator: 400 observations at the full recipe, with half the demo-pair
groups from LIBERO-Mem and half from auxiliary LIBERO. The wrapper appends up to
32 extra primary observations per optimizer step, one per selected anchor-row
by default. Negatives never enter the base SimCLR denominator. Thus the original
DTW portion remains 50/50; the total encoded observations including the extra
primary negatives are not 50/50. Repeated DTW anchor rows can receive repeated
negative IDs, and all counts refer to observation rows rather than unique IDs.

Only exact original positive frame IDs present in the mining grid are eligible;
there is no snapping or replacement of DTW positives. With the default
`--hard-negative-anchor-scope common`, anchors must have candidates in both
pools. Both settings use the smaller available count per anchor when more than
one negative is requested, matching anchors and counts for a fixed positive
batch/seed. `selected` instead measures each pool's full coverage and is not the
matched-coverage ablation. The miner's per-anchor cap still bounds candidates.
Budget is a maximum; a step can consume fewer negatives or none. A run that
never consumes any negatives fails rather than saving a completed checkpoint.

Sampling uses a separate RNG. Negative image augmentation also saves/restores
worker Python/NumPy/Torch CPU RNG states, preserving subsequent positive
sampling/augmentation. Each extra row loads **its own** current image, instruction
and causal prefix through the existing dataset. No progress audit or review
annotations are loaded. Additional training forwards naturally change dropout
draws; identical stochastic network activations to baseline are not promised.

For normalized learned embeddings, let `q` be the original anchor, `p` its
opposite-half DTW partner, and `n` a selected same-demo mined candidate:

```text
L_hard = mean softplus((dot(q,n) - dot(q,p) + margin) / temperature)
L_total = L_SimCLR + weight * L_hard
```

Defaults are `weight=0.1`, `temperature=0.1`, `margin=0.05`; the existing base
SimCLR temperature remains `0.01`. Similarity/loss arithmetic is FP32, while
retriever compute remains BF16. Both terms train the same history retriever;
GR00T stays frozen. This unit adds no policy adherence loss or policy module.

Before model loading, the launcher binds fold, primary dataset, both pool
checksums, encoder and history-cache signatures. Training additionally validates
every mined episode's source stamps, descriptor/action checksum, pair gates and
TRAIN-mixture-normalized actions. Its protocol records the entire objective
recipe, which later bank/policy stages inherit. The other four LIBERO datasets
continue to supply DTW positives but receive no intra-trajectory mined negatives.

### Train both fold-A settings

The full mining export and existing five feature caches are sufficient. Choose
fresh output directories; the launcher rejects an existing retriever root.
Run the two settings sequentially on the shared allocation:

```bash
cd /mnt/data/vhoangth2/repos/Isaac-GR00T-RA-VLA
GR00T_PY=/home/vhoangth2/miniconda3/envs/gr00t/bin/python
BASE_REPO=/mnt/data/vhoangth2/repos/Isaac-GR00T

train_hard_retriever() {
  local pool="$1" tag="$2"
  srun --jobid=67919 --overlap --ntasks=1 --cpus-per-task=3 --mem=48G \
    --chdir="$PWD" \
    env PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
        OPENBLAS_NUM_THREADS=1 USE_TF=0 USE_FLAX=0 HF_HUB_OFFLINE=1 \
        NO_ALBUMENTATIONS_UPDATE=1 TOKENIZERS_PARALLELISM=false \
    "$GR00T_PY" -u -m scripts.rag.libero_mem \
      --stage retriever --fold A --seed 42 \
      --retriever-path "outputs/retriever/libero_mem_hn_${tag}_fold_a_s42" \
      --auxiliary-root "$BASE_REPO/demo_data/libero_loso_clean" \
      --history-cache-root "$BASE_REPO/outputs/libero_mem_memory_features" \
      --hard-negative-export outputs/intra_traj_negatives/libero_mem_fold_a_s42 \
      --hard-negative-pool "$pool" --hard-negative-anchor-scope common \
      --hard-negative-budget 32 --hard-negatives-per-anchor 1 \
      --hard-negative-weight 0.1 --hard-negative-temperature 0.1 \
      --hard-negative-margin 0.05 \
      --num-iterations 1000 --num-trajs 10 --num-frames 20 --num-workers 2
}

train_hard_retriever visual_time vt
train_hard_retriever visual_time_action vta
```

Add `--dry-run` to inspect a plan without writing/loading a model. Optional
`--gpu-memory-fraction` caps the child allocator; leave it unset when the GPU is
dedicated. Change the allocation ID when needed. Full retriever logs are inside
each output root in `retriever.log`, and `metrics.jsonl` records total/SimCLR/hard
losses, counts, eligible rows, similarity gap, margin violations and the sampled
action-conflict fraction. `first_hard_negative_batch.json` records exact links,
candidate IDs and history shapes; `hard_negative_training.json` records validated
coverage; `completed.json` includes actual negative totals, frozen-base/gradient
checks, history weight changes and peak allocated/reserved VRAM.

After training, build **new keys** for each retriever. Reuse compatible frozen
payloads with the existing training/support-memory stages and `--reuse-memory`
pointing to the naive bank; old learned keys themselves cannot be reused. Keep
the same seed, selected demonstrations and frame stride. Bank stages inherit
the objective automatically, so omit `--hard-negative-export` there. Then run
the existing fixed retrieval audit with each new support bank and the same query
manifest, including history controls. Compare coverage and retrieval metrics
before training/evaluating a policy; this unit does not launch those full jobs.

### Unit-2 validation

On allocation 67919, both pools completed three real GPU optimizer steps with
80 original observations and a negative budget of eight. Both consumed 8/6/8
negatives, with matching first-batch anchor/DTW-partner indices and matching
per-step eligible counts. Losses/gradients were finite, history weights changed,
and the GR00T base stayed frozen without gradients. BF16 checkpoint save/reload
and masked-padding invariance reproduced embeddings exactly.

A full-batch Visual+Temporal smoke completed two steps with 400 original
observations plus 32 negatives each. Peak memory was 19.847 GiB allocated and
20.852 GiB reserved on H100; these are short-smoke measurements. A capped bank
build reused the naive bank payload and computed new keys for 45 tasks, three
demos per task, two frames per demo (270 candidates). The new bank inherited
the saved hard-negative recipe.

There are 47 passing CPU regression tests across mining, DTW sampling, history
encoding, the new objective/wrappers, provenance rejection and fold/bank recipes.
Lint and scoped whitespace checks pass. Runtime details are in the ignored
`outputs/libero_mem_hn_training_unit2/validation.json`. Smoke losses establish
pipeline correctness, not improved retrieval quality; full training and the
fixed held-out retrieval audit are still required.
