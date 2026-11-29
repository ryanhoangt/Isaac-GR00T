# History-conditioned retriever

Naive-hybrid unit 2 extends the existing RA-VLA retriever with causal visual
history. Unit 1 supplies the [shared FrameSamp data/cache](HISTORY_DATA.md).
The action policy and rollout server are integrated in later units.

## Model and training

For each observation, the existing frozen Eagle vision tower and text embedding
table produce current image/text tokens (both cameras and the language
instruction). This is the existing RA-VLA **pre-LLM** representation; the frozen
language transformer is not run on history tokens.

The retriever projects current tokens and history image features separately to
512 dimensions. It adds a learned projection of the history's 3D temporal/spatial
sine/cosine positions and learned current/history stream embeddings. It
concatenates the streams, runs the existing two-layer BERT encoder, takes a
masked mean across both streams, and L2-normalizes to produce `z`. The default
history budget remains 512 tokens, or up to 32 front-view frames.

Both sides of every DTW pair receive **their own demonstration's observed
prefix, including their respective current frame**. No future frame, historical
action/state, normalized future progress, or total demonstration length enters
the history representation. Valid current/history tokens can attend to each
other; causality is enforced by constructing the prefix before encoding.
Padding is excluded from attention keys and pooling. Temporal positions are
source frame indices rather than sampled slot IDs.

The raw-action DTW positives, opposite-half SimCLR targets, temperature, and
50/50 primary/auxiliary pair-group sampler are unchanged. There are no new hard
negatives, memory adherence loss, or policy fusion in this unit. Full retriever
training still means 1,000 optimizer steps by default, with 400 observations
per step for `num-trajs=10`, `num-frames=20`.

## Compatibility and provenance

History is opt-in through `--history-cache-root`. Without it, the original
retriever recipe and version-1 fold protocol remain available. Existing
retriever checkpoints without `history_config` load without extra weights.
A history checkpoint stores the complete FrameSamp configuration and requires
all three history input fields; it cannot silently fall back to current-only
encoding. Conversely, current-only checkpoints reject history inputs.

The launcher uses `LiberoMemMemoryDataConfig` and the existing history dataset.
All five caches must be complete with compatible encoder identities and feature
geometry. Dataset adapters validate source episodes/videos/vectors. The frozen
training backbone is checked against every cache's extraction signature before
training. `history_training.json` and the version-2 `libero_mem_protocol.json`
record cache paths, manifest hashes, encoder identity and resolved history
settings. Workers use spawn and reopen their own bounded video/feature caches.

The low-level trainer also accepts `--history-caches` in dataset-path order,
`--memory-config`, and a data config that preserves history fields. The fold
launcher supplies these together; prefer it for LIBERO-Mem experiments.

## Train fold A

The existing five feature caches are reused read-only. Run from the RA-VLA
checkout, choosing a fresh retriever output path:

```bash
cd /mnt/data/vhoangth2/repos/Isaac-GR00T-RA-VLA
export PYTHONPATH="$PWD"
GR00T_PY=/home/vhoangth2/miniconda3/envs/gr00t/bin/python
AUX_ROOT=/mnt/data/vhoangth2/repos/Isaac-GR00T/demo_data/libero_loso_clean
HISTORY_ROOT=/mnt/data/vhoangth2/repos/Isaac-GR00T/outputs/libero_mem_memory_features
RETRIEVER=outputs/retriever/libero_mem_history_fold_a_s42

srun --jobid=67919 --overlap --ntasks=1 --cpus-per-task=4 --mem=32G \
  env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
      USE_TF=0 USE_FLAX=0 HF_HUB_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1 \
      TOKENIZERS_PARALLELISM=false \
  "$GR00T_PY" -u -m scripts.rag.libero_mem \
    --stage retriever --fold A --retriever-path "$RETRIEVER" \
    --auxiliary-root "$AUX_ROOT" --history-cache-root "$HISTORY_ROOT" \
    --seed 42 --num-trajs 10 --num-frames 20 \
    --num-iterations 1000 --num-workers 2
```

Append `--dry-run` for metadata-only planning without creating output. The
subprocess log is `$RETRIEVER/retriever.log`; `metrics.jsonl` records each step's
loss, gradient norm, learning rate and observation count. Weights are saved at
the end; optimizer-state resume is not implemented in this retriever trainer.
For fold B, first build a complete `fold_b` feature cache and use a fresh fold-B
retriever path. Held-out fold data are not a retriever training source.

## BF16 sensitivity diagnostic

This compares vision features extracted in batches of one and sixteen, then
measures embedding drift, cosine-score changes and top-1 agreement while
holding current image/text tokens and candidate keys fixed. It also compares
recomputed batch-16 features against the existing cache. Both fresh feature
variants are quantized to the cache's storage dtype before encoding history.

```bash
srun --jobid=67919 --overlap --ntasks=1 --cpus-per-task=2 --mem=16G \
  env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
      USE_TF=0 USE_FLAX=0 HF_HUB_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1 \
  "$GR00T_PY" -u -m scripts.rag.diagnose_history_retriever \
    --retriever-path "$RETRIEVER" \
    --dataset-path /mnt/data/vhoangth2/datasets/libero_mem_fold_a_train \
    --feature-cache "$HISTORY_ROOT/fold_a" \
    --output "$RETRIEVER/bf16_diagnostic.json"
```

The diagnostic uses the first two demonstrations of one training instruction:
four query frames and sixteen uniformly selected frames in the other demo.
`--query-frames`, `--candidates`, and `--batch-size` customize this inspection.
This is a small sensitivity check, not a retrieval-accuracy or rollout-success
measurement. Rerun it after full training; smoke weights do not establish
numerical robustness of the trained model.

## Remaining integration

Production training/support bank keys must be rebuilt with history-conditioned
embeddings in unit 3. The old current-only keys cannot be reused with this
checkpoint. This launcher rejects bank stages for history checkpoints until
that integration is implemented. Later units add policy history concatenation
and online episode history/reset handling.

## Local validation

Allocation `67919` passed 192 regression tests; one pre-existing Streamlit UI
test was skipped because its dependency is absent from the training environment.
Checks include legacy checkpoint reload and numeric equivalence, history
checkpoint reload, gradients through both projections and stream embeddings,
history/position influence on `z`, padding invariance including NaN padding,
fold/cache binding, sampler ordering, and existing bank/policy/serving behavior.

Real-data smoke artifacts:

- `outputs/retriever/libero_mem_history_unit2_smoke/`: three optimizer steps,
  eight observations per step, spawned workers, complete five-source dataset
  bindings. Both current and history projections updated; the base model
  remained frozen without gradients. Peak allocated CUDA memory: 5.50 GiB.
- `outputs/retriever/libero_mem_history_unit2_batch400_smoke/`: one optimizer
  step with the full 400-observation recipe, ten DTW demo-pair groups with
  exactly five primary and five auxiliary groups. Finite loss/gradients and
  weight updates; peak allocated CUDA memory: 19.85 GiB. This is a smoke
  measurement, not a bound on all batches in full training.
- `outputs/retriever/libero_mem_history_unit2_smoke/bf16_diagnostic.json`:
  64 real frames, four queries and sixteen candidates using three-step smoke
  weights. Recomputed batch-16 features matched the cache exactly. Batch-one
  versus batch-sixteen features differed by 1.15% relative L2; normalized
  embeddings differed by 0.1604%, maximum cosine-score difference was
  `7.13e-5`, and all four queries retained top-1. This limited diagnostic
  does not establish robustness after full training or across all tasks.

The aggregate evidence is recorded in
`outputs/libero_mem_history_retriever_unit2/validation.json`.
