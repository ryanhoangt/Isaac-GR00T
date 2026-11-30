# History-conditioned demonstration banks

Naive-hybrid unit 3 connects the [history retriever](HISTORY_RETRIEVER.md) to the
existing bank builder. Each candidate key uses the candidate's current images
and instruction plus its own causal FrameSamp prefix, including the current
frame. Candidate `episode_ids` and `frame_ids` stay aligned with actions and
policy context. Current-only retrievers retain the original builder path.

The bank builder reads history geometry from the saved retriever checkpoint
and checks it against `history_training.json`. It does not reinterpret a YAML
file that might have changed since training. Frozen vision weights/signatures,
cache geometry, source vectors/video identities and selected episode bindings
are validated before key encoding. Manifests record retriever/config/metadata
fingerprints and the actual bank-history cache manifests and encoder identity.

## Reuse the existing policy context

With `--reuse-memory`, only `keys` are recomputed. Existing `pixel_values`,
`action`, `action_mask`, `backbone_features`, `backbone_attention_mask`,
`episode_ids`, `frame_ids`, and other payload tensors are copied and verified
bitwise after saving. The source bank is read-only; the output is a separate
file, without hard links. This avoids rerunning the frozen language backbone.
Current image/text embeddings still run through the frozen vision/text table
for the new retriever.

Reuse checks the complete source manifest, dataset metadata, original
retriever/normalization provenance, frozen base-model path, source files and
ordered candidate identities. Independently serialized `metadata.pt` files may
have different file hashes, so normalization compatibility compares their
decoded contents. Both file fingerprints remain recorded. The supported reuse
path requires the LIBERO instruction-keyed recipe and unchanged transforms.

A target bank can select a subset of source candidates, including a coarser
stride for a smoke test. Every requested episode/frame/instruction must exist
in the source bank; missing/reordered payload identities are rejected. Changing
the retriever dimension requires rebuilding context rather than reusing it.
Omit `--reuse-memory` to build all payload tensors using the existing encoder
with the new history-enabled dataset.

## Support history uses only selected Full demos

The training banks reuse the five completed training feature caches recorded
in the retriever's training protocol. The default support cache is:

```text
outputs/retriever/libero_mem_history_fold_a_s42/history_features/support_fold_b/
```

On the first support-bank build, the frozen vision encoder creates a cache for
the exact selected Full support demos: 15 demos for three per held-out task.
Every selected demo is encoded at all source frames, even when bank keys use a
stride or smoke cap. Thus a key at frame 64 samples the prefix 0–64 rather than
only earlier strided bank candidates. Raw unseen query trajectories are not
cached or passed to inference. Source-audit checks remain in the fold launcher.

The cache is reused by subsequent builds with the same selection. Partial
extraction resumes verified episodes automatically. `--support-history-cache`
can select an existing complete fold cache or a selected-demo cache; insufficient
coverage is rejected. A selected-demo cache cannot be used as a full training
cache. No complete fold-B dataset extraction is needed for fold-A support.

## Build full fold-A banks

Run sequentially from the RA-VLA checkout. The retriever has already completed
1,000 steps. These commands use the original selection (seed 42, three demos
per bank, stride four) and new output files under the history retriever root.

```bash
cd /mnt/data/vhoangth2/repos/Isaac-GR00T-RA-VLA
export PYTHONPATH="$PWD"
GR00T_PY=/home/vhoangth2/miniconda3/envs/gr00t/bin/python
AUX_ROOT=/mnt/data/vhoangth2/repos/Isaac-GR00T/demo_data/libero_loso_clean
RETRIEVER=outputs/retriever/libero_mem_history_fold_a_s42
OLD_RETRIEVER=outputs/retriever/libero_mem_fold_a_s42
AUDIT=/mnt/data/vhoangth2/repos/Isaac-GR00T/outputs/libero_mem_source_audit_unit1_verified.json

srun --jobid=67919 --overlap --ntasks=1 --cpus-per-task=2 --mem=32G \
  env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
      USE_TF=0 USE_FLAX=0 HF_HUB_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1 \
      TOKENIZERS_PARALLELISM=false \
  "$GR00T_PY" -u -m scripts.rag.libero_mem \
    --stage training-memory --fold A --retriever-path "$RETRIEVER" \
    --auxiliary-root "$AUX_ROOT" --seed 42 \
    --reuse-memory "$OLD_RETRIEVER/libero_mem_train.pt" \
    --num-trajs-per-task 3 --frame-stride 4 --batch-size 4 \
    --gpu-memory-fraction 0.15

srun --jobid=67919 --overlap --ntasks=1 --cpus-per-task=2 --mem=24G \
  env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
      USE_TF=0 USE_FLAX=0 HF_HUB_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1 \
      TOKENIZERS_PARALLELISM=false \
  "$GR00T_PY" -u -m scripts.rag.libero_mem \
    --stage support-memory --fold A --retriever-path "$RETRIEVER" \
    --auxiliary-root "$AUX_ROOT" --source-audit "$AUDIT" --seed 42 \
    --reuse-memory "$OLD_RETRIEVER/libero_mem_support.pt" \
    --num-trajs-per-task 3 --frame-stride 4 --batch-size 4 \
    --gpu-memory-fraction 0.15
```

Outputs are `$RETRIEVER/libero_mem_train.pt` / `.json` (45 banks, 135 demos,
6,245 candidates for the current data) and `libero_mem_support.pt` / `.json`
(five banks, 15 demos, 1,341 candidates). The copied payload files together
require about 25 GiB. Existing outputs are refused. Logs are
`training-memory.log` and `support-memory.log`; each manifest records completed
banks and ends with `status: complete` or `failed`.

Append `--dry-run` to inspect the fold recipe without encoding or creating
output. For a capped smoke build, use a separate `--memory-name` and
`--max-frames-per-demo`; capped banks are not valid for full training/evaluation.
Bank encoding does not resume partial output banks: keep a failed manifest for
inspection and choose a fresh output stem. The selected-demo feature extraction
has its own resumable episode cache.

## Validation and remaining integration

The GPU smoke uses the fully trained history retriever and covers all 45
training and five support banks with at most two candidates/demo, stride 64.
The separate names are `libero_mem_train_unit3_smoke` and
`libero_mem_support_unit3_smoke`. They are capped validation artifacts, not the
full production banks above. The complete selected support feature cache
contains 15 demos and 5,340 frames and can be reused for full support keys.

Direct fresh encoding checks frames 0 and 64 in one demo per training source
and every held-out task. It compares raw-image/action preprocessing, keys,
valid backbone context and retrieval action lookup, and verifies that sampling
the cached full episode gives exactly the same history as sampling only the
observed prefix. Aggregate evidence is in
`outputs/libero_mem_history_banks_unit3/validation.json`.

Units 4 and 5 add history to the action policy and online serving. The existing
current-only RA-VLA checkpoints continue to use their original banks. The new
history-key banks are inputs for the upcoming naive policy integration.
