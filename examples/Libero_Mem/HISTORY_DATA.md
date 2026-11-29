# Shared FrameSamp history infrastructure

This is naive-hybrid unit 1. It ports the existing GR00T FrameSamp data/cache
components into RA-VLA and removes their dependency on RoboMME example modules.
It does not change the retriever, action head, losses or existing training/eval
launchers. Subsequent units add history-conditioned retrieval, bank keys, policy
concatenation and online serving.

## Representation and causal boundary

The frozen N1.5 SigLIP vision tower and connector encode each front-view frame
into a 4x4 grid of 2048-dimensional tokens. Memory preprocessing is deterministic
224x224 resize-with-padding and normalization, with no image augmentation. Stored
LIBERO videos already have the runtime orientation and are not rotated again.

The existing FrameSamp convention is the observed prefix **0 through t,
including the current frame**. Uniform sampling selects up to 32 frames and
retains the first/current endpoints; short prefixes use all observed frames and
right-pad to the token budget. This preserves the memory-only baseline rather
than introducing a different history convention during the port. Future frames
and total episode length do not affect the selected prefix. Positions encode
original frame indices and 4x4 spatial grid centers, not sampled slot numbers or
normalized future progress.

| Field | Default shape | Dtype |
| --- | --- | --- |
| `static_image_emb` | `[512,2048]` | float32 |
| `static_pos_emb` | `[512,768]` | float32 |
| `static_mask` | `[512]` | bool |

The position features are concatenated 3D sine/cosine features. This unit does
not introduce RoPE or another attention implementation into the retriever.
`static_mask` distinguishes observed and padded tokens; it is not an adherence
loss mask. Historical states/actions are validated for provenance, not passed
as history inputs.

## Shared components

| Component | Responsibility |
| --- | --- |
| `gr00t/data/memory_config.py` | Config validation, causal sampling, position features, `OnlineFrameMemory` |
| `gr00t/data/config/framesamp-history.yaml` | Default FrameSamp data settings |
| `gr00t/data/visual_features.py` | Frozen vision-only loading, preprocessing, pooling and encoder signatures |
| `gr00t/data/memory_cache.py` | Atomic episode publication, checksums, resumable extraction and read-only memmaps |
| `gr00t/data/memory_dataset.py` | Shared cache binding and bounded feature-map LRU |
| `gr00t/data/memory_transform.py` | Preserve history fields through GR00T transforms |
| `examples/Libero_Mem/feature_cache.py` | LIBERO video/provenance adapter |
| `examples/Libero_Mem/memory_dataset.py` | Stable LIBERO-Mem/fold and auxiliary episode binding |

The LIBERO history dataset also reuses RA-VLA's bounded video decoder with exact
integer frame indices. Feature maps and decoded videos have separate limits;
spawned workers reopen their own maps and do not serialize decoded video arrays.
History samples do not change dataset length, action targets, normalization or
primary-epoch 50/50 mixture semantics.

The default `integration_type: context` describes the intended history consumer;
no policy path is enabled by loading it. The old `modulation` config schema is
accepted for data/cache compatibility. Its attention/fusion fields are retained
as compatibility metadata and do not instantiate a model here. The historical
preprocessing version string `robomme_memory_rgb_v1` is also retained because it
is part of existing cache fingerprints.

`OnlineFrameMemory` provides a reusable buffer, not an RPC/policy integration.
It publishes a prefix only after all appended frames encode successfully,
quantizes to the training storage dtype, and clears its visible length on reset.
It retains the observed features up to an explicit episode-frame limit so exact
uniform resampling remains possible; the *model input* is capped at 512 tokens.

## Reuse existing feature caches

The completed caches are shared read-only at:

```text
/mnt/data/vhoangth2/repos/Isaac-GR00T/outputs/libero_mem_memory_features/
  fold_a/
  spatial/
  object/
  goal/
  long/
```

No copying or hard links are needed. Loader bindings verify stable episode keys,
initial-state provenance, physical-vector hashes and video content. A canonical
all-task cache can bind either reindexed fold when it covers those episodes;
the existing fold-A-only cache cannot supply fold B. Partial smoke caches cannot
stand in for a full training cache.

```python
from examples.Libero_Mem.memory_dataset import LiberoMemMemoryDataset

data = LiberoMemMemoryDataset(
    "/mnt/data/vhoangth2/datasets/libero_mem_fold_a_train",
    memory_cache="/mnt/data/vhoangth2/repos/Isaac-GR00T/outputs/libero_mem_memory_features/fold_a",
    video_backend="torchvision_av",
    max_open_episodes=2,
    video_cache_size=2,
)
sample = data[0]
assert sample["static_image_emb"].shape == (512, 2048)
data.close()
```

Use the corresponding source/cache for auxiliary LIBERO. Both cache/model
settings must match before later retriever/policy integration. Existing RA-VLA
retrieval banks are a separate artifact: their old keys will need rebuilding
when the retrieval encoder changes.

## Build a new cache when needed

From the RA-VLA checkout, metadata-only preview does not load model weights,
decode video or create output:

```bash
cd /mnt/data/vhoangth2/repos/Isaac-GR00T-RA-VLA

srun --jobid=67919 --overlap --ntasks=1 --cpus-per-task=2 --mem=8G \
  env PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 \
      OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 USE_TF=0 USE_FLAX=0 \
  /home/vhoangth2/miniconda3/envs/gr00t/bin/python \
    scripts/cache_libero_mem_visual_features.py \
    --source /mnt/data/vhoangth2/datasets/libero_mem_fold_a_train \
    --output outputs/history_cache_preview --episode-indices 0 --dry-run
```

Remove `--dry-run` to extract, adding `--batch-size 16 --gpu-memory-limit-gib 6`
when sharing the current allocation. Omit `--episode-indices` for full coverage.
Use a fresh output path. `--resume` accepts the same episode selection, source
and encoder settings and reuses verified completed episodes. Extraction loads
only frozen vision/connector weights, not the language model or action head.

Features are float16 on disk by default and float32 at the loader interface;
encoder compute remains BF16. Cache verification compares direct features in
the same batch context used for extraction. **BF16 features can vary with batch
shape/layout**, even with identical weights and signatures. Matching the original
extraction batch size is needed for strict old/new numeric comparisons. Online
batch-one comparisons are checked against the baseline batch-one implementation
separately; no bitwise equality across different batch shapes is promised.

## Port provenance and validation

Data/cache components reuse the GR00T implementation from `994b46f`; frozen
vision loading and version-aware signatures derive from `9b1786e` and
`6da063c`. Model modulation, memory-only trainers and HTTP memory policies are
not ported. Existing RA-VLA training/serving entry points retain their behavior.

Tests cover source timestamps, future-frame exclusion, short-prefix padding,
offline/online sampling, atomic append/reset, real MP4 decoding, both reindexed
folds, auxiliary caches, source/corruption rejection, extraction resume, spawned
BC loading, bounded video caches and metadata-only CLI preview.

```bash
srun --jobid=67919 --overlap --ntasks=1 --cpus-per-task=2 --mem=12G \
  env PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 \
      OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 USE_TF=0 USE_FLAX=0 \
      NO_ALBUMENTATIONS_UPDATE=1 \
  /home/vhoangth2/miniconda3/envs/gr00t/bin/python -m pytest -q \
    tests/test_history_config.py tests/test_history_buffer.py \
    tests/test_memory_visual_features.py tests/test_libero_mem_history_data.py
```

The real-data GPU smoke artifacts are in
`outputs/libero_mem_history_infra_unit1/validation.json`. They check old-cache
compatibility, verified extraction/resume, direct vision features and real
LIBERO-Mem/auxiliary history samples. They do not train a history retriever.


Local validation on allocation `67919` passed 101 regression cases; one existing
Streamlit UI case was skipped in the training environment. Lint passed. The GPU
smoke verified 162 real frames, first/middle/last direct feature checks, cache
resume without re-encoding, and real fold-A/auxiliary sample loading. All five
existing cache encoder signatures matched; the reproduced batch-16 cache was
numerically identical to its baseline counterpart. Encoder peak allocated CUDA
memory was 0.95 GiB (reserved 1.04 GiB).

For the eight-frame live prefix, batch-one feature values matched the old
baseline implementation exactly when batch and input layout matched. Positions
and masks matched offline exactly. Live batch one versus cached batch sixteen
had approximately 1.17% relative L2 feature difference in this sample; that
batch/layout sensitivity is inherited from the BF16 extraction path rather than
introduced by this port. This smoke does not establish a universal numeric
bound or assess retriever/policy quality.
