# FrameSamp memory data

Unit 7 prepares the data for a **FrameSamp + Modul memory-only baseline**.
Its intended objective is the existing action flow-matching loss. No memory
adherence loss, proposed-method loss mask, or retrieval mechanism is added.
Unit 8 adds [model, training-launcher and online-policy wiring](TRAINING.md#framesamp--modul-memory-baseline).
`train_libero_mem.py` uses the vanilla architecture by default; enable memory
explicitly with `--memory-cache-root`.

## Representation and reuse

The frozen encoder is the base GR00T N1.5 SigLIP vision tower and connector,
loaded without the language model or action head. Each stored front-view RGB
frame produces a 4×4 grid of 2048-dimensional tokens using mean pooling.
Video frames are read as stored: the converted LIBERO-Mem videos already have
the runtime orientation, so extraction does not rotate them again.

At training step `t`, FrameSamp uniformly selects up to 32 frames from the
observed prefix `0..t`, retaining the first and current frames. A short prefix
uses every available frame and pads the rest. This matches the existing
RoboMME baseline; future frames never enter a sample. Each sample supplies:

| Field | Shape | Loader dtype |
| --- | --- | --- |
| `static_image_emb` | `[512, 2048]` | float32 |
| `static_pos_emb` | `[512, 768]` | float32 |
| `static_mask` | `[512]` | bool |

`static_mask` indicates real versus padded memory tokens; it is **not a loss
mask**. Position embeddings encode original frame indices and spatial grid
positions. The cache defaults to float16 storage and bfloat16 encoder compute.
Historical robot states and actions are checked for provenance but are not
memory inputs. Current observations, state normalization and the 16-step action
targets still use the existing `LiberoDataConfig` behavior.

Storage, atomic publication/resume and memmap loading live in
[`gr00t/data/memory_cache.py`](../../gr00t/data/memory_cache.py) and
[`gr00t/data/memory_dataset.py`](../../gr00t/data/memory_dataset.py).
RoboMME and LIBERO-Mem share those components, the frozen encoder and FrameSamp
implementation. Source decoding and episode binding remain benchmark-specific.
Existing RoboMME entry points and cache format remain compatible.

## Build caches

Keep datasets unchanged. Put derived caches outside their dataset directories,
for example under `outputs/libero_mem_memory_features/`. Run from the GR00T
repository root with an active GPU allocation:

```bash
ALLOC=67919  # replace if this allocation has expired
PYTHON=/home/vhoangth2/miniconda3/envs/gr00t/bin/python

srun --jobid="$ALLOC" --overlap --ntasks=1 --cpus-per-task=2 --mem=10G \
  env PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 USE_TF=0 \
  "$PYTHON" scripts/cache_libero_mem_visual_features.py \
  --source /mnt/data/vhoangth2/datasets/libero_mem_fold_a_train \
  --output outputs/libero_mem_memory_features/fold_a \
  --batch-size 2 --gpu-memory-limit-gib 6
```

The small batch and 6 GiB allocator cap are suitable for sharing the current
training GPU. Extraction still competes for GPU compute. For a dedicated GPU,
the default batch size is 16 and the cap can be omitted.

Use the same command for these source/output pairs:

| Source | Cache suffix under `outputs/libero_mem_memory_features/` |
| --- | --- |
| `/mnt/data/vhoangth2/datasets/libero_mem_fold_a_train` | `fold_a` |
| `/mnt/data/vhoangth2/datasets/libero_mem_fold_b_train` | `fold_b` |
| `demo_data/libero_loso_clean/spatial` | `spatial` |
| `demo_data/libero_loso_clean/object` | `object` |
| `demo_data/libero_loso_clean/goal` | `goal` |
| `demo_data/libero_loso_clean/long` | `long` |

Add `--dry-run` for a metadata-only plan: it does not load Torch/model weights,
decode videos or create the cache. Add `--episode-indices 0` for a one-episode
smoke test in a separate output directory. Add `--resume` to continue an existing
cache with the **same source, episode selection and encoder settings**. A smoke
cache cannot be expanded into a full cache by changing the selection on resume.
Existing outputs otherwise fail rather than being overwritten.

The complete two-fold plus four-suite inventory has 594,741 frames, requiring
about **36.30 GiB** for float16 feature arrays, plus manifests and array headers.
This stores every source frame, rather than selecting 32 frames once: each
training anchor needs its own causal prefix selection.

By default extraction verifies first/middle/last frame features against fresh
encoder calls in their original batch context. Episodes are published atomically
and protected by a writer lock. Manifests bind encoder weights, preprocessing,
pooling, precision, dataset metadata, image content and physical vector hashes.
The training integration checks the loaded model against this signature before
training and keeps the cached encoder frozen.

## Load samples

```python
from examples.Libero_Mem.memory_dataset import LiberoMemMemoryDataset

dataset = LiberoMemMemoryDataset(
    "/mnt/data/vhoangth2/datasets/libero_mem_fold_a_train",
    memory_cache="outputs/libero_mem_memory_features/fold_a",
)
sample = dataset[0]
assert sample["static_image_emb"].shape == (512, 2048)
assert sample["static_mask"].sum() == 16  # first frame only
dataset.close()
```

Use the same class for auxiliary LIBERO with its corresponding cache. It works
with `LeRobotMixtureDataset`, including the existing primary-epoch sampler:
memory does not change the sample count, 50/50 batch composition or normalization
statistics. Spawned workers reopen read-only memmaps; checksums are verified on
first access in each process and open episodes are bounded by an LRU.

LIBERO-Mem bindings use stable task/demo identity, vector hashes, video hashes
and initial-state provenance instead of local episode numbers. Thus a canonical
all-task cache can also serve either reindexed fold. Only the selected fold's
episodes and statistics are used. Loading a copied fold does not reopen the
canonical dataset or original HDF5 files. Auxiliary caches are bound to their
task vocabulary and episode identity.

## Validation

`tests/test_libero_mem_memory_data.py` covers real MP4 decoding, reindexed folds,
auxiliary inputs, causal selection/padding, provenance and corruption rejection,
resume, source changes, pickling and a spawned two-worker co-training loader.
The existing RoboMME memory configuration/cache/dataset/training tests exercise
the shared refactor as well.

The local GPU smoke report is
`outputs/libero_mem_memory_smoke_unit7_verified/validation.json` (ignored by Git).
It encoded and verified one real LIBERO-Mem episode (162 frames) and one auxiliary
LIBERO episode (110 frames), then exhausted a finite two-worker mixture loader.
Batch shapes were `[2,512,2048]` and `[2,512,768]`; peak reserved encoder memory
was 0.895 GiB with batch size 2. This checks data/cache integration, not memory
model training or benchmark success. Full feature caches have not been launched.
