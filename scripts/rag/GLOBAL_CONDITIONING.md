# Gated global conditioning in RA-VLA

Step 3 connects the Global Task Perceiver to the RA-VLA action head. A separate
global cross-attention residual follows each existing cross-attention block
(eight sites in the released 16-block DiT). Each residual has a scalar
`tanh(gate)` initialized to zero. Its output projection has normal nonzero
initialization, so action loss can start opening the gate.

The original local conditioning, retrieved-action tokens, flow initialization,
action horizon and denoising schedule are retained. A local RA-VLA model has
no global modules until explicitly enabled. The global path currently uses
top-k=1.

## Warm start and inputs

The training runner now starts from **GR00T base**; see [TRAIN_GL_VLA.md](TRAIN_GL_VLA.md).
The low-level example below remains useful for testing a local RA-VLA warm start.

Load the local checkpoint first, then add global modules **before constructing
the optimizer**. This preserves the pretrained local weights:

```python
import torch
from gr00t.rag.ravla import RAVLA
from gr00t.rag.global_context import collate_global_demonstrations

vla = RAVLA.from_pretrained(
    "ra-vla-official-assets/ravla/ravla/libero_gos/checkpoint_3",
    torch_dtype=torch.bfloat16, device_map="cuda",
)
vla.enable_global_context()
```

For each query, the caller supplies the complete demo corresponding to its
retrieved local segment. Given `records_for_retrieved_segments` in query order
and a normal transformed RA-VLA `batch`:

```python
batch["global_context"] = collate_global_demonstrations(records_for_retrieved_segments)
losses = vla(batch)
```

The existing retrieval components must also be attached with
`set_retrieval_components`. Attach a step-1 feature cache with
`set_global_memory(cache)` to look up source demos automatically from the same
top-1 indices used for local retrieval. With automatic lookup, do not also
supply manual global inputs. The new training runner attaches both memories;
the old training launcher does not. For cached-token serving/evaluation, see
[EVAL_GL_VLA.md](EVAL_GL_VLA.md).

The Perceiver runs inside the action head, outside retrieval's `no_grad` block.
Support positions retain FP32 precision even when the policy uses BF16.
Global tokens are computed once per action chunk and reused across denoising
steps. The inherited adherence pass pairs each irrelevant local context with
its own global tokens by applying the same batch roll; no additional negative
sampling or global-only swapping is introduced.

Alternatively, supply `batch["global_tokens"]` with shape `[B, K_g, d_g]` for
already encoded context. This bypasses the Perceiver and is intended for
deployment after training. Supply exactly one of the two global inputs when
the global path is enabled. During Perceiver training, use raw descriptors
without detaching or caching the trainable tokens.

At gate=0, action loss gives a gradient to the gates; its gradient to the
attention/Perceiver weights is zero. Once gates open, action gradients reach
these modules. `enable_delta_reconstruction(weight=0.1)` adds a separate
Perceiver signal even while the action gates are closed. The decoder is not
called by inference.

## Checkpoints and verification

`vla.enable_global_context(...)` stores its complete configuration in
`vla.config.global_context_cfg`. Standard `save_pretrained` and
`RAVLA.from_pretrained` reconstruct and restore the new modules. Do not call
`init_new_weights()` when warm-starting: it resets the trained local action
conditioning layers.

Tests check exact local outputs/losses at closed gates, trainable gates and
Perceiver gradients, original flow initialization, context pairing, preserved
position precision, and checkpoint round-trip:

```bash
srun --jobid=69764 --overlap --ntasks=1 --cpus-per-task=4 \
  env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 HF_HUB_OFFLINE=1 USE_TF=0 \
  NO_ALBUMENTATIONS_UPDATE=1 TOKENIZERS_PARALLELISM=false \
  /home/vhoangth2/miniconda3/envs/gr00t/bin/python -m pytest -q \
  tests/test_global_conditioning.py tests/test_global_context.py tests/test_support_memory.py
```
