# Global Task Perceiver

`gr00t.rag.global_context.GlobalTaskPerceiver` implements the second GL-VLA
step: compressing one complete support demo into one global token set.
It consumes the frozen features produced by `build_support_memory.py`.
Existing step-1 caches can be reused without re-running the VLM.

Defaults are 16 latent tokens, hidden dimension 512, two Perceiver blocks,
eight attention heads, and two camera views. The input projection maps the
released checkpoint's 2048-dimensional descriptors to the hidden dimension.
Sinusoidal temporal encoding uses normalized original frame progress, scaled
by 1000 before computing phases in FP32. Learned view embeddings distinguish
the external and wrist cameras. All time/view descriptors form one context
sequence; the module does not return a separate latent set per frame.

The attention/FFN design follows the local `flamingo-pytorch` reference,
with an explicit padding mask. Attribution and its MIT license are included
in `gr00t/rag/LICENSE.flamingo`; no Flamingo package dependency is needed.

## Usage

Run on the allocated GPU node, from the repo root in the `gr00t` environment:

```python
import torch
from gr00t.rag.global_context import (
    GlobalTaskPerceiver,
    collate_global_demonstrations,
)

cache = torch.load(
    "outputs/gl_vla/step1_gos_smoke_20261210/global_features.pt",
    map_location="cpu", weights_only=True,
)
demo_ids = list(cache["demonstrations"])
records = [cache["demonstrations"][demo_id] for demo_id in demo_ids]
batch = collate_global_demonstrations(records)
batch = {name: tensor.to("cuda") for name, tensor in batch.items()}
model = GlobalTaskPerceiver().to("cuda")
tokens = model(**batch)  # [len(demo_ids), 16, 512], in demo_ids order
```

The model starts with fresh weights. This output becomes useful task context
only after training with the policy and auxiliary objective in later steps.
This step does not inject global tokens into RA-VLA or train a policy.
The next component is described in [GLOBAL_CONDITIONING.md](GLOBAL_CONDITIONING.md).

The collator pads variable-length demos and preserves cached frame progress.
Its `frame_mask` has shape `[batch, time]`, with `True` for valid frames; both
views share that validity. The module also accepts these three tensors
directly: `features [B,T,V,D]`, `frame_progress [B,T]`, and optional
`frame_mask [B,T]`. Every demo needs at least one valid frame.

Forward supports gradients through all global modules. During training,
recompute global tokens from frozen descriptors each time; do not detach or
cache them while the Perceiver is being optimized. Once trained and frozen,
tokens can be precomputed for deployment. Weights use the standard PyTorch
`state_dict` API; restore them with the same constructor configuration.

Behavioral tests cover padding isolation, demo independence, time/view
associations, final-frame influence, gradients, BF16 and state restoration:

```bash
srun --jobid=69764 --overlap --ntasks=1 --cpus-per-task=4 \
  env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  /home/vhoangth2/miniconda3/envs/gr00t/bin/python -m pytest -q \
  tests/test_global_context.py tests/test_support_memory.py
```
