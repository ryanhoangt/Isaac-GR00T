# History modulation for RA-VLA

## Unit 1: reusable model core

This unit ports `gr00t/model/action_head/memory.py` byte-for-byte from the
Isaac-GR00T memory-only `FrameSamp+Modul` baseline. It reuses
`MemoryFeatureEncoder`, split-half RoPE, one-KV-head memory attention and
RMSNorm-based scale/shift modulation. It does not introduce a separate encoder
per benchmark or change frozen feature extraction.

Each DiT block first performs its original attention/residual operation. Its
hidden tokens then query the encoded visual history. The attended history
produces per-token scale and shift, modulating the FFN input:

```text
history_tokens = MemoryFeatureEncoder(cached_images, position_features)
context = MemoryAttention(hidden_states, history_tokens, valid_mask)
scale, shift = Projection(context)
ff_input = RMSNorm(hidden_states) * (1 + scale) + shift
hidden_states += original_FFN(original_LayerNorm(ff_input))
```

The existing timestep-conditioned normalization and pretrained FFN LayerNorm
remain in place. The proposal's AdaLN-style integration is specifically this
RMSNorm-based implementation inherited from the memory-only baseline.

The same modules attach to both vanilla `DiT` and `RAVLADiT` using
`enable_memory(fusion_config)`. In RA-VLA, both the interleaved self-attention
blocks and the query/retrieval attention blocks receive the query history.
Retrieved feature/action routing, pairwise context assembly and retrieval
replacement remain the existing RA-VLA operations. `ret_random=True` replaces
retrieval while keeping query history unchanged and at the query batch size,
independently of the number of retrieved segments K.

The shared DiT entry validates geometry, device/dtype, boolean masks, nonempty
prefixes and finite valid tokens once per pass. Padded nonfinite memory tokens
are masked before attention. The caller must also sanitize raw padded image
and position features **before** running the feature encoder; high-level policy
wiring will reuse the existing history dataset and masking contract in unit 2.

With memory disabled, no new weights or random draws are introduced. Existing
current-only and naive-concat policies continue through the same path. Enabling
memory adds modules in place, preserves existing parameter objects/values and
is idempotent for an identical configuration. Diffusers config reconstruction
and weight save/load preserve late-enabled modulation.

## Configuration and remaining work

`memory_config` here describes **policy fusion**, not a replacement for the
saved retriever/data-cache configuration. Use a deep copy of the history
configuration, set `integration_type: modulation`, and require
`memory_token_dim`/attention heads to match the DiT inner width. For N1.5 this
is 1,536, while the cached image width remains 2,048. Existing history caches,
retriever weights and bank keys are unchanged by this policy-fusion choice.

The model core accepts encoded `memory_tokens` and a boolean `memory_mask`.
The policy-level `concat`/`modulation` option, high-level action-head
`forward`/`get_action` plumbing, training launchers, policy checkpoint/resume
bindings and online serving mode will be integrated in **unit 2**. There is no
full modulation-policy training command at this stage. Existing training
commands still select the naive concat baseline.

The next policy experiment will keep the existing BC + retrieval-adherence
loss. Counterfactual history and memory-adherence loss are deferred. This
allows a matched-retriever/bank comparison of concat versus modulation before
adding another objective.

## Validation

CPU tests cover the reference attention/RoPE/RMSNorm formula, optional position
encoding, gradient flow into the encoder and every RA-VLA modulation block,
K=1/3, both retrieval-replacement settings, interleaved/noninterleaved blocks,
padding invariance, history sensitivity, source-input preservation, invalid
configs/inputs, unchanged pretrained parameters and strict config/weight reload.
The new core and existing history-policy/retriever/serving/training suites pass
81 tests; another 29 original RA-VLA training/serving cases also pass, for 110
tests total. Twelve independently captured pre-port cases have bitwise-equal
weights, outputs, losses and actions after the port for current-only/naive-concat
heads and memory-disabled vanilla/RA-VLA DiTs.

A GPU smoke on allocation 67919 loaded the trained 20k checkpoint's complete
16-layer DiT weights, then added the memory encoder/modulators. It used two real
cached causal prefixes through frames 0/127 (16/512 valid history tokens), K=3,
BF16 and two optimizer steps. Every modulation block received finite nonzero
gradients, encoder weights changed, padding was inert and strict reconstruction
reproduced outputs exactly. Peak memory was 3.827 GiB allocated / 4.194 GiB
reserved. The original DiT weights were frozen for this core smoke.

That GPU test used synthetic action hidden tokens and a synthetic objective;
these numbers are **not** full policy training VRAM or task-performance results.
Full policy train/inference validation belongs to unit 2. Runtime evidence is
in the ignored `outputs/libero_mem_modulation_unit1/` directory:
`legacy_parity.json` and `gpu_validation.json`.
