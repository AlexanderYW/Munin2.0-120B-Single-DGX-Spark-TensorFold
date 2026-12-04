# Patches

Applied in order with `git apply` on TensorFold [v1.3.8](https://github.com/ashhart/TensorFold/releases/tag/v1.3.8)
(`fb00ac31`) when `scripts/prepare.sh` builds the image. Patches `0001`–`0002` make Munin 2.0 load on stock v1.3.8;
patches `0003`–`0004` add lossless Blackwell/Spark performance and Danish MTP optimizations (enabled by default in
`scripts/config.sh`); patch `0005` adds an opt-in lossy `--ultrafast` verify profile (disabled by default). They leave
Nemotron 3.5 Super VL, Lightning and Bolt checkpoints on the paths they used before.

TensorFold serves the latent-MoE Nemotron-H (`nemotron_h` with `moe_latent_size`) from NVIDIA's Nemotron 3.5 Super VL
NVFP4 export. Munin 2.0 has the same text model (88 blocks, 512 experts, 22 picked, a 1,024-wide latent, one MTP
layer), but its ModelOpt `MIXED_PRECISION` export stores three things differently. Stock v1.3.8 refuses all three at load:

| Tensor | Super VL NVFP4 | Munin 2.0 NVFP4 | Stock v1.3.8 |
| --- | --- | --- | --- |
| `mixer.shared_experts.{up,down}_proj` | NVFP4 | FP8 in 37 layers; FP8 up / NVFP4 down in layer 1; one bf16 half in layers 8, 41, 76 | `UnexpectedTensor` (the shared table takes NVFP4 only) |
| `mtp.layers.1.mixer.experts.*` | NVFP4 | bf16 (the whole MTP layer is excluded from quantization) | `UnexpectedTensor` |
| `lm_head` | FP8 | bf16 | `UnexpectedTensor` in the draft head |

## 0001-nemotron-bf16-draft-head.patch

`cuda_modelopt.fp8DraftHead`: when `lm_head` is bf16, the draft head is lm_head's bf16 rows for the embedded draft ids,
packed with the lane's bf16 packer. This is the same thing `cuda_salm.draftHead` (Nemotron 3.5 Transcribe) does, and
it keeps `draft_coverage` as the FP8 path does. The draft head only proposes tokens; the full bf16 head verifies them.

## 0002-nemotron-latent-dense-shared-bf16-experts.patch

- **Dense shared expert** (`cuda_latent.zig`): when a layer's shared up and down are not both NVFP4, the shared expert
  loads as two dense projections, each in its stored format (FP8 with its static scales, NVFP4 or bf16), through
  `cuda_modelopt.dense`. The MoE block runs `down(relu²(up(y)))` on the main stream: two `linear().decode` calls and a
  new element-wise kernel, `tf_super_relu2_rows`. Its bf16 rows go into ymoe's shared region, and `tf_super_moe_out_sums`
  adds them to the block output, with the same arithmetic `tf_super_moe_out` applies to the share sums. With
  `--precision checkpoint` the FP8 halves take e4m3 rows by their input scales, as vLLM runs them.
  - These layers skip the summed prompt down kernels (`cuda_latent_ck.routed` now takes `sum` from its caller) and use
    the per-share fp32 rows with `tf_super_combine`. Both paths add a pick's shares in share order, round the sum to
    bf16, then weight the picks in order.
  - These layers do not run the shared expert on the side stream, because the dense projections share the lane
    partials and e4m3 row buffers with `fc1/fc2_latent_proj`.
  - Tensor parallel (`TF_NEMOTRON_WORLD=2`) is refused for these layers by name.
- **bf16 routed experts** (`cuda_latent.bf16Table`): an expert table whose tensors are bf16 (Munin's MTP layer) loads
  onto the existing grouped bf16 kernels (`experts_bf16.cu`, relu² up, fp32 down), cut into the same two width shares
  as the NVFP4 tables. `cuda_engine.zig` loads those kernels for every latent ModelOpt checkpoint. In checkpoint math
  only a round's last rows reach this table (the MTP head runs its MoE on one row per stream). A pass of 128 rows or
  more is refused rather than overrunning the activation scratch, which that mode sizes for 127 rows.
- `cuda_state.lanePartBytes` also sizes the split-K partials for the shared expert's two shapes
  ([5376, 4096] and [4096, 5376]).
- A host test checks that the dense shared rows fit ymoe's shared region at every pass size.

Not done: the new kernels have no launch records in `zig/src/core/contract/nemotron_prompt_records.zig`, so the contract
runner (`tf-cuda-test`) does not cover them.

## 0003-nemotron-latent-perf-and-blackwell.patch

Lossless (bit-identical) prefill and decode optimizations for Munin 2.0 on Blackwell (SM121 / DGX Spark):

- **Summed routed-expert prompt path** (`cuda_latent.zig`): decouples `sums` (`ck.promptSum` + `tf_super_combine_sums`)
  from `dense == null` so all 40 MoE layers use the summed prompt down path (4× less `ymoe` traffic during prefill).
- **Side-stream overlap for dense shared experts** (`cuda_latent.zig`, `cuda_state.zig`): runs `denseRows` on `f.side`
  concurrently with routed experts during decode windows (`rows <= max_window`) using a dedicated `side_ck8` tail slice
  of `b.ck8` (preserving `scratch_count = 48` for SM89 tests).
- **Prompt GEMM tiles for dense projections** (`cuda_latent.zig`, `cuda_kernels.zig`): switches `fc1_latent_proj`,
  `fc2_latent_proj`, and `dense.up`/`dense.down` to `o.linear().prompt(...)` when `rows >= cuda.ck.prompt_tokens`, and
  wires `TF_NEMOTRON_PROMPT_BF16` (default `1`, calls `lane.loadPrompt(k.d)` so the ~115 bf16 dense projections use
  prefill tiles instead of decode kernels), `TF_NEMOTRON_PDL` (default `1` on sm_90+), and `TF_NEMOTRON_FUSED_SPLIT`
  (default `0`, opt-in `lane.fuse_split_n = 2048`).
- **Unclustered 128×128 FP8 prompt tile** (`ck_lane.cu`, `ck.zig`): adds `tf_ck8_128_128` (`BM=128, BN=128, BK=64`) for
  `ti == 4` when `sk == 1` on sm_90+, doubling A-operand reuse on FP8 Mamba `in_proj` layers during prefill while leaving
  SM89's `tf_ck8_128` unchanged.

## 0004-nemotron-mtp-quant-and-danish-draft-ids.patch

Lossless target output (drafts are still verified against the full bf16 target `lm_head`):

- **GPU W4A16 NVFP4 quantization of bf16 MTP + draft head** (`modelopt_pack.cu`, `cuda/modelopt.zig`,
  `cuda_modelopt.zig`, `cuda_latent.zig`, `cuda_costs.zig`): when `TF_NEMOTRON_MTP_QUANT=nvfp4` (default in
  `scripts/config.sh`), quantizes the 512 bf16 MTP routed experts (in chunks of 64 on GPU via `tf_bf16_amax_rows` +
  `tf_bf16_quant_nvfp4` into `Nvfp4Experts`), MTP dense projections, and bf16 `draft_head` into W4A16 NVFP4 at load.
  Frees ~4.4 GiB of memory and cuts MTP draft bandwidth ~3.6× without altering the verified target distribution. Set
  `TF_NEMOTRON_MTP_QUANT=bf16` to keep the stored bf16 MTP tensors.
- **Configurable Danish+English+code `draft_ids`** (`draft_ids.zig`, `cuda_modelopt.zig`, `cuda_mtp.zig`,
  `cuda_lanes.zig`): `TF_NEMOTRON_DRAFT_IDS` accepts `full` (full vocab draft head), a path to a sorted token-ID file
  (default `/opt/tensorfold/share/munin-draft-ids.txt`, built from `scripts/munin-draft-ids.txt`: 88,512 IDs covering all
  49,152 stock IDs plus 100% of ASCII/Latin-1/Danish `æ/ø/å` tokens), or unset for stock 49k IDs. Eliminates Danish
  draft-head fallback to the 1.07 GiB bf16 `lm_head` and updates `cuda_lanes.zig` cost pricing for the active subset.

## 0005-nemotron-ultrafast-verify.patch

Strictly **opt-in** lossy acceleration (`PROFILE=ultrafast` or `./start.sh --ultrafast`; completely off by default):

- **Verify-time MoE expert-union budgeting** (`nemotron_latent.cu`, `cuda_latent.zig`, `cuda_costs.zig`):
  `tf_super_topk_budget` runs only on target verify windows (`2 <= rows <= 32`) when `TF_NEMOTRON_VERIFY_MOE_BUDGET > 0`.
  Caps the union of active experts across verify rows (`_BUDGET`, `_BUDGET_MAX`), keeps each row's top `_KEEP` experts
  unconditionally, and optionally rescales dropped mass (`_PARSEVAL=1`).
- **GPU-side relaxed speculative acceptance** (`nemotron_ops.cu`, `cuda_kernels.zig`, `cuda_forward.zig`):
  CUDA-graph-safe `tf_relaxed_verify_greedy` and `tf_relaxed_verify_sampled` kernels accept a draft token when it lies
  within target top-k (`TF_NEMOTRON_ACCEPT_TOPK`), within logit margin (`TF_NEMOTRON_ACCEPT_MARGIN`), or passes a
  softened ratio threshold (`TF_NEMOTRON_ACCEPT_SOFT`). Single-row decode (`rows == 1`) is unaffected.
