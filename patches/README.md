# Patches

Applied in order with `git apply` on TensorFold [v1.3.4](https://github.com/ashhart/TensorFold/releases/tag/v1.3.4)
(`12ebd414`) when `scripts/prepare.sh` builds the image. Both change only the Nemotron family's CUDA loader and
forward pass (`zig/src/families/nemotron/`, `zig/kernels/cuda/nemotron_latent.cu`). They leave Nemotron 3.5 Super VL,
Lightning and Bolt checkpoints on the paths they used before.

TensorFold serves the latent-MoE Nemotron-H (`nemotron_h` with `moe_latent_size`) from NVIDIA's Nemotron 3.5 Super VL
NVFP4 export. Munin 2.0 has the same text model (88 blocks, 512 experts, 22 picked, a 1,024-wide latent, one MTP
layer), but its ModelOpt `MIXED_PRECISION` export stores three things differently. Stock v1.3.4 refuses all three at load:

| Tensor | Super VL NVFP4 | Munin 2.0 NVFP4 | Stock v1.3.4 |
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

Not done: the new kernel has no launch record in `zig/src/core/contract/nemotron_prompt_records.zig`, so the contract
runner (`tf-cuda-test`) does not cover it.
