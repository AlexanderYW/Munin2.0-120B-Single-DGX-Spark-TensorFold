<h1 align="center">Munin 2.0 120B NVFP4 on one DGX Spark (TensorFold)</h1>

Serve **Munin 2.0** from Danish Foundation Models on a single NVIDIA DGX Spark (GB10, 128 GB) through an
OpenAI-compatible API. The checkpoint is [`danish-foundation-models/munin-2.0-nvfp4`](https://huggingface.co/danish-foundation-models/munin-2.0-nvfp4)
at revision `587a57d0`. Munin 2.0 is a Danish-and-English reasoning model with the Nemotron 3 Super 120B-A12B
architecture (Nemotron-H: Mamba-2, attention and a latent MoE). The recipe serves it with [TensorFold](https://github.com/ashhart/TensorFold)'s Zig engine,
`tensorfold-native` (release [v1.3.8](https://github.com/ashhart/TensorFold/releases/tag/v1.3.8), commit `fb00ac31`),
plus the five patches in [`patches/`](patches/README.md), inside NVIDIA's PyTorch container. It uses one GPU and drafts
with the checkpoint's own MTP head.

```bash
./start.sh              # build the image, download the checkpoint (~80 GB), serve exact (lossless) on port 8888
./start.sh --ultrafast  # opt-in lossy verify MoE budgeting + relaxed speculative acceptance
./stop.sh
```

## Why the patches

TensorFold serves this architecture from NVIDIA's Nemotron 3.5 Super VL NVFP4 export. Munin's ModelOpt
`MIXED_PRECISION` export keeps three parts in other formats, and stock v1.3.8 refuses all three at load:

- the MoE shared expert in FP8 (bf16 or NVFP4 in a few layers) instead of NVFP4
- the whole MTP layer in bf16, including its 512 routed experts
- `lm_head` in bf16 instead of FP8

[`patches/README.md`](patches/README.md) describes all five patches. In short:

- **Compatibility (`0001`–`0002`):** runs the shared expert as two dense projections in their stored formats, supports bf16 MTP routed experts, and reads bf16 rows for the draft head.
- **Lossless Blackwell/Spark speed (`0003`):** enables the summed routed-expert prompt path on all 40 MoE layers, overlaps decode-window dense shared experts on the side stream, enables bf16 prefill GEMM tiles (`TF_NEMOTRON_PROMPT_BF16=1`) and PDL (`TF_NEMOTRON_PDL=1`), and adds an unclustered 128×128 FP8 prompt tile for Mamba `in_proj`.
- **NVFP4 MTP + Danish draft IDs (`0004`):** quantizes the bf16 MTP layer and draft head to W4A16 NVFP4 on GPU at load (`TF_NEMOTRON_MTP_QUANT=nvfp4`, saving ~4.4 GiB and ~3.6× MTP bandwidth) and loads an 88,512-token Danish+English+code `draft_ids` list ([`scripts/munin-draft-ids.txt`](scripts/munin-draft-ids.txt)) so Danish prompts stay on the fast draft head instead of falling back to the 1.07 GiB bf16 `lm_head`. Drafts are still verified against the exact target model, so target replies remain lossless (set `TF_NEMOTRON_MTP_QUANT=bf16` to keep the stored bf16 MTP weights).
- **Opt-in `--ultrafast` (`0005`):** disabled by default (`PROFILE=exact`). When enabled with `--ultrafast` / `PROFILE=ultrafast`, activates verify-time MoE expert-union budgeting and GPU-side relaxed speculative acceptance for higher decode speed at a small quality trade-off.

## What it serves

| | |
| --- | --- |
| Model | `munin-2.0` (`SERVED_NAME`), `danish-foundation-models/munin-2.0-nvfp4@587a57d0`, 75 GiB of safetensors |
| Weights in memory | 74.44 GiB with default W4A16 NVFP4 MTP (78.56 GiB with `TF_NEMOTRON_MTP_QUANT=bf16`, 72.45 GiB with `DRAFTS=0`); load takes ~68–76 s from the page cache |
| Window | 131,072 tokens (`CONTEXT`, the model's `max_position_embeddings`); 9 KiB of KV a token (8 of 88 blocks are attention) |
| Streams | up to 4 at once (`PARALLEL`), sharing a page pool; ~30 GiB left after the 8 GiB reserve (49 prompt-cache slots, 16 GiB cache) |
| Precision | `--precision checkpoint` (default): e4m3 rows into the FP8 layers and NVFP4 rows into the NVFP4 experts, as vLLM runs this checkpoint on Blackwell. `PRECISION=full` uses bf16 rows throughout |
| Drafts | MTP (quantized to W4A16 NVFP4 at load by default, with an 88,512-token Danish+English+code draft head) plus TensorFold's context copies. `DRAFTS=0` turns them off. In `exact` mode drafts are verified against the exact bf16 target head, so replies are token-identical |
| Chat | the checkpoint's template: reasoning on by default (`reasoning_content`), `chat_template_kwargs: {"enable_thinking": false}` per request or `THINKING=0`; tool calls; structured output (libtfgrammar) |
| Sampling | temperature 0.8, top_p 0.95 by default (the model card's); a request's own values win |

Not served: tensor parallel over two Sparks. Patch 0002 refuses it, because a FP8/bf16 shared expert runs whole on
one GPU. External drafters (`--drafter`, DFlash/DSpine) are also out: TensorFold's Nemotron family drafts with its MTP head only.

## Correctness

`python3 tools/check.py` against the running server. It passes all 11 checks in both precision modes:

- Drafted greedy replies equal `"draft": false` token for token. This covers Danish, English prose, code and an agent turn.
- Four concurrent replies equal their solo runs.
- A tool call returns its array argument as a JSON array.
- Thinking off answers in `content`.
- Thinking on puts its reasoning in `reasoning_content` and the answer in `content`.

## Performance

Measured on one DGX Spark (GB10, 121 GiB visible) with `python3 tools/bench.py`:

- Settings: `--context 131072 --parallel 4`. 256 tokens a reply, thinking off, `ignore_eos`.
- Each cell is the median of 3 runs.
- Decode speed is the server's own `tokens_per_second`, with the first token excluded.
- Aggregate is the sum over the concurrent streams.

Decode with MTP drafts, `--precision checkpoint` on v1.3.8 (`exact` lossless default, patches `0001`–`0004`):

| Prompt | 1 stream, greedy | 4 streams, greedy (aggregate) | 1 stream, T=0.8 | 4 streams, T=0.8 (aggregate) | Accepted tokens a round (greedy, 1 stream) |
| --- | --- | --- | --- | --- | --- |
| Danish prose | 30.2 tok/s | 93.6 tok/s | 28.6 tok/s | 62.9 tok/s | 2.23 |
| English prose | 33.6 tok/s | 97.4 tok/s | 31.4 tok/s | 69.4 tok/s | 2.64 |
| Python code | 42.2 tok/s | 144.4 tok/s | 41.6 tok/s | 89.1 tok/s | 3.88 |

Opt-in `--ultrafast` (`PROFILE=ultrafast`, patch `0005`: verify-time MoE expert-union budgeting + GPU relaxed acceptance, small quality trade-off):

| Prompt | 1 stream, greedy | 4 streams, greedy (aggregate) | 1 stream, T=0.8 | 4 streams, T=0.8 (aggregate) | Accepted tokens a round (greedy, 1 stream) |
| --- | --- | --- | --- | --- | --- |
| Danish prose | 33.3 tok/s | 106.0 tok/s | 29.6 tok/s | 87.9 tok/s | 2.46 |
| English prose | 40.6 tok/s | 124.7 tok/s | 35.6 tok/s | 101.3 tok/s | 3.05 |
| Python code | 49.4 tok/s | 141.4 tok/s | 49.5 tok/s | 117.4 tok/s | 3.94 |

Compared to the earlier v1.3.4/v1.3.5 baseline (patches `0001`–`0002` only: greedy 1s 26.7 / 31.8 / 39.5, 4s 80.1 / 104.3 / 133.5; T=0.8 1s 24.3 / 30.6 / 39.8, 4s 58.3 / 66.5 / 81.7), lossless `exact` gains +6–13% on 1-stream greedy decode (+3–18% at T=0.8) and +4–9% on 4-stream T=0.8 decode while freeing 4.1 GiB of memory; opt-in `--ultrafast` gains +25–28% on 1-stream greedy decode and +44–52% on 4-stream T=0.8 decode.

Without drafts (`DRAFTS=0`, measured on v1.3.4) every prompt decodes at 16.6 tok/s on one stream and 60.1 tok/s across four. `MTP_DRAFTS=3` (the model card's vLLM setting) measured within noise of the engine's own cost-based depth, so the default leaves it unset. `PRECISION=full` decodes about the same (24.8 / 30.3 / 38.5 tok/s on baseline).

Cold prefill (fresh random Danish and English text every run, nothing resumed from the prompt cache):

| Prompt | `checkpoint` (v1.3.8, patches `0001`–`0004`) | `checkpoint` (v1.3.5 baseline) | `full` (v1.3.4 baseline) |
| --- | --- | --- | --- |
| 5.5k tokens | 2.46 s, 2,255 tok/s (+18.6%) | 2.89 s, 1,901 tok/s | 4.57 s, 1,206 tok/s |
| 22k tokens | 9.30 s, 2,365 tok/s (+33.8%) | 12.38 s, 1,767 tok/s | 18.03 s, 1,224 tok/s |
| 88k tokens | 43.53 s, 2,023 tok/s (+27.0%) | 55.18 s, 1,593 tok/s | |

Time to first token on the short decode prompts is 0.08–0.10 s for one stream and 0.24–0.31 s for four. A later turn of
the same conversation resumes from the prompt cache.

## Settings

Everything lives in [`scripts/config.sh`](scripts/config.sh). The environment wins over `./.env`; see
[`.env.example`](.env.example).

| Setting | Default | |
| --- | --- | --- |
| `PORT`, `HOST`, `SERVED_NAME` | 8888, 0.0.0.0, munin-2.0 | |
| `PROFILE` | exact | `exact` (lossless default) or `ultrafast` (`./start.sh --ultrafast`, opt-in lossy verify) |
| `CONTEXT` | 131072 | at most 131072 |
| `PARALLEL` | 4 | 1 to 16; a cap: streams take KV pages as they need them |
| `MAX_TOKENS` | 32768 | reasoning and answer together |
| `THINKING` | 1 | the chat template's `enable_thinking` default |
| `DRAFTS`, `MTP_DRAFTS` | 1, unset | `--no-drafts`; `--mtp-drafts N` caps drafts a round |
| `TF_NEMOTRON_MTP_QUANT` | nvfp4 | W4A16 NVFP4 GPU quantization of bf16 MTP + draft head at load (`bf16` keeps stored bf16) |
| `TF_NEMOTRON_DRAFT_IDS` | `/opt/tensorfold/share/munin-draft-ids.txt` | 88,512 Danish+English+code IDs (`full` or unset for stock 49k) |
| `TF_NEMOTRON_PROMPT_BF16`, `TF_NEMOTRON_PDL` | 1, 1 | bf16 prefill GEMM tiles and sm_90+ PDL (lossless) |
| `PRECISION` | checkpoint | or `full` |
| `TEMPERATURE`, `TOP_P`, `TOP_K` | 0.8, 0.95, 0 | |
| `TENSORFOLD_API_KEY` | unset | require a bearer token; without it the server warns that a non-loopback port is open |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | 8 | MemAvailable the engine leaves free |

Extra `tensorfold-native serve` arguments go after the defaults and win: `./start.sh restart --parallel 2`.
`DRY_RUN=1 ./start.sh` prints the docker command.

## Disk

The image (`tensorfold-munin2:v1.3.8-fb00ac3`) adds about 1 GB to NVIDIA's `pytorch:26.07-py3` base. The checkpoint
takes 75 GiB under `HF_CACHE`. On a tight disk, run `scripts/prepare.sh --image-only` first, then
`docker builder prune` to drop the build stage's layers, then `scripts/prepare.sh` for the download.

## Credits and licenses

- Munin 2.0: Danish Foundation Models, under the [NVIDIA Nemotron Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/).
- TensorFold: by ashhart, under its own license, which is copied into the image at `/opt/tensorfold/share/doc/tensorfold`.
- libtfgrammar: comes from TensorFold's release archive, with xgrammar's Apache-2.0 notices.
- The patches in `patches/` modify TensorFold source and carry its license.
