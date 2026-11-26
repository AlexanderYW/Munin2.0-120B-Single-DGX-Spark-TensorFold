<h1 align="center">Munin 2.0 120B NVFP4 on one DGX Spark (TensorFold)</h1>

Serve **Munin 2.0** from Danish Foundation Models on a single NVIDIA DGX Spark (GB10, 128 GB) through an
OpenAI-compatible API. The checkpoint is [`danish-foundation-models/munin-2.0-nvfp4`](https://huggingface.co/danish-foundation-models/munin-2.0-nvfp4)
at revision `587a57d0`. Munin 2.0 is a Danish-and-English reasoning model with the Nemotron 3 Super 120B-A12B
architecture (Nemotron-H: Mamba-2, attention and a latent MoE). The recipe serves it with [TensorFold](https://github.com/ashhart/TensorFold)'s Zig engine,
`tensorfold-native` (release [v1.3.5](https://github.com/ashhart/TensorFold/releases/tag/v1.3.5), commit `02b324ae`),
plus the two patches in [`patches/`](patches/README.md), inside NVIDIA's PyTorch container. It uses one GPU and drafts
with the checkpoint's own MTP head.

```bash
./start.sh       # build the image, download the checkpoint (~80 GB), serve on port 8888, smoke test
./stop.sh
```

## Why the patches

TensorFold serves this architecture from NVIDIA's Nemotron 3.5 Super VL NVFP4 export. Munin's ModelOpt
`MIXED_PRECISION` export keeps three parts in other formats, and stock v1.3.5 refuses all three at load:

- the MoE shared expert in FP8 (bf16 or NVFP4 in a few layers) instead of NVFP4
- the whole MTP layer in bf16, including its 512 routed experts
- `lm_head` in bf16 instead of FP8

[`patches/README.md`](patches/README.md) describes the changes. In short:

- the shared expert runs as two dense projections in their stored formats
- the bf16 MTP experts run on TensorFold's existing grouped bf16 kernels
- the draft head reads bf16 rows

Nothing is converted or re-quantized; every tensor is read as stored.

## What it serves

| | |
| --- | --- |
| Model | `munin-2.0` (`SERVED_NAME`), `danish-foundation-models/munin-2.0-nvfp4@587a57d0`, 75 GiB of safetensors |
| Weights in memory | 78.56 GiB as the engine reports it (72.45 GiB with `DRAFTS=0`: the MTP layer is 6.1 GiB); load takes about 90 s from the page cache |
| Window | 131,072 tokens (`CONTEXT`, the model's `max_position_embeddings`); 9 KiB of KV a token (8 of 88 blocks are attention) |
| Streams | up to 4 at once (`PARALLEL`), sharing a page pool; 23 GiB of the Spark stays available with the server up |
| Precision | `--precision checkpoint` (default): e4m3 rows into the FP8 layers and NVFP4 rows into the NVFP4 experts, as vLLM runs this checkpoint on Blackwell. `PRECISION=full` uses bf16 rows throughout |
| Drafts | MTP (the checkpoint's own bf16 head) plus TensorFold's context copies. `DRAFTS=0` turns them off. Drafts are verified, so replies are the same either way |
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

Decode with MTP drafts, `--precision checkpoint` (the defaults):

| Prompt | 1 stream, greedy | 4 streams, greedy (aggregate) | 1 stream, T=0.8 | 4 streams, T=0.8 (aggregate) | Accepted tokens a round (greedy, 1 stream) |
| --- | --- | --- | --- | --- | --- |
| Danish prose | 26.7 tok/s | 80.1 tok/s | 24.3 tok/s | 58.3 tok/s | 2.31 |
| English prose | 31.8 tok/s | 104.3 tok/s | 30.6 tok/s | 66.5 tok/s | 2.64 |
| Python code | 39.5 tok/s | 133.5 tok/s | 39.8 tok/s | 81.7 tok/s | 3.94 |

The greedy columns and the `checkpoint` prefill column were measured on v1.3.5. The T=0.8 columns, the `DRAFTS=0`,
`MTP_DRAFTS=3` and `PRECISION=full` figures were measured on v1.3.4. That release's greedy decode was within 1% on one
stream (26.8 / 31.5 / 39.4 tok/s) and 78.5 / 96.5 / 133.0 tok/s across four.

Without drafts (`DRAFTS=0`) every prompt decodes at 16.6 tok/s on one stream and 60.1 tok/s across four. MTP
therefore gives 1.6x on Danish, 1.9x on English and 2.4x on code. Danish accepts fewer drafts than English, which is
part of why it is the slowest of the three. `MTP_DRAFTS=3` (the model card's vLLM setting) measured within noise of
the engine's own cost-based depth (26.8 / 30.4 / 38.1 tok/s on one stream), so the default leaves it unset.
`PRECISION=full` decodes about the same (24.8 / 30.3 / 38.5 tok/s).

Cold prefill (fresh random Danish and English text every run, nothing resumed from the prompt cache):

| Prompt | `checkpoint` (default) | `full` |
| --- | --- | --- |
| 5.5k tokens | 2.89 s, 1,901 tok/s | 4.57 s, 1,206 tok/s |
| 22k tokens | 12.38 s, 1,767 tok/s | 18.03 s, 1,224 tok/s |
| 88k tokens | 55.18 s, 1,593 tok/s | |

On v1.3.4 the long prompts were 7–9% faster (22k: 11.32 s, 88k: 51.24 s). The likely cause, not isolated: v1.3.5 fills a new prompt in chunks of up
to 4,096 tokens between other streams' decode rounds (TensorFold #4700), so a long prompt no longer stalls replies
already streaming.

Time to first token on the short decode prompts is 0.1 s for one stream and about 0.3 s for four. A later turn of
the same conversation resumes from the prompt cache.

## Settings

Everything lives in [`scripts/config.sh`](scripts/config.sh). The environment wins over `./.env`; see
[`.env.example`](.env.example).

| Setting | Default | |
| --- | --- | --- |
| `PORT`, `HOST`, `SERVED_NAME` | 8888, 0.0.0.0, munin-2.0 | |
| `CONTEXT` | 131072 | at most 131072 |
| `PARALLEL` | 4 | 1 to 16; a cap: streams take KV pages as they need them |
| `MAX_TOKENS` | 32768 | reasoning and answer together |
| `THINKING` | 1 | the chat template's `enable_thinking` default |
| `DRAFTS`, `MTP_DRAFTS` | 1, unset | `--no-drafts`; `--mtp-drafts N` caps drafts a round |
| `PRECISION` | checkpoint | or `full` |
| `TEMPERATURE`, `TOP_P`, `TOP_K` | 0.8, 0.95, 0 | |
| `TENSORFOLD_API_KEY` | unset | require a bearer token; without it the server warns that a non-loopback port is open |
| `TENSORFOLD_MEMORY_RESERVE_GIB` | 8 | MemAvailable the engine leaves free |

Extra `tensorfold-native serve` arguments go after the defaults and win: `./start.sh restart --parallel 2`.
`DRY_RUN=1 ./start.sh` prints the docker command.

## Disk

The image (`tensorfold-munin2:v1.3.5-02b324a`) adds about 1 GB to NVIDIA's `pytorch:26.07-py3` base. The checkpoint
takes 75 GiB under `HF_CACHE`. On a tight disk, run `scripts/prepare.sh --image-only` first, then
`docker builder prune` to drop the build stage's layers, then `scripts/prepare.sh` for the download.

## Credits and licenses

- Munin 2.0: Danish Foundation Models, under the [NVIDIA Nemotron Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/).
- TensorFold: by ashhart, under its own license, which is copied into the image at `/opt/tensorfold/share/doc/tensorfold`.
- libtfgrammar: comes from TensorFold's release archive, with xgrammar's Apache-2.0 notices.
- The patches in `patches/` modify TensorFold source and carry its license.
