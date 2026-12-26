# Hy4.1-Flash-SAGE-REXL3-recipe

[![Follow @vic305 on X](https://img.shields.io/badge/Follow-%40vic305-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/vic305)

Serving recipe for **Hy4.1-Flash** ([`tencent/Hy4.1-flash`](https://huggingface.co/tencent/Hy4.1-flash)) quantized with **SAGE** to EXL3 / REXL3 — **`5.36 bpw`** (standard [**base**](https://huggingface.co/vcruz305/Hy4.1-Flash-SAGE-REXL3-5.36bpw) and [**DEFUSED**](https://huggingface.co/vcruz305/Hy4.1-Flash-DEFUSED-SAGE-REXL3-5.36bpw)) for one NVIDIA DGX Spark (`121.68 GiB` unified memory) — served by **`rexl3-serve`** built from [REXL3 PR `#266`](https://github.com/REXL3/REXL3/pull/266) (`engine/hy4-1-flash`, commit `6f3300ec`) with built-in **5-layer DFly2.1 7-step speculative decoding** (`--spec auto`), **Q4 compressed sparse MLA KV cache**, **8192-row shared-pool aliased prefill**, **NVMe-streamed Engram tables**, **segmented CUDA decode graphs**, and **host-RAM prefix caching**. One folder per hardware setup; each folder is self-contained and its README carries the settings and numbers for that setup.

## Required repositories and model links

| Item | Link | Pin |
|---|---|---|
| Runtime engine (`REXL3`) | <https://github.com/REXL3/REXL3/pull/266> | PR `#266` (`engine/hy4-1-flash`), commit `6f3300ecc8eb73c6534b8489d82be5a3fc588323` |
| Target pack, base `5.36 bpw` (`1× DGX Spark`, default) | <https://huggingface.co/vcruz305/Hy4.1-Flash-SAGE-REXL3-5.36bpw> | revision `921925b965d74e1c7dd45884b8a6025f1fc1673c` |
| Target pack, `DEFUSED` `5.36 bpw` (`1× DGX Spark`) | <https://huggingface.co/vcruz305/Hy4.1-Flash-DEFUSED-SAGE-REXL3-5.36bpw> | revision `5dc134a121439231ef2b96b6cf672694e000b525` |
| Upstream `DEFUSED` BF16 reference | <https://huggingface.co/vcruz305/Hy4.1-Flash-DEFUSED> | — |
| Upstream base model | <https://huggingface.co/tencent/Hy4.1-flash> | revision `0db369642c550cab91645d0c4a6bc1739da2ac0c` |

## Status

| Setup | Folder | Engine | Status |
|---|---|---|---|
| One DGX Spark (GB10, `sm_121`, 121.68 GiB unified) | [`dgx-spark/`](dgx-spark/README.md) | `rexl3-serve` PR `#266` (`6f3300ec`), `5.36 bpw`, built-in DFly2.1 (`--spec auto`), Q4 compressed sparse KV, `--allow-unvalidated-pack`, `262K` default (`SLOTS=4`) or optional `1M` (`SLOTS=1`) | **Measured end-to-end on GB10** (`setup.sh` → `download_and_verify.sh` → `serve.sh` → `smoke.sh` → `bench.py` → `bench_concurrency.py`, both `262K` and `1M` context) |

## Quick start

Enter the hardware folder and run from inside it:

```bash
cd dgx-spark       # 1x DGX Spark (5.36 bpw, default 262K SLOTS=4)
bash scripts/run.sh
```

`run.sh` fetches and compiles `rexl3-serve` at the pinned PR `#266` commit (`6f3300ec`) for `sm_121`, downloads and SHA-256-verifies the pinned pack, starts `rexl3-serve` with DFly2.1 speculative decoding (`--spec auto`), prefix caching, and `--allow-unvalidated-pack`, waits for `/health` and `/v1/models`, and runs `smoke.sh`. Options are environment variables:

```bash
VARIANT=defused bash scripts/run.sh                      # DEFUSED 5.36 bpw pack (default: base)
MAX_MODEL_LEN=1048576 SLOTS=1 bash scripts/run.sh        # full 1M (1,048,576) context on 1x Spark
bash scripts/download_and_verify.sh --all                # fetch both variants (hardlinks shared 60.24 GiB Engram shards)
RUN_BENCH=1 bash scripts/run.sh                          # also run bench.py (and bench_concurrency.py when SLOTS >= 4)
python3 scripts/bench.py --greedy                        # single stream at temperature 0 (also GREEDY=1)
python3 scripts/bench.py --greedy --thinking             # single stream with reasoning_effort=high
python3 scripts/bench_concurrency.py                     # C=1, C=2, C=4 (SLOTS=4)
```

Or stage by stage on one DGX Spark:

```bash
bash scripts/setup.sh                  # fetch + build rexl3-serve PR #266 (6f3300ec, sm_121, Rust 1.89.0)
bash scripts/download_and_verify.sh    # pinned pack download, then sha256sum -c for all 24 payload files
bash scripts/serve.sh                  # starts detached, DFly2.1 auto, chunk=8192 (auto), --allow-unvalidated-pack
bash scripts/guard.sh watch            # returns MILESTONE=SERVE_UP when /health=200 and this PID serves the pack
bash scripts/smoke.sh                  # greedy, sampled, thinking split, tool_calls, /metrics -> SMOKE PASS
```

The API is OpenAI-compatible at `http://127.0.0.1:18094/v1`. Clients that append `/chat/completions` themselves need the base URL **including** `/v1`.

## Packs

| Artifact | Bits | Disk / GPU Footprint | Quality against source checkpoint (model card) | Hardware / Role |
|---|---:|---|---|---|
| [`Hy4.1-Flash-SAGE-REXL3-5.36bpw`](https://huggingface.co/vcruz305/Hy4.1-Flash-SAGE-REXL3-5.36bpw) | 5.36 | `161.72 GiB` disk (`101.42 GiB` GPU + `60.24 GiB` NVMe Engram) | top-1 agreement **97.57%**, mean KLD **0.005138** nats | `1× DGX Spark` (default); built-in 5-layer `DFly2.1` |
| [`Hy4.1-Flash-DEFUSED-SAGE-REXL3-5.36bpw`](https://huggingface.co/vcruz305/Hy4.1-Flash-DEFUSED-SAGE-REXL3-5.36bpw) | 5.36 | `161.72 GiB` disk (`101.42 GiB` GPU + `60.24 GiB` NVMe Engram) | highest top-1 agreement **97.31%** (held-out **97.23%**), held-out mean KLD **0.009618** nats | `1× DGX Spark` **DEFUSED** (OBS-DWM) pack; built-in 5-layer `DFly2.1` |

Both packs keep the `60.24 GiB` Engram sidecar tables (`engram-00001-of-00002.safetensors` and `engram-00002-of-00002.safetensors`, row-amax `F8_E4M3` + `F32` scales) streamed off NVMe without consuming GPU VRAM, and share bit-identical Engram shards (`a19b7402...` and `06a2ce91...`). `download_and_verify.sh` hardlinks matching Engram shards from a sibling variant directory automatically, saving `60.24 GiB` of download and disk space when installing both variants.

Top-1 and KLD come from the Hugging Face model cards, not from this recipe's runs.

## Why PR `#266` and `--allow-unvalidated-pack` are required

Support for `hy_v4_flash` (`Hy4-flash` and `Hy4.1-flash`) currently lives on [REXL3 PR `#266`](https://github.com/REXL3/REXL3/pull/266) (`engine/hy4-1-flash`, commit `6f3300ec`), which is not yet sealed into a tagged release binary. `scripts/setup.sh` builds `rexl3-serve` directly from that pinned commit, and `scripts/serve.sh` passes `--allow-unvalidated-pack` automatically so `rexl3-serve` admits the unsealed pack.

## Measured speed (1× DGX Spark, GB10 `sm_121`, `5.36 bpw`, `--spec auto`)

Measured end-to-end on one NVIDIA DGX Spark (`121.68 GiB` unified memory) with [`Hy4.1-Flash-SAGE-REXL3-5.36bpw`](https://huggingface.co/vcruz305/Hy4.1-Flash-SAGE-REXL3-5.36bpw) using this recipe's own `bench.py` and `bench_concurrency.py` against `rexl3-serve` PR `#266` (`6f3300ec`):

| Workload | Context / Mode | Measured |
|---|---|---:|
| Short prompts (`bench.py` default, `t=0.9`, `no_think`, 12 reqs) | `262K`, `SLOTS=4` | **28.9 tok/s** median (`23.1–39.4`; `code 39.4`, `devops 28.9`, `prose 24.1`) |
| Short prompts (`bench.py --greedy`, `t=0`, `no_think`, 12 reqs) | `262K`, `SLOTS=4` | **29.2 tok/s** median (`23.5–40.8`; `code 40.7`, `devops 29.2`, `prose 24.5`) |
| Short prompts (`bench.py --greedy --thinking`, `t=0`, `high`, 9 reqs) | `262K`, `SLOTS=4` | **26.8 tok/s** median (`22.1–32.2`; `code 32.1`, `devops 26.8`, `prose 22.7`) |
| Long prompt prefill (`bench.py --greedy --prompt-tokens`, client `pt / ttft`) | `16K` (`17,408` tok) / `32K` (`35,367` tok) | **1,466.4 tok/s** (`11.87 s` TTFT) / **1,457.5 tok/s** (`24.27 s` TTFT) |
| Full `1M` (`1,048,576`) ctx (`bench.py --greedy`, `no_think`, 6 reqs) | `1M`, `SLOTS=1` | **28.4 tok/s** median (`23.6–40.8`; `code 39.5`, `4.2–4.6 GiB` host RAM free) |
| Multi-stream concurrency (`bench_concurrency.py`, `SLOTS=4`, `t=0.9`, `no_think`) | `C=1` / `C=2` / `C=4` | **29.7** / **20.7** / **25.5 tok/s** aggregate *(DFly2.1 stands down at `C >= 2`)* |

Full tables, conditions, memory breakdown, and caveats are in [`dgx-spark/README.md`](dgx-spark/README.md).

## Cards tested on

| Card | Memory | Folder | Status |
|---|---|---|---|
| NVIDIA DGX Spark (GB10, `sm_121`) | 121.68 GiB unified | `dgx-spark/` | Measured (`5.36 bpw`, `262K` `SLOTS=4` & `1M` `SLOTS=1`, prefill, single-stream sampled/greedy/thinking & `C=1/2/4` concurrency) |

Nothing else has been verified.

## Credits and license

- Pack quantization (**SAGE**) and recipe: Victor Cruz (`vcruz305`). SAGE is our own mixed-precision quantization method for EXL3. The method is not published.
- **DEFUSED** variant (**OBS-DWM**): inspired by Blackfrost-AI's Domain Weight Modification process ([Ablagent](https://github.com/Blackfrost-AI/Ablagent)). The method is not published.
- Upstream base model: Tencent, `tencent/Hy4.1-flash`. Weights are not redistributed in this repository.
- REXL3 engine: its upstream authors (<https://github.com/REXL3/REXL3>).
- Recipe scripts and documentation: MIT.

## Layout

| Path | What |
|---|---|
| `dgx-spark/` | scripts, `SHA256SUMS.base`, `SHA256SUMS.defused`, and README for one DGX Spark (`5.36 bpw`) |
| `LICENSE` | MIT |
