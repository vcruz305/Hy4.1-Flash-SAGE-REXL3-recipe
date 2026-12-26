# Hy4.1-Flash SAGE REXL3 5.36 bpw on one DGX Spark

Serves [`vcruz305/Hy4.1-Flash-SAGE-REXL3-5.36bpw`](https://huggingface.co/vcruz305/Hy4.1-Flash-SAGE-REXL3-5.36bpw) (default) or [`vcruz305/Hy4.1-Flash-DEFUSED-SAGE-REXL3-5.36bpw`](https://huggingface.co/vcruz305/Hy4.1-Flash-DEFUSED-SAGE-REXL3-5.36bpw) (`VARIANT=defused`) through `rexl3-serve` built from [REXL3 PR `#266`](https://github.com/REXL3/REXL3/pull/266) (`engine/hy4-1-flash`, commit `6f3300ec`), with built-in **5-layer DFly2.1 7-step speculative decoding** (`--spec auto`), **Q4 compressed sparse MLA KV cache**, **8192-row shared-pool aliased prefill**, **NVMe-streamed Engram tables**, **prefix caching ON**, and **`--allow-unvalidated-pack`** at full **262,144-token** (`SLOTS=4`) or **1,048,576-token** (`SLOTS=1`) context.

## Quick start

Needs one NVIDIA DGX Spark (GB10, `sm_121`, 121.68 GiB unified memory) running Ubuntu 24.04 on `aarch64`, CUDA `13.0` toolkit (`nvcc`), Rust `1.89.0` (`rustup toolchain install 1.89.0`), `git`, `build-essential`, `curl`, `python3`, and `huggingface_hub` (or the `hf` CLI). Needs ~10 GB free under `RECIPE_HOME` for the source build (default `CLEAN_BUILD_TARGET=1` drops `target/` after installing `bin/rexl3-serve`) and ~170 GiB free on fast local NVMe under `MODELS_DIR` for one pack (or ~275 GiB for both `base` and `defused`, because the `60.24 GiB` Engram shards are bit-identical and hardlinked automatically). Run from this folder:

```bash
bash scripts/run.sh     # setup (build PR #266), download + verify, serve, wait for /health=200, smoke test
```

Or stage by stage:

```bash
bash scripts/setup.sh                  # fetch + build rexl3-serve PR #266 (6f3300ec, sm_121)
bash scripts/download_and_verify.sh    # pinned 5.36 bpw pack download, then sha256sum -c for all 24 payload files
bash scripts/serve.sh                  # starts detached, DFly2.1 auto, chunk=8192 (auto), --allow-unvalidated-pack
bash scripts/guard.sh watch            # returns MILESTONE=SERVE_UP when /health=200 and this PID serves the pack
bash scripts/smoke.sh                  # greedy, sampled, thinking split, tool_calls, /metrics -> SMOKE PASS
python3 scripts/bench.py               # single stream (sampled t=0.9, no_think)
GREEDY=1 python3 scripts/bench.py      # single stream (greedy t=0, no_think)
python3 scripts/bench.py --greedy --thinking   # single stream (greedy t=0, reasoning_effort=high)
python3 scripts/bench_concurrency.py   # C=1, C=2, C=4 (requires SLOTS >= 4)
```

Common overrides:

```bash
VARIANT=defused bash scripts/run.sh                # DEFUSED 5.36 bpw pack
MAX_MODEL_LEN=1048576 SLOTS=1 bash scripts/run.sh  # full 1M (1,048,576) context on 1x DGX Spark
bash scripts/download_and_verify.sh --all          # fetch both base and defused (hardlinks shared 60.24 GiB Engram shards)
DEFAULT_REASONING_EFFORT=no_think bash scripts/serve.sh   # disable thinking by default
```

The API is OpenAI-compatible at `http://127.0.0.1:18094/v1`. Clients that append `/chat/completions` themselves need the base URL **including** `/v1`.

Everything installs under `RECIPE_HOME` (default `~/hy41-flash-rexl3`): the binary lives at `bin/rexl3-serve`, source checkout at `.deps/rexl3-src`, and server logs/PIDs under `run/`. Packs go to `MODELS_DIR` (default `~/models`). Both packs are public and ungated.

## The settings

| Setting | Default | Note |
|---|---|---|
| `VARIANT` | `base` | `base` ([`Hy4.1-Flash-SAGE-REXL3-5.36bpw`](https://huggingface.co/vcruz305/Hy4.1-Flash-SAGE-REXL3-5.36bpw)) or `defused` ([`Hy4.1-Flash-DEFUSED-SAGE-REXL3-5.36bpw`](https://huggingface.co/vcruz305/Hy4.1-Flash-DEFUSED-SAGE-REXL3-5.36bpw)) |
| `SLOTS` | `4` | concurrent decode slots at `262K` (set `SLOTS=1` when `MAX_MODEL_LEN=1048576`) |
| `MAX_MODEL_LEN` | `262144` | per-request context window (`1048576` also fits on 1× DGX Spark with `SLOTS=1`) |
| `PREFILL_CHUNK` | `auto` | omits `--prefill-chunk` so Hy4.1's auto-ladder admits `8192` on DGX Spark (or explicit `512..4096`) |
| `SPEC_MODE` | `auto` | built-in 5-layer DFly2.1 7-step speculative decoding (`auto`, `mtp`, `copy`, `none`) |
| `REXL3_MTP_CONF` | `0.75` | DFly2.1 device-side confidence threshold (measured optimum; registered switch) |
| `REXL3_GLM_PDL` | `0` | Blackwell PDL overlap mask (`0` measured faster on GB10 for fused Hy4.1 MoE decode; registered switch) |
| `DEFAULT_THINKING` | `template` | pairs with `DEFAULT_REASONING_EFFORT` |
| `DEFAULT_REASONING_EFFORT` | `high` | default reasoning effort when a request omits `enable_thinking` / `reasoning_effort` (`high` or `no_think`) |
| `PREFIX_CACHE` | `on` | host-RAM prefix cache ON (`128 MiB` budget, `3` snapshot slots, `56` page blocks) |
| `HOST` / `PORT` | `127.0.0.1` / `18094` | use `HOST=127.0.0.2` when `127.0.0.1:PORT` is already taken |
| `REXL3_CUDA_ARCH` | `sm_121` | GB10 target |
| `CLEAN_BUILD_TARGET` | `1` | removes `.deps/rexl3-src/target` after copying `rexl3-serve` into `bin/` |

`scripts/env.sh` holds these and the pins. `DRY_RUN=1 bash scripts/serve.sh` prints the exact command and env vars without starting anything.

## Measured speed

Measured live on one NVIDIA DGX Spark (GB10, `sm_121`, 121.68 GiB unified memory, Ubuntu 24.04.5 LTS, kernel `7.0.0-1019-nvidia`, NVIDIA driver `580.178.04`, CUDA `13.0.88`, Rust `1.89.0`) with [`Hy4.1-Flash-SAGE-REXL3-5.36bpw`](https://huggingface.co/vcruz305/Hy4.1-Flash-SAGE-REXL3-5.36bpw), `rexl3-serve` built by `scripts/setup.sh` from PR `#266` (`6f3300ec`), `PREFILL_CHUNK=auto` (`chunk=8192` admitted), `SPEC_MODE=auto`, `REXL3_MTP_CONF=0.75`, `REXL3_GLM_PDL=0`, `PREFIX_CACHE=on`.

All streaming decode rates are client-side `usage.completion_tokens / (total_dt - ttft)` via `stream_options.include_usage=true` (`0` errors, `0` CUDA graph capture failures/evictions/demotions).

### Single-stream short prompts (`scripts/bench.py`, `262K` `SLOTS=4` and `1M` `SLOTS=1`)

| Mode | Context | Requests | Median | Min | Max | `code` | `devops` | `prose` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Sampled (`t=0.9, top_p=1.0, no_think`, `bench.py` default) | `262K`, `SLOTS=4` | 12 (4×3) | **28.9 tok/s** | 23.1 | 39.4 | **39.4** | 28.9 | 24.1 |
| Greedy (`t=0, no_think`, `bench.py --greedy`) | `262K`, `SLOTS=4` | 12 (4×3) | **29.2 tok/s** | 23.5 | 40.8 | **40.7** | 29.2 | 24.5 |
| Thinking ON (`t=0, high`, `bench.py --greedy --thinking`, 384 tok) | `262K`, `SLOTS=4` | 9 (3×3) | **26.8 tok/s** | 22.1 | 32.2 | **32.1** | 26.8 | 22.7 |
| Greedy at full `1M` context (`MAX_MODEL_LEN=1048576 SLOTS=1`) | `1M`, `SLOTS=1` | 6 (2×3) | **28.4 tok/s** | 23.6 | 40.8 | **39.5** | 28.4 | 24.0 |

On longer 5-prompt `no_think` greedy verification at `262K` (`math_proof`, `json_api`, `cuda_gemm`, `dijkstra`, `rust_lockfree`), single-stream decode averages **`31.83–32.01 tok/s`** (`40.37–40.44 tok/s` peak on `math_proof`; **`17.53–17.58 tok/s`** serial baseline with `--spec none`, **`5/5`** token-identical to `--spec auto`).

### Long prompts and prefill (`scripts/bench.py --greedy --prompt-tokens`, `chunk=8192`)

| Prompt (`bench.py` unique-nonce synthetic log, cold) | Prompt tokens | Client prefill (`pt / ttft`) | TTFT | Post-prefill decode |
|---|---:|---:|---:|---:|
| `long-4096` | 4,389 | **1,071.1 tok/s** | 4.098 s | 22.8 tok/s |
| `long-8192` | 8,728 | **1,076.7 tok/s** | 8.106 s | 20.4 tok/s |
| `long-16384` | 17,408 | **1,466.4 tok/s** | 11.871 s | 21.8 tok/s |
| `long-32768` | 35,367 | **1,457.5 tok/s** | 24.265 s | 22.9 tok/s |

The `4K` and `8K` unique-nonce numeric logs hit cold NVMe Engram lookups; on natural prose prompts (`--prefix-cache off`, 3-run median), cold prefill reaches **`1,534.2 tok/s`** at `7.9K` (`8,023` tok), **`1,495.2 tok/s`** at `8K` (`11,083` tok), **`1,512.3 tok/s`** at `16.0K` (`16,183` tok), and **`1,484.4 tok/s`** at `32K` (`32,333` tok).

### Multi-stream concurrency (`scripts/bench_concurrency.py`, `SLOTS=4`, `262K`, `no_think`, 3 repeats)

| Mode | Streams | Aggregate median (`min–max`) | Per stream (p50) | Notes |
|---|---:|---:|---:|---|
| Sampled (`t=0.9, top_p=1.0`) | `C=1` | **29.7 tok/s** (`24.5–38.8`) | 29.7 tok/s | DFly2.1 active |
| Sampled (`t=0.9, top_p=1.0`) | `C=2` | **20.7 tok/s** (`20.1–21.9`) | 10.8 tok/s | (loss vs `C=1`: DFly2.1 stands down to batched serial decode at `C >= 2`) |
| Sampled (`t=0.9, top_p=1.0`) | `C=4` | **25.5 tok/s** (`25.1–25.6`) | 6.6 tok/s | batched serial decode across 4 slots |
| Greedy (`t=0`) | `C=1` | **29.9 tok/s** (`25.1–39.7`) | 29.9 tok/s | DFly2.1 active |
| Greedy (`t=0`) | `C=2` | **20.0 tok/s** (`20.0–20.6`) | 10.2 tok/s | (loss vs `C=1`: DFly2.1 stands down at `C >= 2`) |
| Greedy (`t=0`) | `C=4` | **25.0 tok/s** (`25.0–26.8`) | 6.7 tok/s | batched serial decode across 4 slots |

### Memory footprint (`121.68 GiB` GB10 unified memory)

- Model GPU weights (42 trunk layers + `lm_head` + 5-layer `DFly2.1` draft head): **`101.42 GiB`** resident.
- NVMe Engram sidecar tables (`engram-00001` + `engram-00002`): **`60.24 GiB`** streamed directly off NVMe (`2 GiB` host LRU cache, zero GPU VRAM).
- Live `MemAvailable` after full boot + CUDA graph capture: **`4.4 GiB`** at `262K` `SLOTS=4` (`3.5 GiB` under `C=4` load) and **`4.6 GiB`** at `1M` `SLOTS=1` (`4.2 GiB` after warm decode), with `15.7 GiB` swap untouched.

`guard.sh status` prints `health`, `endpoint`, `MemAvailable`, `SwapFree`, `nvidia-smi`, and the last lines of `server.log`.

## Correctness checks

`scripts/smoke.sh` must print `SMOKE PASS`. It checks, against the running server:

- greedy `t=0` (`no_think`): HTTP 200, `finish_reason=stop`, answer contains `Paris`, no leaked Hy4 control markers;
- sampled `t=0.9, top_p=1.0, seed=1` (`no_think`): HTTP 200, non-empty reply;
- thinking split (`reasoning_effort=high`): `reasoning_content` and `content` are separate channels, answer contains `391`;
- `tool_calls`: a `get_weather` request (`tool_choice=auto`) is parsed into `message.tool_calls` with `Tokyo` in the arguments;
- `/metrics`: DFly2.1 speculative acceptance per decode round (`rexl3_spec_position_accepted_total` / `rexl3_spec_seq_rounds_total`) is greater than `1.0` (measured `2.98` accepted / **`3.98` tokens per round**).

## Known limits

- **Source build required until PR `#266` lands in a release.** `setup.sh` fetches and builds PR `#266` (`6f3300ec`) from `https://github.com/REXL3/REXL3.git` (~2–3 min on DGX Spark) and `serve.sh` passes `--allow-unvalidated-pack`.
- **Single-stream bandwidth ceiling on 1× DGX Spark.** Serial decode (`17.58 tok/s` mean) already runs at `~91%` of GB10's sustained LPDDR5X STREAM bandwidth for `101.42 GiB` (`5.36 bpw`) weights; single-stream DFly2.1 peaks at ~`40.8 tok/s` (`~29–32 tok/s` median/mean).
- **Concurrency stands down DFly2.1.** At `C >= 2` simultaneous requests, `rexl3-serve` steps down single-stream DFly2.1 speculation into batched serial decode (`20.7 tok/s` at `C=2`, `25.5 tok/s` at `C=4`), so single-stream `C=1` (`29.7–40.8 tok/s`) yields the highest aggregate rate on this `5.36 bpw` pack.
- **Empty `<tool_calls:opensource>` wrapper in `content`.** When the model emits a tool call, `hy_v4.rs` parses the call into `message.tool_calls` cleanly (`finish_reason="tool_calls"`) and can leave an empty `<tool_calls:opensource></tool_calls:opensource>` wrapper in `message.content`.
- **Text-only serving.** The Hy4 vision tower is not built in PR `#266`; image inputs are refused.
- **`reasoning_effort` accepts only `high` or `no_think`.** Other values return HTTP 400.
- **Local NVMe required for Engram.** Keep `MODELS_DIR` on fast local NVMe so Engram table lookups stay low-latency.

## Do not

- pass `--prefill-chunk 8192`: the CLI parser caps explicit `--prefill-chunk` at `4096`; leave `PREFILL_CHUNK=auto` so Hy4.1's auto-ladder admits `8192`.
- pass `--kv-dtype q4`: `hy_v4_flash` uses Q4 compressed sparse KV automatically and refuses `--kv-dtype q4`.
- drop `--allow-unvalidated-pack`: `rexl3-serve` refuses to boot an unsealed pack without it.
- stop the server with `pkill`, `fuser`, or by port. Use `bash scripts/guard.sh stop`; it signals only the PID this recipe wrote after verifying its command line against the recorded model directory.
- set `SLOTS > 1` with `MAX_MODEL_LEN=1048576` on a single 121.68 GiB DGX Spark.

## Runtime identity

| Component | Pin |
|---|---|
| Target pack — base (default) | [`vcruz305/Hy4.1-Flash-SAGE-REXL3-5.36bpw`](https://huggingface.co/vcruz305/Hy4.1-Flash-SAGE-REXL3-5.36bpw) @ `921925b965d74e1c7dd45884b8a6025f1fc1673c` |
| Target pack — `DEFUSED` | [`vcruz305/Hy4.1-Flash-DEFUSED-SAGE-REXL3-5.36bpw`](https://huggingface.co/vcruz305/Hy4.1-Flash-DEFUSED-SAGE-REXL3-5.36bpw) @ `5dc134a121439231ef2b96b6cf672694e000b525` |
| Upstream `DEFUSED` BF16 reference | [`vcruz305/Hy4.1-Flash-DEFUSED`](https://huggingface.co/vcruz305/Hy4.1-Flash-DEFUSED) |
| Upstream base model | [`tencent/Hy4.1-flash`](https://huggingface.co/tencent/Hy4.1-flash) @ `0db369642c550cab91645d0c4a6bc1739da2ac0c` |
| REXL3 engine | `REXL3/REXL3` [PR `#266`](https://github.com/REXL3/REXL3/pull/266) (`engine/hy4-1-flash`), commit `6f3300ecc8eb73c6534b8489d82be5a3fc588323` (`rexl3-serve 0.1.5`, `sm_121`, `nvcc 13.0.88`, `rustc 1.89.0`) |
| Host | Ubuntu 24.04.5 LTS (`7.0.0-1019-nvidia` aarch64), NVIDIA DGX Spark (GB10, `sm_121`, 121.68 GiB unified, driver `580.178.04`) |

`SHA256SUMS.base` and `SHA256SUMS.defused` are the authority for payload contents; `README.md` and `.gitattributes` are excluded so model-card updates do not break checksums.

## Layout

| Path | What |
|---|---|
| `scripts/env.sh` | pins, paths, GB10 serve defaults, `api_curl`, `verify_runtime()` |
| `scripts/setup.sh` | fetches PR `#266` (`6f3300ec`), builds `rexl3-serve` for `sm_121` with Rust `1.89.0`, runs `verify_runtime()`; `--check` verifies an existing install |
| `scripts/download_and_verify.sh` | pinned pack download via `hf` / `huggingface_hub` (`HF_XET_HIGH_PERFORMANCE=1`), shared `60.24 GiB` Engram shard hardlinking across variants, `sha256sum -c` against `SHA256SUMS.*`; `--all`, `DRY_RUN=1` |
| `scripts/serve.sh` | starts `rexl3-serve` detached with `--allow-unvalidated-pack`, `--spec auto`, `chunk=8192` (`auto`), `REXL3_MTP_CONF=0.75`, `REXL3_GLM_PDL=0`, writes `server.pid`; `DRY_RUN=1` prints the command |
| `scripts/guard.sh` | `status`, `watch` (alive PID + `/health=200` + expected model in `/v1/models`), `stop` (its own PID only) |
| `scripts/smoke.sh` | greedy, sampled, thinking split, `tool_calls`, `/metrics` DFly2.1 acceptance; must print `SMOKE PASS` |
| `scripts/bench.py` | single-stream TTFT + pure decode (`stream_options.include_usage`), `--greedy`/`GREEDY=1`, `--thinking`, `--repeats 4`, `--prompt-tokens` |
| `scripts/bench_concurrency.py` | concurrent throughput at `C=1`, `C=2`, `C=4` |
| `scripts/run.sh` | all stages in order, optional `RUN_BENCH=1` |
| `SHA256SUMS.base`, `SHA256SUMS.defused` | checksums of all 24 payload files relative to `MODELS_DIR` |
