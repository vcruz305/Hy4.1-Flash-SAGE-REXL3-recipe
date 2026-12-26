#!/usr/bin/env bash
# Pins, paths and settings for the Hy4.1-Flash SAGE REXL3 recipe, DGX Spark folder.
# Sourced by every script. Installs nothing. Override any value by exporting it before a script runs.
#
#   VARIANT=base|defused      target pack (default base: Hy4.1-Flash-SAGE-REXL3-5.36bpw)
#
# Pack revisions and engine commit are immutable pins. The SHA256SUMS files decide what the files must be.

# --- runtime pins (REXL3 PR #266: engine/hy4-1-flash) -----------------------------------------
export REXL3_REPO_URL="${REXL3_REPO_URL:-https://github.com/REXL3/REXL3.git}"
export REXL3_PR_NUMBER="${REXL3_PR_NUMBER:-266}"
export REXL3_BRANCH="${REXL3_BRANCH:-engine/hy4-1-flash}"
export REXL3_COMMIT="${REXL3_COMMIT:-6f3300ecc8eb73c6534b8489d82be5a3fc588323}"
export REXL3_COMMIT_SHORT="${REXL3_COMMIT:0:8}"
export REXL3_CUDA_ARCH="${REXL3_CUDA_ARCH:-sm_121}"
export RUST_TOOLCHAIN="${RUST_TOOLCHAIN:-1.89.0}"
export CUDA_TAG="${CUDA_TAG:-13.0}"
export CLEAN_BUILD_TARGET="${CLEAN_BUILD_TARGET:-1}"
export BUILD_MIN_FREE_GB="${BUILD_MIN_FREE_GB:-10}"

# --- packs ------------------------------------------------------------------------------------
export VARIANT="${VARIANT:-base}"

# select_variant <base|defused>: sets the target pack's repo, pinned revision, local name and checksum file.
select_variant() {
  case "$1" in
    base)    PACK_REPO=vcruz305/Hy4.1-Flash-SAGE-REXL3-5.36bpw
             PACK_REV=921925b965d74e1c7dd45884b8a6025f1fc1673c
             PACK_NAME="Hy4.1-Flash-SAGE-REXL3-5.36bpw" ;;
    defused) PACK_REPO=vcruz305/Hy4.1-Flash-DEFUSED-SAGE-REXL3-5.36bpw
             PACK_REV=5dc134a121439231ef2b96b6cf672694e000b525
             PACK_NAME="Hy4.1-Flash-DEFUSED-SAGE-REXL3-5.36bpw" ;;
    *) echo "bad VARIANT=$1 (base or defused)" >&2; return 1 ;;
  esac
  SUMS_PACK="SHA256SUMS.$1"
  export PACK_REPO PACK_REV PACK_NAME SUMS_PACK
}
select_variant "$VARIANT" || { echo "bad VARIANT=$VARIANT" >&2; exit 1; }

# --- paths ------------------------------------------------------------------------------------
_RECIPE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export RECIPE_ROOT="${RECIPE_ROOT:-$_RECIPE_ROOT}"
export RECIPE_HOME="${RECIPE_HOME:-$HOME/hy41-flash-rexl3}"     # REXL3 binary, source build, run directory
export REXL3_BIN="${REXL3_BIN:-$RECIPE_HOME/bin/rexl3-serve}"   # verified PR #266 sm_121 binary
export REXL3_SRC_DIR="${REXL3_SRC_DIR:-$RECIPE_HOME/.deps/rexl3-src}"
export MODELS_DIR="${MODELS_DIR:-$HOME/models}"                 # each pack is a directory directly under this
export MODEL_DIR="${MODEL_DIR:-$MODELS_DIR/$PACK_NAME}"         # the selected target pack
export RUN_DIR="$RECIPE_HOME/run"

# --- CUDA / Rust toolchain --------------------------------------------------------------------
if [[ -z "${CUDA_HOME:-}" ]]; then
  for c in /usr/local/cuda-13.0 /usr/local/cuda-13.1 /usr/local/cuda; do
    [[ -x "$c/bin/nvcc" ]] && CUDA_HOME="$c" && break
  done
fi
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export PATH="$CUDA_HOME/bin:$HOME/.cargo/bin:$PATH"
unset PYTHONPATH   # tool shells sometimes export one for another environment

# --- serve settings (verified GB10 defaults for Hy4.1-Flash 5.36 bpw) -------------------------
export HOST="${HOST:-127.0.0.1}"                     # 127.0.0.2 if 127.0.0.1:PORT is already taken
export PORT="${PORT:-18094}"
export SLOTS="${SLOTS:-4}"                           # 4 slots at 262K; set SLOTS=1 for MAX_MODEL_LEN=1048576
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"      # 262144 (default) or 1048576 (1M with SLOTS=1)
export PREFILL_CHUNK="${PREFILL_CHUNK:-auto}"        # auto admits 8192-row shared-pool aliased prefill on DGX Spark (or explicit <=4096)
export SPEC_MODE="${SPEC_MODE:-auto}"                # built-in 5-layer DFly2.1 7-step speculative decoding
export REXL3_MTP_CONF="${REXL3_MTP_CONF:-0.75}"      # DFly2.1 device-side confidence threshold (measured optimum)
export REXL3_GLM_PDL="${REXL3_GLM_PDL:-0}"           # 0 is measured faster on GB10 for fused Hy4.1 MoE decode
export DEFAULT_THINKING="${DEFAULT_THINKING:-template}"
export DEFAULT_REASONING_EFFORT="${DEFAULT_REASONING_EFFORT:-high}"   # high or no_think
export PREFIX_CACHE="${PREFIX_CACHE:-on}"
export REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-3600}"
export QUEUE_TIMEOUT="${QUEUE_TIMEOUT:-3600}"

# Curl for the server's API. The bearer header is added only when REXL3_API_KEY is set, and is never printed.
api_curl() {
  if [[ -n "${REXL3_API_KEY:-}" ]]; then curl -H "Authorization: Bearer $REXL3_API_KEY" "$@"; else curl "$@"; fi
}

# verify_runtime: the binary exists and reports the pinned PR #266 commit, sm_121 CUDA arch,
# and a real CUDA kernel hash (rejecting CPU-only stubs).
verify_runtime() {
  [[ -x "$REXL3_BIN" ]] || { echo "RUNTIME CHECK FAIL: $REXL3_BIN not found (run scripts/setup.sh)"; return 1; }
  local ver problems=()
  ver=$(CUDA_VISIBLE_DEVICES=-1 "$REXL3_BIN" --version 2>&1 || true)
  if ! grep -qF -- "$REXL3_COMMIT_SHORT" <<<"$ver"; then
    problems+=("version does not report commit $REXL3_COMMIT_SHORT")
  fi
  grep -Eq "cuda_arch[[:space:]]+$REXL3_CUDA_ARCH([[:space:]]|$)" <<<"$ver" || problems+=("version does not report cuda_arch $REXL3_CUDA_ARCH")
  if grep -Eq 'nvcc[[:space:]]+none' <<<"$ver"; then problems+=("binary was built without nvcc (CPU-only stub)"); fi
  if grep -Eq 'kernel_hash[[:space:]]+none' <<<"$ver"; then problems+=("binary has no CUDA kernel_hash (CPU-only stub)"); fi
  if (( ${#problems[@]} )); then
    echo "RUNTIME CHECK FAIL"
    for p in "${problems[@]}"; do echo " - $p"; done
    echo " $ver"
    return 1
  fi
  echo "RUNTIME CHECK PASS: $(grep -m1 '^version' <<<"$ver" || head -n 1 <<<"$ver") ($(grep -m1 '^commit' <<<"$ver" | awk '{print $2}'))"
}
