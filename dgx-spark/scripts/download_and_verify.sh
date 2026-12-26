#!/usr/bin/env bash
# Download the pinned Hy4.1-Flash 5.36 bpw pack selected by VARIANT from Hugging Face
# into $MODELS_DIR, then verify all 24 payload files against SHA256SUMS.<variant>.
#   bash scripts/download_and_verify.sh              target pack VARIANT (default base)
#   bash scripts/download_and_verify.sh --all        both base and defused packs (hardlinks shared 60.24 GiB Engram shards)
#   DRY_RUN=1 bash scripts/download_and_verify.sh    print the file plan; no network, no writes
# Pins are immutable, so there is no fallback to main: a revision that does not resolve stops the run.
# README.md and .gitattributes are excluded so model-card updates never break verification.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"

die() { echo "DOWNLOAD FAIL: $*" >&2; exit 1; }

VARIANT_REQUESTED="$VARIANT"
MODE="${1:-}"
case "$MODE" in
  ""|--all) ;;
  *) die "unknown argument: $MODE (use --all)" ;;
esac
if [[ "${DRY_RUN:-0}" != 1 ]]; then
  if ! command -v hf >/dev/null 2>&1; then
    python3 -c 'import huggingface_hub' 2>/dev/null || die "need the hf CLI or python3 huggingface_hub (pip install 'huggingface_hub[hf_xet]')"
  fi
fi

plan_files() {
  awk -v pre="$2/" '
    { p = substr($0, index($0, "  ") + 2) }
    index(p, "/.cache/") > 0 { next }
    index(p, pre) != 1 { next }
    { print substr(p, length(pre) + 1) }' "$1"
}

verify_files() {
  local sums=$1 prefix=$2 filt n
  filt=$(mktemp "${TMPDIR:-/tmp}/verify.XXXXXX")
  awk -v pre="$prefix/" '
    { p = substr($0, index($0, "  ") + 2) }
    index(p, "/.cache/") > 0 { next }
    index(p, pre) != 1 { next }
    { print }' "$sums" > "$filt"
  n=$(wc -l < "$filt" | tr -d ' ')
  if (( n == 0 )); then rm -f "$filt"; die "no payload lines for $prefix in $(basename "$sums")"; fi
  if ( cd "$MODELS_DIR" && sha256sum -c --quiet "$filt" ); then
    echo "VERIFY PASS: $n files match $(basename "$sums") ($prefix)"
    rm -f "$filt"
  else
    rm -f "$filt"
    die "files under $MODELS_DIR differ from $(basename "$sums") ($prefix)"
  fi
}

# Hardlink bit-identical NVMe Engram sidecar shards (engram-00001 & engram-00002, 60.24 GiB)
# from a sibling variant directory when present and SHA-256-verified, avoiding duplicate downloads and disk use.
reuse_engram_shards() {
  local target_dir=$1 sums=$2 prefix=$3 sibling_dir=$4
  [[ -d "$sibling_dir" && "$sibling_dir" != "$target_dir" ]] || return 0
  mkdir -p "$target_dir"
  local shard want_sha have_sha
  for shard in engram-00001-of-00002.safetensors engram-00002-of-00002.safetensors; do
    [[ -f "$target_dir/$shard" ]] && continue
    [[ -f "$sibling_dir/$shard" ]] || continue
    want_sha=$(awk -v p="$prefix/$shard" '$2 == p {print $1; exit}' "$sums")
    [[ -n "$want_sha" ]] || continue
    echo "checking sibling Engram shard $sibling_dir/$shard ..."
    have_sha=$(sha256sum "$sibling_dir/$shard" | awk '{print $1}')
    if [[ "$have_sha" == "$want_sha" ]]; then
      if ln "$sibling_dir/$shard" "$target_dir/$shard" 2>/dev/null; then
        echo "hardlinked shared Engram shard: $shard (saved ~30.1 GiB)"
      fi
    fi
  done
}

fetch_one() {
  local repo=$1 rev=$2 local_dir=$3 sums=$4 prefix=$5 sibling_dir=$6 list missing n
  list=$(mktemp "${TMPDIR:-/tmp}/plan.XXXXXX")
  plan_files "$sums" "$prefix" > "$list"
  n=$(wc -l < "$list" | tr -d ' ')
  echo "plan: $repo @ ${rev:0:12}: $n payload files -> $local_dir"
  if [[ "${DRY_RUN:-0}" == 1 ]]; then
    sed 's/^/  /' "$list" | head -n 8
    rm -f "$list"
    return 0
  fi
  reuse_engram_shards "$local_dir" "$sums" "$prefix" "$sibling_dir"

  missing=$(mktemp "${TMPDIR:-/tmp}/missing.XXXXXX")
  while IFS= read -r f; do
    [[ -n "$f" && ! -f "$local_dir/$f" ]] && echo "$f"
  done < "$list" > "$missing"
  local n_miss
  n_miss=$(wc -l < "$missing" | tr -d ' ')

  if (( n_miss > 0 )); then
    mkdir -p "$local_dir"
    if command -v hf >/dev/null 2>&1; then
      local args=(download "$repo" --revision "$rev" --local-dir "$local_dir" --include)
      local f
      while IFS= read -r f; do
        if [[ -n "$f" ]]; then args+=("$f"); fi
      done < "$missing"
      HF_XET_HIGH_PERFORMANCE=1 hf "${args[@]}"
    else
      HF_XET_HIGH_PERFORMANCE=1 HF_HUB_ENABLE_HF_TRANSFER=0 python3 - "$repo" "$rev" "$local_dir" "$missing" <<'PY'
import sys
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.utils import RevisionNotFoundError

repo, rev, local_dir, listing = sys.argv[1:5]
patterns = [line.strip() for line in open(listing) if line.strip()]
try:
    HfApi().model_info(repo, revision=rev)
except RevisionNotFoundError:
    sys.exit(f"pinned revision {rev} of {repo} does not resolve; refusing to fall back to another revision")
snapshot_download(repo_id=repo, revision=rev, local_dir=local_dir, max_workers=8, allow_patterns=patterns)
print(f"downloaded {len(patterns)} files of {repo} @ {rev[:12]} to {local_dir}")
PY
    fi
  else
    echo "all $n files already present under $local_dir; running SHA-256 verification"
  fi
  rm -f "$list" "$missing"
  verify_files "$sums" "$prefix"
}

check_disk() {
  mkdir -p "$MODELS_DIR"
  local free_gib
  free_gib=$(df -Pk "$MODELS_DIR" | awk 'NR==2 {print int($4 / 1048576)}')
  (( free_gib >= $1 )) || die "need $1 GiB free under $MODELS_DIR, have $free_gib GiB"
}

run_pack() {
  local v=$1 sib_name
  select_variant "$v" || die "bad VARIANT $v"
  if [[ "$v" == "base" ]]; then
    sib_name="Hy4.1-Flash-DEFUSED-SAGE-REXL3-5.36bpw"
  else
    sib_name="Hy4.1-Flash-SAGE-REXL3-5.36bpw"
  fi
  if [[ "${DRY_RUN:-0}" != 1 ]]; then
    if [[ -f "$MODELS_DIR/$PACK_NAME/model-00001-of-00013.safetensors" ]]; then
      check_disk 5
    elif [[ -f "$MODELS_DIR/$PACK_NAME/engram-00001-of-00002.safetensors" || -f "$MODELS_DIR/$sib_name/engram-00001-of-00002.safetensors" ]]; then
      check_disk 108
    else
      check_disk 170
    fi
  fi
  fetch_one "$PACK_REPO" "$PACK_REV" "$MODELS_DIR/$PACK_NAME" "$RECIPE_ROOT/$SUMS_PACK" "$PACK_NAME" "$MODELS_DIR/$sib_name"
}

if [[ "$MODE" == --all ]]; then
  run_pack base
  run_pack defused
else
  run_pack "$VARIANT_REQUESTED"
fi

echo "DOWNLOAD AND VERIFY DONE"
