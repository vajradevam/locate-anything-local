#!/usr/bin/env bash
# Hot-swappable quant downloader for LocateAnything-3B.
#
#   ./scripts/download_model.sh            # download the default Q4_K_M + mmproj
#   ./scripts/download_model.sh Q5_K_M     # download a different quant (+ mmproj)
#   ./scripts/download_model.sh Q8_0 Q6_K  # several at once
#   ./scripts/download_model.sh --list     # list what's available / present
#
# The mmproj (vision tower) is shared across every quant and only fetched once.
set -euo pipefail

REPO="yuuko-eth/LocateAnything-3B-GGUF"
BASE="https://huggingface.co/${REPO}/resolve/main"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)/models"
MMPROJ="mmproj-LocateAnything-3B-BF16.gguf"

# quant -> filename
declare -A QUANTS=(
  [Q4_K_M]="LocateAnything-3B-Q4_K_M.gguf"
  [Q5_K_M]="LocateAnything-3B-Q5_K_M.gguf"
  [Q6_K]="LocateAnything-3B-Q6_K.gguf"
  [Q8_0]="LocateAnything-3B-Q8_0.gguf"
  [BF16]="LocateAnything-3B-BF16.gguf"
)

mkdir -p "$MODELS_DIR"

fetch() {  # $1 = filename
  local f="$1" dest="${MODELS_DIR}/$1"
  if [[ -f "$dest" ]]; then
    echo ">> $f already present ($(du -h "$dest" | cut -f1)), skipping"
    return
  fi
  echo ">> downloading $f ..."
  # -C - resumes a partial download if interrupted
  curl -L -C - --fail -o "$dest" "${BASE}/${f}"
  echo ">> done: $f ($(du -h "$dest" | cut -f1))"
}

if [[ "${1:-}" == "--list" ]]; then
  echo "Available quants (in repo $REPO):"
  for q in "${!QUANTS[@]}"; do
    local_f="${MODELS_DIR}/${QUANTS[$q]}"
    [[ -f "$local_f" ]] && state="present" || state="not downloaded"
    printf "  %-8s %-40s [%s]\n" "$q" "${QUANTS[$q]}" "$state"
  done | sort
  exit 0
fi

# Always make sure the shared mmproj is present.
fetch "$MMPROJ"

quants=("$@")
[[ ${#quants[@]} -eq 0 ]] && quants=("Q4_K_M")
for q in "${quants[@]}"; do
  if [[ -z "${QUANTS[$q]:-}" ]]; then
    echo "!! unknown quant '$q'. Known: ${!QUANTS[*]}" >&2
    continue
  fi
  fetch "${QUANTS[$q]}"
done
