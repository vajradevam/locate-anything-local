#!/usr/bin/env bash
# Benchmark the CPU build vs the Vulkan (Iris Xe offload) build on the same task.
#
#   ./scripts/bench.sh                       # default image/prompt
#   ./scripts/bench.sh data/street.jpg "Locate all the instances that match the following description: person."
#
# Runs each build twice (warm) and prints llama.cpp's own prompt-eval / eval
# timings so you can compare image-encode + token throughput.
set -euo pipefail

PROJ="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LLAMA="${LLAMA_CPP_DIR:-$HOME/llama.cpp-grounders}"
MODEL="${PROJ}/models/LocateAnything-3B-Q4_K_M.gguf"
MMPROJ="${PROJ}/models/mmproj-LocateAnything-3B-BF16.gguf"

IMAGE="${1:-${PROJ}/data/cats_remote.jpg}"
PROMPT="${2:-Locate the cats.}"
NREP="${NREP:-1024}"

run_build() {  # $1 = label, $2 = binary, $3 = ngl, $4 = extra
  local label="$1" bin="$2" ngl="$3" extra="${4:-}"
  echo "============================================================"
  echo ">> $label   (ngl=$ngl $extra)"
  echo "============================================================"
  # -v makes the fork emit llama_perf timing + "image ... encoded in N ms".
  # shellcheck disable=SC2086
  "$bin" -m "$MODEL" --mmproj "$MMPROJ" --image "$IMAGE" -p "$PROMPT" \
         --temp 0 -n "$NREP" -c 8192 -ngl "$ngl" -v $extra 2>&1 \
    | grep -iE "encoded in|prompt eval time|eval time|total time|load time|<ref>" \
    | sed -E 's/^[0-9.]+ [ID] //' || true
  echo
}

echo "image : $IMAGE"
echo "prompt: $PROMPT"
echo

run_build "CPU build"            "${LLAMA}/build/bin/llama-mtmd-cli"        0  "--no-mmproj-offload"
run_build "Vulkan build (IrisXe)" "${LLAMA}/build-vulkan/bin/llama-mtmd-cli" 99 ""
