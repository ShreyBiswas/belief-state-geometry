#!/usr/bin/env bash
# Every experiment on the 8B models, on one GPU. A result already saved with the same sizes and
# seeds is skipped, so the script can be run again after an interruption.
set -euo pipefail
cd "$(dirname "$0")"
run() { python "experiments/$1.py" --skip-saved "${@:2}"; }

run past_only_ceiling llada-base llada-mess3 llama-base llama-mess3 qwen-base qwen-mess3
run steering llada-mess3 llama-mess3 qwen-mess3
run masking_grid llada-base
run layer_fade llada-base
run readouts llada-base llada-mess3 llama-base llama-mess3 qwen-base qwen-mess3
run loss_gap llada-mess3 llama-mess3 qwen-mess3 llada-zero-one-random llama-zero-one-random \
    llada-random-random-xor llama-random-random-xor llada-mess3-assignment-2 llama-mess3-assignment-2
run readouts llada-zero-one-random llama-zero-one-random llada-random-random-xor \
    llama-random-random-xor llada-base-assignment-2 llada-mess3-assignment-2 \
    llama-base-assignment-2 llama-mess3-assignment-2
run past_only_ceiling llada-base-assignment-2 llada-mess3-assignment-2 \
    llama-base-assignment-2 llama-mess3-assignment-2
