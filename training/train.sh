#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "Usage: $0 BEIT3_LARGE_ITC.pth TRAINING_CACHE OUTPUT_DIRECTORY" >&2
    exit 2
fi
trainer="$(dirname "$0")/train.py"
weights="$1"
cache="$2"
output="$3"
python "$trainer" --stage m1 --pretrained "$weights" --cache "$cache" --output "$output/m1"
python "$trainer" --stage m2 --pretrained "$weights" --cache "$cache" --output "$output/m2" \
    --start-from "$output/m1/best.pt"
python "$trainer" --stage m3 --pretrained "$weights" --cache "$cache" --output "$output/m3" \
    --start-from "$output/m2/best.pt"
