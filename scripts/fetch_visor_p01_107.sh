#!/usr/bin/env bash
set -euo pipefail

root_dir=${1:-datasets/visor_source}
mkdir -p "$root_dir"

visor_base="https://data.bris.ac.uk/datasets/2v6cgv1x04ol22qp9rm9x2j6a7"
epic_base="https://data.bris.ac.uk/datasets/2g1n6qdydwa9u22shpxqzp0t8m"

curl -L --retry 3 -C - -o "$root_dir/frame_mapping.json" \
  "$visor_base/frame_mapping.json"
curl -L --retry 3 -C - -o "$root_dir/P01_107.json" \
  "$visor_base/GroundTruth-SparseAnnotations/annotations/val/P01_107.json"
curl -L --retry 3 -C - -o "$root_dir/P01_107_interpolations.zip" \
  "$visor_base/Interpolations-DenseAnnotations/val/P01_107_interpolations.zip"
curl -L --retry 3 -C - -o "$root_dir/P01_107.MP4" \
  "$epic_base/P01/videos/P01_107.MP4"

unzip -oq "$root_dir/P01_107_interpolations.zip" -d "$root_dir"

if command -v md5sum >/dev/null 2>&1; then
  actual_md5=$(md5sum "$root_dir/P01_107.MP4" | awk '{print $1}')
else
  actual_md5=$(md5 -q "$root_dir/P01_107.MP4")
fi
expected_md5="bc3442247aae71250ae88746e553dd7e"
if [[ "$actual_md5" != "$expected_md5" ]]; then
  echo "P01_107.MP4 MD5 mismatch: $actual_md5" >&2
  exit 1
fi

echo "VISOR source files are ready in $root_dir"
echo "License: CC BY-NC 4.0; research/non-commercial use only."
