#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"

printf 'v1\tchanged\tsha256:old\nv1\tmissing\tsha256:gone\nv1\tno-digest\tsha256:expected\nv2\tgood\tsha256:ok\n' > expected.tsv
printf 'v1\tchanged\tsha256:new\talice\nv1\tno-digest\t\talice\nv2\tgood\tsha256:ok\tbob\nv3\tadded asset\tsha256:new\tcarol\n' > live-all.tsv
bash "$script_dir/compare-release-assets.sh"
grep -Fqx $'v1\tmissing\tsha256:gone' missing-or-changed.tsv
grep -Fqx $'v1\tchanged\tsha256:old' missing-or-changed.tsv
grep -Fqx $'v1\tchanged\tsha256:new' new-or-changed.tsv
grep -Fqx $'v1\tno-digest\t\talice' no-digest.tsv
! grep -Fq no-digest missing-or-changed.tsv
grep -Fqx v3 unrecorded-tags.txt

: > live-all.tsv
bash "$script_dir/compare-release-assets.sh"
test "$(wc -l < missing-or-changed.tsv)" -eq 4

: > expected.tsv
printf 'v3\tadded asset\tsha256:new\tcarol\n' > live-all.tsv
bash "$script_dir/compare-release-assets.sh"
test ! -s missing-or-changed.tsv
test ! -s new-or-changed.tsv
grep -Fqx v3 unrecorded-tags.txt

echo 'PASS: digestless assets warn only; missing and changed assets fail; empty input files are handled.'
