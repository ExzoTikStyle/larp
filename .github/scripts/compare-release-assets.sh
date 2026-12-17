#!/usr/bin/env bash
set -euo pipefail

# expected.tsv is sorted, three tab-separated fields; live-all.tsv has uploader as field four.
awk -F'\t' '$3==""' live-all.tsv > no-digest.tsv
awk -F'\t' 'FILENAME==ARGV[1]{if ($3=="") no_digest[$1 FS $2]=1; next} !(($1 FS $2) in no_digest)' live-all.tsv expected.tsv | LC_ALL=C sort > expected-comparable.tsv
awk -F'\t' -v OFS='\t' '$3!=""{print $1,$2,$3}' live-all.tsv | LC_ALL=C sort > live.tsv
cut -f1 expected.tsv | LC_ALL=C sort -u > recorded-tags.txt
awk -F'\t' 'FILENAME==ARGV[1]{t[$1]=1;next} ($1 in t)' recorded-tags.txt live.tsv | LC_ALL=C sort > live-recorded.tsv
LC_ALL=C comm -23 expected-comparable.tsv live-recorded.tsv > missing-or-changed.tsv
LC_ALL=C comm -13 expected-comparable.tsv live-recorded.tsv > new-or-changed.tsv
awk -F'\t' 'FILENAME==ARGV[1]{t[$1]=1;next} !($1 in t){print $1}' recorded-tags.txt live-all.tsv | LC_ALL=C sort -u > unrecorded-tags.txt
