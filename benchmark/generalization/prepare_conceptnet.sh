#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p joint
cd joint
if [[ ! -f assertions.csv.gz ]]; then
    curl -fsSL --retry 3 https://conceptnet.s3.amazonaws.com/downloads/2019/edges/conceptnet-assertions-5.7.0.csv.gz -o assertions.csv.gz.part
    mv assertions.csv.gz.part assertions.csv.gz
fi
echo 'accd65fe94038584295574ddc26e1500c1919c8c4532bf771811cafd0948af7e  assertions.csv.gz' | sha256sum -c -
gzip -dc assertions.csv.gz | LC_ALL=C grep -E $'\t/r/(IsA|HasProperty|CapableOf|AtLocation|HasA|PartOf|UsedFor|RelatedTo|Synonym)\t/c/en/[a-z]+(/[^\t]*)?\t/c/en/' > english.tsv.part
mv english.tsv.part english.tsv
