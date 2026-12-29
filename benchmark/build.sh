#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/generalization"
test -f wordnet.sqlite || python index_wordnet.py
test -f joint/english.tsv || bash prepare_conceptnet.sh
python build_pairs.py
python build_joint.py
