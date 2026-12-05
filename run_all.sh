#!/usr/bin/env bash
set -e
python bigram.py
for r in S M L A1 A2 A3 A4 A5; do
  python train.py --config configs/$r.json
done
python tools/make_figures.py