#!/usr/bin/env bash
# Every number and figure in the paper, from the committed Haiku rewrites and verdicts. No API calls; ~2 minutes.
set -euo pipefail
cd "$(dirname "$0")/.."
python analysis/prelim.py      # preliminary regressions (paper appendix)  -> results/prelim/
python analysis/stats.py       # all reported statistics                     -> results/stats/
python analysis/figures.py     # all figures (needs results/stats/)         -> results/figures/
