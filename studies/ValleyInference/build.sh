#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p runs
cd paper
tectonic --keep-logs manuscript.tex >../runs/paper.log 2>&1
pdfinfo manuscript.pdf |grep Pages
grep -Ei 'Overfull|Missing char|^!' manuscript.log || true
