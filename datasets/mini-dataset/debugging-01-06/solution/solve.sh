#!/bin/bash
set -euo pipefail
# Dataset-provided expected output: a packaging/scoring oracle, not a solver.
mkdir -p /mnt/spreadsheet_output
cp /solution/golden.xlsx '/mnt/spreadsheet_output/01_06_output.xlsx'
