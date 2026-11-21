#!/bin/bash
set -euo pipefail
mkdir -p /logs/verifier
# Infrastructure failures must surface as verifier errors, not model failures.
rm -f /logs/verifier/reward.txt /logs/verifier/reward.json
python -I /tests/grade.py
