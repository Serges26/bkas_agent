#!/bin/sh
set -eu
mkdir -p /logs/verifier
chmod 700 /logs/verifier
printf '0\n' > /logs/verifier/reward.txt
exec /usr/local/bin/python3 -I -B /tests/runner.py
