#!/bin/sh
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Drake Stapleton
# Ask a running server the question from the MI300X and MI325X receipts and compare all 24 token ids.
# Usage: runtime/check-gpu.sh [PORT]   (default 18099)
set -eu
want=71093,66,198,390,1866,1494,264,11,514,292,8,313,198,262,460,318,64,835,292,8,907,264,535,292
got=$(curl -fsS --noproxy 127.0.0.1 "http://127.0.0.1:${1:-18099}/v1/chat/completions" -H 'Content-Type: application/json' -d \
  '{"messages":[{"role":"user","content":"Write a C function that returns the larger of two ints."}],"max_tokens":24}' \
  | sed -n 's/.*"token_ids":\[\([0-9,]*\)\].*/\1/p')
if [ "$got" = "$want" ]; then
  echo "check-gpu: PASS, 24 of 24 tokens match the receipts"
else
  echo "check-gpu: FAIL" >&2
  echo "want $want" >&2
  echo "got  $got" >&2
  exit 1
fi
