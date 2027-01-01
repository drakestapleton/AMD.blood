#!/bin/sh
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Drake Stapleton
# Download Qwen/Qwen3.8-27B-FP8 at the revision the hardware receipts used and check every file.
# Usage: runtime/get-model.sh DIR      about 30 GB; run it again to resume.
# The weights keep their own license, shown on the model's page.
set -eu
[ "$#" -eq 1 ] || { echo "usage: get-model.sh DIR" >&2; exit 64; }
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
rev=017b9c7af6b5689d5dd426a76e0bc077eb5ca20a
base=${MODEL_BASE:-https://huggingface.co/Qwen/Qwen3.8-27B-FP8/resolve/$rev}
list=${MODEL_LIST:-$here/model.sha256}
mkdir -p "$1"
cd "$1"
while read -r want name; do
  [ -f "$name" ] && continue
  echo "get-model: $name"
  curl -fL --retry 5 --retry-delay 2 -C - -o "$name.part" "$base/$name"
  if [ "$(sha256sum < "$name.part" | cut -c1-64)" != "$want" ]; then
    rm -f "$name.part"
    echo "get-model: $name has the wrong SHA-256; run this again" >&2
    exit 1
  fi
  mv "$name.part" "$name"
done < "$list"
# For tests only: the checkpoint's own chat template, compared with the server's prompt.
[ -f chat_template.jinja ] || curl -fsSL -o chat_template.jinja "$base/chat_template.jinja" || rm -f chat_template.jinja
echo "get-model: checking all files"
sha256sum -c --quiet "$list"
echo "get-model: ready in $(pwd)"
