#!/bin/sh
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Drake Stapleton
# Build the AMD.blood chat server on x86-64 Linux. Usage: runtime/build.sh [OUT]   (default runtime/out)
# The compiler, the launcher, the planner and the kernels are the ones the rest of this repo builds.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
out=${1:-$here/out}
mkdir -p "$out/bin" "$out/kernels" "$out/work"
omc=$(sh "$here/../get-omc.sh")
gpu=../omega/gpu/amd; L=$gpu/kfd/launch-e2
cd "$here"

# compile OUTPUT MODE SOURCE...   MODE lib hoists declarations so units can use each other's globals.
compile() {
  bin=$1; mode=$2; shift 2
  tmp=$out/work/$(basename "$bin").om
  {
    printf 'target x86linux\n'
    case $mode in
      program) cat "$@" ;;
      units) printf 'om2\n'; cat "$@" ;;
      lib) printf 'om2\n'; grep -hE '^(global|const|text) ' "$@"; grep -hvE '^(global|const|text) ' "$@" ;;
    esac
  } > "$tmp"
  "$omc" < "$tmp" > "$bin.part"
  chmod 755 "$bin.part"
  mv "$bin.part" "$bin"
}

compile "$out/bin/amd-blood-serve" lib vendor/tokio.om vendor/json.om vendor/sha256.om src/model.om \
  vendor/unicode.om vendor/unicode-data.om vendor/tokenizer.om vendor/http.om vendor/notls.om \
  src/chat.om src/reply.om src/serve.om
compile "$out/bin/emit-plan-x86" program $gpu/plan-gen/emit_plan.om
compile "$out/bin/launch-x86" units $L/common.om $L/elf.om $L/device.om $L/dispatch.om \
  src/worker.om src/plan.om $L/main.om $gpu/kfd/cli.om
compile "$out/work/hsaco" program $gpu/gfx942/hsaco.om

# kernels.sha256 names the 39 kernels this server loads; the newest table of each name wins.
while read -r _ file; do
  name=${file%.hsaco}
  for d in e4 e3 e2 .; do
    isa=$gpu/gfx942/$d/$name.isa
    [ ! -f "$isa" ] || break
  done
  "$out/work/hsaco" "$isa" > "$out/kernels/$file"
done < kernels.sha256
(cd "$out/kernels" && sha256sum -c --quiet "$here/kernels.sha256")
echo "build: $out/bin/amd-blood-serve and $(wc -l < kernels.sha256) GPU kernels ready"
