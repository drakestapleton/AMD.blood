#!/bin/sh
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Drake Stapleton <drake@aienos.com>
# Atlas at the direction of Drake Stapleton
# Builds the AMD servers, the launcher, the tools and every GPU kernel into out/.
#   sh build.sh                     for the x86-64 Linux machine that holds the GPU
#   TARGET=a64linux sh build.sh     for 64-bit Arm Linux
set -eu
ROOT=$(CDPATH= cd -- "$(dirname "$0")" && pwd); cd "$ROOT"
OMC=$(sh get-omc.sh); T=${TARGET:-x86linux}; OUT=${OUT:-out}; S=omega/gpu/amd; G=omega/om/gpu/glm54
mkdir -p "$OUT/kernels/base" "$OUT/kernels/e2" "$OUT/kernels/e3" "$OUT/kernels/e4"
om() { # name files...
  name=$1; shift
  { printf 'target %s\nom2\n' "$T"; cat "$@" | grep -vxE 'om2|target [a-z0-9]+'; } | "$OMC" > "$OUT/$name.part" 2> "$OUT/err" \
    && [ -s "$OUT/$name.part" ] && [ ! -s "$OUT/err" ] || { echo "FAIL build $name: $(head -3 "$OUT/err")" >&2; exit 1; }
  chmod +x "$OUT/$name.part"; mv "$OUT/$name.part" "$OUT/$name"; echo "built $name ($(wc -c < "$OUT/$name" | tr -d ' ') bytes)"
}
om glm54-serve "$G/glm54_serve_app.om"
om gguf-tok "$G/gguf_tok_app.om"
om omega-serve-amd "$S/serve/omega_serve_amd.om"
om emit-plan "$S/plan-gen/emit_plan.om"
om targets omega/gpu/targets.om
L=$S/kfd/launch-e2
om omega-launch "$L/common.om" "$L/elf.om" "$L/device.om" "$L/dispatch.om" "$L/plan.om" "$L/main.om" "$S/kfd/cli.om"
H=a64linux; [ "$(uname -m)" = x86_64 ] && H=x86linux
TT=$T; T=$H; om hsaco "$S/gfx942/hsaco.om"; T=$TT   # the kernel writer runs here, so it is built for this machine
n=0
for d in base e2 e3 e4; do
  src=$S/gfx942; [ "$d" = base ] || src=$src/$d
  for isa in "$src"/*.isa; do
    k=$(basename "$isa" .isa)
    "$OUT/hsaco" "$isa" > "$OUT/kernels/$d/$k.hsaco" 2> "$OUT/err" && [ ! -s "$OUT/err" ] || { echo "FAIL kernel $d/$k: $(head -2 "$OUT/err")" >&2; exit 1; }
    n=$((n + 1))
  done
done
rm -f "$OUT/err"; echo "built $n MI300X and MI325X kernels"
