#!/bin/sh
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Drake Stapleton <drake@aienos.com>
# Atlas at the direction of Drake Stapleton
# Builds everything for this machine and checks it. No GPU is opened. Ends with AMD_BLOOD_CHECK PASS.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname "$0")" && pwd); cd "$ROOT"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT INT TERM
H=a64linux; [ "$(uname -m)" = x86_64 ] && H=x86linux
N=0; ok() { N=$((N + 1)); echo "PASS $*"; }; no() { echo "AMD_BLOOD_CHECK FAIL $*" >&2; exit 1; }
OMC=$(sh get-omc.sh); export OMC
sha256sum --quiet -c SOURCES.sha256 || no "omega/ differs from SOURCES.sha256"
ok "source matches omega-mv, $(wc -l < SOURCES.sha256 | tr -d ' ') files"
TARGET=$H OUT=$T/b sh build.sh > "$T/log" 2>&1 || no "$(tail -3 "$T/log")"
ok "everything builds: $(tail -1 "$T/log")"
"$T/b/glm54-serve" --self-test > "$T/o" 2>&1 && grep -q 'GLM54_SERVE_SELFTEST=PASS' "$T/o" || no "glm54-serve self-test: $(tail -2 "$T/o")"
ok "GLM 5.4 server self-test"
"$T/b/gguf-tok" --self-test > "$T/o" 2>&1 || no "gguf-tok self-test: $(tail -2 "$T/o")"
ok "tokenizer self-test"
"$T/b/omega-serve-amd" --self-test > "$T/o" 2>&1 && grep -q 'DRY_TEST PASS' "$T/o" || no "omega-serve-amd self-test: $(tail -2 "$T/o")"
ok "Qwen 3.8 server HTTP and streaming self-test"
n=0
same() { got=$(sha256sum "$T/b/kernels/$1/$2.hsaco" | cut -d' ' -f1); [ "$got" = "$3" ] || no "kernel $1/$2 differs from the hardware receipt"; n=$((n + 1)); }
while read -r k name sha; do [ "$k" = obj ] && same base "$name" "$sha"; done < omega/gpu/amd/card.tsv || :
while read -r k name sha; do [ "$k" = obj ] && same e2 "$name" "$sha"; done < omega/gpu/amd/gfx942/e2/card-e2.tsv || :
[ "$n" -ge 22 ] || no "only $n kernels compared"
ok "$n kernels match the MI300X receipts byte for byte"
n=0; for f in "$T"/b/kernels/*/*.hsaco; do "$T/b/targets" load AMDGPU_HSACO "$f" gfx942 > "$T/o" 2>&1 || no "$(basename "$f") refused: $(tail -1 "$T/o")"; n=$((n + 1)); done
ok "$n kernel files load as gfx942 code objects"
"$OMC" --build-app amd-rdna --target "$H" --out "$T/rdna" && chmod +x "$T/rdna"
"$T/rdna" selftest > "$T/o" 2>&1 || no "R9700 self-test: $(tail -2 "$T/o")"
for op in vadd_f32 matmul_f32 wmma_bf16 wmma_fp8 gemv_i4; do
  "$OMC" --target gfx1201 --chip amd-r9700 --op "$op" --out "$T/$op.hsaco"
  "$T/rdna" replay "$op" "$T/$op.hsaco" > "$T/o" 2>&1 || no "R9700 replay of $op: $(tail -2 "$T/o")"
done
ok "Radeon AI PRO R9700 self-test and 5 kernels replayed"
if [ "$H" = x86linux ]; then
  sh runtime/build.sh "$T/chat" > "$T/log" 2>&1 || no "chat server: $(tail -3 "$T/log")"
  ok "Qwen 3.8 chat server and its 39 kernels build and match their digests"
fi
# Controls: each planted fault must be refused.
f=$T/b/kernels/base/vadd.hsaco; cp "$f" "$T/bad"; printf '\377' | dd of="$T/bad" bs=1 conv=notrunc 2>/dev/null
"$T/b/targets" load AMDGPU_HSACO "$T/bad" gfx942 >/dev/null 2>&1 && no "a damaged kernel file was accepted"
dd if=/dev/null of="$T/vadd_f32.hsaco" bs=1 seek=900 2>/dev/null
"$T/rdna" replay vadd_f32 "$T/vadd_f32.hsaco" >/dev/null 2>&1 && no "a cut-off R9700 kernel was accepted"
ok "controls: damaged and cut-off kernels are refused"
echo "AMD_BLOOD_CHECK PASS checks=$N gpu=NOT_RUN"
