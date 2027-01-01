<!-- SPDX-License-Identifier: MIT -->
<!-- Copyright (c) 2026 Drake Stapleton <drake@aienos.com> -->
# Native gfx1201 for Radeon AI PRO R9700

**Host verified. Physical R9700 execution is NOT_RUN.** The source candidate emits AMD HSA code objects with executable Wave32 kernels. The standalone Linux app can replay those bytes on a CPU or send a checked image directly through KFD. It does not load the MI300 model plan. See the [GPU roadmap](../../../docs/GPU-ROADMAP.md) for inference and hardware milestones.

## Get a compiler and check one kernel

Use a compiler built from this source candidate. The bundled release binaries predate this target. For an Arm64 Linux source build, run from the repository root with a fresh output directory.

```sh
out=$(mktemp -d)
seed/out/omc --target a64linux --out "$out/compose" < seed/omc/uni/omc_compose.om
"$out/compose" --manifest seed/omc/uni/omc-uni.units --target a64linux --out "$out/uni.om"
seed/out/omc --target a64linux --out "$out/omc" < "$out/uni.om"
cd "$out"
```

For an x86-64 Linux target, select `x86linux` for both the unified source composition and final compiler output. Use the resulting executable on that host. With only the new `omc` in an empty directory, run the following commands. The example uses the Linux x86-64 qualifier.

```sh
./omc --target gfx1201 --chip amd-r9700 --op vadd_f32 --out add.hsaco
./omc --build-app amd-rdna --target x86linux --out omega-rdna
./omega-rdna selftest
./omega-rdna replay vadd_f32 add.hsaco
```

Use `--target a64linux` for the qualifier on Arm Linux. The Apple Silicon compiler can emit objects and cross-compile the Linux qualifier. Omega emits the instruction stream and HSACO directly. The Linux app uses the kernel’s `amdgpu` and KFD interfaces and the device firmware. LLVM is an optional independent disassembly check.

`gfx1201` and `amd-gfx1201` select the same writer. `amd-r9700` is the default chip. The existing `amd-rdna4` profile selects the portable SPIR-V path. A raw table contains a single `K` record, its arguments and instruction data. Use `./omc --target gfx1201 < gpu/amd/gfx1201/vadd.isa > add.hsaco` from the source root, or put `target gfx1201` on the first line of the input. `--op` selects an embedded table and takes no source input. A mixed Omega program can embed a kernel as follows.

```text
om2
kernel add_image target gfx1201 chip amd-r9700
  op vadd_f32
end
fn main to int
  bytes = new uchar add_image_len 0
  if ne add_image_load bytes add_image_len
    ret 1
  end
  ret 0
end
```

The mixed program loads an image into host memory. Its `main` performs no device access. The `driver amd-kfd` directive remains the older Instinct path. Use `amd-rdna` for RDNA 4 qualification.

## Executable kernels

All use one-dimensional 32-lane groups. Kernargs begin with little-endian 64-bit pointers at offsets 0, 8 and 16. Dimensions follow as unsigned 32-bit words. Allocate non-overlapping buffers and bound each FP32 buffer to at most 2^30 elements.

| Operation | Arguments and launch shape | Host fixture |
| --- | --- | --- |
| [`vadd_f32`](vadd.isa) | `a, b, dst, n`. Use ceil(n / 32) groups for positive n. | 257 outputs and a partial final wave |
| [`matmul_f32`](matmul.isa) | `a, b, dst, m, n, k`. Row-major A[m,k], B[k,n] and C[m,n]. Use m groups with positive dimensions. | 3 by 5 times 5 by 37, 111 outputs |
| [`wmma_bf16`](wmma_bf16.isa) | `a, bt, dst`. One group. Row-major BF16 A and transposed B, FP32 C. | 16 by 16 by 16, 256 outputs |
| [`wmma_fp8`](wmma_fp8.isa) | Same layout, one group, OCP E4M3 input and FP32 C. | 16 by 16 by 16, 256 outputs |
| [`gemv_i4`](gemv_i4.isa) | `weights, x, dst, blocks`. One group per weight row. Each 128-value block of weights or activations includes a BF16 scale. | Three rows, 256 columns and signed results checked against unpacked FP32 inputs |

The object writer emits ELF64 `EM_AMDGPU`, HSA v5 and machine ID `0x4e`. The table format supports three-dword GLOBAL memory instructions for this target. See the [AMDGPU ABI](https://llvm.org/docs/AMDGPUUsage.html), [RDNA 4 ISA](https://gpuopen.com/download/rdna4-instruction-set-architecture.pdf) and [AMD matrix layout guide](https://gpuopen.com/learn/using_matrix_core_amd_rdna4/). The separate [host interpreter](replay.om) checks the implemented instructions and fixtures, including EXEC masking, waits, bounds and matrix lane layout. It is a limited test interpreter. It cannot establish GPU scheduling, cache coherence, exceptional floating-point behavior or throughput.

### FP8 payloads

Use `./omega-rdna convert-fnuz < weights.e4m3fnuz > weights.e4m3` only for unpacked E4M3 FNUZ payload bytes. Preserve scale metadata independently. Never pipe a checkpoint container, E5M2 data or an existing OCP payload through this conversion. The converter rebiases finite values, rounds subnormals to nearest with ties to even, maps FNUZ `0x80` to OCP NaN `0x7f` and converts FNUZ `0x40` to OCP `0x38`. The host test checks all 256 input codes. See [AMD’s RDNA 4 precision guide](https://gpuopen.com/learn/wmma-guide-amd-rdna-4-gpus-part-2/).

### Packed weights and KV vectors

The [block codecs](quant.om) read and write little-endian streams. Feed the packers raw finite FP32 values without headers. The weight codec takes 128 values at a time. Both KV codecs take 32. Use complete blocks and discard the output on any error. A partial input block, a nonfinite value or a bad scale returns 65. Packing is lossy. Each block stores signed two’s-complement codes followed by a positive BF16 scale. For INT4 the first element is the low nibble. The encoder rounds scaled values to nearest with ties to even and clips to ±7 or ±127.

| Pack | Unpack | Bytes per block including scale |
| --- | --- | --- |
| `pack-i4` | `unpack-i4` | 66 |
| `pack-kv4` | `unpack-kv4` | 18 |
| `pack-kv8` | `unpack-kv8` | 34 |

To replay a projection with your own inputs, supply row-major weights and a single vector with the same number of columns. Use 1 through 1023 rows and 128 through 16384 columns, with a multiple of 128 columns. These are qualification limits. The last word of the readback page remains a guard.

```sh
./omc --target gfx1201 --op gemv_i4 --out proj.hsaco
./omega-rdna pack-i4 < weights.f32 > weights.i4
./omega-rdna pack-i4 < vector.f32 > vector.i4
./omega-rdna replay gemv_i4 proj.hsaco weights.i4 vector.i4 replay.f32
```

The app infers the width from the vector length, checks the row stride and validates the scales. The kernel uses a signed INT4 dot product, five DS lane exchanges, explicit waits and one FP32 store per row. The [reference calculation](projection.om) sums signed products directly from packed bytes. Replay checks agreement with those quantized inputs. Compare the result to your original model separately to measure quantization error. Output is raw little-endian FP32 and must be a new file. The KV codecs are independent building blocks for future attention integration.

## First device run

Require a compatible Linux `amdgpu` kernel driver, firmware, KFD topology, access to `/dev/kfd` and the corresponding DRM render node. The app uses the [Linux KFD ABI](https://github.com/torvalds/linux/blob/master/include/uapi/linux/kfd_ioctl.h) and checks [queue context sizes](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/amdkfd/kfd_queue.c). Run `./omega-rdna discover` first. It reads topology without submitting work. Exit 77 means no matching node. Validate the PCI identity against the intended R9700. Several cards share `gfx1201`. Use the numeric KFD node from discovery for `NODE`, distinct from the GPU ID and DRM minor.

```sh
./omega-rdna check vadd_f32 add.hsaco
./omega-rdna run vadd_f32 add.hsaco "$NODE" 1
./omega-rdna run vadd_f32 add.hsaco "$NODE" 129
./omega-rdna run-vram vadd_f32 add.hsaco "$NODE" 129
```

After the basic checks pass, the custom projection uses the same files as host replay.

```sh
./omega-rdna run gemv_i4 proj.hsaco "$NODE" 1 weights.i4 vector.i4 gpu.f32
cmp replay.f32 gpu.f32
```

Run the commands individually and stop on failure. Repeat with each listed operation and the matching file. An exact image check precedes device access. The app submits its own checked in-memory bytes. A custom table can compile but cannot enter this hardware test. `run` uses coherent GTT data buffers. `run-vram` requires CPU-visible VRAM for the inputs and output. Both use a VRAM end-of-pipe buffer. The 64-slot queue wraps during a 129-dispatch test. Repeat counts are limited to 1 through 65536. Readback checks the final output page, including every guard word. A repeat test checks the final contents only.

Exit 65 rejects an object, 66 indicates incompatible topology, 75 signals a dispatch deadline, 76 indicates a result mismatch and 78 reports an inactive queue signal. The ten-second deadline covers dispatch and completion polling. It cannot interrupt a blocked driver call. Preserve the diagnostics and kernel fault log. A fault or timeout exits the process and leaves resource reclamation to the driver. Recheck device health before a fresh invocation. There is no automatic reset or retry. A supported hardware claim requires a real `hardware=PASS` readback on the recorded device and build.

## Estimate a memory budget

```text
omega-rdna plan PARAMS KV_LAYERS KV_HEADS HEAD_DIM WEIGHT_BITS KV_BITS TOKENS BATCH RESERVE_MIB WORKSPACE_MIB HOST_LIMIT_MIB FREE_MIB...
```

Pass one measured free MiB count per rank. The [planner](../../tile/model/rdna_budget.om) supports 1, 2, 4 or 8 ranks with evenly divisible KV heads. It models equal dense weight shards, 16-bit dense or 4/8-bit packed storage, one two-byte scale per 128 quantized weights or 32 quantized KV elements per vector and 4 KiB allocation rounding. The last block of each weight shard and each KV vector includes padding. Include any additional per-tensor padding in the reserve. Fixed workspace must include attention temporaries and any transfer staging. A positive host limit requires workspace. Weight offload is capped across all ranks together. The result chooses the largest whole context up to the request that fits every rank. It neither allocates memory nor transfers data.

```sh
./omega-rdna plan 27000000000 32 8 128 8 16 32768 1 2048 2048 0 32768
./omega-rdna plan 27000000000 32 8 128 4 8 32768 1 2048 2048 0 32768
```

These synthetic inputs request 32768 tokens. The first estimate admits 20163 tokens and the second admits all 32768. The last argument is hypothetical free MiB. Real capacity depends on actual tensors, alignment, scale format, allocator behavior and other workloads. Invalid shapes return 64, insufficient capacity returns 72 and byte-count overflow returns 75.

## Verify changes

The [CPU queue test](queue_test.om) uses the launcher’s packet writer with anonymous Linux mappings. It checks 129 submissions over 64 slots, an inactive signal before submission, a stalled completion, an invalid shape and a full ring with no consumer. The test shortens the polling deadline to 200 ms. No GPU device is opened. Run it through the M5 compiler gate.

The unified compiler gates M5, M6 and M8 cover chip guards, instruction mutations, standalone and mixed generation, qualifier parity and empty-directory execution. Run `BASE_OMC="$PWD/seed/out/omc" sh seed/omc/verify-compiler.sh /path/to/trial-omc` on Arm64 Linux. For a trial, the gate builds both companion compilers from the same checkout and leaves the shipped pins in place.

[Accounting laws](accounting.evp) cover natural-number rank accounting and the Wave32 index stride. They cover the formulas used in `rb_fit` and `vadd.isa`. Machine-code correctness, unsigned overflow guards and physical behavior require separate tests. Reproduce the proof from the repository root.

```sh
p=$(mktemp -d)
s=proofs/evidentia/specs/native
evidentia_store author "$s/induction.evp" "$p/types"
evidentia_store author "$s/arithmetic.evp" "$p/count" "$p/types"
evidentia_store author gpu/amd/gfx1201/accounting.evp "$p/accounting.omev2" "$p/count"
evidentia_kernel_v2 --verify-v2 "$p/accounting.omev2" --no-axioms --require-root 709e4780b264686e145e81143324abc26421bbaf9a819af27f4e406649dccc1f
```
