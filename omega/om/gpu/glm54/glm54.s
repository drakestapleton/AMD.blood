// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Drake Stapleton <drake@aienos.com>
// GLM-5.4 (glm-loop) native kernels for AMD Instinct MI300X (gfx942).
// Direct /dev/kfd AQL dispatch from Pure Seeded Omega.
// Header table: 16 bytes per kernel (entry_offset, lds_bytes, vgpr_count, wg_size).
// Calling convention: s[0:1]=kernarg(64B), s2=gx, s3=gy, v0=tid.
.amdgcn_target "amdgcn-amd-amdhsa--gfx942"
.text

.macro HEAD name, lds, vgpr, wg
    .long k_\name - blob, \lds, \vgpr, \wg
.endm

blob:
    HEAD zero,          0,    16, 256   // 0
    HEAD copy,          0,    16, 256   // 1
    HEAD add,           0,    16, 256   // 2
    HEAD loop_blend,    0,    16, 256   // 3
    HEAD rmsnorm,       64,   24, 256   // 4
    HEAD layernorm128,  0,    24, 64    // 5
    HEAD silu_mul,      0,    16, 256   // 6
    HEAD rope64,        0,    24, 64    // 7
    HEAD hadamard128,   512,  24, 64    // 8
    HEAD embed_q4_k,    0,    32, 64    // 9
    HEAD gemv_f32,      0,    24, 64    // 10
    HEAD gemv_q8_0,     0,    32, 64    // 11
    HEAD gemv_q5_k,     0,    32, 64    // 12
    HEAD gemv_q6_k,     0,    32, 64    // 13
    HEAD gemv_iq4_xs,   0,    32, 64    // 14
    HEAD moe_route,     2112, 32, 64    // 15
    HEAD moe_iq1_m,     0,    48, 64    // 16
    HEAD moe_iq1_s,     0,    48, 64    // 17
    HEAD moe_iq2_xxs,   0,    48, 64    // 18
    HEAD moe_reduce,    0,    24, 256   // 19
    HEAD loop_sigmoid,  0,    16, 64    // 20
    HEAD pack_q_mla,    0,    16, 64    // 21
    HEAD kv_store,      0,    16, 64    // 22
    HEAD mla_attn,      2560, 32, 256   // 23
    HEAD dsa_score,     0,    32, 64    // 24
    HEAD argmax_part,   2048, 16, 256   // 25
    HEAD argmax_final,  2048, 16, 256   // 26

.macro BEGIN name
.p2align 8
k_\name:
    s_load_dwordx8 s[8:15], s[0:1], 0x0
    s_load_dwordx8 s[16:23], s[0:1], 0x20
    v_and_b32 v0, 0x3ff, v0
    s_waitcnt lgkmcnt(0)
.endm

// 64-bit scalar pointer add: d = b + a * m (d != b, t scratch sgpr)
.macro PMUL d, b, a, m, t
    s_mul_hi_u32 s[\t], \a, \m
    s_mul_i32 s[\d], \a, \m
    s_add_u32 s[\d], s[\b], s[\d]
    s_addc_u32 s[\d+1], s[\b+1], s[\t]
.endm

// 64-bit scalar pointer add: d = b + reg_off (unsigned 32-bit)
.macro PADD d, b, off
    s_add_u32 s[\d], s[\b], \off
    s_addc_u32 s[\d+1], s[\b+1], 0
.endm

// Wave64 reduction via DPP + readlane (result broadcast to all 64 lanes). Clobbers s[80:83].
.macro WAVE op, r
    s_nop 1
    .irp sh, 8, 4, 2, 1
    \op\()_dpp v[\r], v[\r], v[\r] row_shr:\sh row_mask:0xf bank_mask:0xf
    s_nop 1
    .endr
    v_readlane_b32 s80, v[\r], 15
    v_readlane_b32 s81, v[\r], 31
    v_readlane_b32 s82, v[\r], 47
    v_readlane_b32 s83, v[\r], 63
    s_nop 1
    v_mov_b32 v[\r], s80
    \op v[\r], s81, v[\r]
    \op v[\r], s82, v[\r]
    \op v[\r], s83, v[\r]
.endm

// Safe SFU wrapper (1 wait state after transcendental on gfx942)
.macro SFU op, d, a
    \op v[\d], v[\a]
    s_nop 0
.endm

// ============================================================
// 0: zero(dst, N)   wg=256
// ============================================================
BEGIN zero
    s_lshl_b32 s24, s2, 8
    v_add_u32 v1, s24, v0
    v_cmp_lt_u32 vcc, v1, s10
    s_and_saveexec_b64 s[26:27], vcc
    s_cbranch_execz .Lzero_end
    v_lshlrev_b32 v2, 2, v1
    v_mov_b32 v3, 0
    global_store_dword v2, v3, s[8:9]
.Lzero_end:
    s_endpgm

// ============================================================
// 1: copy(src, dst, N)   wg=256
// ============================================================
BEGIN copy
    s_lshl_b32 s24, s2, 8
    v_add_u32 v1, s24, v0
    v_cmp_lt_u32 vcc, v1, s12
    s_and_saveexec_b64 s[26:27], vcc
    s_cbranch_execz .Lcopy_end
    v_lshlrev_b32 v2, 2, v1
    global_load_dword v3, v2, s[8:9]
    s_waitcnt vmcnt(0)
    global_store_dword v2, v3, s[10:11]
.Lcopy_end:
    s_endpgm

// ============================================================
// 2: add(a, b, dst, N)   wg=256
// ============================================================
BEGIN add
    s_lshl_b32 s24, s2, 8
    v_add_u32 v1, s24, v0
    v_cmp_lt_u32 vcc, v1, s14
    s_and_saveexec_b64 s[26:27], vcc
    s_cbranch_execz .Ladd_end
    v_lshlrev_b32 v2, 2, v1
    global_load_dword v3, v2, s[8:9]
    global_load_dword v4, v2, s[10:11]
    s_waitcnt vmcnt(0)
    v_add_f32 v3, v3, v4
    global_store_dword v2, v3, s[12:13]
.Ladd_end:
    s_endpgm

// ============================================================
// 3: loop_blend(cycle_in, cur_io, beta_ptr, N)   wg=256
// cur_io[i] = cycle_in[i] + beta[0] * (cur_io[i] - cycle_in[i])
// ============================================================
BEGIN loop_blend
    s_load_dword s25, s[12:13], 0x0
    s_lshl_b32 s24, s2, 8
    v_add_u32 v1, s24, v0
    v_cmp_lt_u32 vcc, v1, s14
    s_and_saveexec_b64 s[26:27], vcc
    s_cbranch_execz .Llb_end
    v_lshlrev_b32 v2, 2, v1
    global_load_dword v3, v2, s[8:9]
    global_load_dword v4, v2, s[10:11]
    s_waitcnt vmcnt(0) lgkmcnt(0)
    v_sub_f32 v4, v4, v3
    v_fma_f32 v3, v4, s25, v3
    global_store_dword v2, v3, s[10:11]
.Llb_end:
    s_endpgm

// ============================================================
// 4: rmsnorm(x, w, y, N, eps_f32)   wg=256, lds=64, 1 WG
// If w == 0: unweighted RMSNorm (for loop_gate).
// ============================================================
BEGIN rmsnorm
    v_mov_b32 v2, 0              // sum_sq
    v_mov_b32 v1, v0             // i = tid
.Lrms_sum:
    v_cmp_lt_u32 vcc, v1, s14
    s_and_saveexec_b64 s[26:27], vcc
    s_cbranch_execz .Lrms_sum_done
    v_lshlrev_b32 v3, 2, v1
    global_load_dword v4, v3, s[8:9]
    s_waitcnt vmcnt(0)
    v_fma_f32 v2, v4, v4, v2
    v_add_u32 v1, 256, v1
    s_mov_b64 exec, s[26:27]
    s_branch .Lrms_sum
.Lrms_sum_done:
    s_mov_b64 exec, s[26:27]
    WAVE v_add_f32, 2
    // Store each wave's sum to LDS[wave*4]
    v_lshrrev_b32 v5, 6, v0      // wave_id 0..3
    v_and_b32 v6, 63, v0
    v_cmp_eq_u32 vcc, v6, 0
    s_and_saveexec_b64 s[26:27], vcc
    v_lshlrev_b32 v7, 2, v5
    ds_write_b32 v7, v2
    s_waitcnt lgkmcnt(0)
    s_mov_b64 exec, s[26:27]
    s_barrier
    // Every lane reads all 4 wave sums
    v_mov_b32 v8, 0
    ds_read_b32 v9, v8 offset:0
    ds_read_b32 v10, v8 offset:4
    ds_read_b32 v11, v8 offset:8
    ds_read_b32 v12, v8 offset:12
    s_waitcnt lgkmcnt(0)
    v_add_f32 v9, v9, v10
    v_add_f32 v11, v11, v12
    v_add_f32 v9, v9, v11
    // inv_rms = rsqrt(sum_sq / N + eps)
    v_cvt_f32_u32 v10, s14
    SFU v_rcp_f32, 10, 10
    v_fma_f32 v9, v9, v10, s15
    SFU v_rsq_f32, 9, 9          // v9 = inv_rms
    // Check if w == 0
    s_or_b32 s28, s10, s11
    v_mov_b32 v1, v0
.Lrms_out:
    v_cmp_lt_u32 vcc, v1, s14
    s_and_saveexec_b64 s[26:27], vcc
    s_cbranch_execz .Lrms_end
    v_lshlrev_b32 v3, 2, v1
    global_load_dword v4, v3, s[8:9]
    s_cmp_eq_u32 s28, 0
    s_cbranch_scc1 .Lrms_now
    global_load_dword v5, v3, s[10:11]
    s_waitcnt vmcnt(0)
    v_mul_f32 v4, v4, v9
    v_mul_f32 v4, v4, v5
    s_branch .Lrms_st
.Lrms_now:
    s_waitcnt vmcnt(0)
    v_mul_f32 v4, v4, v9
.Lrms_st:
    global_store_dword v3, v4, s[12:13]
    v_add_u32 v1, 256, v1
    s_mov_b64 exec, s[26:27]
    s_branch .Lrms_out
.Lrms_end:
    s_endpgm

// ============================================================
// 5: layernorm128(x, w, b, y, eps_f32)   wg=64, 1 WG (dim=128)
// Each lane handles elements v0 and v0+64.
// ============================================================
BEGIN layernorm128
    v_lshlrev_b32 v1, 2, v0
    global_load_dword v2, v1, s[8:9] offset:0
    global_load_dword v3, v1, s[8:9] offset:256
    global_load_dword v4, v1, s[10:11] offset:0
    global_load_dword v5, v1, s[10:11] offset:256
    global_load_dword v6, v1, s[12:13] offset:0
    global_load_dword v7, v1, s[12:13] offset:256
    s_waitcnt vmcnt(0)
    v_add_f32 v8, v2, v3
    WAVE v_add_f32, 8
    v_mul_f32 v8, 0x3c000000, v8     // * (1/128) = mean
    v_sub_f32 v2, v2, v8
    v_sub_f32 v3, v3, v8
    v_mul_f32 v9, v2, v2
    v_fma_f32 v9, v3, v3, v9
    WAVE v_add_f32, 9
    v_mul_f32 v9, 0x3c000000, v9
    v_add_f32 v9, s16, v9            // var + eps
    SFU v_rsq_f32, 9, 9              // inv_std
    v_mul_f32 v2, v2, v9
    v_mul_f32 v3, v3, v9
    v_fma_f32 v2, v2, v4, v6
    v_fma_f32 v3, v3, v5, v7
    global_store_dword v1, v2, s[14:15] offset:0
    global_store_dword v1, v3, s[14:15] offset:256
    s_endpgm

// ============================================================
// 6: silu_mul(g, u, y, N)   wg=256
// y[i] = (g[i] / (1 + exp(-g[i]))) * u[i]
// ============================================================
BEGIN silu_mul
    s_lshl_b32 s24, s2, 8
    v_add_u32 v1, s24, v0
    v_cmp_lt_u32 vcc, v1, s14
    s_and_saveexec_b64 s[26:27], vcc
    s_cbranch_execz .Lsilu_end
    v_lshlrev_b32 v2, 2, v1
    global_load_dword v3, v2, s[8:9]
    global_load_dword v4, v2, s[10:11]
    s_waitcnt vmcnt(0)
    v_mul_f32 v5, 0xbfb8aa3b, v3     // -g * log2(e)
    SFU v_exp_f32, 5, 5
    v_add_f32 v5, 1.0, v5
    SFU v_rcp_f32, 5, 5
    v_mul_f32 v3, v3, v5
    v_mul_f32 v3, v3, v4
    global_store_dword v2, v3, s[12:13]
.Lsilu_end:
    s_endpgm

// ============================================================
// 7: rope64(buf, cs_ptr, stride_f32, off_f32)  wg=64, gx=head
// LLAMA_ROPE_TYPE_NORM (adjacent pairs (2i, 2i+1), i=0..31).
// cs_ptr holds 64 floats: cs[2i]=cos, cs[2i+1]=sin.
// ============================================================
BEGIN rope64
    v_cmp_lt_u32 vcc, v0, 32
    s_and_saveexec_b64 s[26:27], vcc
    s_cbranch_execz .Lrope_end
    // head_base = buf + (gx * stride + off) * 4
    s_mul_i32 s24, s2, s12
    s_add_u32 s24, s24, s13
    s_lshl_b32 s24, s24, 2
    PADD 28, 8, s24
    v_lshlrev_b32 v1, 3, v0          // 8 * i bytes
    global_load_dwordx2 v[2:3], v1, s[28:29]
    global_load_dwordx2 v[4:5], v1, s[10:11] // v4=cos, v5=sin
    s_waitcnt vmcnt(0)
    // x0' = x0*cos - x1*sin; x1' = x0*sin + x1*cos
    v_mul_f32 v6, v2, v4
    v_fma_f32 v6, -v3, v5, v6
    v_mul_f32 v7, v2, v5
    v_fma_f32 v7, v3, v4, v7
    global_store_dwordx2 v[1:1], v[6:7], s[28:29]
.Lrope_end:
    s_endpgm

// ============================================================
// 8: hadamard128(buf)  wg=64, lds=512, gx=head
// In-place 128-point Walsh-Hadamard transform * (1/sqrt(128)).
// ============================================================
BEGIN hadamard128
    s_lshl_b32 s24, s2, 9            // gx * 128 * 4
    PADD 28, 8, s24
    v_lshlrev_b32 v1, 2, v0          // lane * 4
    global_load_dword v2, v1, s[28:29] offset:0
    global_load_dword v3, v1, s[28:29] offset:256
    s_waitcnt vmcnt(0)
    ds_write_b32 v1, v2 offset:0
    ds_write_b32 v1, v3 offset:256
    s_waitcnt lgkmcnt(0)
    // 7 butterfly stages: step = 1, 2, 4, 8, 16, 32, 64
    .irp st, 1, 2, 4, 8, 16, 32, 64
    // i0 = ((tid / st) * 2 * st) + (tid % st); i1 = i0 + st
    v_and_b32 v4, (\st - 1), v0
    v_and_b32 v5, (~(\st - 1)), v0
    v_lshlrev_b32 v5, 1, v5
    v_or_b32 v4, v5, v4              // i0
    v_lshlrev_b32 v6, 2, v4          // byte off i0
    v_add_u32 v7, (\st * 4), v6      // byte off i1
    ds_read_b32 v2, v6
    ds_read_b32 v3, v7
    s_waitcnt lgkmcnt(0)
    v_add_f32 v8, v2, v3
    v_sub_f32 v9, v2, v3
    ds_write_b32 v6, v8
    ds_write_b32 v7, v9
    s_waitcnt lgkmcnt(0)
    .endr
    ds_read_b32 v2, v1 offset:0
    ds_read_b32 v3, v1 offset:256
    s_waitcnt lgkmcnt(0)
    // 1 / sqrt(128) = 0.08838834764831845 = 0x3db504f3
    v_mul_f32 v2, 0x3db504f3, v2
    v_mul_f32 v3, 0x3db504f3, v3
    global_store_dword v1, v2, s[28:29] offset:0
    global_store_dword v1, v3, s[28:29] offset:256
    s_endpgm

// ============================================================
// Helper: Q4_K / Q5_K 6-bit scale & min extraction from 12-byte scales
// Inputs: s[30:31]=blk_ptr (scales at +4), v10=is (0..7)
// Outputs: v11=sc (f32), v12=m (f32). Clobbers v13..v16.
// ============================================================
.macro K4_SCALE_MIN
    v_cmp_lt_u32 vcc, v10, 4
    s_and_saveexec_b64 s[34:35], vcc
    // is < 4: sc = scales[is] & 63, m = scales[is+4] & 63
    v_add_u32 v13, 4, v10
    global_load_ubyte v14, v13, s[30:31] offset:0
    global_load_ubyte v15, v13, s[30:31] offset:4
    s_waitcnt vmcnt(0)
    v_and_b32 v11, 63, v14
    v_and_b32 v12, 63, v15
    s_xor_b64 exec, exec, s[34:35]
    // is >= 4: sc = (scales[is+4]&15)|((scales[is-4]>>6)<<4), m = (scales[is+4]>>4)|((scales[is]>>6)<<4)
    v_add_u32 v13, 8, v10            // 4 + is + 4
    global_load_ubyte v14, v13, s[30:31] offset:0   // scales[is+4]
    v_mov_b32 v13, v10               // 4 + (is - 4) = is
    global_load_ubyte v15, v13, s[30:31] offset:0   // scales[is-4]
    global_load_ubyte v16, v13, s[30:31] offset:4   // scales[is]
    s_waitcnt vmcnt(0)
    v_and_b32 v11, 15, v14
    v_lshrrev_b32 v15, 6, v15
    v_lshl_or_b32 v11, v15, 4, v11
    v_lshrrev_b32 v12, 4, v14
    v_lshrrev_b32 v16, 6, v16
    v_lshl_or_b32 v12, v16, 4, v12
    s_mov_b64 exec, s[34:35]
    v_cvt_f32_u32 v11, v11
    v_cvt_f32_u32 v12, v12
.endm

// ============================================================
// 9: embed_q4_k(W_base, out, tok_id, row_bytes)  wg=64, gx=blk (0..23)
// Dequantizes 1 Q4_K block (144 bytes -> 256 f32) per WG.
// ============================================================
BEGIN embed_q4_k
    // row_ptr = W_base + tok_id * row_bytes + gx * 144
    PMUL 30, 8, s12, s13, 32
    s_mul_i32 s32, s2, 144
    PADD 30, 30, s32
    // Load f16 d (+0) and dmin (+2)
    s_load_dword s24, s[30:31], 0x0
    s_waitcnt lgkmcnt(0)
    s_and_b32 s25, s24, 0xffff
    s_lshr_b32 s26, s24, 16
    v_cvt_f32_f16 v20, s25           // d
    v_cvt_f32_f16 v21, s26           // dmin
    v_and_b32 v1, 31, v0             // l = 0..31
    v_lshrrev_b32 v2, 5, v0          // hi = 0..1
    // out_base = out + gx * 1024 bytes
    s_lshl_b32 s32, s2, 10
    PADD 36, 10, s32
    // Loop c = 0..3 (chunks of 64 elems)
    .irp c, 0, 1, 2, 3
    v_add_u32 v10, (\c * 2), v2      // is = 2*c + hi
    K4_SCALE_MIN
    v_mul_f32 v11, v20, v11          // d1 = d * sc
    v_mul_f32 v12, v21, v12          // m1 = dmin * m
    v_add_u32 v13, (16 + \c * 32), v1
    global_load_ubyte v14, v13, s[30:31]
    s_waitcnt vmcnt(0)
    v_lshlrev_b32 v15, 2, v2         // shift = hi * 4
    v_lshrrev_b32 v14, v15, v14
    v_and_b32 v14, 15, v14
    v_cvt_f32_u32 v14, v14
    v_fma_f32 v14, v11, v14, -v12
    v_lshlrev_b32 v15, 5, v2         // hi * 32
    v_add_u32 v15, v15, v1
    v_add_u32 v15, (\c * 64), v15
    v_lshlrev_b32 v15, 2, v15
    global_store_dword v15, v14, s[36:37]
    .endr
    s_endpgm

// ============================================================
// 10: gemv_f32(W, x, y, K, scale_f32)   wg=64, gx=row
// ============================================================
BEGIN gemv_f32
    s_lshl_b32 s24, s14, 2           // K * 4 bytes
    PMUL 28, 8, s2, s24, 26          // W_row
    v_mov_b32 v2, 0                  // acc
    v_mov_b32 v1, v0                 // i = lane
.Lgf32_lp:
    v_cmp_lt_u32 vcc, v1, s14
    s_and_saveexec_b64 s[26:27], vcc
    s_cbranch_execz .Lgf32_done
    v_lshlrev_b32 v3, 2, v1
    global_load_dword v4, v3, s[28:29]
    global_load_dword v5, v3, s[10:11]
    s_waitcnt vmcnt(0)
    v_fma_f32 v2, v4, v5, v2
    v_add_u32 v1, 64, v1
    s_mov_b64 exec, s[26:27]
    s_branch .Lgf32_lp
.Lgf32_done:
    s_mov_b64 exec, s[26:27]
    WAVE v_add_f32, 2
    v_mul_f32 v2, v2, s15
    v_cmp_eq_u32 vcc, v0, 0
    s_and_saveexec_b64 s[26:27], vcc
    s_lshl_b32 s24, s2, 2
    v_mov_b32 v3, s24
    global_store_dword v3, v2, s[12:13]
    s_endpgm

// ============================================================
// 11: gemv_q8_0(W, x, y, nb, N, x_stride_f32, y_stride_f32, x_off_f32)
// wg=64, gx=row (0..N-1), gy=batch (0..B-1).
// Q8_0 block = 34 bytes (f16 d at +0, int8 qs[32] at +2).
// 2 blocks per iteration (half = v0>>5, t = v0&31). Safe 2B loads!
// ============================================================
BEGIN gemv_q8_0
    // row_idx = gy * N + gx
    s_mul_i32 s24, s3, s15
    s_add_u32 s24, s24, s2
    s_mul_i32 s25, s14, 34           // row_bytes = nb * 34
    PMUL 28, 8, s24, s25, 26         // s[28:29] = W_row
    // x_ptr = x + (gy * x_stride + x_off) * 4
    s_mul_i32 s24, s3, s16
    s_add_u32 s24, s24, s18
    s_lshl_b32 s24, s24, 2
    PADD 30, 10, s24                 // s[30:31] = x_batch
    v_lshrrev_b32 v1, 5, v0          // b = half (0 or 1)
    v_and_b32 v2, 31, v0             // t = 0..31
    v_mov_b32 v3, 0                  // acc
.Lq8_lp:
    v_cmp_lt_u32 vcc, v1, s14
    s_and_saveexec_b64 s[26:27], vcc
    s_cbranch_execz .Lq8_done
    v_mul_lo_u32 v4, v1, 34          // blk byte offset
    global_load_ushort v5, v4, s[28:29] offset:0
    v_add_u32 v6, v4, v2
    global_load_sbyte v7, v6, s[28:29] offset:2
    v_lshlrev_b32 v8, 5, v1          // b * 32
    v_add_u32 v8, v8, v2
    v_lshlrev_b32 v8, 2, v8
    global_load_dword v9, v8, s[30:31]
    s_waitcnt vmcnt(0)
    v_cvt_f32_f16 v5, v5
    v_cvt_f32_i32 v7, v7
    v_mul_f32 v7, v5, v7
    v_fma_f32 v3, v7, v9, v3
    v_add_u32 v1, 2, v1
    s_mov_b64 exec, s[26:27]
    s_branch .Lq8_lp
.Lq8_done:
    s_mov_b64 exec, s[26:27]
    WAVE v_add_f32, 3
    v_cmp_eq_u32 vcc, v0, 0
    s_and_saveexec_b64 s[26:27], vcc
    // y_idx = gy * y_stride + gx
    s_mul_i32 s24, s3, s17
    s_add_u32 s24, s24, s2
    s_lshl_b32 s24, s24, 2
    v_mov_b32 v4, s24
    global_store_dword v4, v3, s[12:13]
    s_endpgm

// ============================================================
// 12: gemv_q5_k(W, x, y, nb)  wg=64, gx=row
// Q5_K block = 176 bytes (d+0, dmin+2, scales[12]+4, qh[32]+16, qs[128]+48).
// ============================================================
BEGIN gemv_q5_k
    s_mul_i32 s25, s14, 176
    PMUL 30, 8, s2, s25, 26          // s[30:31] = blk_ptr
    s_mov_b32 s38, s10
    s_mov_b32 s39, s11               // s[38:39] = x_ptr
    v_and_b32 v1, 31, v0             // l = 0..31
    v_lshrrev_b32 v2, 5, v0          // hi = 0..1
    v_mov_b32 v3, 0                  // acc
    s_mov_b32 s28, 0                 // b = 0
.Lq5_lp:
    s_cmp_lt_u32 s28, s14
    s_cbranch_scc0 .Lq5_done
    s_load_dword s24, s[30:31], 0x0
    v_add_u32 v17, 16, v1            // qh[l]
    global_load_ubyte v18, v17, s[30:31]
    s_waitcnt vmcnt(0) lgkmcnt(0)
    s_and_b32 s25, s24, 0xffff
    s_lshr_b32 s26, s24, 16
    v_cvt_f32_f16 v20, s25           // d
    v_cvt_f32_f16 v21, s26           // dmin
    .irp c, 0, 1, 2, 3
    v_add_u32 v10, (\c * 2), v2      // is = 2*c + hi
    K4_SCALE_MIN
    v_mul_f32 v11, v20, v11          // d1
    v_mul_f32 v12, v21, v12          // m1
    v_add_u32 v13, (48 + \c * 32), v1
    global_load_ubyte v14, v13, s[30:31]
    v_lshlrev_b32 v15, 5, v2         // hi * 32
    v_add_u32 v15, v15, v1
    v_add_u32 v15, (\c * 64), v15
    v_lshlrev_b32 v15, 2, v15
    global_load_dword v19, v15, s[38:39]
    s_waitcnt vmcnt(0)
    v_lshlrev_b32 v16, 2, v2         // hi * 4
    v_lshrrev_b32 v14, v16, v14
    v_and_b32 v14, 15, v14
    // high bit: ((qh[l] >> (2*c + hi)) & 1) << 4
    v_lshrrev_b32 v16, v10, v18
    v_and_b32 v16, 1, v16
    v_lshl_or_b32 v14, v16, 4, v14
    v_cvt_f32_u32 v14, v14
    v_fma_f32 v14, v11, v14, -v12
    v_fma_f32 v3, v14, v19, v3
    .endr
    PADD 30, 30, 176
    PADD 38, 38, 1024
    s_add_u32 s28, s28, 1
    s_branch .Lq5_lp
.Lq5_done:
    WAVE v_add_f32, 3
    v_cmp_eq_u32 vcc, v0, 0
    s_and_saveexec_b64 s[26:27], vcc
    s_lshl_b32 s24, s2, 2
    v_mov_b32 v4, s24
    global_store_dword v4, v3, s[12:13]
    s_endpgm

// ============================================================
// 13: gemv_q6_k(W, x, y, nb)  wg=64, gx=row
// Q6_K block = 210 bytes (ql[128]+0, qh[64]+128, sc[16]+192, f16 d+208).
// half = v0>>5 (0..1), l = v0&31 (0..31), is = l>>4 (0..1).
// ============================================================
BEGIN gemv_q6_k
    s_mul_i32 s25, s14, 210
    PMUL 30, 8, s2, s25, 26          // s[30:31] = blk_ptr
    s_mov_b32 s38, s10
    s_mov_b32 s39, s11               // s[38:39] = x_ptr
    v_lshrrev_b32 v1, 5, v0          // half (0..1)
    v_and_b32 v2, 31, v0             // l (0..31)
    v_lshrrev_b32 v4, 4, v2          // is (0..1)
    // Precompute intra-block byte offsets for this lane
    v_lshlrev_b32 v5, 6, v1          // half * 64
    v_add_u32 v5, v5, v2             // ql0 off
    v_lshlrev_b32 v6, 5, v1          // half * 32
    v_add_u32 v6, 128, v6
    v_add_u32 v6, v6, v2             // qh off
    v_lshlrev_b32 v7, 3, v1          // half * 8
    v_add_u32 v7, 192, v7
    v_add_u32 v7, v7, v4             // sc0 off
    v_lshlrev_b32 v8, 7, v1          // half * 128
    v_add_u32 v8, v8, v2
    v_lshlrev_b32 v8, 2, v8          // x byte off for +0
    v_mov_b32 v3, 0                  // acc
    v_mov_b32 v22, 208
    s_mov_b32 s28, 0
.Lq6_lp:
    s_cmp_lt_u32 s28, s14
    s_cbranch_scc0 .Lq6_done
    global_load_ushort v9, v22, s[30:31]
    global_load_ubyte v10, v5, s[30:31] offset:0    // ql[l]
    global_load_ubyte v11, v5, s[30:31] offset:32   // ql[l+32]
    global_load_ubyte v12, v6, s[30:31] offset:0    // qh[l]
    global_load_sbyte v13, v7, s[30:31] offset:0    // sc[is+0]
    global_load_sbyte v14, v7, s[30:31] offset:2    // sc[is+2]
    global_load_sbyte v15, v7, s[30:31] offset:4    // sc[is+4]
    global_load_sbyte v16, v7, s[30:31] offset:6    // sc[is+6]
    global_load_dword v17, v8, s[38:39] offset:0
    global_load_dword v18, v8, s[38:39] offset:128
    global_load_dword v19, v8, s[38:39] offset:256
    global_load_dword v20, v8, s[38:39] offset:384
    s_waitcnt vmcnt(0)
    v_cvt_f32_f16 v9, v9             // d
    // q1 = ((ql0 & 15) | ((qh & 3) << 4)) - 32
    v_and_b32 v23, 15, v10
    v_and_b32 v24, 3, v12
    v_lshl_or_b32 v23, v24, 4, v23
    v_sub_i32 v23, v23, 32
    v_cvt_f32_i32 v23, v23
    v_cvt_f32_i32 v13, v13
    v_mul_f32 v23, v23, v13
    v_mul_f32 v21, v23, v17          // partial sum for block
    // q2 = ((ql1 & 15) | (((qh>>2)&3) << 4)) - 32
    v_and_b32 v23, 15, v11
    v_bfe_u32 v24, v12, 2, 2
    v_lshl_or_b32 v23, v24, 4, v23
    v_sub_i32 v23, v23, 32
    v_cvt_f32_i32 v23, v23
    v_cvt_f32_i32 v14, v14
    v_mul_f32 v23, v23, v14
    v_fma_f32 v21, v23, v18, v21
    // q3 = ((ql0 >> 4) | (((qh>>4)&3) << 4)) - 32
    v_lshrrev_b32 v23, 4, v10
    v_bfe_u32 v24, v12, 4, 2
    v_lshl_or_b32 v23, v24, 4, v23
    v_sub_i32 v23, v23, 32
    v_cvt_f32_i32 v23, v23
    v_cvt_f32_i32 v15, v15
    v_mul_f32 v23, v23, v15
    v_fma_f32 v21, v23, v19, v21
    // q4 = ((ql1 >> 4) | (((qh>>6)&3) << 4)) - 32
    v_lshrrev_b32 v23, 4, v11
    v_lshrrev_b32 v24, 6, v12
    v_lshl_or_b32 v23, v24, 4, v23
    v_sub_i32 v23, v23, 32
    v_cvt_f32_i32 v23, v23
    v_cvt_f32_i32 v16, v16
    v_mul_f32 v23, v23, v16
    v_fma_f32 v21, v23, v20, v21
    v_fma_f32 v3, v9, v21, v3
    PADD 30, 30, 210
    PADD 38, 38, 1024
    s_add_u32 s28, s28, 1
    s_branch .Lq6_lp
.Lq6_done:
    WAVE v_add_f32, 3
    v_cmp_eq_u32 vcc, v0, 0
    s_and_saveexec_b64 s[26:27], vcc
    s_lshl_b32 s24, s2, 2
    v_mov_b32 v4, s24
    global_store_dword v4, v3, s[12:13]
    s_endpgm

// ============================================================
// 14: gemv_iq4_xs(W, x, y, lut, nb)  wg=64, gx=row
// IQ4_XS block = 136 bytes (f16 d+0, u16 scales_h+2, u8 scales_l[4]+4, u8 qs[128]+8).
// ib = v0>>3 (0..7), pair = v0&7 (0..7) -> j = 2*pair, 2*pair+1 (4 elems/lane).
// kvalues_iq4nl[16 f32] is at lut + 18432.
// ============================================================
BEGIN gemv_iq4_xs
    s_mul_i32 s25, s16, 136
    PMUL 30, 8, s2, s25, 26          // s[30:31] = blk_ptr
    s_mov_b32 s38, s10
    s_mov_b32 s39, s11               // s[38:39] = x_ptr
    PADD 34, 14, 18432               // s[34:35] = kvalues_iq4nl[16 f32]
    v_lshrrev_b32 v1, 3, v0          // ib = 0..7
    v_and_b32 v2, 7, v0              // pair = 0..7
    v_lshrrev_b32 v4, 1, v1          // ib >> 1
    v_add_u32 v4, 4, v4              // scales_l byte off
    v_and_b32 v5, 1, v1
    v_lshlrev_b32 v5, 2, v5          // 4 * (ib & 1)
    v_lshlrev_b32 v6, 1, v1          // 2 * ib
    // qs byte off = 8 + ib*16 + pair*2
    v_lshlrev_b32 v7, 4, v1
    v_lshlrev_b32 v8, 1, v2
    v_add_u32 v7, v7, v8
    v_add_u32 v7, 8, v7
    // x byte off for j = pair*2: (ib*32 + pair*2) * 4
    v_lshlrev_b32 v9, 5, v1
    v_add_u32 v9, v9, v8
    v_lshlrev_b32 v9, 2, v9
    v_mov_b32 v3, 0                  // acc
    s_mov_b32 s28, 0
.Liq4_lp:
    s_cmp_lt_u32 s28, s16
    s_cbranch_scc0 .Liq4_done
    s_load_dword s24, s[30:31], 0x0  // lo16=d, hi16=scales_h
    global_load_ubyte v10, v4, s[30:31]
    global_load_ushort v11, v7, s[30:31] // qs[j], qs[j+1]
    global_load_dwordx2 v[12:13], v9, s[38:39] offset:0   // x[j], x[j+1]
    global_load_dwordx2 v[14:15], v9, s[38:39] offset:64  // x[j+16], x[j+17]
    s_waitcnt vmcnt(0) lgkmcnt(0)
    s_and_b32 s25, s24, 0xffff
    s_lshr_b32 s26, s24, 16          // scales_h
    v_cvt_f32_f16 v16, s25           // d
    v_lshrrev_b32 v10, v5, v10
    v_and_b32 v10, 15, v10
    v_lshrrev_b32 v17, v6, s26
    v_and_b32 v17, 3, v17
    v_lshl_or_b32 v10, v17, 4, v10   // ls (0..63)
    v_sub_i32 v10, v10, 32
    v_cvt_f32_i32 v10, v10
    v_mul_f32 v16, v16, v10          // dl = d * (ls - 32)
    // Extract 4 nibbles & look up kvalues_iq4nl
    v_and_b32 v18, 15, v11
    v_bfe_u32 v19, v11, 4, 4
    v_bfe_u32 v20, v11, 8, 4
    v_bfe_u32 v21, v11, 12, 4
    v_lshlrev_b32 v18, 2, v18
    v_lshlrev_b32 v19, 2, v19
    v_lshlrev_b32 v20, 2, v20
    v_lshlrev_b32 v21, 2, v21
    global_load_dword v18, v18, s[34:35]
    global_load_dword v19, v19, s[34:35]
    global_load_dword v20, v20, s[34:35]
    global_load_dword v21, v21, s[34:35]
    s_waitcnt vmcnt(0)
    v_mul_f32 v22, v18, v12          // q[j]_lo * x[j]
    v_fma_f32 v22, v19, v14, v22     // q[j]_hi * x[j+16]
    v_fma_f32 v22, v20, v13, v22     // q[j+1]_lo * x[j+1]
    v_fma_f32 v22, v21, v15, v22     // q[j+1]_hi * x[j+17]
    v_fma_f32 v3, v16, v22, v3
    PADD 30, 30, 136
    PADD 38, 38, 1024
    s_add_u32 s28, s28, 1
    s_branch .Liq4_lp
.Liq4_done:
    WAVE v_add_f32, 3
    v_cmp_eq_u32 vcc, v0, 0
    s_and_saveexec_b64 s[26:27], vcc
    s_lshl_b32 s24, s2, 2
    v_mov_b32 v4, s24
    global_store_dword v4, v3, s[12:13]
    s_endpgm

// ============================================================
// 15: moe_route(router, bias, sel_ids, sel_wts, scale_f32)
// wg=64, lds=2048, 1 WG. 256 experts (4 per lane).
// probs[e] = sigmoid(router[e]), score[e] = probs[e] + bias[e].
// Pick top 8 by score[e], w_k = (probs[e_k] / sum) * scale_f32.
// LDS layout: 0..1023 = probs[256], 1024..2047 = score[256].
// ============================================================
BEGIN moe_route
    .irp j, 0, 1, 2, 3
    v_add_u32 v1, (\j * 64), v0
    v_lshlrev_b32 v2, 2, v1
    global_load_dword v3, v2, s[8:9]
    global_load_dword v4, v2, s[10:11]
    s_waitcnt vmcnt(0)
    // sigmoid(v3)
    v_mul_f32 v5, 0xbfb8aa3b, v3
    SFU v_exp_f32, 5, 5
    v_add_f32 v5, 1.0, v5
    SFU v_rcp_f32, 5, 5              // probs[e]
    v_add_f32 v6, v5, v4             // score[e] = probs + bias
    ds_write_b32 v2, v5 offset:0
    ds_write_b32 v2, v6 offset:1024
    .endr
    s_waitcnt lgkmcnt(0)
    // Lane 0 does exact top-8 scan over 256 scores in LDS (microseconds, deterministic tie-break: lower index wins!)
    v_cmp_eq_u32 vcc, v0, 0
    s_and_saveexec_b64 s[26:27], vcc
    v_mov_b32 v10, 0                 // sum_w = 0
    s_mov_b32 s24, 0                 // k = 0..7
.Lmr_k:
    s_cmp_lt_u32 s24, 8
    s_cbranch_scc0 .Lmr_norm
    v_mov_b32 v11, 0xff800000        // best_score = -inf
    v_mov_b32 v12, 0                 // best_idx = 0
    s_mov_b32 s25, 0                 // e = 0..255
.Lmr_scan:
    s_cmp_lt_u32 s25, 256
    s_cbranch_scc0 .Lmr_pick
    s_lshl_b32 s28, s25, 2
    v_mov_b32 v13, s28
    ds_read_b32 v14, v13 offset:1024
    s_waitcnt lgkmcnt(0)
    v_cmp_gt_f32 vcc, v14, v11
    v_cndmask_b32 v11, v11, v14, vcc
    v_mov_b32 v15, s25
    v_cndmask_b32 v12, v12, v15, vcc
    s_add_u32 s25, s25, 1
    s_branch .Lmr_scan
.Lmr_pick:
    // Mask picked score to -inf in LDS, read unbiased prob
    v_lshlrev_b32 v13, 2, v12
    v_mov_b32 v14, 0xff800000
    ds_write_b32 v13, v14 offset:1024
    ds_read_b32 v15, v13 offset:0
    s_waitcnt lgkmcnt(0)
    v_add_f32 v10, v10, v15          // sum_w += prob
    s_lshl_b32 s28, s24, 2
    v_mov_b32 v16, s28
    global_store_dword v16, v12, s[12:13]   // sel_ids[k]
    ds_write_b32 v16, v15 offset:2048       // stash raw weight in LDS[2048+4k]
    s_waitcnt lgkmcnt(0)
    s_add_u32 s24, s24, 1
    s_branch .Lmr_k
.Lmr_norm:
    // factor = scale_f32 / (sum_w + 1e-20)
    v_add_f32 v10, 0x1e3ce508, v10
    SFU v_rcp_f32, 10, 10
    v_mul_f32 v10, v10, s16
    s_mov_b32 s24, 0
.Lmr_st:
    s_cmp_lt_u32 s24, 8
    s_cbranch_scc0 .Lmr_end
    s_lshl_b32 s28, s24, 2
    v_mov_b32 v16, s28
    ds_read_b32 v15, v16 offset:2048
    s_waitcnt lgkmcnt(0)
    v_mul_f32 v15, v15, v10
    global_store_dword v16, v15, s[14:15]
    s_add_u32 s24, s24, 1
    s_branch .Lmr_st
.Lmr_end:
    s_endpgm

// ============================================================
// Helper macro for 8-element IQ1 dot product with delta & dl
// Inputs: v[20:21]=grid u64 (8 signed i8), v22=delta (f32), v23=dl (f32),
//         v[24:27]=x[0..3], v[28:31]=x[4..7], v3=acc. Clobbers v32, v33.
// ============================================================
.macro IQ1_DOT8
    v_mov_b32 v33, 0
    .irp j, 0, 1, 2, 3
    v_bfe_i32 v32, v20, (\j * 8), 8
    v_cvt_f32_i32 v32, v32
    v_add_f32 v32, v32, v22
    v_fma_f32 v33, v32, v[24+\j], v33
    .endr
    .irp j, 0, 1, 2, 3
    v_bfe_i32 v32, v21, (\j * 8), 8
    v_cvt_f32_i32 v32, v32
    v_add_f32 v32, v32, v22
    v_fma_f32 v33, v32, v[28+\j], v33
    .endr
    v_fma_f32 v3, v23, v33, v3
.endm

// ============================================================
// 16: moe_iq1_m(W, x, y, lut, sel_ids, nb, N, x_stride_f32)
// wg=64, gx=row (0..N-1), gy=expert_slot (0..7).
// IQ1_M block = 56 bytes (qs[32]+0, qh[16]+32, scales[8]+48).
// 2 superblocks per iter: half=v0>>5, g=v0&31, ib=g>>2, l=g&3.
// ============================================================
BEGIN moe_iq1_m
    // exp_id = sel_ids[gy]
    s_lshl_b32 s24, s3, 2
    s_load_dword s25, s[16:17], s24
    s_waitcnt lgkmcnt(0)
    // row_idx = exp_id * N + gx
    s_mul_i32 s24, s25, s19
    s_add_u32 s24, s24, s2
    s_mul_i32 s26, s18, 56           // row_bytes = nb * 56
    PMUL 28, 8, s24, s26, 27         // s[28:29] = W_row
    // x_ptr = x + gy * x_stride * 4
    s_mul_i32 s24, s3, s20
    s_lshl_b32 s24, s24, 2
    PADD 30, 10, s24                 // s[30:31] = x_exp
    v_lshrrev_b32 v1, 5, v0          // b = half (0 or 1)
    v_and_b32 v2, 31, v0             // g = 0..31
    v_lshrrev_b32 v4, 2, v2          // ib = 0..7
    v_and_b32 v5, 3, v2              // l = 0..3
    v_lshrrev_b32 v6, 1, v2          // g >> 1 (qh byte idx)
    v_and_b32 v7, 1, v2
    v_lshlrev_b32 v7, 2, v7          // (g & 1) * 4 (nibble shift in qh)
    v_lshrrev_b32 v8, 1, v4          // ib >> 1 (sc u16 idx)
    v_lshlrev_b32 v8, 1, v8          // (ib >> 1) * 2
    // sc_shift = 6*(ib&1) + (l>=2 ? 3 : 0)
    v_and_b32 v9, 1, v4
    v_mul_lo_u32 v9, v9, 6
    v_lshrrev_b32 v10, 1, v5         // l >> 1 (0 or 1)
    v_mul_lo_u32 v10, v10, 3
    v_add_u32 v9, v9, v10            // sc_shift
    v_mov_b32 v3, 0                  // acc
.Liq1m_lp:
    v_cmp_lt_u32 vcc, v1, s18
    s_and_saveexec_b64 s[34:35], vcc
    s_cbranch_execz .Liq1m_done
    v_mul_lo_u32 v11, v1, 56         // blk byte off
    // Load 8 bytes of scales (+48) as 2 dwords (blk is 8-byte aligned!)
    global_load_dwordx2 v[12:13], v11, s[28:29] offset:48
    v_add_u32 v14, v11, v2
    global_load_ubyte v15, v14, s[28:29] offset:0    // qs[g]
    v_add_u32 v14, v11, v6
    global_load_ubyte v16, v14, s[28:29] offset:32   // qh[g>>1]
    v_add_u32 v14, v11, v8
    global_load_ushort v17, v14, s[28:29] offset:48  // sc[ib>>1]
    // Load 8 floats of x: (b*256 + g*8) * 4 = b*1024 + g*32
    v_lshlrev_b32 v18, 10, v1
    v_lshlrev_b32 v19, 5, v2
    v_add_u32 v18, v18, v19
    global_load_dwordx4 v[24:27], v18, s[30:31] offset:0
    global_load_dwordx4 v[28:31], v18, s[30:31] offset:16
    s_waitcnt vmcnt(0)
    // Reconstruct f16 scale from v12 (sc0 | sc1<<16), v13 (sc2 | sc3<<16)
    // u16 = (sc0>>12) | ((sc1>>8)&0xf0) | ((sc2>>4)&0xf00) | (sc3&0xf000)
    v_bfe_u32 v34, v12, 12, 4        // sc0 >> 12
    v_bfe_u32 v35, v12, 28, 4        // sc1 >> 12
    v_lshl_or_b32 v34, v35, 4, v34
    v_bfe_u32 v35, v13, 12, 4        // sc2 >> 12
    v_lshl_or_b32 v34, v35, 8, v34
    v_bfe_u32 v35, v13, 28, 4        // sc3 >> 12
    v_lshl_or_b32 v34, v35, 12, v34
    v_cvt_f32_f16 v34, v34           // d
    // dl = d * (2 * ((sc[ib>>1] >> sc_shift) & 7) + 1)
    v_lshrrev_b32 v17, v9, v17
    v_and_b32 v17, 7, v17
    v_lshlrev_b32 v17, 1, v17
    v_add_u32 v17, 1, v17
    v_cvt_f32_u32 v17, v17
    v_mul_f32 v23, v34, v17          // dl
    // nib = (qh >> ((g&1)*4)) & 15
    v_lshrrev_b32 v16, v7, v16
    v_and_b32 v35, 7, v16            // high 3 bits of idx
    v_lshl_or_b32 v15, v35, 8, v15   // grid idx (0..2047)
    // delta = (nib & 8) ? -0.125 : +0.125
    v_and_b32 v35, 8, v16
    v_cmp_ne_u32 vcc, v35, 0
    v_mov_b32 v22, 0x3e000000
    v_mov_b32 v35, 0xbe000000
    v_cndmask_b32 v22, v22, v35, vcc
    // Load iq1s_grid[idx] (8 bytes at lut + idx*8)
    v_lshlrev_b32 v15, 3, v15
    global_load_dwordx2 v[20:21], v15, s[14:15]
    s_waitcnt vmcnt(0)
    IQ1_DOT8
    v_add_u32 v1, 2, v1
    s_mov_b64 exec, s[34:35]
    s_branch .Liq1m_lp
.Liq1m_done:
    s_mov_b64 exec, s[34:35]
    WAVE v_add_f32, 3
    v_cmp_eq_u32 vcc, v0, 0
    s_and_saveexec_b64 s[34:35], vcc
    // y[gy * N + gx]
    s_mul_i32 s24, s3, s19
    s_add_u32 s24, s24, s2
    s_lshl_b32 s24, s24, 2
    v_mov_b32 v4, s24
    global_store_dword v4, v3, s[12:13]
    s_endpgm

// ============================================================
// 17: moe_iq1_s(W, x, y, lut, sel_ids, nb, N, x_stride_f32)
// wg=64, gx=row (0..N-1), gy=expert_slot (0..7).
// IQ1_S block = 50 bytes (f16 d+0, u8 qs[32]+2, u16 qh[8]+34).
// ============================================================
BEGIN moe_iq1_s
    s_lshl_b32 s24, s3, 2
    s_load_dword s25, s[16:17], s24
    s_waitcnt lgkmcnt(0)
    s_mul_i32 s24, s25, s19
    s_add_u32 s24, s24, s2
    s_mul_i32 s26, s18, 50           // row_bytes = nb * 50
    PMUL 28, 8, s24, s26, 27
    s_mul_i32 s24, s3, s20
    s_lshl_b32 s24, s24, 2
    PADD 30, 10, s24
    v_lshrrev_b32 v1, 5, v0          // b = half (0 or 1)
    v_and_b32 v2, 31, v0             // g = 0..31
    v_lshrrev_b32 v4, 2, v2          // ib = 0..7
    v_and_b32 v5, 3, v2              // l = 0..3
    v_mul_lo_u32 v6, v5, 3           // 3 * l
    v_lshlrev_b32 v7, 1, v4          // ib * 2
    v_mov_b32 v3, 0
.Liq1s_lp:
    v_cmp_lt_u32 vcc, v1, s18
    s_and_saveexec_b64 s[34:35], vcc
    s_cbranch_execz .Liq1s_done
    v_mul_lo_u32 v11, v1, 50
    global_load_ushort v12, v11, s[28:29] offset:0   // d (f16)
    v_add_u32 v14, v11, v2
    global_load_ubyte v15, v14, s[28:29] offset:2    // qs[g]
    v_add_u32 v14, v11, v7
    global_load_ushort v16, v14, s[28:29] offset:34  // qh[ib]
    v_lshlrev_b32 v18, 10, v1
    v_lshlrev_b32 v19, 5, v2
    v_add_u32 v18, v18, v19
    global_load_dwordx4 v[24:27], v18, s[30:31] offset:0
    global_load_dwordx4 v[28:31], v18, s[30:31] offset:16
    s_waitcnt vmcnt(0)
    v_cvt_f32_f16 v12, v12           // d
    // dl = d * (2 * ((qh >> 12) & 7) + 1)
    v_bfe_u32 v17, v16, 12, 3
    v_lshlrev_b32 v17, 1, v17
    v_add_u32 v17, 1, v17
    v_cvt_f32_u32 v17, v17
    v_mul_f32 v23, v12, v17          // dl
    // delta = (qh & 0x8000) ? -0.125 : +0.125
    v_and_b32 v35, 0x8000, v16
    v_cmp_ne_u32 vcc, v35, 0
    v_mov_b32 v22, 0x3e000000
    v_mov_b32 v35, 0xbe000000
    v_cndmask_b32 v22, v22, v35, vcc
    // idx = qs[g] | (((qh >> (3*l)) & 7) << 8)
    v_lshrrev_b32 v35, v6, v16
    v_and_b32 v35, 7, v35
    v_lshl_or_b32 v15, v35, 8, v15
    v_lshlrev_b32 v15, 3, v15
    global_load_dwordx2 v[20:21], v15, s[14:15]
    s_waitcnt vmcnt(0)
    IQ1_DOT8
    v_add_u32 v1, 2, v1
    s_mov_b64 exec, s[34:35]
    s_branch .Liq1s_lp
.Liq1s_done:
    s_mov_b64 exec, s[34:35]
    WAVE v_add_f32, 3
    v_cmp_eq_u32 vcc, v0, 0
    s_and_saveexec_b64 s[34:35], vcc
    s_mul_i32 s24, s3, s19
    s_add_u32 s24, s24, s2
    s_lshl_b32 s24, s24, 2
    v_mov_b32 v4, s24
    global_store_dword v4, v3, s[12:13]
    s_endpgm

// ============================================================
// 18: moe_iq2_xxs(W, x, y, lut, sel_ids, nb, N, x_stride_f32)
// wg=64, gx=row (0..N-1), gy=expert_slot (0..7).
// IQ2_XXS block = 66 bytes (f16 d+0, 8 groups of 8 bytes at +2: aux0[4B], aux1[4B]).
// iq2xxs_grid[256] (2048B) is at lut + 16384. Safe 2B loads!
// ============================================================
BEGIN moe_iq2_xxs
    s_lshl_b32 s24, s3, 2
    s_load_dword s25, s[16:17], s24
    s_waitcnt lgkmcnt(0)
    s_mul_i32 s24, s25, s19
    s_add_u32 s24, s24, s2
    s_mul_i32 s26, s18, 66           // row_bytes = nb * 66
    PMUL 28, 8, s24, s26, 27
    s_mul_i32 s24, s3, s20
    s_lshl_b32 s24, s24, 2
    PADD 30, 10, s24
    PADD 36, 14, 16384               // s[36:37] = iq2xxs_grid[256]
    v_lshrrev_b32 v1, 5, v0          // b = half (0 or 1)
    v_and_b32 v2, 31, v0             // g = 0..31
    v_lshrrev_b32 v4, 2, v2          // ib32 = 0..7
    v_and_b32 v5, 3, v2              // l = 0..3
    v_lshlrev_b32 v6, 3, v4          // ib32 * 8
    v_add_u32 v7, v6, v5             // ib32*8 + l (grid idx byte off from +2)
    v_mul_lo_u32 v8, v5, 7           // 7 * l (shift in aux1)
    v_mov_b32 v3, 0
.Liq2x_lp:
    v_cmp_lt_u32 vcc, v1, s18
    s_and_saveexec_b64 s[34:35], vcc
    s_cbranch_execz .Liq2x_done
    s_mov_b32 s90, 66
    v_mul_lo_u32 v11, v1, s90
    global_load_ushort v12, v11, s[28:29] offset:0   // d (f16)
    v_add_u32 v14, v11, v7
    global_load_ubyte v15, v14, s[28:29] offset:2    // aux8[l]
    v_add_u32 v14, v11, v6
    global_load_ushort v16, v14, s[28:29] offset:6   // aux1 lo16
    global_load_ushort v17, v14, s[28:29] offset:8   // aux1 hi16
    v_lshlrev_b32 v18, 10, v1
    v_lshlrev_b32 v19, 5, v2
    v_add_u32 v18, v18, v19
    global_load_dwordx4 v[24:27], v18, s[30:31] offset:0
    global_load_dwordx4 v[28:31], v18, s[30:31] offset:16
    s_waitcnt vmcnt(0)
    v_lshl_or_b32 v16, v17, 16, v16  // aux32[1]
    v_cvt_f32_f16 v12, v12           // d
    // db = d * (0.5 + (aux1 >> 28)) * 0.25
    v_lshrrev_b32 v17, 28, v16
    v_cvt_f32_u32 v17, v17
    v_add_f32 v17, 0.5, v17
    v_mul_f32 v17, 0x3e800000, v17   // * 0.25
    v_mul_f32 v23, v12, v17          // db
    // signs = s7 | ((popcount(s7) & 1) << 7)
    v_lshrrev_b32 v22, v8, v16
    v_and_b32 v22, 127, v22
    v_bcnt_u32_b32 v34, v22, 0
    v_and_b32 v34, 1, v34
    v_lshl_or_b32 v22, v34, 7, v22   // 8 sign bits!
    // Load iq2xxs_grid[aux8[l]] (8 bytes)
    v_lshlrev_b32 v15, 3, v15
    global_load_dwordx2 v[20:21], v15, s[36:37]
    s_waitcnt vmcnt(0)
    v_mov_b32 v33, 0
    .irp j, 0, 1, 2, 3
    v_bfe_u32 v32, v20, (\j * 8), 8
    v_cvt_f32_u32 v32, v32
    v_bfe_u32 v34, v22, \j, 1
    v_lshlrev_b32 v34, 31, v34
    v_xor_b32 v32, v32, v34
    v_fma_f32 v33, v32, v[24+\j], v33
    .endr
    .irp j, 0, 1, 2, 3
    v_bfe_u32 v32, v21, (\j * 8), 8
    v_cvt_f32_u32 v32, v32
    v_bfe_u32 v34, v22, (\j + 4), 1
    v_lshlrev_b32 v34, 31, v34
    v_xor_b32 v32, v32, v34
    v_fma_f32 v33, v32, v[28+\j], v33
    .endr
    v_fma_f32 v3, v23, v33, v3
    v_add_u32 v1, 2, v1
    s_mov_b64 exec, s[34:35]
    s_branch .Liq2x_lp
.Liq2x_done:
    s_mov_b64 exec, s[34:35]
    WAVE v_add_f32, 3
    v_cmp_eq_u32 vcc, v0, 0
    s_and_saveexec_b64 s[34:35], vcc
    s_mul_i32 s24, s3, s19
    s_add_u32 s24, s24, s2
    s_lshl_b32 s24, s24, 2
    v_mov_b32 v4, s24
    global_store_dword v4, v3, s[12:13]
    s_endpgm

// ============================================================
// 19: moe_reduce(h_io, sh_out, exp_out, sel_wts, N)  wg=256
// h[i] += sh_out[i] + sum_{k=0..7} sel_wts[k] * exp_out[k*N + i]
// ============================================================
BEGIN moe_reduce
    s_load_dwordx8 s[32:39], s[14:15], 0x0   // sel_wts[0..7]
    s_lshl_b32 s24, s2, 8
    v_add_u32 v1, s24, v0
    v_cmp_lt_u32 vcc, v1, s16
    s_and_saveexec_b64 s[26:27], vcc
    s_cbranch_execz .Lmred_end
    v_lshlrev_b32 v2, 2, v1
    global_load_dword v3, v2, s[8:9]         // h[i]
    global_load_dword v4, v2, s[10:11]       // sh_out[i]
    s_waitcnt vmcnt(0) lgkmcnt(0)
    v_add_f32 v3, v3, v4
    s_lshl_b32 s25, s16, 2                   // N * 4 bytes
    s_mov_b32 s28, s12
    s_mov_b32 s29, s13
    .irp k, 0, 1, 2, 3, 4, 5, 6, 7
    global_load_dword v5, v2, s[28:29]
    s_waitcnt vmcnt(0)
    v_fma_f32 v3, v5, s[32+\k], v3
    PADD 28, 28, s25
    .endr
    global_store_dword v2, v3, s[8:9]
.Lmred_end:
    s_endpgm

// ============================================================
// 20: loop_sigmoid(dot_ptr, bias_ptr, beta_out)  wg=64, 1 WG
// ============================================================
BEGIN loop_sigmoid
    v_cmp_eq_u32 vcc, v0, 0
    s_and_saveexec_b64 s[26:27], vcc
    v_mov_b32 v1, 0
    global_load_dword v2, v1, s[8:9]
    global_load_dword v3, v1, s[10:11]
    s_waitcnt vmcnt(0)
    v_add_f32 v2, v2, v3
    v_mul_f32 v2, 0xbfb8aa3b, v2
    SFU v_exp_f32, 2, 2
    v_add_f32 v2, 1.0, v2
    SFU v_rcp_f32, 2, 2
    global_store_dword v1, v2, s[12:13]
    s_endpgm

// ============================================================
// 21: pack_q_mla(q_abs, q_raw, Q_out)  wg=64, gx=head (0..63)
// Q_out[h, 0..511] = q_abs[h, 0..511]
// Q_out[h, 512..575] = q_raw[h, 192..255]
// ============================================================
BEGIN pack_q_mla
    s_mul_i32 s24, s2, 2048          // h * 512 * 4
    PADD 26, 8, s24                  // q_abs[h]
    s_mul_i32 s24, s2, 1024          // h * 256 * 4
    s_add_u32 s24, s24, 768          // + 192 * 4
    PADD 28, 10, s24                 // q_pe[h]
    s_mul_i32 s24, s2, 2304          // h * 576 * 4
    PADD 30, 12, s24                 // Q_out[h]
    v_lshlrev_b32 v1, 2, v0          // lane * 4
    .irp j, 0, 1, 2, 3, 4, 5, 6, 7
    global_load_dword v2, v1, s[26:27] offset:(\j * 256)
    s_waitcnt vmcnt(0)
    global_store_dword v1, v2, s[30:31] offset:(\j * 256)
    .endr
    global_load_dword v2, v1, s[28:29] offset:0
    s_waitcnt vmcnt(0)
    global_store_dword v1, v2, s[30:31] offset:2048
    s_endpgm

// ============================================================
// 22: kv_store(kv_cmpr, k_pe, dst_bank, slot)  wg=64, 1 WG
// Writes [kv_cmpr(512), k_pe(64)] into dst_bank + slot * 576 * 4.
// ============================================================
BEGIN kv_store
    PMUL 26, 12, s14, 2304, 28
    v_lshlrev_b32 v1, 2, v0
    .irp j, 0, 1, 2, 3, 4, 5, 6, 7
    global_load_dword v2, v1, s[8:9] offset:(\j * 256)
    s_waitcnt vmcnt(0)
    global_store_dword v1, v2, s[26:27] offset:(\j * 256)
    .endr
    global_load_dword v2, v1, s[10:11] offset:0
    s_waitcnt vmcnt(0)
    global_store_dword v1, v2, s[26:27] offset:2048
    s_endpgm

// ============================================================
// 23: mla_attn(Q, kv_main, kv_swa, top_k, out, n_main, n_swa, kq_scale)
// wg=256 (4 waves), lds=2560, gx=head (0..63).
// LDS[0..2303] = Q[h, 0..575], LDS[2304..2319] = 4 wave partial dot sums.
// Unified online softmax over kv_main (n_main, indexed by top_k if !=0)
// and kv_swa (n_swa, slots 0..n_swa-1).
// ============================================================
BEGIN mla_attn
    // Load Q[h, 0..575] into LDS[0..2303]
    s_mul_i32 s24, s2, 2304
    PADD 26, 8, s24                  // Q[h]
    v_lshlrev_b32 v1, 2, v0          // tid * 4
    global_load_dword v2, v1, s[26:27] offset:0
    global_load_dword v3, v1, s[26:27] offset:1024
    s_waitcnt vmcnt(0)
    ds_write_b32 v1, v2 offset:0
    ds_write_b32 v1, v3 offset:1024
    v_cmp_lt_u32 vcc, v0, 64
    s_and_saveexec_b64 s[28:29], vcc
    global_load_dword v4, v1, s[26:27] offset:2048
    s_waitcnt vmcnt(0)
    ds_write_b32 v1, v4 offset:2048
    s_mov_b64 exec, s[28:29]
    s_waitcnt lgkmcnt(0)
    s_barrier
    // Keep Q[tid], Q[tid+256], and Q[tid+512] (for tid<64) in registers!
    // v2=Q[tid], v3=Q[tid+256], v4=Q[tid+512] (0 if tid>=64)
    v_cmp_ge_u32 vcc, v0, 64
    v_cndmask_b32 v4, v4, 0, vcc
    // Wave bookkeeping for 4-wave reduce
    v_lshrrev_b32 v5, 6, v0          // wave_id (0..3)
    v_lshlrev_b32 v5, 2, v5
    v_add_u32 v5, 2304, v5           // LDS slot for this wave
    v_and_b32 v6, 63, v0             // lane_in_wave
    // Online softmax state
    v_mov_b32 v10, 0xff800000        // m = -inf
    v_mov_b32 v11, 0                 // l = 0
    v_mov_b32 v12, 0                 // acc0 (dim tid)
    v_mov_b32 v13, 0                 // acc1 (dim tid+256)
    // Loop pass 1: t = 0..n_main-1
    s_or_b32 s30, s14, s15           // has_topk = (top_k != 0)
    s_mov_b32 s32, 0                 // t = 0
.Lmla_m_lp:
    s_cmp_lt_u32 s32, s18
    s_cbranch_scc0 .Lmla_swa_init
    s_cmp_eq_u32 s30, 0
    s_cbranch_scc1 .Lmla_m_dense
    s_lshl_b32 s33, s32, 2
    s_load_dword s34, s[14:15], s33  // slot = top_k[t]
    s_waitcnt lgkmcnt(0)
    s_branch .Lmla_m_go
.Lmla_m_dense:
    s_mov_b32 s34, s32
.Lmla_m_go:
    PMUL 36, 10, s34, 2304, 38       // s[36:37] = kv_main + slot * 2304
    // Load K[tid], K[tid+256], K[tid+512]
    global_load_dword v14, v1, s[36:37] offset:0
    global_load_dword v15, v1, s[36:37] offset:1024
    v_mov_b32 v16, 0
    v_cmp_lt_u32 vcc, v0, 64
    s_and_saveexec_b64 s[40:41], vcc
    global_load_dword v16, v1, s[36:37] offset:2048
    s_mov_b64 exec, s[40:41]
    s_waitcnt vmcnt(0)
    v_mul_f32 v17, v2, v14
    v_fma_f32 v17, v3, v15, v17
    v_fma_f32 v17, v4, v16, v17
    WAVE v_add_f32, 17
    v_cmp_eq_u32 vcc, v6, 0
    s_and_saveexec_b64 s[40:41], vcc
    ds_write_b32 v5, v17
    s_waitcnt lgkmcnt(0)
    s_mov_b64 exec, s[40:41]
    s_barrier
    v_mov_b32 v18, 2304
    ds_read_b32 v17, v18 offset:0
    ds_read_b32 v19, v18 offset:4
    ds_read_b32 v20, v18 offset:8
    ds_read_b32 v21, v18 offset:12
    s_waitcnt lgkmcnt(0)
    v_add_f32 v17, v17, v19
    v_add_f32 v20, v20, v21
    v_add_f32 v17, v17, v20
    v_mul_f32 v17, v17, s20          // score = dot * kq_scale
    // Online softmax update
    v_max_f32 v19, v10, v17          // m_new
    v_sub_f32 v20, v10, v19
    v_mul_f32 v20, 0x3fb8aa3b, v20   // (m - m_new) * log2(e)
    SFU v_exp_f32, 20, 20            // alpha
    v_sub_f32 v21, v17, v19
    v_mul_f32 v21, 0x3fb8aa3b, v21   // (score - m_new) * log2(e)
    SFU v_exp_f32, 21, 21            // p
    v_fma_f32 v11, v11, v20, v21     // l = l*alpha + p
    v_mul_f32 v12, v12, v20
    v_fma_f32 v12, v21, v14, v12     // acc0 = acc0*alpha + p*V[tid]
    v_mul_f32 v13, v13, v20
    v_fma_f32 v13, v21, v15, v13     // acc1 = acc1*alpha + p*V[tid+256]
    v_mov_b32 v10, v19               // m = m_new
    s_barrier
    s_add_u32 s32, s32, 1
    s_branch .Lmla_m_lp

.Lmla_swa_init:
    s_mov_b32 s32, 0
.Lmla_s_lp:
    s_cmp_lt_u32 s32, s19
    s_cbranch_scc0 .Lmla_finish
    PMUL 36, 12, s32, 2304, 38       // s[36:37] = kv_swa + t * 2304
    global_load_dword v14, v1, s[36:37] offset:0
    global_load_dword v15, v1, s[36:37] offset:1024
    v_mov_b32 v16, 0
    v_cmp_lt_u32 vcc, v0, 64
    s_and_saveexec_b64 s[40:41], vcc
    global_load_dword v16, v1, s[36:37] offset:2048
    s_mov_b64 exec, s[40:41]
    s_waitcnt vmcnt(0)
    v_mul_f32 v17, v2, v14
    v_fma_f32 v17, v3, v15, v17
    v_fma_f32 v17, v4, v16, v17
    WAVE v_add_f32, 17
    v_cmp_eq_u32 vcc, v6, 0
    s_and_saveexec_b64 s[40:41], vcc
    ds_write_b32 v5, v17
    s_waitcnt lgkmcnt(0)
    s_mov_b64 exec, s[40:41]
    s_barrier
    v_mov_b32 v18, 2304
    ds_read_b32 v17, v18 offset:0
    ds_read_b32 v19, v18 offset:4
    ds_read_b32 v20, v18 offset:8
    ds_read_b32 v21, v18 offset:12
    s_waitcnt lgkmcnt(0)
    v_add_f32 v17, v17, v19
    v_add_f32 v20, v20, v21
    v_add_f32 v17, v17, v20
    v_mul_f32 v17, v17, s20
    v_max_f32 v19, v10, v17
    v_sub_f32 v20, v10, v19
    v_mul_f32 v20, 0x3fb8aa3b, v20
    SFU v_exp_f32, 20, 20
    v_sub_f32 v21, v17, v19
    v_mul_f32 v21, 0x3fb8aa3b, v21
    SFU v_exp_f32, 21, 21
    v_fma_f32 v11, v11, v20, v21
    v_mul_f32 v12, v12, v20
    v_fma_f32 v12, v21, v14, v12
    v_mul_f32 v13, v13, v20
    v_fma_f32 v13, v21, v15, v13
    v_mov_b32 v10, v19
    s_barrier
    s_add_u32 s32, s32, 1
    s_branch .Lmla_s_lp

.Lmla_finish:
    SFU v_rcp_f32, 11, 11
    v_mul_f32 v12, v12, v11
    v_mul_f32 v13, v13, v11
    s_mul_i32 s24, s2, 2048          // h * 512 * 4
    PADD 26, 16, s24
    global_store_dword v1, v12, s[26:27] offset:0
    global_store_dword v1, v13, s[26:27] offset:1024
    s_endpgm

// ============================================================
// 24: dsa_score(iq[32,128], lid_k[n_kv,128], iw[32], scores[n_kv])
// wg=64, gx=t (0..n_kv-1). Each lane handles dims v0 and v0+64.
// ============================================================
BEGIN dsa_score
    PMUL 26, 10, s2, 512, 28         // lid_k[t] (128 * 4 = 512 bytes)
    v_lshlrev_b32 v1, 2, v0
    global_load_dword v2, v1, s[26:27] offset:0
    global_load_dword v3, v1, s[26:27] offset:256
    s_waitcnt vmcnt(0)
    v_mov_b32 v4, 0                  // total score (only valid in lane 0)
    s_mov_b32 s30, s8
    s_mov_b32 s31, s9                // iq_ptr
    s_mov_b32 s24, 0                 // h = 0..31
.Ldsa_lp:
    s_cmp_lt_u32 s24, 32
    s_cbranch_scc0 .Ldsa_done
    s_lshl_b32 s25, s24, 2
    s_load_dword s28, s[12:13], s25  // iw[h] (already prescaled by 1/64)
    global_load_dword v5, v1, s[30:31] offset:0
    global_load_dword v6, v1, s[30:31] offset:256
    s_waitcnt vmcnt(0) lgkmcnt(0)
    v_mul_f32 v7, v2, v5
    v_fma_f32 v7, v3, v6, v7
    WAVE v_add_f32, 7
    v_max_f32 v7, 0.0, v7            // ReLU(dot)
    v_fma_f32 v4, v7, s28, v4
    PADD 30, 30, 512
    s_add_u32 s24, s24, 1
    s_branch .Ldsa_lp
.Ldsa_done:
    v_cmp_eq_u32 vcc, v0, 0
    s_and_saveexec_b64 s[26:27], vcc
    s_lshl_b32 s24, s2, 2
    v_mov_b32 v5, s24
    global_store_dword v5, v4, s[14:15]
    s_endpgm

// ============================================================
// 25: argmax_part(logits, part_val, part_idx, N)  wg=256, lds=2048
// ============================================================
BEGIN argmax_part
    s_lshl_b32 s24, s2, 8
    v_add_u32 v1, s24, v0
    v_mov_b32 v2, 0xff800000
    v_mov_b32 v3, v1
    v_cmp_lt_u32 vcc, v1, s14
    s_and_saveexec_b64 s[26:27], vcc
    v_lshlrev_b32 v4, 2, v1
    global_load_dword v2, v4, s[8:9]
    s_waitcnt vmcnt(0)
    s_mov_b64 exec, s[26:27]
    v_lshlrev_b32 v5, 2, v0
    ds_write_b32 v5, v2 offset:0
    ds_write_b32 v5, v3 offset:1024
    s_waitcnt lgkmcnt(0)
    s_barrier
    .irp st, 128, 64, 32, 16, 8, 4, 2, 1
    v_cmp_gt_u32 vcc, \st, v0
    s_and_saveexec_b64 s[26:27], vcc
    ds_read_b32 v6, v5 offset:(\st * 4)
    ds_read_b32 v7, v5 offset:(1024 + \st * 4)
    s_waitcnt lgkmcnt(0)
    v_cmp_gt_f32 vcc, v6, v2
    v_cndmask_b32 v2, v2, v6, vcc
    v_cndmask_b32 v3, v3, v7, vcc
    ds_write_b32 v5, v2 offset:0
    ds_write_b32 v5, v3 offset:1024
    s_waitcnt lgkmcnt(0)
    s_mov_b64 exec, s[26:27]
    s_barrier
    .endr
    v_cmp_eq_u32 vcc, v0, 0
    s_and_saveexec_b64 s[26:27], vcc
    s_lshl_b32 s24, s2, 2
    v_mov_b32 v5, s24
    global_store_dword v5, v2, s[10:11]
    global_store_dword v5, v3, s[12:13]
    s_endpgm

// ============================================================
// 26: argmax_final(part_val, part_idx, out_idx, M)  wg=256, lds=2048, 1 WG
// ============================================================
BEGIN argmax_final
    v_mov_b32 v2, 0xff800000
    v_mov_b32 v3, 0
    v_mov_b32 v1, v0
.Laf_lp:
    v_cmp_lt_u32 vcc, v1, s14
    s_and_saveexec_b64 s[26:27], vcc
    s_cbranch_execz .Laf_red
    v_lshlrev_b32 v4, 2, v1
    global_load_dword v6, v4, s[8:9]
    global_load_dword v7, v4, s[10:11]
    s_waitcnt vmcnt(0)
    v_cmp_gt_f32 vcc, v6, v2
    v_cndmask_b32 v2, v2, v6, vcc
    v_cndmask_b32 v3, v3, v7, vcc
    v_add_u32 v1, 256, v1
    s_mov_b64 exec, s[26:27]
    s_branch .Laf_lp
.Laf_red:
    s_mov_b64 exec, s[26:27]
    v_lshlrev_b32 v5, 2, v0
    ds_write_b32 v5, v2 offset:0
    ds_write_b32 v5, v3 offset:1024
    s_waitcnt lgkmcnt(0)
    s_barrier
    .irp st, 128, 64, 32, 16, 8, 4, 2, 1
    v_cmp_gt_u32 vcc, \st, v0
    s_and_saveexec_b64 s[26:27], vcc
    ds_read_b32 v6, v5 offset:(\st * 4)
    ds_read_b32 v7, v5 offset:(1024 + \st * 4)
    s_waitcnt lgkmcnt(0)
    v_cmp_gt_f32 vcc, v6, v2
    v_cndmask_b32 v2, v2, v6, vcc
    v_cndmask_b32 v3, v3, v7, vcc
    ds_write_b32 v5, v2 offset:0
    ds_write_b32 v5, v3 offset:1024
    s_waitcnt lgkmcnt(0)
    s_mov_b64 exec, s[26:27]
    s_barrier
    .endr
    v_cmp_eq_u32 vcc, v0, 0
    s_and_saveexec_b64 s[26:27], vcc
    v_mov_b32 v5, 0
    global_store_dword v5, v3, s[12:13]
    s_endpgm
