// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Drake Stapleton <drake@aienos.com>
// Pure-Omega AMD Instinct MI300X (gfx942 / CDNA3) training and multi-GPU collective kernels
// for train/omega-llm/amd (ollm-amd). Zero ROCm, zero HIP, zero RCCL.
//
// Header table at offset 0: one 16-byte record per kernel: (entry_offset, lds_bytes, vgprs, wg_size).
// Calling convention: s[0:1]=kernarg_ptr (64 bytes), s2=wg_x, s3=wg_y, v0=flat_tid (masked & 0x3ff).
// Wait states follow AMD CDNA3 ISA section 4.5.
.amdgcn_target "amdgcn-amd-amdhsa--gfx942"
.text

.macro HEAD name, lds, vgpr, wg
    .long k_\name - blob, \lds, \vgpr, \wg
.endm

blob:
    HEAD zero,          0,    16, 256   // 0
    HEAD copy,          0,    16, 256   // 1
    HEAD add2,          0,    16, 256   // 2
    HEAD add_ip,        0,    16, 256   // 3
    HEAD gemm_bf16,  9216,    64, 256   // 4
    HEAD gemm_f32,   9216,    64, 256   // 5
    HEAD emb_fwd,       0,    24,  64   // 6
    HEAD emb_bwd_wte,   0,    24,  64   // 7
    HEAD emb_bwd_wpe,   0,    24,  64   // 8
    HEAD rms_fwd,       0,    32,  64   // 9
    HEAD rms_bwd,       0,    32,  64   // 10
    HEAD colsum,        0,    24,  64   // 11
    HEAD attn_fwd,   8192,    48,  64   // 12
    HEAD attn_bwd_dq,8192,    48,  64   // 13
    HEAD attn_bwd_dkdv, 0,    48,  64   // 14
    HEAD relu_fwd,      0,    16, 256   // 15
    HEAD relu_bwd,      0,    16, 256   // 16
    HEAD ce_fwd_bwd,    0,    32,  64   // 17
    HEAD grad_sqnorm,1024,    24, 256   // 18
    HEAD adam_step,     0,    32, 256   // 19
    HEAD allreduce_rs,  0,    32, 256   // 20
    HEAD allreduce_ag,  0,    16, 256   // 21

// Wave64 sum reduction of float in vreg across 64 lanes -> result in sdst (and all lanes in vreg)
.macro WAVE_SUM vreg, vtmp, sdst, stmp0, stmp1, stmp2, stmp3
    s_nop 1
    v_add_f32_dpp \vreg, \vreg, \vreg row_shr:8 row_mask:0xf bank_mask:0xf
    s_nop 1
    v_add_f32_dpp \vreg, \vreg, \vreg row_shr:4 row_mask:0xf bank_mask:0xf
    s_nop 1
    v_add_f32_dpp \vreg, \vreg, \vreg row_shr:2 row_mask:0xf bank_mask:0xf
    s_nop 1
    v_add_f32_dpp \vreg, \vreg, \vreg row_shr:1 row_mask:0xf bank_mask:0xf
    s_nop 1
    v_readlane_b32 \stmp0, \vreg, 15
    v_readlane_b32 \stmp1, \vreg, 31
    v_readlane_b32 \stmp2, \vreg, 47
    v_readlane_b32 \stmp3, \vreg, 63
    v_mov_b32 \vreg, \stmp0
    v_mov_b32 \vtmp, \stmp1
    v_add_f32 \vreg, \vreg, \vtmp
    v_mov_b32 \vtmp, \stmp2
    v_add_f32 \vreg, \vreg, \vtmp
    v_mov_b32 \vtmp, \stmp3
    v_add_f32 \vreg, \vreg, \vtmp
    s_nop 1
    v_readfirstlane_b32 \sdst, \vreg
.endm

// Wave64 max reduction of float in vreg across 64 lanes -> result in sdst
.macro WAVE_MAX vreg, vtmp, sdst, stmp0, stmp1, stmp2, stmp3
    s_nop 1
    v_max_f32_dpp \vreg, \vreg, \vreg row_shr:8 row_mask:0xf bank_mask:0xf
    s_nop 1
    v_max_f32_dpp \vreg, \vreg, \vreg row_shr:4 row_mask:0xf bank_mask:0xf
    s_nop 1
    v_max_f32_dpp \vreg, \vreg, \vreg row_shr:2 row_mask:0xf bank_mask:0xf
    s_nop 1
    v_max_f32_dpp \vreg, \vreg, \vreg row_shr:1 row_mask:0xf bank_mask:0xf
    s_nop 1
    v_readlane_b32 \stmp0, \vreg, 15
    v_readlane_b32 \stmp1, \vreg, 31
    v_readlane_b32 \stmp2, \vreg, 47
    v_readlane_b32 \stmp3, \vreg, 63
    v_mov_b32 \vreg, \stmp0
    v_mov_b32 \vtmp, \stmp1
    v_max_f32 \vreg, \vreg, \vtmp
    v_mov_b32 \vtmp, \stmp2
    v_max_f32 \vreg, \vreg, \vtmp
    v_mov_b32 \vtmp, \stmp3
    v_max_f32 \vreg, \vreg, \vtmp
    s_nop 1
    v_readfirstlane_b32 \sdst, \vreg
.endm

// Round two FP32 values (rlo, rhi) to packed BF16 (RTNE ties-to-even) into dst; s30=0x07060302
.macro F32X2_TO_BF16X2 rlo, rhi, dst, t0, t1
    v_lshrrev_b32 \t0, 16, \rlo
    v_and_b32 \t0, 1, \t0
    v_add_u32 \t0, 0x7fff, \t0
    v_add_u32 \t0, \rlo, \t0
    v_lshrrev_b32 \t1, 16, \rhi
    v_and_b32 \t1, 1, \t1
    v_add_u32 \t1, 0x7fff, \t1
    v_add_u32 \t1, \rhi, \t1
    v_perm_b32 \dst, \t1, \t0, s30
.endm

// Compute 64-bit address dst[lo:hi] = base[slo:shi] + idx * stride_bytes (32-bit unsigned)
.macro ADDR64_STRIDE vlo, vhi, slo, shi, vidx, sstride, vtmp
    v_mul_lo_u32 \vlo, \vidx, \sstride
    v_mul_hi_u32 \vhi, \vidx, \sstride
    v_mov_b32 \vtmp, \shi
    v_add_co_u32 \vlo, vcc, \slo, \vlo
    v_addc_co_u32 \vhi, vcc, \vtmp, \vhi, vcc
.endm

// ============================================================================
// 0. k_zero: dst[i] = 0.0f for i < N. Args: dst(0:8), N(8:4). WG=256.
// ============================================================================
.p2align 8
k_zero:
    s_load_dwordx2 s[4:5], s[0:1], 0x0
    s_load_dword s6, s[0:1], 0x8
    v_and_b32 v0, 0x3ff, v0
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s7, s2, 8
    v_add_u32 v1, s7, v0
    v_cmp_lt_u32 vcc, v1, s6
    s_and_saveexec_b64 s[8:9], vcc
    s_cbranch_execz .Lzero_done
    v_lshlrev_b32 v2, 2, v1
    v_lshrrev_b32 v3, 30, v1
    v_mov_b32 v5, s5
    v_add_co_u32 v2, vcc, s4, v2
    v_addc_co_u32 v3, vcc, v5, v3, vcc
    v_mov_b32 v4, 0
    global_store_dword v[2:3], v4, off
.Lzero_done:
    s_endpgm

// ============================================================================
// 1. k_copy: dst[i] = src[i] for i < N. Args: src(0:8), dst(8:8), N(16:4). WG=256.
// ============================================================================
.p2align 8
k_copy:
    s_load_dwordx4 s[4:7], s[0:1], 0x0
    s_load_dword s8, s[0:1], 0x10
    v_and_b32 v0, 0x3ff, v0
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s9, s2, 8
    v_add_u32 v1, s9, v0
    v_cmp_lt_u32 vcc, v1, s8
    s_and_saveexec_b64 s[10:11], vcc
    s_cbranch_execz .Lcopy_done
    v_lshlrev_b32 v2, 2, v1
    v_lshrrev_b32 v3, 30, v1
    v_mov_b32 v8, s5
    v_add_co_u32 v4, vcc, s4, v2
    v_addc_co_u32 v5, vcc, v8, v3, vcc
    global_load_dword v9, v[4:5], off
    v_mov_b32 v8, s7
    v_add_co_u32 v6, vcc, s6, v2
    v_addc_co_u32 v7, vcc, v8, v3, vcc
    s_waitcnt vmcnt(0)
    global_store_dword v[6:7], v9, off
.Lcopy_done:
    s_endpgm

// ============================================================================
// 2. k_add2: dst[i] = a[i] + b[i]. Args: a(0:8), b(8:8), dst(16:8), N(24:4). WG=256.
// ============================================================================
.p2align 8
k_add2:
    s_load_dwordx4 s[4:7], s[0:1], 0x0
    s_load_dwordx2 s[8:9], s[0:1], 0x10
    s_load_dword s10, s[0:1], 0x18
    v_and_b32 v0, 0x3ff, v0
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s11, s2, 8
    v_add_u32 v1, s11, v0
    v_cmp_lt_u32 vcc, v1, s10
    s_and_saveexec_b64 s[12:13], vcc
    s_cbranch_execz .Ladd2_done
    v_lshlrev_b32 v2, 2, v1
    v_lshrrev_b32 v3, 30, v1
    v_mov_b32 v10, s5
    v_add_co_u32 v4, vcc, s4, v2
    v_addc_co_u32 v5, vcc, v10, v3, vcc
    global_load_dword v11, v[4:5], off
    v_mov_b32 v10, s7
    v_add_co_u32 v6, vcc, s6, v2
    v_addc_co_u32 v7, vcc, v10, v3, vcc
    global_load_dword v12, v[6:7], off
    v_mov_b32 v10, s9
    v_add_co_u32 v8, vcc, s8, v2
    v_addc_co_u32 v9, vcc, v10, v3, vcc
    s_waitcnt vmcnt(0)
    v_add_f32 v11, v11, v12
    global_store_dword v[8:9], v11, off
.Ladd2_done:
    s_endpgm

// ============================================================================
// 3. k_add_ip: dst[i] += src[i]. Args: dst(0:8), src(8:8), N(16:4). WG=256.
// ============================================================================
.p2align 8
k_add_ip:
    s_load_dwordx4 s[4:7], s[0:1], 0x0
    s_load_dword s8, s[0:1], 0x10
    v_and_b32 v0, 0x3ff, v0
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s9, s2, 8
    v_add_u32 v1, s9, v0
    v_cmp_lt_u32 vcc, v1, s8
    s_and_saveexec_b64 s[10:11], vcc
    s_cbranch_execz .Laddip_done
    v_lshlrev_b32 v2, 2, v1
    v_lshrrev_b32 v3, 30, v1
    v_mov_b32 v8, s5
    v_add_co_u32 v4, vcc, s4, v2
    v_addc_co_u32 v5, vcc, v8, v3, vcc
    global_load_dword v9, v[4:5], off
    v_mov_b32 v8, s7
    v_add_co_u32 v6, vcc, s6, v2
    v_addc_co_u32 v7, vcc, v8, v3, vcc
    global_load_dword v10, v[6:7], off
    s_waitcnt vmcnt(0)
    v_add_f32 v9, v9, v10
    global_store_dword v[4:5], v9, off
.Laddip_done:
    s_endpgm

// ============================================================================
// 4. k_gemm_bf16: CDNA3 BF16 MFMA (v_mfma_f32_16x16x16_bf16) 64x64 GEMM, K_tile=32.
//    C[M, N] = op(A)[M, K] @ op(B)[K, N] + (beta ? C[M, N] : 0)
//    Inputs A, B are FP32 in VRAM, rounded to BF16 (RTNE) on LDS write; exact FP32 accum.
//    Args (44B): A(0:8), B(8:8), C(16:8), M(24:4), N(28:4), K(32:4), mode(36:4), beta(40:4)
//    mode: 0=NN (A[M,K], B[K,N]), 1=NT (A[M,K], B[N,K]), 2=TN (A[K,M], B[K,N])
//    Grid: (ceil(N/64), ceil(M/64)), WG=256 (4 waves), LDS=9216 B, 64 VGPRs.
//    LDS layout: A_lds[64][36 bf16 = 72 B] at 0..4607; B_lds[64][36 bf16 = 72 B] at 4608..9215.
// ============================================================================
.p2align 8
k_gemm_bf16:
    s_load_dwordx4 s[4:7], s[0:1], 0x0      // s[4:5]=A, s[6:7]=B
    s_load_dwordx4 s[8:11], s[0:1], 0x10    // s[8:9]=C, s10=M, s11=N
    s_load_dwordx2 s[12:13], s[0:1], 0x20   // s12=K, s13=mode
    s_load_dword s14, s[0:1], 0x28          // s14=beta
    v_and_b32 v0, 0x3ff, v0
    s_waitcnt lgkmcnt(0)

    s_lshl_b32 s15, s3, 6                   // m_base = wg_y * 64
    s_lshl_b32 s16, s2, 6                   // n_base = wg_x * 64
    s_cmp_ge_u32 s15, s10
    s_cbranch_scc1 .Lgbf_done
    s_cmp_ge_u32 s16, s11
    s_cbranch_scc1 .Lgbf_done

    // Strides in floats: s17=sa_m, s18=sa_k, s19=sb_n, s20=sb_k
    s_cmp_eq_u32 s13, 2
    s_cbranch_scc1 .Lgbf_tn
    s_mov_b32 s17, s12                      // NN/NT: sa_m = K
    s_mov_b32 s18, 1                        // sa_k = 1
    s_cmp_eq_u32 s13, 1
    s_cbranch_scc1 .Lgbf_nt
    s_mov_b32 s19, 1                        // NN: sb_n = 1, sb_k = N
    s_mov_b32 s20, s11
    s_branch .Lgbf_st_ok
.Lgbf_nt:
    s_mov_b32 s19, s12                      // NT: sb_n = K, sb_k = 1
    s_mov_b32 s20, 1
    s_branch .Lgbf_st_ok
.Lgbf_tn:
    s_mov_b32 s17, 1                        // TN: sa_m = 1, sa_k = M
    s_mov_b32 s18, s10
    s_mov_b32 s19, 1                        // sb_n = 1, sb_k = N
    s_mov_b32 s20, s11
.Lgbf_st_ok:
    s_mov_b32 s30, 0x07060302               // BF16 pack permute mask
    s_mov_b32 s21, 72                       // LDS row stride (bytes)

    // Precompute loader coordinates:
    // Each of 256 threads loads 8 floats (4 BF16 pairs) for A and 8 floats for B.
    // Row-major along K (sa_k==1): ld_r = tid >> 2 (0..63), ld_k0 = (tid & 3) * 8 (0,8,16,24)
    // Col-major along K (sa_k!=1): ld_r = tid & 63 (0..63), ld_k0 = (tid >> 6) * 8 (0,8,16,24)
    s_cmp_eq_u32 s18, 1
    s_cbranch_scc0 .Lgbf_a_cm
    v_lshrrev_b32 v32, 2, v0                // v32 = a_r (0..63)
    v_and_b32 v33, 3, v0
    v_lshlrev_b32 v33, 3, v33               // v33 = a_k0 (0,8,16,24)
    s_branch .Lgbf_a_ld_ok
.Lgbf_a_cm:
    v_and_b32 v32, 63, v0                   // v32 = a_r (0..63)
    v_lshrrev_b32 v33, 6, v0
    v_lshlrev_b32 v33, 3, v33               // v33 = a_k0 (0,8,16,24)
.Lgbf_a_ld_ok:
    v_add_u32 v34, s15, v32                 // v34 = global m = m_base + a_r
    v_mul_lo_u32 v35, v32, s21
    v_lshlrev_b32 v36, 1, v33
    v_add_u32 v35, v35, v36                 // v35 = A_lds write offset (bytes)

    s_cmp_eq_u32 s20, 1
    s_cbranch_scc0 .Lgbf_b_cm
    v_lshrrev_b32 v36, 2, v0                // v36 = b_c (0..63)
    v_and_b32 v37, 3, v0
    v_lshlrev_b32 v37, 3, v37               // v37 = b_k0 (0,8,16,24)
    s_branch .Lgbf_b_ld_ok
.Lgbf_b_cm:
    v_and_b32 v36, 63, v0                   // v36 = b_c (0..63)
    v_lshrrev_b32 v37, 6, v0
    v_lshlrev_b32 v37, 3, v37               // v37 = b_k0 (0,8,16,24)
.Lgbf_b_ld_ok:
    v_add_u32 v38, s16, v36                 // v38 = global n = n_base + b_c
    v_mul_lo_u32 v39, v36, s21
    v_lshlrev_b32 v40, 1, v37
    v_add_u32 v39, v39, v40
    v_add_u32 v39, 4608, v39                // v39 = B_lds write offset (bytes)

    // Precompute MFMA LDS read addresses for this wave
    v_lshrrev_b32 v40, 6, v0                // wave (0..3)
    v_and_b32 v41, 1, v40                   // wave_m (0..1)
    v_lshrrev_b32 v42, 1, v40               // wave_n (0..1)
    v_and_b32 v43, 15, v0                   // lr (0..15)
    v_and_b32 v44, 63, v0
    v_lshrrev_b32 v44, 4, v44               // lg (0..3)
    v_lshlrev_b32 v45, 3, v44               // lg * 8

    v_lshlrev_b32 v1, 5, v41
    v_add_u32 v1, v1, v43
    v_mul_lo_u32 v1, v1, s21
    v_add_u32 v1, v1, v45                   // v1 = a0_lds = (wave_m*32 + lr)*72 + lg*8
    v_add_u32 v2, 1152, v1                  // v2 = a1_lds = a0_lds + 16*72

    v_lshlrev_b32 v3, 5, v42
    v_add_u32 v3, v3, v43
    v_mul_lo_u32 v3, v3, s21
    v_add_u32 v3, v3, v45
    v_add_u32 v3, 4608, v3                  // v3 = b0_lds
    v_add_u32 v46, 1152, v3                 // v46 = b1_lds

    // Zero 16 FP32 accumulators v[4:19]
    .irp r, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19
        v_mov_b32 v\r, 0
    .endr

    s_mov_b32 s22, 0                        // k_base = 0
.Lgbf_kloop:
    // Load 8 floats of A: (m = v34, k = s22 + v33 + u) for u=0..7 into v[48:55]
    // Fast path when m < M and k_base + 32 <= K and sa_k == 1 -> two global_load_dwordx4!
    s_add_u32 s23, s22, 32
    s_cmp_le_u32 s23, s12
    s_cbranch_scc0 .Lgbf_a_slow
    s_cmp_eq_u32 s18, 1
    s_cbranch_scc0 .Lgbf_a_slow
    v_cmp_lt_u32 vcc, v34, s10
    s_and_saveexec_b64 s[24:25], vcc
    v_mul_lo_u32 v56, v34, s17
    v_add_u32 v57, s22, v33
    v_add_u32 v56, v56, v57
    v_lshlrev_b32 v58, 2, v56
    v_lshrrev_b32 v59, 30, v56
    v_mov_b32 v60, s5
    v_add_co_u32 v58, vcc, s4, v58
    v_addc_co_u32 v59, vcc, v60, v59, vcc
    global_load_dwordx4 v[48:51], v[58:59], off
    global_load_dwordx4 v[52:55], v[58:59], off offset:16
    s_xor_b64 exec, exec, s[24:25]
    .irp r, 48, 49, 50, 51, 52, 53, 54, 55
        v_mov_b32 v\r, 0
    .endr
    s_mov_b64 exec, s[24:25]
    s_branch .Lgbf_a_pack
.Lgbf_a_slow:
    .irp u, 0, 1, 2, 3, 4, 5, 6, 7
        v_mov_b32 v[48+\u], 0
        v_add_u32 v57, s22, v33
        v_add_u32 v57, \u, v57
        v_cmp_lt_u32 vcc, v34, s10
        s_and_saveexec_b64 s[24:25], vcc
        v_cmp_lt_u32 vcc, v57, s12
        s_and_saveexec_b64 s[26:27], vcc
        v_mul_lo_u32 v56, v34, s17
        v_mul_lo_u32 v58, v57, s18
        v_add_u32 v56, v56, v58
        v_lshlrev_b32 v58, 2, v56
        v_lshrrev_b32 v59, 30, v56
        v_mov_b32 v60, s5
        v_add_co_u32 v58, vcc, s4, v58
        v_addc_co_u32 v59, vcc, v60, v59, vcc
        global_load_dword v[48+\u], v[58:59], off
        s_mov_b64 exec, s[26:27]
        s_mov_b64 exec, s[24:25]
    .endr
.Lgbf_a_pack:
    // Load 8 floats of B into v[20:27] while A loads return (or right after)
    s_add_u32 s23, s22, 32
    s_cmp_le_u32 s23, s12
    s_cbranch_scc0 .Lgbf_b_slow
    s_cmp_eq_u32 s20, 1
    s_cbranch_scc0 .Lgbf_b_slow
    v_cmp_lt_u32 vcc, v38, s11
    s_and_saveexec_b64 s[24:25], vcc
    v_mul_lo_u32 v56, v38, s19
    v_add_u32 v57, s22, v37
    v_add_u32 v56, v56, v57
    v_lshlrev_b32 v58, 2, v56
    v_lshrrev_b32 v59, 30, v56
    v_mov_b32 v60, s7
    v_add_co_u32 v58, vcc, s6, v58
    v_addc_co_u32 v59, vcc, v60, v59, vcc
    global_load_dwordx4 v[20:23], v[58:59], off
    global_load_dwordx4 v[24:27], v[58:59], off offset:16
    s_xor_b64 exec, exec, s[24:25]
    .irp r, 20, 21, 22, 23, 24, 25, 26, 27
        v_mov_b32 v\r, 0
    .endr
    s_mov_b64 exec, s[24:25]
    s_branch .Lgbf_wait_ab
.Lgbf_b_slow:
    .irp u, 0, 1, 2, 3, 4, 5, 6, 7
        v_mov_b32 v[20+\u], 0
        v_add_u32 v57, s22, v37
        v_add_u32 v57, \u, v57
        v_cmp_lt_u32 vcc, v38, s11
        s_and_saveexec_b64 s[24:25], vcc
        v_cmp_lt_u32 vcc, v57, s12
        s_and_saveexec_b64 s[26:27], vcc
        v_mul_lo_u32 v56, v38, s19
        v_mul_lo_u32 v58, v57, s20
        v_add_u32 v56, v56, v58
        v_lshlrev_b32 v58, 2, v56
        v_lshrrev_b32 v59, 30, v56
        v_mov_b32 v60, s7
        v_add_co_u32 v58, vcc, s6, v58
        v_addc_co_u32 v59, vcc, v60, v59, vcc
        global_load_dword v[20+\u], v[58:59], off
        s_mov_b64 exec, s[26:27]
        s_mov_b64 exec, s[24:25]
    .endr
.Lgbf_wait_ab:
    s_waitcnt vmcnt(0)

    // Pack A (8 f32 -> 4 bf16x2) & write to A_lds
    F32X2_TO_BF16X2 v48, v49, v28, v56, v57
    F32X2_TO_BF16X2 v50, v51, v29, v56, v57
    F32X2_TO_BF16X2 v52, v53, v30, v56, v57
    F32X2_TO_BF16X2 v54, v55, v31, v56, v57
    ds_write_b128 v35, v[28:31]

    // Pack B (8 f32 -> 4 bf16x2) & write to B_lds
    F32X2_TO_BF16X2 v20, v21, v28, v56, v57
    F32X2_TO_BF16X2 v22, v23, v29, v56, v57
    F32X2_TO_BF16X2 v24, v25, v30, v56, v57
    F32X2_TO_BF16X2 v26, v27, v31, v56, v57
    ds_write_b128 v39, v[28:31]

    s_waitcnt lgkmcnt(0)
    s_barrier

    // MFMA step 0 (k=0..15) + prefetch step 1 (k=16..31)
    ds_read_b64 v[20:21], v1
    ds_read_b64 v[22:23], v2
    ds_read_b64 v[24:25], v3
    ds_read_b64 v[26:27], v46
    ds_read_b64 v[28:29], v1  offset:32
    ds_read_b64 v[30:31], v2  offset:32
    ds_read_b64 v[48:49], v3  offset:32
    ds_read_b64 v[50:51], v46 offset:32
    s_waitcnt lgkmcnt(4)
    v_mfma_f32_16x16x16_bf16 v[4:7],   v[20:21], v[24:25], v[4:7]
    v_mfma_f32_16x16x16_bf16 v[8:11],  v[20:21], v[26:27], v[8:11]
    v_mfma_f32_16x16x16_bf16 v[12:15], v[22:23], v[24:25], v[12:15]
    v_mfma_f32_16x16x16_bf16 v[16:19], v[22:23], v[26:27], v[16:19]

    s_waitcnt lgkmcnt(0)
    v_mfma_f32_16x16x16_bf16 v[4:7],   v[28:29], v[48:49], v[4:7]
    v_mfma_f32_16x16x16_bf16 v[8:11],  v[28:29], v[50:51], v[8:11]
    v_mfma_f32_16x16x16_bf16 v[12:15], v[30:31], v[48:49], v[12:15]
    v_mfma_f32_16x16x16_bf16 v[16:19], v[30:31], v[50:51], v[16:19]

    s_barrier
    s_add_u32 s22, s22, 32
    s_cmp_lt_u32 s22, s12
    s_cbranch_scc1 .Lgbf_kloop

    s_nop 10

    // Epilogue: C[i, j] where:
    // C00 (v[4+idx]):  i = m_base + wave_m*32 + 4*lg + idx,      j = n_base + wave_n*32 + lr
    // C01 (v[8+idx]):  i = m_base + wave_m*32 + 4*lg + idx,      j = n_base + wave_n*32 + 16 + lr
    // C10 (v[12+idx]): i = m_base + wave_m*32 + 16 + 4*lg + idx, j = n_base + wave_n*32 + lr
    // C11 (v[16+idx]): i = m_base + wave_m*32 + 16 + 4*lg + idx, j = n_base + wave_n*32 + 16 + lr
    v_lshlrev_b32 v20, 5, v41
    v_lshlrev_b32 v21, 2, v44
    v_add_u32 v20, v20, v21
    v_add_u32 v20, s15, v20                 // v20 = r0 = m_base + wave_m*32 + 4*lg
    v_add_u32 v21, 16, v20                  // v21 = r1 = r0 + 16

    v_lshlrev_b32 v22, 5, v42
    v_add_u32 v22, v22, v43
    v_add_u32 v22, s16, v22                 // v22 = c0 = n_base + wave_n*32 + lr
    v_add_u32 v23, 16, v22                  // v23 = c1 = c0 + 16

    s_lshl_b32 s28, s11, 2                  // N * 4 (row byte stride of C)

    .macro STORE_TILE_ROW vrow, vcol0, vcol1, vacc0, vacc1
        v_cmp_lt_u32 vcc, \vrow, s10
        s_and_saveexec_b64 s[24:25], vcc
        v_mul_lo_u32 v26, \vrow, s28
        v_mul_hi_u32 v27, \vrow, s28
        v_lshlrev_b32 v28, 2, \vcol0
        v_add_co_u32 v26, vcc, v26, v28
        v_addc_co_u32 v27, vcc, 0, v27, vcc
        v_mov_b32 v29, s9
        v_add_co_u32 v26, vcc, s8, v26
        v_addc_co_u32 v27, vcc, v29, v27, vcc
        // col0
        v_cmp_lt_u32 vcc, \vcol0, s11
        s_and_saveexec_b64 s[26:27], vcc
        s_cmp_lg_u32 s14, 0
        s_cbranch_scc0 1f
        global_load_dword v30, v[26:27], off
        s_waitcnt vmcnt(0)
        v_add_f32 \vacc0, \vacc0, v30
    1:
        global_store_dword v[26:27], \vacc0, off
        s_mov_b64 exec, s[26:27]
        // col1 (offset +64 bytes)
        v_cmp_lt_u32 vcc, \vcol1, s11
        s_and_saveexec_b64 s[26:27], vcc
        s_cmp_lg_u32 s14, 0
        s_cbranch_scc0 2f
        global_load_dword v30, v[26:27], off offset:64
        s_waitcnt vmcnt(0)
        v_add_f32 \vacc1, \vacc1, v30
    2:
        global_store_dword v[26:27], \vacc1, off offset:64
        s_mov_b64 exec, s[26:27]
        s_mov_b64 exec, s[24:25]
    .endm

    .irp idx, 0, 1, 2, 3
        v_add_u32 v24, \idx, v20
        STORE_TILE_ROW v24, v22, v23, v[4+\idx], v[8+\idx]
        v_add_u32 v25, \idx, v21
        STORE_TILE_ROW v25, v22, v23, v[12+\idx], v[16+\idx]
    .endr

.Lgbf_done:
    s_endpgm

// ============================================================================
// 5. k_gemm_f32: CDNA3 FP32 MFMA (v_mfma_f32_16x16x4_f32) 64x64 GEMM, K_tile=16.
//    Exact same ABI as k_gemm_bf16. Zero BF16 rounding, full IEEE FP32 inputs & accum.
//    Grid: (ceil(N/64), ceil(M/64)), WG=256 (4 waves), LDS=9216 B, 64 VGPRs.
//    LDS layout: A_lds[64][18 f32 = 72 B] at 0..4607; B_lds[64][18 f32 = 72 B] at 4608..9215.
// ============================================================================
.p2align 8
k_gemm_f32:
    s_load_dwordx4 s[4:7], s[0:1], 0x0
    s_load_dwordx4 s[8:11], s[0:1], 0x10
    s_load_dwordx2 s[12:13], s[0:1], 0x20
    s_load_dword s14, s[0:1], 0x28
    v_and_b32 v0, 0x3ff, v0
    s_waitcnt lgkmcnt(0)

    s_lshl_b32 s15, s3, 6
    s_lshl_b32 s16, s2, 6
    s_cmp_ge_u32 s15, s10
    s_cbranch_scc1 .Lgf32_done
    s_cmp_ge_u32 s16, s11
    s_cbranch_scc1 .Lgf32_done

    s_cmp_eq_u32 s13, 2
    s_cbranch_scc1 .Lgf32_tn
    s_mov_b32 s17, s12
    s_mov_b32 s18, 1
    s_cmp_eq_u32 s13, 1
    s_cbranch_scc1 .Lgf32_nt
    s_mov_b32 s19, 1
    s_mov_b32 s20, s11
    s_branch .Lgf32_st_ok
.Lgf32_nt:
    s_mov_b32 s19, s12
    s_mov_b32 s20, 1
    s_branch .Lgf32_st_ok
.Lgf32_tn:
    s_mov_b32 s17, 1
    s_mov_b32 s18, s10
    s_mov_b32 s19, 1
    s_mov_b32 s20, s11
.Lgf32_st_ok:
    s_mov_b32 s21, 72

    // 256 threads load 64x16 = 1024 floats (4 floats/thread)
    s_cmp_eq_u32 s18, 1
    s_cbranch_scc0 .Lgf32_a_cm
    v_lshrrev_b32 v32, 2, v0                // a_r (0..63)
    v_and_b32 v33, 3, v0
    v_lshlrev_b32 v33, 2, v33               // a_k0 (0,4,8,12)
    s_branch .Lgf32_a_ld_ok
.Lgf32_a_cm:
    v_and_b32 v32, 63, v0                   // a_r (0..63)
    v_lshrrev_b32 v33, 6, v0
    v_lshlrev_b32 v33, 2, v33               // a_k0 (0,4,8,12)
.Lgf32_a_ld_ok:
    v_add_u32 v34, s15, v32
    v_mul_lo_u32 v35, v32, s21
    v_lshlrev_b32 v36, 2, v33
    v_add_u32 v35, v35, v36                 // A_lds write offset

    s_cmp_eq_u32 s20, 1
    s_cbranch_scc0 .Lgf32_b_cm
    v_lshrrev_b32 v36, 2, v0
    v_and_b32 v37, 3, v0
    v_lshlrev_b32 v37, 2, v37
    s_branch .Lgf32_b_ld_ok
.Lgf32_b_cm:
    v_and_b32 v36, 63, v0
    v_lshrrev_b32 v37, 6, v0
    v_lshlrev_b32 v37, 2, v37
.Lgf32_b_ld_ok:
    v_add_u32 v38, s16, v36
    v_mul_lo_u32 v39, v36, s21
    v_lshlrev_b32 v40, 2, v37
    v_add_u32 v39, v39, v40
    v_add_u32 v39, 4608, v39                // B_lds write offset

    v_lshrrev_b32 v40, 6, v0
    v_and_b32 v41, 1, v40                   // wave_m
    v_lshrrev_b32 v42, 1, v40               // wave_n
    v_and_b32 v43, 15, v0                   // lr
    v_and_b32 v44, 63, v0
    v_lshrrev_b32 v44, 4, v44               // lg
    v_lshlrev_b32 v45, 2, v44               // lg * 4 (1 f32 per lane per k_step!)

    v_lshlrev_b32 v1, 5, v41
    v_add_u32 v1, v1, v43
    v_mul_lo_u32 v1, v1, s21
    v_add_u32 v1, v1, v45                   // a0_lds
    v_add_u32 v2, 1152, v1                  // a1_lds

    v_lshlrev_b32 v3, 5, v42
    v_add_u32 v3, v3, v43
    v_mul_lo_u32 v3, v3, s21
    v_add_u32 v3, v3, v45
    v_add_u32 v3, 4608, v3                  // b0_lds
    v_add_u32 v46, 1152, v3                 // b1_lds

    .irp r, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19
        v_mov_b32 v\r, 0
    .endr

    s_mov_b32 s22, 0
.Lgf32_kloop:
    // Load 4 floats of A into v[48:51]
    s_add_u32 s23, s22, 16
    s_cmp_le_u32 s23, s12
    s_cbranch_scc0 .Lgf32_a_slow
    s_cmp_eq_u32 s18, 1
    s_cbranch_scc0 .Lgf32_a_slow
    v_cmp_lt_u32 vcc, v34, s10
    s_and_saveexec_b64 s[24:25], vcc
    v_mul_lo_u32 v56, v34, s17
    v_add_u32 v57, s22, v33
    v_add_u32 v56, v56, v57
    v_lshlrev_b32 v58, 2, v56
    v_lshrrev_b32 v59, 30, v56
    v_mov_b32 v60, s5
    v_add_co_u32 v58, vcc, s4, v58
    v_addc_co_u32 v59, vcc, v60, v59, vcc
    global_load_dwordx4 v[48:51], v[58:59], off
    s_xor_b64 exec, exec, s[24:25]
    v_mov_b32 v48, 0
    v_mov_b32 v49, 0
    v_mov_b32 v50, 0
    v_mov_b32 v51, 0
    s_mov_b64 exec, s[24:25]
    s_branch .Lgf32_b_load
.Lgf32_a_slow:
    .irp u, 0, 1, 2, 3
        v_mov_b32 v[48+\u], 0
        v_add_u32 v57, s22, v33
        v_add_u32 v57, \u, v57
        v_cmp_lt_u32 vcc, v34, s10
        s_and_saveexec_b64 s[24:25], vcc
        v_cmp_lt_u32 vcc, v57, s12
        s_and_saveexec_b64 s[26:27], vcc
        v_mul_lo_u32 v56, v34, s17
        v_mul_lo_u32 v58, v57, s18
        v_add_u32 v56, v56, v58
        v_lshlrev_b32 v58, 2, v56
        v_lshrrev_b32 v59, 30, v56
        v_mov_b32 v60, s5
        v_add_co_u32 v58, vcc, s4, v58
        v_addc_co_u32 v59, vcc, v60, v59, vcc
        global_load_dword v[48+\u], v[58:59], off
        s_mov_b64 exec, s[26:27]
        s_mov_b64 exec, s[24:25]
    .endr
.Lgf32_b_load:
    // Load 4 floats of B into v[52:55]
    s_add_u32 s23, s22, 16
    s_cmp_le_u32 s23, s12
    s_cbranch_scc0 .Lgf32_b_slow
    s_cmp_eq_u32 s20, 1
    s_cbranch_scc0 .Lgf32_b_slow
    v_cmp_lt_u32 vcc, v38, s11
    s_and_saveexec_b64 s[24:25], vcc
    v_mul_lo_u32 v56, v38, s19
    v_add_u32 v57, s22, v37
    v_add_u32 v56, v56, v57
    v_lshlrev_b32 v58, 2, v56
    v_lshrrev_b32 v59, 30, v56
    v_mov_b32 v60, s7
    v_add_co_u32 v58, vcc, s6, v58
    v_addc_co_u32 v59, vcc, v60, v59, vcc
    global_load_dwordx4 v[52:55], v[58:59], off
    s_xor_b64 exec, exec, s[24:25]
    v_mov_b32 v52, 0
    v_mov_b32 v53, 0
    v_mov_b32 v54, 0
    v_mov_b32 v55, 0
    s_mov_b64 exec, s[24:25]
    s_branch .Lgf32_wait_ab
.Lgf32_b_slow:
    .irp u, 0, 1, 2, 3
        v_mov_b32 v[52+\u], 0
        v_add_u32 v57, s22, v37
        v_add_u32 v57, \u, v57
        v_cmp_lt_u32 vcc, v38, s11
        s_and_saveexec_b64 s[24:25], vcc
        v_cmp_lt_u32 vcc, v57, s12
        s_and_saveexec_b64 s[26:27], vcc
        v_mul_lo_u32 v56, v38, s19
        v_mul_lo_u32 v58, v57, s20
        v_add_u32 v56, v56, v58
        v_lshlrev_b32 v58, 2, v56
        v_lshrrev_b32 v59, 30, v56
        v_mov_b32 v60, s7
        v_add_co_u32 v58, vcc, s6, v58
        v_addc_co_u32 v59, vcc, v60, v59, vcc
        global_load_dword v[52+\u], v[58:59], off
        s_mov_b64 exec, s[26:27]
        s_mov_b64 exec, s[24:25]
    .endr
.Lgf32_wait_ab:
    s_waitcnt vmcnt(0)
    ds_write_b128 v35, v[48:51]
    ds_write_b128 v39, v[52:55]
    s_waitcnt lgkmcnt(0)
    s_barrier

    // 4 MFMA steps (k = 0..3, 4..7, 8..11, 12..15)
    .irp ks, 0, 1, 2, 3
        ds_read_b32 v20, v1  offset:(\ks * 16)
        ds_read_b32 v21, v2  offset:(\ks * 16)
        ds_read_b32 v22, v3  offset:(\ks * 16)
        ds_read_b32 v23, v46 offset:(\ks * 16)
        s_waitcnt lgkmcnt(0)
        v_mfma_f32_16x16x4_f32 v[4:7],   v20, v22, v[4:7]
        v_mfma_f32_16x16x4_f32 v[8:11],  v20, v23, v[8:11]
        v_mfma_f32_16x16x4_f32 v[12:15], v21, v22, v[12:15]
        v_mfma_f32_16x16x4_f32 v[16:19], v21, v23, v[16:19]
    .endr

    s_barrier
    s_add_u32 s22, s22, 16
    s_cmp_lt_u32 s22, s12
    s_cbranch_scc1 .Lgf32_kloop

    s_nop 10

    v_lshlrev_b32 v20, 5, v41
    v_lshlrev_b32 v21, 2, v44
    v_add_u32 v20, v20, v21
    v_add_u32 v20, s15, v20
    v_add_u32 v21, 16, v20

    v_lshlrev_b32 v22, 5, v42
    v_add_u32 v22, v22, v43
    v_add_u32 v22, s16, v22
    v_add_u32 v23, 16, v22
    s_lshl_b32 s28, s11, 2

    .irp idx, 0, 1, 2, 3
        v_add_u32 v24, \idx, v20
        STORE_TILE_ROW v24, v22, v23, v[4+\idx], v[8+\idx]
        v_add_u32 v25, \idx, v21
        STORE_TILE_ROW v25, v22, v23, v[12+\idx], v[16+\idx]
    .endr

.Lgf32_done:
    s_endpgm

// ============================================================================
// 6. k_emb_fwd: out[r, d] = wte[x[r], d] + wpe[r % T, d].
//    Args: x_u32(0:8), wte(8:8), wpe(16:8), out(24:8), D(32:4), T(36:4), R(40:4).
//    Grid: (ceil(D/64), R), WG=64.
// ============================================================================
.p2align 8
k_emb_fwd:
    s_load_dwordx4 s[4:7], s[0:1], 0x0      // x, wte
    s_load_dwordx4 s[8:11], s[0:1], 0x10    // wpe, out
    s_load_dwordx2 s[12:13], s[0:1], 0x20   // D, T
    s_load_dword s14, s[0:1], 0x28          // R
    v_and_b32 v0, 0x3ff, v0
    s_waitcnt lgkmcnt(0)
    s_cmp_ge_u32 s3, s14
    s_cbranch_scc1 .Lembf_done
    s_lshl_b32 s15, s2, 6
    v_add_u32 v1, s15, v0                   // d
    v_cmp_lt_u32 vcc, v1, s12
    s_and_saveexec_b64 s[16:17], vcc
    s_cbranch_execz .Lembf_done

    // Load tok = x[r] via global_load_dword (vL1/L2 coherent with host writes!)
    s_lshl_b32 s18, s3, 2
    v_mov_b32 v4, s18
    v_mov_b32 v5, 0
    v_mov_b32 v3, s5
    v_add_co_u32 v4, vcc, s4, v4
    v_addc_co_u32 v5, vcc, v3, v5, vcc
    global_load_dword v8, v[4:5], off
    // Compute t = r % T (simple loop since B <= 64)
    s_mov_b32 s20, s3
.Lembf_mod:
    s_cmp_lt_u32 s20, s13
    s_cbranch_scc1 .Lembf_mod_ok
    s_sub_u32 s20, s20, s13
    s_branch .Lembf_mod
.Lembf_mod_ok:
    s_waitcnt vmcnt(0)
    s_nop 1
    v_readfirstlane_b32 s19, v8

    // wte[tok * D + d]
    s_mul_i32 s21, s19, s12
    v_add_u32 v2, s21, v1
    v_lshlrev_b32 v4, 2, v2
    v_lshrrev_b32 v5, 30, v2
    v_mov_b32 v3, s7
    v_add_co_u32 v4, vcc, s6, v4
    v_addc_co_u32 v5, vcc, v3, v5, vcc
    global_load_dword v6, v[4:5], off

    // wpe[t * D + d]
    s_mul_i32 s22, s20, s12
    v_add_u32 v2, s22, v1
    v_lshlrev_b32 v4, 2, v2
    v_lshrrev_b32 v5, 30, v2
    v_mov_b32 v3, s9
    v_add_co_u32 v4, vcc, s8, v4
    v_addc_co_u32 v5, vcc, v3, v5, vcc
    global_load_dword v7, v[4:5], off

    // out[r * D + d]
    s_mul_i32 s23, s3, s12
    v_add_u32 v2, s23, v1
    v_lshlrev_b32 v4, 2, v2
    v_lshrrev_b32 v5, 30, v2
    v_mov_b32 v3, s11
    v_add_co_u32 v4, vcc, s10, v4
    v_addc_co_u32 v5, vcc, v3, v5, vcc

    s_waitcnt vmcnt(0)
    v_add_f32 v6, v6, v7
    global_store_dword v[4:5], v6, off
.Lembf_done:
    s_endpgm

// ============================================================================
// 7. k_emb_bwd_wte: dwte[x[r], d] += dh[r, d] (atomic_add_f32).
//    Args: x_u32(0:8), dh(8:8), dwte(16:8), D(24:4), R(28:4). Grid: (ceil(D/64), R), WG=64.
// ============================================================================
.p2align 8
k_emb_bwd_wte:
    s_load_dwordx4 s[4:7], s[0:1], 0x0      // x, dh
    s_load_dwordx4 s[8:11], s[0:1], 0x10    // dwte, D, R
    v_and_b32 v0, 0x3ff, v0
    s_waitcnt lgkmcnt(0)
    s_cmp_ge_u32 s3, s11
    s_cbranch_scc1 .Lembb_done
    s_lshl_b32 s12, s2, 6
    v_add_u32 v1, s12, v0
    v_cmp_lt_u32 vcc, v1, s10
    s_and_saveexec_b64 s[14:15], vcc
    s_cbranch_execz .Lembb_done

    s_lshl_b32 s16, s3, 2
    v_mov_b32 v4, s16
    v_mov_b32 v5, 0
    v_mov_b32 v3, s5
    v_add_co_u32 v4, vcc, s4, v4
    v_addc_co_u32 v5, vcc, v3, v5, vcc
    global_load_dword v8, v[4:5], off
    s_mul_i32 s18, s3, s10
    v_add_u32 v2, s18, v1
    v_lshlrev_b32 v4, 2, v2
    v_lshrrev_b32 v5, 30, v2
    v_mov_b32 v3, s7
    v_add_co_u32 v4, vcc, s6, v4
    v_addc_co_u32 v5, vcc, v3, v5, vcc
    global_load_dword v6, v[4:5], off
    s_waitcnt vmcnt(0)
    s_nop 1
    v_readfirstlane_b32 s17, v8

    s_mul_i32 s19, s17, s10
    v_add_u32 v2, s19, v1
    v_lshlrev_b32 v4, 2, v2
    v_lshrrev_b32 v5, 30, v2
    v_mov_b32 v3, s9
    v_add_co_u32 v4, vcc, s8, v4
    v_addc_co_u32 v5, vcc, v3, v5, vcc
    global_atomic_add_f32 v[4:5], v6, off
.Lembb_done:
    s_endpgm

// ============================================================================
// 8. k_emb_bwd_wpe: dwpe[t, d] += sum_{b=0..B-1} dh[(b*T+t)*D + d] (zero atomics).
//    Args: dh(0:8), dwpe(8:8), D(16:4), T(20:4), B(24:4). Grid: (ceil(D/64), T), WG=64.
// ============================================================================
.p2align 8
k_emb_bwd_wpe:
    s_load_dwordx4 s[4:7], s[0:1], 0x0      // dh, dwpe
    s_load_dwordx2 s[8:9], s[0:1], 0x10     // D, T
    s_load_dword s10, s[0:1], 0x18          // B
    v_and_b32 v0, 0x3ff, v0
    s_waitcnt lgkmcnt(0)
    s_cmp_ge_u32 s3, s9
    s_cbranch_scc1 .Lwpeb_done
    s_lshl_b32 s11, s2, 6
    v_add_u32 v1, s11, v0
    v_cmp_lt_u32 vcc, v1, s8
    s_and_saveexec_b64 s[12:13], vcc
    s_cbranch_execz .Lwpeb_done

    v_mov_b32 v6, 0
    s_mul_i32 s14, s9, s8                   // T * D
    s_mul_i32 s15, s3, s8                   // t * D
    s_mov_b32 s16, 0
.Lwpeb_loop:
    v_add_u32 v2, s15, v1
    v_lshlrev_b32 v4, 2, v2
    v_lshrrev_b32 v5, 30, v2
    v_mov_b32 v3, s5
    v_add_co_u32 v4, vcc, s4, v4
    v_addc_co_u32 v5, vcc, v3, v5, vcc
    global_load_dword v7, v[4:5], off
    s_waitcnt vmcnt(0)
    v_add_f32 v6, v6, v7
    s_add_u32 s15, s15, s14
    s_add_u32 s16, s16, 1
    s_cmp_lt_u32 s16, s10
    s_cbranch_scc1 .Lwpeb_loop

    s_mul_i32 s15, s3, s8
    v_add_u32 v2, s15, v1
    v_lshlrev_b32 v4, 2, v2
    v_lshrrev_b32 v5, 30, v2
    v_mov_b32 v3, s7
    v_add_co_u32 v4, vcc, s6, v4
    v_addc_co_u32 v5, vcc, v3, v5, vcc
    global_load_dword v7, v[4:5], off
    s_waitcnt vmcnt(0)
    v_add_f32 v6, v6, v7
    global_store_dword v[4:5], v6, off
.Lwpeb_done:
    s_endpgm

// ============================================================================
// 9. k_rms_fwd: 1 wave (64 lanes) per row r < R.
//    s[r] = sqrt(sum(v^2)/D + 1e-5); y[r, d] = (v[r, d] / s[r]) * g[d].
//    Args: v(0:8), g(8:8), y(16:8), s_out(24:8), D(32:4), R(36:4). Grid: (R, 1), WG=64.
// ============================================================================
.p2align 8
k_rms_fwd:
    s_load_dwordx4 s[4:7], s[0:1], 0x0      // v, g
    s_load_dwordx4 s[8:11], s[0:1], 0x10    // y, s_out
    s_load_dwordx2 s[12:13], s[0:1], 0x20   // D, R
    v_and_b32 v0, 0x3ff, v0
    s_waitcnt lgkmcnt(0)
    s_cmp_ge_u32 s2, s13
    s_cbranch_scc1 .Lrmsf_done

    s_mul_i32 s14, s2, s12                  // row_off = r * D (floats)
    v_mov_b32 v2, 0                         // partial sum of squares
    s_mov_b32 s15, 0
.Lrmsf_s1:
    v_add_u32 v1, s15, v0
    v_cmp_lt_u32 vcc, v1, s12
    s_and_saveexec_b64 s[16:17], vcc
    v_add_u32 v3, s14, v1
    v_lshlrev_b32 v4, 2, v3
    v_lshrrev_b32 v5, 30, v3
    v_mov_b32 v6, s5
    v_add_co_u32 v4, vcc, s4, v4
    v_addc_co_u32 v5, vcc, v6, v5, vcc
    global_load_dword v7, v[4:5], off
    s_waitcnt vmcnt(0)
    v_fma_f32 v2, v7, v7, v2
    s_mov_b64 exec, s[16:17]
    s_add_u32 s15, s15, 64
    s_cmp_lt_u32 s15, s12
    s_cbranch_scc1 .Lrmsf_s1

    WAVE_SUM v2, v8, s18, s19, s20, s21, s22
    // s18 = sum(v^2); compute s = sqrt(sum/D + 1e-5) and inv_s = 1/s
    v_cvt_f32_u32 v9, s12
    v_rcp_f32 v9, v9
    s_nop 0
    v_mul_f32 v10, s18, v9
    v_add_f32 v10, 0x3727c5ac, v10          // + 1e-5f
    v_sqrt_f32 v11, v10                     // s
    s_nop 0
    v_rcp_f32 v12, v11                      // inv_s (refined 1 NR step for full f32 accuracy!)
    s_nop 0
    v_fma_f32 v13, -v11, v12, 1.0
    v_fma_f32 v12, v12, v13, v12
    s_nop 1
    v_readfirstlane_b32 s23, v11            // s
    v_readfirstlane_b32 s24, v12            // inv_s

    // Store s_out[r] by lane 0
    v_cmp_eq_u32 vcc, v0, 0
    s_and_saveexec_b64 s[16:17], vcc
    s_lshl_b32 s25, s2, 2
    v_mov_b32 v4, s25
    v_mov_b32 v5, 0
    v_mov_b32 v6, s11
    v_add_co_u32 v4, vcc, s10, v4
    v_addc_co_u32 v5, vcc, v6, v5, vcc
    v_mov_b32 v7, s23
    global_store_dword v[4:5], v7, off
    s_mov_b64 exec, s[16:17]

    // Pass 2: y[r, d] = v[r, d] * inv_s * g[d]
    s_mov_b32 s15, 0
.Lrmsf_s2:
    v_add_u32 v1, s15, v0
    v_cmp_lt_u32 vcc, v1, s12
    s_and_saveexec_b64 s[16:17], vcc
    v_add_u32 v3, s14, v1
    v_lshlrev_b32 v4, 2, v3
    v_lshrrev_b32 v5, 30, v3
    v_mov_b32 v6, s5
    v_add_co_u32 v4, vcc, s4, v4
    v_addc_co_u32 v5, vcc, v6, v5, vcc
    global_load_dword v7, v[4:5], off

    v_lshlrev_b32 v8, 2, v1
    v_mov_b32 v9, 0
    v_mov_b32 v6, s7
    v_add_co_u32 v8, vcc, s6, v8
    v_addc_co_u32 v9, vcc, v6, v9, vcc
    global_load_dword v10, v[8:9], off

    v_lshlrev_b32 v4, 2, v3
    v_lshrrev_b32 v5, 30, v3
    v_mov_b32 v6, s9
    v_add_co_u32 v4, vcc, s8, v4
    v_addc_co_u32 v5, vcc, v6, v5, vcc

    s_waitcnt vmcnt(0)
    v_mul_f32 v7, v7, s24
    v_mul_f32 v7, v7, v10
    global_store_dword v[4:5], v7, off
    s_mov_b64 exec, s[16:17]
    s_add_u32 s15, s15, 64
    s_cmp_lt_u32 s15, s12
    s_cbranch_scc1 .Lrmsf_s2
.Lrmsf_done:
    s_endpgm

// ============================================================================
// 10. k_rms_bwd: 1 wave (64 lanes) per row r < R.
//     n = v/s, dn = da*g, c = sum(dn*n)/D; dh += (dn - n*c)/s; dg_part[r,d] = da*n.
//     Args (56B): v(0:8), g(8:8), s_in(16:8), da(24:8), dh(32:8), dg_part(40:8), D(48:4), R(52:4).
//     Grid: (R, 1), WG=64.
// ============================================================================
.p2align 8
k_rms_bwd:
    s_load_dwordx4 s[4:7], s[0:1], 0x0      // v, g
    s_load_dwordx4 s[8:11], s[0:1], 0x10    // s_in, da
    s_load_dwordx4 s[12:15], s[0:1], 0x20   // dh, dg_part
    s_load_dwordx2 s[16:17], s[0:1], 0x30   // D, R
    v_and_b32 v0, 0x3ff, v0
    s_waitcnt lgkmcnt(0)
    s_cmp_ge_u32 s2, s17
    s_cbranch_scc1 .Lrmsb_done

    // Load s = s_in[r] via global_load_dword (L2 coherent with k_rms_fwd!)
    s_lshl_b32 s18, s2, 2
    s_mul_i32 s20, s2, s16                  // row_off = r * D
    v_mov_b32 v4, s18
    v_mov_b32 v5, 0
    v_mov_b32 v6, s9
    v_add_co_u32 v4, vcc, s8, v4
    v_addc_co_u32 v5, vcc, v6, v5, vcc
    global_load_dword v2, v[4:5], off
    s_waitcnt vmcnt(0)
    v_rcp_f32 v3, v2
    s_nop 0
    v_fma_f32 v4, -v2, v3, 1.0
    v_fma_f32 v3, v3, v4, v3
    s_nop 1
    v_readfirstlane_b32 s21, v3             // inv_s

    // Pass 1: sum(da * g * v * inv_s)
    v_mov_b32 v2, 0
    s_mov_b32 s22, 0
.Lrmsb_p1:
    v_add_u32 v1, s22, v0
    v_cmp_lt_u32 vcc, v1, s16
    s_and_saveexec_b64 s[24:25], vcc
    v_add_u32 v3, s20, v1
    v_lshlrev_b32 v4, 2, v3
    v_lshrrev_b32 v5, 30, v3
    v_mov_b32 v6, s5
    v_add_co_u32 v4, vcc, s4, v4
    v_addc_co_u32 v5, vcc, v6, v5, vcc
    global_load_dword v7, v[4:5], off       // v

    v_lshlrev_b32 v8, 2, v1
    v_mov_b32 v9, 0
    v_mov_b32 v6, s7
    v_add_co_u32 v8, vcc, s6, v8
    v_addc_co_u32 v9, vcc, v6, v9, vcc
    global_load_dword v10, v[8:9], off      // g

    v_lshlrev_b32 v4, 2, v3
    v_lshrrev_b32 v5, 30, v3
    v_mov_b32 v6, s11
    v_add_co_u32 v4, vcc, s10, v4
    v_addc_co_u32 v5, vcc, v6, v5, vcc
    global_load_dword v11, v[4:5], off      // da

    s_waitcnt vmcnt(0)
    v_mul_f32 v7, v7, s21                   // n = v * inv_s
    v_mul_f32 v11, v11, v10                 // dn = da * g
    v_fma_f32 v2, v11, v7, v2
    s_mov_b64 exec, s[24:25]
    s_add_u32 s22, s22, 64
    s_cmp_lt_u32 s22, s16
    s_cbranch_scc1 .Lrmsb_p1

    WAVE_SUM v2, v8, s26, s27, s28, s29, s30
    v_cvt_f32_u32 v9, s16
    v_rcp_f32 v9, v9
    s_nop 0
    v_mul_f32 v10, s26, v9                  // c = sum / D
    s_nop 1
    v_readfirstlane_b32 s26, v10

    // Pass 2: dh += (da*g - n*c)*inv_s, dg_part[r, d] = da*n
    s_mov_b32 s22, 0
.Lrmsb_p2:
    v_add_u32 v1, s22, v0
    v_cmp_lt_u32 vcc, v1, s16
    s_and_saveexec_b64 s[24:25], vcc
    v_add_u32 v3, s20, v1
    v_lshlrev_b32 v4, 2, v3
    v_lshrrev_b32 v5, 30, v3

    v_mov_b32 v6, s5
    v_add_co_u32 v12, vcc, s4, v4
    v_addc_co_u32 v13, vcc, v6, v5, vcc
    global_load_dword v7, v[12:13], off     // v

    v_lshlrev_b32 v8, 2, v1
    v_mov_b32 v9, 0
    v_mov_b32 v6, s7
    v_add_co_u32 v8, vcc, s6, v8
    v_addc_co_u32 v9, vcc, v6, v9, vcc
    global_load_dword v10, v[8:9], off      // g

    v_mov_b32 v6, s11
    v_add_co_u32 v12, vcc, s10, v4
    v_addc_co_u32 v13, vcc, v6, v5, vcc
    global_load_dword v11, v[12:13], off    // da

    v_mov_b32 v6, s13
    v_add_co_u32 v14, vcc, s12, v4
    v_addc_co_u32 v15, vcc, v6, v5, vcc

    v_mov_b32 v6, s15
    v_add_co_u32 v18, vcc, s14, v4
    v_addc_co_u32 v19, vcc, v6, v5, vcc

    s_waitcnt vmcnt(0)
    v_mul_f32 v7, v7, s21                   // n = v * inv_s
    v_mul_f32 v17, v11, v7                  // dg = da * n
    global_store_dword v[18:19], v17, off
    v_mul_f32 v11, v11, v10                 // dn = da * g
    v_fma_f32 v11, -v7, s26, v11            // dn - n*c
    v_mul_f32 v16, v11, s21                 // dh = (dn - n*c)*inv_s (overwrite)
    global_store_dword v[14:15], v16, off

    s_mov_b64 exec, s[24:25]
    s_add_u32 s22, s22, 64
    s_cmp_lt_u32 s22, s16
    s_cbranch_scc1 .Lrmsb_p2
.Lrmsb_done:
    s_endpgm

// ============================================================================
// 11. k_colsum: dst[d] += sum_{r=0..R-1} src[r*D + d].
//     2D grid (ceil(D/64), 32): 32 slices in parallel across rows, 1 atomic add per slice!
//     Args: src(0:8), dst(8:8), D(16:4), R(20:4). Grid: (ceil(D/64), 32), WG=64.
// ============================================================================
.p2align 8
k_colsum:
    s_load_dwordx4 s[4:7], s[0:1], 0x0      // src, dst
    s_load_dwordx2 s[8:9], s[0:1], 0x10     // D, R
    v_and_b32 v0, 0x3ff, v0
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s10, s2, 6
    v_add_u32 v1, s10, v0
    v_cmp_lt_u32 vcc, v1, s8
    s_and_saveexec_b64 s[12:13], vcc
    s_cbranch_execz .Lcsum_done

    s_cmp_ge_u32 s3, s9
    s_cbranch_scc1 .Lcsum_done

    v_mov_b32 v6, 0
    s_mov_b32 s11, s3                       // r = wg_y
    s_mul_i32 s14, s3, s8                   // r * D
    s_lshl_b32 s15, s8, 5                   // 32 * D
.Lcsum_loop:
    v_add_u32 v2, s14, v1
    v_lshlrev_b32 v4, 2, v2
    v_lshrrev_b32 v5, 30, v2
    v_mov_b32 v3, s5
    v_add_co_u32 v4, vcc, s4, v4
    v_addc_co_u32 v5, vcc, v3, v5, vcc
    global_load_dword v7, v[4:5], off
    s_waitcnt vmcnt(0)
    v_add_f32 v6, v6, v7
    s_add_u32 s14, s14, s15
    s_add_u32 s11, s11, 32
    s_cmp_lt_u32 s11, s9
    s_cbranch_scc1 .Lcsum_loop

    v_lshlrev_b32 v4, 2, v1
    v_mov_b32 v5, 0
    v_mov_b32 v3, s7
    v_add_co_u32 v4, vcc, s6, v4
    v_addc_co_u32 v5, vcc, v3, v5, vcc
    global_atomic_add_f32 v[4:5], v6, off
.Lcsum_done:
    s_endpgm

// ============================================================================
// 12. k_attn_fwd: Causal multi-head attention forward, 1 wave per (bh, t).
//     Args (52B): Q(0:8), K(8:8), V(16:8), O(24:8), PA(32:8), T(40:4), D(44:4), H(48:4).
//     Grid: (T, B*H), WG=64, LDS=8192 B (up to T<=2048 floats for softmax row).
//     Supports E = D/H <= 64 (1 lane per head dim; exact for E=16,32,64).
// ============================================================================
.p2align 8
k_attn_fwd:
    s_load_dwordx4 s[4:7], s[0:1], 0x0      // Q, K
    s_load_dwordx4 s[8:11], s[0:1], 0x10    // V, O
    s_load_dwordx4 s[12:15], s[0:1], 0x20   // PA, T, D
    s_load_dword s16, s[0:1], 0x30          // H
    v_and_b32 v0, 0x3ff, v0
    s_waitcnt lgkmcnt(0)

    // bh = wg_y (s3); b = bh / H, h = bh % H (loop since B <= 64)
    s_mov_b32 s17, 0
    s_mov_b32 s18, s3
.Laf_divh:
    s_cmp_lt_u32 s18, s16
    s_cbranch_scc1 .Laf_divh_ok
    s_sub_u32 s18, s18, s16
    s_add_u32 s17, s17, 1
    s_branch .Laf_divh
.Laf_divh_ok:
    // E = D / H
    s_mov_b32 s19, 0
    s_mov_b32 s20, s15
.Laf_dive:
    s_cmp_lt_u32 s20, s16
    s_cbranch_scc1 .Laf_dive_ok
    s_sub_u32 s20, s20, s16
    s_add_u32 s19, s19, 1
    s_branch .Laf_dive
.Laf_dive_ok:
    // s17=b, s18=h, s19=E, s2=t, s14=T, s15=D
    // inv_sqrt_E -> s21
    v_cvt_f32_u32 v1, s19
    v_rsq_f32 v1, v1
    s_nop 1
    v_readfirstlane_b32 s21, v1

    // Base element offset of sequence b, head h: base_bh = b*T*D + h*E
    s_mul_i32 s22, s17, s14
    s_mul_i32 s22, s22, s15
    s_mul_i32 s23, s18, s19
    s_add_u32 s22, s22, s23                 // s22 = base_bh (floats)

    // Load Q[b, t, h, lane] into v2 (0 if lane >= E)
    v_mov_b32 v2, 0
    v_cmp_lt_u32 vcc, v0, s19
    s_and_saveexec_b64 s[24:25], vcc
    s_mul_i32 s26, s2, s15
    s_add_u32 s26, s22, s26
    v_add_u32 v3, s26, v0
    v_lshlrev_b32 v4, 2, v3
    v_lshrrev_b32 v5, 30, v3
    v_mov_b32 v6, s5
    v_add_co_u32 v4, vcc, s4, v4
    v_addc_co_u32 v5, vcc, v6, v5, vcc
    global_load_dword v2, v[4:5], off
    s_waitcnt vmcnt(0)
    s_mov_b64 exec, s[24:25]

    // Pass 1: for j = 0..t, score[j] = dot(Q[t], K[j]) * inv_sqrt_E -> LDS[j*4], track max in s27
    s_mov_b32 s27, 0xff800000               // -inf
    s_mov_b32 s28, 0                        // j = 0
    s_mov_b32 s29, s22                      // k_off = base_bh + j*D
.Laf_jloop:
    v_mov_b32 v7, 0
    v_cmp_lt_u32 vcc, v0, s19
    s_and_saveexec_b64 s[24:25], vcc
    v_add_u32 v3, s29, v0
    v_lshlrev_b32 v4, 2, v3
    v_lshrrev_b32 v5, 30, v3
    v_mov_b32 v6, s7
    v_add_co_u32 v4, vcc, s6, v4
    v_addc_co_u32 v5, vcc, v6, v5, vcc
    global_load_dword v7, v[4:5], off
    s_waitcnt vmcnt(0)
    v_mul_f32 v7, v2, v7
    s_mov_b64 exec, s[24:25]

    WAVE_SUM v7, v8, s30, s31, s32, s33, s34
    v_mov_b32 v9, s30
    v_mul_f32 v9, v9, s21                  // score = dot * inv_sqrt_E
    v_max_f32 v10, v9, s27
    s_nop 1
    v_readfirstlane_b32 s27, v10            // updated max
    // Lane 0 writes score to LDS[j*4]
    v_cmp_eq_u32 vcc, v0, 0
    s_and_saveexec_b64 s[24:25], vcc
    s_lshl_b32 s31, s28, 2
    v_mov_b32 v11, s31
    ds_write_b32 v11, v9
    s_mov_b64 exec, s[24:25]

    s_add_u32 s29, s29, s15
    s_add_u32 s28, s28, 1
    s_cmp_le_u32 s28, s2
    s_cbranch_scc1 .Laf_jloop

    s_waitcnt lgkmcnt(0)

    // Pass 2: exp(score[j] - max) in LDS and sum over j=0..t
    s_add_u32 s35, s2, 1                    // nj = t + 1
    s_mov_b32 s36, 0x3fb8aa3b               // log2(e)
    v_mov_b32 v12, 0                        // sum_exp partial
    s_mov_b32 s28, 0
.Laf_eloop:
    v_add_u32 v13, s28, v0
    v_cmp_lt_u32 vcc, v13, s35
    s_and_saveexec_b64 s[24:25], vcc
    v_lshlrev_b32 v14, 2, v13
    ds_read_b32 v15, v14
    s_waitcnt lgkmcnt(0)
    v_sub_f32 v15, v15, s27
    v_mul_f32 v15, v15, s36
    v_exp_f32 v15, v15
    s_nop 0
    ds_write_b32 v14, v15
    v_add_f32 v12, v12, v15
    s_mov_b64 exec, s[24:25]
    s_add_u32 s28, s28, 64
    s_cmp_lt_u32 s28, s35
    s_cbranch_scc1 .Laf_eloop

    s_waitcnt lgkmcnt(0)
    WAVE_SUM v12, v8, s30, s31, s32, s33, s34
    v_mov_b32 v15, s30
    v_rcp_f32 v16, v15
    s_nop 0
    v_fma_f32 v17, -v15, v16, 1.0
    v_fma_f32 v16, v16, v17, v16
    s_nop 1
    v_readfirstlane_b32 s30, v16            // inv_sum

    // Pass 3: normalize LDS[j] *= inv_sum and store PA[(bh*T + t)*T + j]
    s_mul_i32 s31, s3, s14
    s_add_u32 s31, s31, s2
    s_mul_i32 s31, s31, s14                 // pa_row_off = (bh*T + t)*T
    s_mov_b32 s28, 0
.Laf_nloop:
    v_add_u32 v13, s28, v0
    v_cmp_lt_u32 vcc, v13, s14
    s_and_saveexec_b64 s[24:25], vcc
    v_mov_b32 v15, 0
    v_cmp_lt_u32 vcc, v13, s35
    s_and_saveexec_b64 s[26:27], vcc
    v_lshlrev_b32 v14, 2, v13
    ds_read_b32 v15, v14
    s_waitcnt lgkmcnt(0)
    v_mul_f32 v15, v15, s30
    ds_write_b32 v14, v15
    s_mov_b64 exec, s[26:27]
    v_add_u32 v3, s31, v13
    v_lshlrev_b32 v4, 2, v3
    v_lshrrev_b32 v5, 30, v3
    v_mov_b32 v6, s13
    v_add_co_u32 v4, vcc, s12, v4
    v_addc_co_u32 v5, vcc, v6, v5, vcc
    global_store_dword v[4:5], v15, off
    s_mov_b64 exec, s[24:25]
    s_add_u32 s28, s28, 64
    s_cmp_lt_u32 s28, s14
    s_cbranch_scc1 .Laf_nloop

    s_waitcnt lgkmcnt(0)

    // Pass 4: O[b, t, h, lane] = sum_{j=0..t} P[j] * V[b, j, h, lane]
    v_mov_b32 v18, 0
    s_mov_b32 s28, 0
    s_mov_b32 s29, s22
    v_cmp_lt_u32 vcc, v0, s19
    s_and_saveexec_b64 s[24:25], vcc
    s_cbranch_execz .Laf_done
.Laf_vloop:
    s_lshl_b32 s32, s28, 2
    v_mov_b32 v14, s32
    ds_read_b32 v15, v14
    v_add_u32 v3, s29, v0
    v_lshlrev_b32 v4, 2, v3
    v_lshrrev_b32 v5, 30, v3
    v_mov_b32 v6, s9
    v_add_co_u32 v4, vcc, s8, v4
    v_addc_co_u32 v5, vcc, v6, v5, vcc
    global_load_dword v7, v[4:5], off
    s_waitcnt vmcnt(0) lgkmcnt(0)
    v_fma_f32 v18, v15, v7, v18
    s_add_u32 s29, s29, s15
    s_add_u32 s28, s28, 1
    s_cmp_le_u32 s28, s2
    s_cbranch_scc1 .Laf_vloop

    s_mul_i32 s26, s2, s15
    s_add_u32 s26, s22, s26
    v_add_u32 v3, s26, v0
    v_lshlrev_b32 v4, 2, v3
    v_lshrrev_b32 v5, 30, v3
    v_mov_b32 v6, s11
    v_add_co_u32 v4, vcc, s10, v4
    v_addc_co_u32 v5, vcc, v6, v5, vcc
    global_store_dword v[4:5], v18, off
.Laf_done:
    s_endpgm

// ============================================================================
// 13. k_attn_bwd_dq: 1 wave per (bh, t). Computes dS[(bh*T+t)*T + j] and dQ[b, t, h, e].
//     Args (64B): K(0:8), V(8:8), O(16:8), dO(24:8), PA(32:8), dS(40:8), dQ(48:8), T(56:4), D(60:4)?
//     Wait: pack T,D,H into 12 bytes -> use 64 bytes: pack H=(D/E) or pack T(48:2) H(50:2) D(52:4)?
//     Clean 64-byte ABI: pass K(0:8), V(8:8), O(16:8), dO(24:8), PA(32:8), dS(40:8), dQ(48:8), T_D_H(56:8):
//       word56 = T | (H << 16), word60 = D! Fits cleanly in 64 bytes!
//     Grid: (T, B*H), WG=64, LDS=8192 B.
// ============================================================================
.p2align 8
k_attn_bwd_dq:
    s_load_dwordx4 s[4:7], s[0:1], 0x0      // K, V
    s_load_dwordx4 s[8:11], s[0:1], 0x10    // O, dO
    s_load_dwordx4 s[12:15], s[0:1], 0x20   // PA, dS
    s_load_dwordx4 s[16:19], s[0:1], 0x30   // dQ, T|(H<<16), D
    v_and_b32 v0, 0x3ff, v0
    s_waitcnt lgkmcnt(0)

    s_and_b32 s20, s18, 0xffff              // T
    s_lshr_b32 s21, s18, 16                 // H
    s_mov_b32 s22, s19                      // D

    // b = wg_y / H, h = wg_y % H
    s_mov_b32 s23, 0
    s_mov_b32 s24, s3
.Labq_divh:
    s_cmp_lt_u32 s24, s21
    s_cbranch_scc1 .Labq_divh_ok
    s_sub_u32 s24, s24, s21
    s_add_u32 s23, s23, 1
    s_branch .Labq_divh
.Labq_divh_ok:
    // E = D / H
    s_mov_b32 s25, 0
    s_mov_b32 s26, s22
.Labq_dive:
    s_cmp_lt_u32 s26, s21
    s_cbranch_scc1 .Labq_dive_ok
    s_sub_u32 s26, s26, s21
    s_add_u32 s25, s25, 1
    s_branch .Labq_dive
.Labq_dive_ok:
    v_cvt_f32_u32 v1, s25
    v_rsq_f32 v1, v1
    s_nop 1
    v_readfirstlane_b32 s27, v1             // inv_sqrt_E

    // base_bh = b*T*D + h*E
    s_mul_i32 s28, s23, s20
    s_mul_i32 s28, s28, s22
    s_mul_i32 s29, s24, s25
    s_add_u32 s28, s28, s29

    // Load O[t] -> v2, dO[t] -> v3, compute dot_do_o -> s30
    v_mov_b32 v2, 0
    v_mov_b32 v3, 0
    v_mov_b32 v10, 0
    v_cmp_lt_u32 vcc, v0, s25
    s_and_saveexec_b64 s[32:33], vcc
    s_mul_i32 s34, s2, s22
    s_add_u32 s34, s28, s34
    v_add_u32 v4, s34, v0
    v_lshlrev_b32 v5, 2, v4
    v_lshrrev_b32 v6, 30, v4
    v_mov_b32 v7, s9
    v_add_co_u32 v8, vcc, s8, v5
    v_addc_co_u32 v9, vcc, v7, v6, vcc
    global_load_dword v2, v[8:9], off
    v_mov_b32 v7, s11
    v_add_co_u32 v8, vcc, s10, v5
    v_addc_co_u32 v9, vcc, v7, v6, vcc
    global_load_dword v3, v[8:9], off
    s_waitcnt vmcnt(0)
    v_mul_f32 v10, v2, v3
    s_mov_b64 exec, s[32:33]
    WAVE_SUM v10, v11, s30, s31, s34, s35, s36  // s30 = dot_do_o

    // pa_row_off = (bh*T + t)*T -> s37
    s_mul_i32 s37, s3, s20
    s_add_u32 s37, s37, s2
    s_mul_i32 s37, s37, s20

    // For j = 0..t: dp = dot(dO[t], V[j]); ds = PA[j] * (dp - dot_do_o) * inv_sqrt_E -> dS[j]
    s_mov_b32 s38, 0                        // j
    s_mov_b32 s39, s28                      // v_off = base_bh + j*D
    v_mov_b32 v20, 0                        // dQ[lane] accum
.Labq_jloop:
    v_mov_b32 v12, 0
    v_cmp_lt_u32 vcc, v0, s25
    s_and_saveexec_b64 s[32:33], vcc
    v_add_u32 v4, s39, v0
    v_lshlrev_b32 v5, 2, v4
    v_lshrrev_b32 v6, 30, v4
    v_mov_b32 v7, s7
    v_add_co_u32 v8, vcc, s6, v5
    v_addc_co_u32 v9, vcc, v7, v6, vcc
    global_load_dword v12, v[8:9], off      // V[j]
    v_mov_b32 v7, s5
    v_add_co_u32 v14, vcc, s4, v5
    v_addc_co_u32 v15, vcc, v7, v6, vcc
    global_load_dword v13, v[14:15], off    // K[j]
    s_waitcnt vmcnt(0)
    v_mul_f32 v12, v3, v12                  // dO[t] * V[j]
    s_mov_b64 exec, s[32:33]

    WAVE_SUM v12, v11, s40, s31, s34, s35, s36  // s40 = dp[j]

    // Load PA[pa_row_off + j] via global_load_dword (L2 coherent with k_attn_fwd!)
    s_add_u32 s41, s37, s38
    s_lshl_b32 s42, s41, 2
    s_lshr_b32 s43, s41, 30
    v_mov_b32 v8, s42
    v_mov_b32 v9, s43
    v_mov_b32 v7, s13
    v_add_co_u32 v8, vcc, s12, v8
    v_addc_co_u32 v9, vcc, v7, v9, vcc
    global_load_dword v18, v[8:9], off
    s_waitcnt vmcnt(0)

    v_mov_b32 v16, s40
    v_sub_f32 v16, v16, s30
    v_mul_f32 v16, v16, v18
    v_mul_f32 v16, v16, s27                 // ds_j
    s_nop 1
    v_readfirstlane_b32 s47, v16

    // dQ[lane] += ds_j * K[j, lane]
    v_fma_f32 v20, s47, v13, v20

    // Lane 0 writes dS[pa_row_off + j] = ds_j
    v_cmp_eq_u32 vcc, v0, 0
    s_and_saveexec_b64 s[32:33], vcc
    s_add_u32 s44, s14, s42
    s_addc_u32 s45, s15, s43
    v_mov_b32 v8, s44
    v_mov_b32 v9, s45
    v_mov_b32 v17, s47
    global_store_dword v[8:9], v17, off
    s_mov_b64 exec, s[32:33]

    s_add_u32 s39, s39, s22
    s_add_u32 s38, s38, 1
    s_cmp_le_u32 s38, s2
    s_cbranch_scc1 .Labq_jloop

    // Store dQ[b, t, h, lane]
    v_cmp_lt_u32 vcc, v0, s25
    s_and_saveexec_b64 s[32:33], vcc
    s_mul_i32 s34, s2, s22
    s_add_u32 s34, s28, s34
    v_add_u32 v4, s34, v0
    v_lshlrev_b32 v5, 2, v4
    v_lshrrev_b32 v6, 30, v4
    v_mov_b32 v7, s17
    v_add_co_u32 v8, vcc, s16, v5
    v_addc_co_u32 v9, vcc, v7, v6, vcc
    global_store_dword v[8:9], v20, off
.Labq_done:
    s_endpgm

// ============================================================================
// 14. k_attn_bwd_dkdv: 1 wave per (bh, j). Zero atomics!
//     dK[b, j, h, e] = sum_{t=j..T-1} dS[(bh*T+t)*T + j] * Q[b, t, h, e]
//     dV[b, j, h, e] = sum_{t=j..T-1} PA[(bh*T+t)*T + j] * dO[b, t, h, e]
//     Args (56B): Q(0:8), dO(8:8), PA(16:8), dS(24:8), dK(32:8), dV(40:8), T|(H<<16)(48:4), D(52:4).
//     Grid: (T, B*H), WG=64.
// ============================================================================
.p2align 8
k_attn_bwd_dkdv:
    s_load_dwordx4 s[4:7], s[0:1], 0x0      // Q, dO
    s_load_dwordx4 s[8:11], s[0:1], 0x10    // PA, dS
    s_load_dwordx4 s[12:15], s[0:1], 0x20   // dK, dV
    s_load_dwordx2 s[16:17], s[0:1], 0x30   // T|(H<<16), D
    v_and_b32 v0, 0x3ff, v0
    s_waitcnt lgkmcnt(0)

    s_and_b32 s18, s16, 0xffff              // T
    s_lshr_b32 s19, s16, 16                 // H
    s_mov_b32 s20, s17                      // D

    s_mov_b32 s21, 0
    s_mov_b32 s22, s3
.Labk_divh:
    s_cmp_lt_u32 s22, s19
    s_cbranch_scc1 .Labk_divh_ok
    s_sub_u32 s22, s22, s19
    s_add_u32 s21, s21, 1
    s_branch .Labk_divh
.Labk_divh_ok:
    s_mov_b32 s23, 0
    s_mov_b32 s24, s20
.Labk_dive:
    s_cmp_lt_u32 s24, s19
    s_cbranch_scc1 .Labk_dive_ok
    s_sub_u32 s24, s24, s19
    s_add_u32 s23, s23, 1
    s_branch .Labk_dive
.Labk_dive_ok:
    v_cmp_lt_u32 vcc, v0, s23
    s_and_saveexec_b64 s[26:27], vcc
    s_cbranch_execz .Labk_done

    // base_bh = b*T*D + h*E
    s_mul_i32 s28, s21, s18
    s_mul_i32 s28, s28, s20
    s_mul_i32 s29, s22, s23
    s_add_u32 s28, s28, s29

    // pa_idx = (bh*T + j)*T + j (starts at t=j, steps by T)
    s_mul_i32 s30, s3, s18
    s_add_u32 s30, s30, s2
    s_mul_i32 s30, s30, s18
    s_add_u32 s30, s30, s2

    // q_off = base_bh + j*D (starts at t=j, steps by D)
    s_mul_i32 s31, s2, s20
    s_add_u32 s31, s28, s31

    v_mov_b32 v2, 0                         // dK accum
    v_mov_b32 v3, 0                         // dV accum
    s_mov_b32 s32, s2                       // t = j
.Labk_tloop:
    s_lshl_b32 s34, s30, 2
    s_lshr_b32 s35, s30, 30
    v_mov_b32 v8, s34
    v_mov_b32 v9, s35
    v_mov_b32 v7, s9
    v_add_co_u32 v14, vcc, s8, v8
    v_addc_co_u32 v15, vcc, v7, v9, vcc
    global_load_dword v12, v[14:15], off    // PA[t, j]
    v_mov_b32 v7, s11
    v_add_co_u32 v14, vcc, s10, v8
    v_addc_co_u32 v15, vcc, v7, v9, vcc
    global_load_dword v13, v[14:15], off    // dS[t, j]

    v_add_u32 v4, s31, v0
    v_lshlrev_b32 v5, 2, v4
    v_lshrrev_b32 v6, 30, v4
    v_mov_b32 v7, s5
    v_add_co_u32 v8, vcc, s4, v5
    v_addc_co_u32 v9, vcc, v7, v6, vcc
    global_load_dword v10, v[8:9], off      // Q[t]
    v_mov_b32 v7, s7
    v_add_co_u32 v8, vcc, s6, v5
    v_addc_co_u32 v9, vcc, v7, v6, vcc
    global_load_dword v11, v[8:9], off      // dO[t]

    s_waitcnt vmcnt(0)
    v_fma_f32 v2, v13, v10, v2
    v_fma_f32 v3, v12, v11, v3

    s_add_u32 s30, s30, s18
    s_add_u32 s31, s31, s20
    s_add_u32 s32, s32, 1
    s_cmp_lt_u32 s32, s18
    s_cbranch_scc1 .Labk_tloop

    // Store dK[b, j, h, lane], dV[b, j, h, lane]
    s_mul_i32 s31, s2, s20
    s_add_u32 s31, s28, s31
    v_add_u32 v4, s31, v0
    v_lshlrev_b32 v5, 2, v4
    v_lshrrev_b32 v6, 30, v4
    v_mov_b32 v7, s13
    v_add_co_u32 v8, vcc, s12, v5
    v_addc_co_u32 v9, vcc, v7, v6, vcc
    global_store_dword v[8:9], v2, off
    v_mov_b32 v7, s15
    v_add_co_u32 v8, vcc, s14, v5
    v_addc_co_u32 v9, vcc, v7, v6, vcc
    global_store_dword v[8:9], v3, off
.Labk_done:
    s_endpgm

// ============================================================================
// 15. k_relu_fwd: rl[i] = max(fp[i], 0). Args: fp(0:8), rl(8:8), N(16:4). WG=256.
// ============================================================================
.p2align 8
k_relu_fwd:
    s_load_dwordx4 s[4:7], s[0:1], 0x0
    s_load_dword s8, s[0:1], 0x10
    v_and_b32 v0, 0x3ff, v0
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s9, s2, 8
    v_add_u32 v1, s9, v0
    v_cmp_lt_u32 vcc, v1, s8
    s_and_saveexec_b64 s[10:11], vcc
    s_cbranch_execz .Lreluf_done
    v_lshlrev_b32 v2, 2, v1
    v_lshrrev_b32 v3, 30, v1
    v_mov_b32 v8, s5
    v_add_co_u32 v4, vcc, s4, v2
    v_addc_co_u32 v5, vcc, v8, v3, vcc
    global_load_dword v9, v[4:5], off
    v_mov_b32 v8, s7
    v_add_co_u32 v6, vcc, s6, v2
    v_addc_co_u32 v7, vcc, v8, v3, vcc
    s_waitcnt vmcnt(0)
    v_max_f32 v9, 0.0, v9
    global_store_dword v[6:7], v9, off
.Lreluf_done:
    s_endpgm

// ============================================================================
// 16. k_relu_bwd: dfp[i] = (fp[i] > 0) ? drl[i] : 0.
//     Args: fp(0:8), drl(8:8), dfp(16:8), N(24:4). WG=256.
// ============================================================================
.p2align 8
k_relu_bwd:
    s_load_dwordx4 s[4:7], s[0:1], 0x0      // fp, drl
    s_load_dwordx2 s[8:9], s[0:1], 0x10     // dfp
    s_load_dword s10, s[0:1], 0x18          // N
    v_and_b32 v0, 0x3ff, v0
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s11, s2, 8
    v_add_u32 v1, s11, v0
    v_cmp_lt_u32 vcc, v1, s10
    s_and_saveexec_b64 s[12:13], vcc
    s_cbranch_execz .Lrelub_done
    v_lshlrev_b32 v2, 2, v1
    v_lshrrev_b32 v3, 30, v1
    v_mov_b32 v10, s5
    v_add_co_u32 v4, vcc, s4, v2
    v_addc_co_u32 v5, vcc, v10, v3, vcc
    global_load_dword v11, v[4:5], off      // fp
    v_mov_b32 v10, s7
    v_add_co_u32 v6, vcc, s6, v2
    v_addc_co_u32 v7, vcc, v10, v3, vcc
    global_load_dword v12, v[6:7], off      // drl
    v_mov_b32 v10, s9
    v_add_co_u32 v8, vcc, s8, v2
    v_addc_co_u32 v9, vcc, v10, v3, vcc
    s_waitcnt vmcnt(0)
    v_cmp_gt_f32 vcc, v11, 0.0
    v_cndmask_b32 v12, 0, v12, vcc
    global_store_dword v[8:9], v12, off
.Lrelub_done:
    s_endpgm

// ============================================================================
// 17. k_ce_fwd_bwd: Fused cross-entropy forward + backward, 1 wave per row r < R.
//     loss[r] = log(sum exp(l - m)) - (l[y[r]] - m);
//     if write_grad != 0: dlogits[r, v] = (prob[v] - (v==y[r])) * inv_R_global.
//     Args (44B): logits(0:8), y_u32(8:8), dlogits(16:8), loss_out(24:8),
//                 V(32:4), R(36:4), inv_R_global_f32(40:4). Grid: (R, 1), WG=64.
// ============================================================================
.p2align 8
k_ce_fwd_bwd:
    s_load_dwordx4 s[4:7], s[0:1], 0x0      // logits, y_u32
    s_load_dwordx4 s[8:11], s[0:1], 0x10    // dlogits, loss_out
    s_load_dwordx2 s[12:13], s[0:1], 0x20   // V, R
    s_load_dword s14, s[0:1], 0x28          // inv_R_global (0.0f -> eval only, skip dlogits)
    v_and_b32 v0, 0x3ff, v0
    s_waitcnt lgkmcnt(0)
    s_cmp_ge_u32 s2, s13
    s_cbranch_scc1 .Lce_done

    // Load target y = y_u32[r] via global_load_dword (L2 coherent!)
    s_lshl_b32 s15, s2, 2
    s_mul_i32 s17, s2, s12                  // row_off = r * V
    v_mov_b32 v4, s15
    v_mov_b32 v5, 0
    v_mov_b32 v6, s7
    v_add_co_u32 v4, vcc, s6, v4
    v_addc_co_u32 v5, vcc, v6, v5, vcc
    global_load_dword v7, v[4:5], off
    s_waitcnt vmcnt(0)
    s_nop 1
    v_readfirstlane_b32 s16, v7

    // Pass 1: row max
    v_mov_b32 v2, 0xff800000
    s_mov_b32 s18, 0
.Lce_p1:
    v_add_u32 v1, s18, v0
    v_cmp_lt_u32 vcc, v1, s12
    s_and_saveexec_b64 s[20:21], vcc
    v_add_u32 v3, s17, v1
    v_lshlrev_b32 v4, 2, v3
    v_lshrrev_b32 v5, 30, v3
    v_mov_b32 v6, s5
    v_add_co_u32 v4, vcc, s4, v4
    v_addc_co_u32 v5, vcc, v6, v5, vcc
    global_load_dword v7, v[4:5], off
    s_waitcnt vmcnt(0)
    v_max_f32 v2, v2, v7
    s_mov_b64 exec, s[20:21]
    s_add_u32 s18, s18, 64
    s_cmp_lt_u32 s18, s12
    s_cbranch_scc1 .Lce_p1

    WAVE_MAX v2, v8, s22, s23, s24, s25, s26    // s22 = max

    // Pass 2: sum exp(l - max)
    s_mov_b32 s27, 0x3fb8aa3b               // log2(e)
    v_mov_b32 v2, 0
    s_mov_b32 s18, 0
.Lce_p2:
    v_add_u32 v1, s18, v0
    v_cmp_lt_u32 vcc, v1, s12
    s_and_saveexec_b64 s[20:21], vcc
    v_add_u32 v3, s17, v1
    v_lshlrev_b32 v4, 2, v3
    v_lshrrev_b32 v5, 30, v3
    v_mov_b32 v6, s5
    v_add_co_u32 v4, vcc, s4, v4
    v_addc_co_u32 v5, vcc, v6, v5, vcc
    global_load_dword v7, v[4:5], off
    s_waitcnt vmcnt(0)
    v_sub_f32 v7, v7, s22
    v_mul_f32 v7, v7, s27
    v_exp_f32 v7, v7
    s_nop 0
    v_add_f32 v2, v2, v7
    s_mov_b64 exec, s[20:21]
    s_add_u32 s18, s18, 64
    s_cmp_lt_u32 s18, s12
    s_cbranch_scc1 .Lce_p2

    WAVE_SUM v2, v8, s28, s23, s24, s25, s26    // s28 = sum_exp

    // Compute loss[r] = log(sum_exp) - (logits[r, y] - max) and inv_sum
    // Load ly = logits[r, y] via global_load_dword (vL1/L2 coherent with k_gemm!)
    s_add_u32 s29, s17, s16
    s_lshl_b32 s30, s29, 2
    s_lshr_b32 s31, s29, 30
    v_mov_b32 v4, s30
    v_mov_b32 v5, s31
    v_mov_b32 v6, s5
    v_add_co_u32 v4, vcc, s4, v4
    v_addc_co_u32 v5, vcc, v6, v5, vcc
    global_load_dword v11, v[4:5], off
    s_waitcnt vmcnt(0)

    v_mov_b32 v9, s28
    v_log_f32 v10, v9                       // log2(sum_exp)
    s_nop 0
    v_mul_f32 v10, 0x3f317218, v10          // * ln(2)
    v_sub_f32 v11, v11, s22                 // ly - max
    v_sub_f32 v10, v10, v11                 // row loss
    v_rcp_f32 v12, v9
    s_nop 0
    v_fma_f32 v13, -v9, v12, 1.0
    v_fma_f32 v12, v12, v13, v12
    s_nop 1
    v_readfirstlane_b32 s35, v12            // inv_sum

    // Lane 0 stores loss_out[r]
    v_cmp_eq_u32 vcc, v0, 0
    s_and_saveexec_b64 s[20:21], vcc
    v_mov_b32 v4, s15
    v_mov_b32 v5, 0
    v_mov_b32 v6, s11
    v_add_co_u32 v4, vcc, s10, v4
    v_addc_co_u32 v5, vcc, v6, v5, vcc
    global_store_dword v[4:5], v10, off
    s_mov_b64 exec, s[20:21]

    // Skip dlogits if inv_R_global == 0 (eval mode)
    s_cmp_eq_u32 s14, 0
    s_cbranch_scc1 .Lce_done

    // Pass 3: dlogits[r, v] = (exp(l-max)*inv_sum - (v==y)) * inv_R_global
    s_mov_b32 s18, 0
.Lce_p3:
    v_add_u32 v1, s18, v0
    v_cmp_lt_u32 vcc, v1, s12
    s_and_saveexec_b64 s[20:21], vcc
    v_add_u32 v3, s17, v1
    v_lshlrev_b32 v4, 2, v3
    v_lshrrev_b32 v5, 30, v3
    v_mov_b32 v6, s5
    v_add_co_u32 v14, vcc, s4, v4
    v_addc_co_u32 v15, vcc, v6, v5, vcc
    global_load_dword v7, v[14:15], off
    v_mov_b32 v6, s9
    v_add_co_u32 v16, vcc, s8, v4
    v_addc_co_u32 v17, vcc, v6, v5, vcc
    s_waitcnt vmcnt(0)
    v_sub_f32 v7, v7, s22
    v_mul_f32 v7, v7, s27
    v_exp_f32 v7, v7
    s_nop 0
    v_mul_f32 v7, v7, s35
    v_cmp_eq_u32 vcc, v1, s16
    v_cndmask_b32 v18, 0, 1.0, vcc
    v_sub_f32 v7, v7, v18
    v_mul_f32 v7, v7, s14
    global_store_dword v[16:17], v7, off
    s_mov_b64 exec, s[20:21]
    s_add_u32 s18, s18, 64
    s_cmp_lt_u32 s18, s12
    s_cbranch_scc1 .Lce_p3
.Lce_done:
    s_endpgm

// ============================================================================
// 18. k_grad_sqnorm: Partial sum of squares per 256-thread block -> out[wg_x].
//     Each block processes stride grid_x * 256 so fixed grid (e.g. 1024 blocks) covers any P!
//     Args: g(0:8), out(8:8), P(16:4), stride_elems(20:4). Grid: (n_blocks, 1), WG=256, LDS=1024 B.
// ============================================================================
.p2align 8
k_grad_sqnorm:
    s_load_dwordx4 s[4:7], s[0:1], 0x0      // g, out
    s_load_dwordx2 s[8:9], s[0:1], 0x10     // P, stride_elems (= n_blocks * 256)
    v_and_b32 v0, 0x3ff, v0
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s10, s2, 8
    v_add_u32 v1, s10, v0                   // i = wg_x * 256 + tid
    v_mov_b32 v2, 0
.Lsq_loop:
    v_cmp_lt_u32 vcc, v1, s8
    s_and_saveexec_b64 s[12:13], vcc
    s_cbranch_execz .Lsq_end_loop
    v_lshlrev_b32 v4, 2, v1
    v_lshrrev_b32 v5, 30, v1
    v_mov_b32 v3, s5
    v_add_co_u32 v4, vcc, s4, v4
    v_addc_co_u32 v5, vcc, v3, v5, vcc
    global_load_dword v6, v[4:5], off
    s_waitcnt vmcnt(0)
    v_fma_f32 v2, v6, v6, v2
    v_add_u32 v1, v1, s9
    s_mov_b64 exec, s[12:13]
    s_branch .Lsq_loop
.Lsq_end_loop:
    s_mov_b64 exec, s[12:13]
    // Wave reduce -> LDS[wave*4] -> wave 0 sums 4 waves
    WAVE_SUM v2, v8, s14, s15, s16, s17, s18
    v_lshrrev_b32 v9, 6, v0                 // wave (0..3)
    v_and_b32 v10, 63, v0
    v_cmp_eq_u32 vcc, v10, 0
    s_and_saveexec_b64 s[12:13], vcc
    v_lshlrev_b32 v11, 2, v9
    v_mov_b32 v12, s14
    ds_write_b32 v11, v12
    s_mov_b64 exec, s[12:13]
    s_waitcnt lgkmcnt(0)
    s_barrier
    v_cmp_eq_u32 vcc, v0, 0
    s_and_saveexec_b64 s[12:13], vcc
    s_cbranch_execz .Lsq_done
    v_mov_b32 v11, 0
    ds_read_b32 v12, v11
    ds_read_b32 v13, v11 offset:4
    ds_read_b32 v14, v11 offset:8
    ds_read_b32 v15, v11 offset:12
    s_waitcnt lgkmcnt(0)
    v_add_f32 v12, v12, v13
    v_add_f32 v14, v14, v15
    v_add_f32 v12, v12, v14
    s_lshl_b32 s19, s2, 2
    v_mov_b32 v4, s19
    v_mov_b32 v5, 0
    v_mov_b32 v3, s7
    v_add_co_u32 v4, vcc, s6, v4
    v_addc_co_u32 v5, vcc, v3, v5, vcc
    global_store_dword v[4:5], v12, off
.Lsq_done:
    s_endpgm

// ============================================================================
// 19. k_adam_step: Fused global-norm clip + Adam update matching adam.om exactly.
//     g_c = g * clip_scale; m = 0.9*m + 0.1*g_c; v = 0.99*v + 0.01*g_c^2;
//     w -= lr_s * (m * inv_bc1) / (sqrt(v * inv_bc2) + 1e-8).
//     Args (52B): w(0:8), g(8:8), m(16:8), v(24:8), P(32:4),
//                 clip_scale(36:4), lr_s(40:4), inv_bc1(44:4), inv_bc2(48:4).
//     Grid: (ceil(P/256), 1), WG=256.
// ============================================================================
.p2align 8
k_adam_step:
    s_load_dwordx4 s[4:7], s[0:1], 0x0      // w, g
    s_load_dwordx4 s[8:11], s[0:1], 0x10    // m, v
    s_load_dwordx4 s[12:15], s[0:1], 0x20   // P, clip, lr_s, inv_bc1
    s_load_dword s16, s[0:1], 0x30          // inv_bc2
    v_and_b32 v0, 0x3ff, v0
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s17, s2, 8
    v_add_u32 v1, s17, v0
    v_cmp_lt_u32 vcc, v1, s12
    s_and_saveexec_b64 s[18:19], vcc
    s_cbranch_execz .Ladam_done

    v_lshlrev_b32 v2, 2, v1
    v_lshrrev_b32 v3, 30, v1

    v_mov_b32 v10, s5
    v_add_co_u32 v4, vcc, s4, v2
    v_addc_co_u32 v5, vcc, v10, v3, vcc
    global_load_dword v12, v[4:5], off      // w

    v_mov_b32 v10, s7
    v_add_co_u32 v6, vcc, s6, v2
    v_addc_co_u32 v7, vcc, v10, v3, vcc
    global_load_dword v13, v[6:7], off      // g

    v_mov_b32 v10, s9
    v_add_co_u32 v8, vcc, s8, v2
    v_addc_co_u32 v9, vcc, v10, v3, vcc
    global_load_dword v14, v[8:9], off      // m

    v_mov_b32 v10, s11
    v_add_co_u32 v16, vcc, s10, v2
    v_addc_co_u32 v17, vcc, v10, v3, vcc
    global_load_dword v15, v[16:17], off    // v

    s_mov_b32 s20, 0x3f666666               // 0.9f
    s_mov_b32 s21, 0x3dcccccd               // 0.1f
    s_mov_b32 s22, 0x3f7d70a4               // 0.99f
    s_mov_b32 s23, 0x3c23d70a               // 0.01f
    s_mov_b32 s24, 0x322bcc77               // 1e-8f

    s_waitcnt vmcnt(0)
    v_mul_f32 v13, v13, s13                 // g_c = g * clip_scale
    v_mul_f32 v14, v14, s20
    v_fma_f32 v14, v13, s21, v14            // m_new
    v_mul_f32 v18, v13, v13                 // g_c^2
    v_mul_f32 v15, v15, s22
    v_fma_f32 v15, v18, s23, v15            // v_new

    global_store_dword v[8:9], v14, off
    global_store_dword v[16:17], v15, off

    v_mul_f32 v19, v14, s15                 // m_hat = m * inv_bc1
    v_mul_f32 v20, v15, s16                 // v_hat = v * inv_bc2
    v_sqrt_f32 v20, v20
    s_nop 0
    v_add_f32 v20, v20, s24                 // denom = sqrt(v_hat) + 1e-8
    v_rcp_f32 v21, v20
    s_nop 0
    v_fma_f32 v22, -v20, v21, 1.0
    v_fma_f32 v21, v21, v22, v21            // 1 / denom (full f32 precision)
    v_mul_f32 v19, v19, v21
    v_fma_f32 v12, -v19, s14, v12           // w -= lr_s * m_hat / denom
    global_store_dword v[4:5], v12, off
.Ladam_done:
    s_endpgm

// ============================================================================
// 20. k_allreduce_rs: Multi-GPU DDP Reduce-Scatter (XGMI P2P / Shared Ring / Loopback).
//     Reads g_ptr[0..W-1][off + i] in fixed ascending rank order 0..W-1 (bit-deterministic!),
//     vectorized 4 floats/thread (dwordx4 fast path when aligned & in-bounds; scalar tail).
//     Args (32B): ptrs_u64_arr(0:8), dst(8:8), off_elems(16:4), count(20:4), world_size(24:4).
//     Grid: (ceil(count/1024), 1), WG=256.
// ============================================================================
.p2align 8
k_allreduce_rs:
    s_load_dwordx4 s[4:7], s[0:1], 0x0      // ptrs_table, dst
    s_load_dwordx2 s[8:9], s[0:1], 0x10     // off_elems, count
    s_load_dword s10, s[0:1], 0x18          // world_size (1..8)
    v_and_b32 v0, 0x3ff, v0
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s11, s2, 10                  // wg_x * 1024
    v_lshlrev_b32 v1, 2, v0
    v_add_u32 v1, s11, v1                   // i0 = wg_x*1024 + tid*4
    v_cmp_lt_u32 vcc, v1, s9
    s_and_saveexec_b64 s[12:13], vcc
    s_cbranch_execz .Larrs_done

    v_add_u32 v14, 4, v1
    v_cmp_le_u32 vcc, v14, s9               // full 4-float vector?
    s_and_b64 s[20:21], exec, vcc
    s_cmp_eq_u64 s[20:21], exec
    s_cbranch_scc0 .Larrs_tail

    // Fast path: full 4-float vector (global_load_dwordx4, sc0 coherent, L2 coalesced!)
    v_add_u32 v2, s8, v1
    v_lshlrev_b32 v3, 2, v2
    v_lshrrev_b32 v4, 30, v2
    v_mov_b32 v16, 0
    v_mov_b32 v17, 0
    v_mov_b32 v18, 0
    v_mov_b32 v19, 0
    s_mov_b32 s14, 0
.Larrs_vloop:
    s_lshl_b32 s15, s14, 3
    v_mov_b32 v8, s15
    v_mov_b32 v9, 0
    v_mov_b32 v5, s5
    v_add_co_u32 v8, vcc, s4, v8
    v_addc_co_u32 v9, vcc, v5, v9, vcc
    global_load_dwordx2 v[10:11], v[8:9], off
    s_waitcnt vmcnt(0)
    v_add_co_u32 v8, vcc, v10, v3
    v_addc_co_u32 v9, vcc, v11, v4, vcc
    global_load_dwordx4 v[20:23], v[8:9], off sc0
    s_waitcnt vmcnt(0)
    v_add_f32 v16, v16, v20
    v_add_f32 v17, v17, v21
    v_add_f32 v18, v18, v22
    v_add_f32 v19, v19, v23
    s_add_u32 s14, s14, 1
    s_cmp_lt_u32 s14, s10
    s_cbranch_scc1 .Larrs_vloop

    v_mov_b32 v5, s7
    v_add_co_u32 v8, vcc, s6, v3
    v_addc_co_u32 v9, vcc, v5, v4, vcc
    global_store_dwordx4 v[8:9], v[16:19], off sc0
    s_branch .Larrs_done

.Larrs_tail:
    // Scalar tail for final <4 elements
    s_mov_b32 s18, 0
.Larrs_t4:
    v_add_u32 v15, s18, v1
    v_cmp_lt_u32 vcc, v15, s9
    s_and_saveexec_b64 s[22:23], vcc
    s_cbranch_execz .Larrs_t4_next
    v_add_u32 v2, s8, v15
    v_lshlrev_b32 v3, 2, v2
    v_lshrrev_b32 v4, 30, v2
    v_mov_b32 v6, 0
    s_mov_b32 s14, 0
.Larrs_tloop:
    s_lshl_b32 s15, s14, 3
    v_mov_b32 v8, s15
    v_mov_b32 v9, 0
    v_mov_b32 v5, s5
    v_add_co_u32 v8, vcc, s4, v8
    v_addc_co_u32 v9, vcc, v5, v9, vcc
    global_load_dwordx2 v[10:11], v[8:9], off
    s_waitcnt vmcnt(0)
    v_add_co_u32 v8, vcc, v10, v3
    v_addc_co_u32 v9, vcc, v11, v4, vcc
    global_load_dword v7, v[8:9], off sc0
    s_waitcnt vmcnt(0)
    v_add_f32 v6, v6, v7
    s_add_u32 s14, s14, 1
    s_cmp_lt_u32 s14, s10
    s_cbranch_scc1 .Larrs_tloop
    v_mov_b32 v5, s7
    v_add_co_u32 v8, vcc, s6, v3
    v_addc_co_u32 v9, vcc, v5, v4, vcc
    global_store_dword v[8:9], v6, off sc0
.Larrs_t4_next:
    s_mov_b64 exec, s[22:23]
    s_add_u32 s18, s18, 1
    s_cmp_lt_u32 s18, 4
    s_cbranch_scc1 .Larrs_t4
.Larrs_done:
    s_endpgm

// ============================================================================
// 21. k_allreduce_ag: Multi-GPU DDP All-Gather shard copy (XGMI P2P / Shared Ring).
//     Vectorized 4 floats/thread (dwordx4 fast path + scalar tail), sc0 coherent!
//     Args (24B): src(0:8), dst(8:8), off_elems(16:4), count(20:4). Grid: (ceil(count/1024), 1), WG=256.
// ============================================================================
.p2align 8
k_allreduce_ag:
    s_load_dwordx4 s[4:7], s[0:1], 0x0      // src, dst
    s_load_dwordx2 s[8:9], s[0:1], 0x10     // off_elems, count
    v_and_b32 v0, 0x3ff, v0
    s_waitcnt lgkmcnt(0)
    s_lshl_b32 s10, s2, 10                  // wg_x * 1024
    v_lshlrev_b32 v1, 2, v0
    v_add_u32 v1, s10, v1
    v_cmp_lt_u32 vcc, v1, s9
    s_and_saveexec_b64 s[12:13], vcc
    s_cbranch_execz .Larag_done

    v_add_u32 v14, 4, v1
    v_cmp_le_u32 vcc, v14, s9
    s_and_b64 s[16:17], exec, vcc
    s_cmp_eq_u64 s[16:17], exec
    s_cbranch_scc0 .Larag_tail

    v_add_u32 v2, s8, v1
    v_lshlrev_b32 v3, 2, v2
    v_lshrrev_b32 v4, 30, v2
    v_mov_b32 v5, s5
    v_add_co_u32 v6, vcc, s4, v3
    v_addc_co_u32 v7, vcc, v5, v4, vcc
    global_load_dwordx4 v[10:13], v[6:7], off sc0
    v_mov_b32 v5, s7
    v_add_co_u32 v8, vcc, s6, v3
    v_addc_co_u32 v9, vcc, v5, v4, vcc
    s_waitcnt vmcnt(0)
    global_store_dwordx4 v[8:9], v[10:13], off sc0
    s_branch .Larag_done

.Larag_tail:
    s_mov_b32 s18, 0
.Larag_t4:
    v_add_u32 v15, s18, v1
    v_cmp_lt_u32 vcc, v15, s9
    s_and_saveexec_b64 s[16:17], vcc
    s_cbranch_execz .Larag_t4_next
    v_add_u32 v2, s8, v15
    v_lshlrev_b32 v3, 2, v2
    v_lshrrev_b32 v4, 30, v2
    v_mov_b32 v5, s5
    v_add_co_u32 v6, vcc, s4, v3
    v_addc_co_u32 v7, vcc, v5, v4, vcc
    global_load_dword v10, v[6:7], off sc0
    v_mov_b32 v5, s7
    v_add_co_u32 v8, vcc, s6, v3
    v_addc_co_u32 v9, vcc, v5, v4, vcc
    s_waitcnt vmcnt(0)
    global_store_dword v[8:9], v10, off sc0
.Larag_t4_next:
    s_mov_b64 exec, s[16:17]
    s_add_u32 s18, s18, 1
    s_cmp_lt_u32 s18, 4
    s_cbranch_scc1 .Larag_t4
.Larag_done:
    s_endpgm
