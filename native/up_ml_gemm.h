/*
 * up.ml High-Throughput Cache-Blocked AVX-512 (12x32 / 8x32) & AVX2 (6x16) GEMM Kernels
 *
 * Features:
 * - Vectorized row-major A conversion with L1D set-conflict-free stride padding
 * - Zero-copy direct double->L1 bp_panel packing (eliminates pb scratch traffic)
 * - Fused register-level bias + activation epilogue (eliminates pc scratch traffic for k <= 128)
 * - Zero-transpose A^T @ B (TN) kernel for Linear weight-gradient backward pass
 * - SIMD 8x8-transposed A @ B^T (NT) kernel for Linear input-gradient backward pass
 */
#ifndef UP_ML_GEMM_H
#define UP_ML_GEMM_H

#include "up_ml_simd.h"

/* ---- Exact FP64 GEMM for small matrices (preserves finite-difference gradCheck) ---- */
static void upml_dgemm_small(int32_t m, int32_t n, int32_t k, int32_t transA, int32_t transB,
                             double alpha, double beta, const double *A, const double *B, double *C) {
    if (beta == 0.0) {
        memset(C, 0, (size_t)m * (size_t)n * sizeof(double));
    } else if (beta != 1.0) {
        int64_t mn = (int64_t)m * (int64_t)n;
        for (int64_t i = 0; i < mn; ++i) C[i] *= beta;
    }
    if (!transA && !transB) {
        for (int32_t i = 0; i < m; ++i) {
            double *cr = C + (size_t)i * n;
            const double *ar = A + (size_t)i * k;
            for (int32_t p = 0; p < k; ++p) {
                double av = alpha * ar[p];
                const double *bp = B + (size_t)p * n;
                for (int32_t j = 0; j < n; ++j) cr[j] += av * bp[j];
            }
        }
    } else if (!transA && transB) {
        for (int32_t i = 0; i < m; ++i) {
            double *cr = C + (size_t)i * n;
            const double *ar = A + (size_t)i * k;
            for (int32_t j = 0; j < n; ++j) {
                const double *bj = B + (size_t)j * k;
                double acc = 0.0;
                for (int32_t p = 0; p < k; ++p) acc += ar[p] * bj[p];
                cr[j] += alpha * acc;
            }
        }
    } else if (transA && !transB) {
        for (int32_t p = 0; p < k; ++p) {
            const double *ap = A + (size_t)p * m;
            const double *bp = B + (size_t)p * n;
            for (int32_t i = 0; i < m; ++i) {
                double av = alpha * ap[i];
                double *cr = C + (size_t)i * n;
                for (int32_t j = 0; j < n; ++j) cr[j] += av * bp[j];
            }
        }
    } else {
        for (int32_t i = 0; i < m; ++i) {
            double *cr = C + (size_t)i * n;
            for (int32_t j = 0; j < n; ++j) {
                double acc = 0.0;
                for (int32_t p = 0; p < k; ++p) acc += A[(size_t)p * m + i] * B[(size_t)j * k + p];
                cr[j] += alpha * acc;
            }
        }
    }
}

/* ---- Direct-pack NN GEMM + fused register epilogue (C = act(A @ B + bias) or C += A @ B) ---- */
static void upml_gemm_nn_fused_f64(int32_t m, int32_t n, int32_t k,
                                   const double *A, const double *B,
                                   const double *bias, int32_t has_bias,
                                   int32_t act_tag, int32_t add_to_dst, double *C) {
#if defined(__AVX512F__)
    const int32_t KC = 128;
    const int32_t NC = 128;
    const int single_k = (k <= KC);
    /* Pad row stride by 16 floats when k is a multiple of 64 to avoid 4 KB L1D set conflicts */
    int32_t lda = (single_k ? k : KC);
    if ((lda & 63) == 0) lda += 16;
    __attribute__((aligned(64))) float pa_stack[4096];
    size_t pa_need = (size_t)m * (size_t)lda + 64u;
    float *pa = (pa_need <= 4096u) ? pa_stack : upml_ensure_buf(&g_tls_a, &g_tls_a_cap, pa_need);
    float *pc_buf = single_k ? NULL : upml_ensure_buf(&g_tls_c, &g_tls_c_cap, (size_t)m * (size_t)n);
    __attribute__((aligned(64))) float bp_panel[128 * 32];

    for (int32_t pc = 0; pc < k; pc += KC) {
        int32_t kc = (pc + KC <= k) ? KC : (k - pc);
        int first_k = (pc == 0);
        int last_k = (pc + kc >= k);

        /* 100% vectorized f64 -> f32 conversion of A[0..m, pc..pc+kc] with conflict-free stride lda */
        for (int32_t r = 0; r < m; ++r) {
            upml_cvt_f64_to_f32_rowmajor(A + (size_t)r * (size_t)k + pc, pa + (size_t)r * (size_t)lda, kc);
        }

        for (int32_t jc = 0; jc < n; jc += NC) {
            int32_t j_end = (jc + NC <= n) ? (jc + NC) : n;
            int32_t j = jc;
            for (; j + 32 <= j_end; j += 32) {
                for (int32_t p = 0; p < kc; ++p) {
                    const double *bs = B + (size_t)(pc + p) * (size_t)n + j;
                    float *bd = bp_panel + (size_t)p * 32;
                    _mm256_store_ps(bd +  0, _mm512_cvtpd_ps(_mm512_loadu_pd(bs +  0)));
                    _mm256_store_ps(bd +  8, _mm512_cvtpd_ps(_mm512_loadu_pd(bs +  8)));
                    _mm256_store_ps(bd + 16, _mm512_cvtpd_ps(_mm512_loadu_pd(bs + 16)));
                    _mm256_store_ps(bd + 24, _mm512_cvtpd_ps(_mm512_loadu_pd(bs + 24)));
                }
                int32_t i = 0;
                /* 12x32 AVX-512 microkernel (24 ZMM accumulators, 12 FMAs/B-load, zero spills) */
                if (m >= 24) {
                    for (; i + 12 <= m; i += 12) {
                        const float *a0  = pa + (size_t)(i +  0) * lda;
                        const float *a1  = pa + (size_t)(i +  1) * lda;
                        const float *a2  = pa + (size_t)(i +  2) * lda;
                        const float *a3  = pa + (size_t)(i +  3) * lda;
                        const float *a4  = pa + (size_t)(i +  4) * lda;
                        const float *a5  = pa + (size_t)(i +  5) * lda;
                        const float *a6  = pa + (size_t)(i +  6) * lda;
                        const float *a7  = pa + (size_t)(i +  7) * lda;
                        const float *a8  = pa + (size_t)(i +  8) * lda;
                        const float *a9  = pa + (size_t)(i +  9) * lda;
                        const float *a10 = pa + (size_t)(i + 10) * lda;
                        const float *a11 = pa + (size_t)(i + 11) * lda;
                        __m512 c00, c01, c10, c11, c20, c21, c30, c31;
                        __m512 c40, c41, c50, c51, c60, c61, c70, c71;
                        __m512 c80, c81, c90, c91, ca0, ca1, cb0, cb1;
                        if (first_k) {
                            c00 = c01 = c10 = c11 = _mm512_setzero_ps();
                            c20 = c21 = c30 = c31 = _mm512_setzero_ps();
                            c40 = c41 = c50 = c51 = _mm512_setzero_ps();
                            c60 = c61 = c70 = c71 = _mm512_setzero_ps();
                            c80 = c81 = c90 = c91 = _mm512_setzero_ps();
                            ca0 = ca1 = cb0 = cb1 = _mm512_setzero_ps();
                        } else {
                            c00 = _mm512_loadu_ps(pc_buf + (size_t)(i +  0) * n + j); c01 = _mm512_loadu_ps(pc_buf + (size_t)(i +  0) * n + j + 16);
                            c10 = _mm512_loadu_ps(pc_buf + (size_t)(i +  1) * n + j); c11 = _mm512_loadu_ps(pc_buf + (size_t)(i +  1) * n + j + 16);
                            c20 = _mm512_loadu_ps(pc_buf + (size_t)(i +  2) * n + j); c21 = _mm512_loadu_ps(pc_buf + (size_t)(i +  2) * n + j + 16);
                            c30 = _mm512_loadu_ps(pc_buf + (size_t)(i +  3) * n + j); c31 = _mm512_loadu_ps(pc_buf + (size_t)(i +  3) * n + j + 16);
                            c40 = _mm512_loadu_ps(pc_buf + (size_t)(i +  4) * n + j); c41 = _mm512_loadu_ps(pc_buf + (size_t)(i +  4) * n + j + 16);
                            c50 = _mm512_loadu_ps(pc_buf + (size_t)(i +  5) * n + j); c51 = _mm512_loadu_ps(pc_buf + (size_t)(i +  5) * n + j + 16);
                            c60 = _mm512_loadu_ps(pc_buf + (size_t)(i +  6) * n + j); c61 = _mm512_loadu_ps(pc_buf + (size_t)(i +  6) * n + j + 16);
                            c70 = _mm512_loadu_ps(pc_buf + (size_t)(i +  7) * n + j); c71 = _mm512_loadu_ps(pc_buf + (size_t)(i +  7) * n + j + 16);
                            c80 = _mm512_loadu_ps(pc_buf + (size_t)(i +  8) * n + j); c81 = _mm512_loadu_ps(pc_buf + (size_t)(i +  8) * n + j + 16);
                            c90 = _mm512_loadu_ps(pc_buf + (size_t)(i +  9) * n + j); c91 = _mm512_loadu_ps(pc_buf + (size_t)(i +  9) * n + j + 16);
                            ca0 = _mm512_loadu_ps(pc_buf + (size_t)(i + 10) * n + j); ca1 = _mm512_loadu_ps(pc_buf + (size_t)(i + 10) * n + j + 16);
                            cb0 = _mm512_loadu_ps(pc_buf + (size_t)(i + 11) * n + j); cb1 = _mm512_loadu_ps(pc_buf + (size_t)(i + 11) * n + j + 16);
                        }
                        const float *bp = bp_panel;
                        for (int32_t p = 0; p < kc; ++p, bp += 32) {
                            __m512 b0 = _mm512_load_ps(bp);
                            __m512 b1 = _mm512_load_ps(bp + 16);
                            __m512 va;
                            va = _mm512_set1_ps(a0[p]);  c00 = _mm512_fmadd_ps(va, b0, c00); c01 = _mm512_fmadd_ps(va, b1, c01);
                            va = _mm512_set1_ps(a1[p]);  c10 = _mm512_fmadd_ps(va, b0, c10); c11 = _mm512_fmadd_ps(va, b1, c11);
                            va = _mm512_set1_ps(a2[p]);  c20 = _mm512_fmadd_ps(va, b0, c20); c21 = _mm512_fmadd_ps(va, b1, c21);
                            va = _mm512_set1_ps(a3[p]);  c30 = _mm512_fmadd_ps(va, b0, c30); c31 = _mm512_fmadd_ps(va, b1, c31);
                            va = _mm512_set1_ps(a4[p]);  c40 = _mm512_fmadd_ps(va, b0, c40); c41 = _mm512_fmadd_ps(va, b1, c41);
                            va = _mm512_set1_ps(a5[p]);  c50 = _mm512_fmadd_ps(va, b0, c50); c51 = _mm512_fmadd_ps(va, b1, c51);
                            va = _mm512_set1_ps(a6[p]);  c60 = _mm512_fmadd_ps(va, b0, c60); c61 = _mm512_fmadd_ps(va, b1, c61);
                            va = _mm512_set1_ps(a7[p]);  c70 = _mm512_fmadd_ps(va, b0, c70); c71 = _mm512_fmadd_ps(va, b1, c71);
                            va = _mm512_set1_ps(a8[p]);  c80 = _mm512_fmadd_ps(va, b0, c80); c81 = _mm512_fmadd_ps(va, b1, c81);
                            va = _mm512_set1_ps(a9[p]);  c90 = _mm512_fmadd_ps(va, b0, c90); c91 = _mm512_fmadd_ps(va, b1, c91);
                            va = _mm512_set1_ps(a10[p]); ca0 = _mm512_fmadd_ps(va, b0, ca0); ca1 = _mm512_fmadd_ps(va, b1, ca1);
                            va = _mm512_set1_ps(a11[p]); cb0 = _mm512_fmadd_ps(va, b0, cb0); cb1 = _mm512_fmadd_ps(va, b1, cb1);
                        }
                        if (last_k) {
                            const double *bj0 = has_bias ? (bias + j) : NULL;
                            const double *bj1 = has_bias ? (bias + j + 16) : NULL;
                            upml_epilogue_store16_avx512(C + (size_t)(i +  0) * n + j, c00, bj0, has_bias, act_tag, add_to_dst);
                            upml_epilogue_store16_avx512(C + (size_t)(i +  0) * n + j + 16, c01, bj1, has_bias, act_tag, add_to_dst);
                            upml_epilogue_store16_avx512(C + (size_t)(i +  1) * n + j, c10, bj0, has_bias, act_tag, add_to_dst);
                            upml_epilogue_store16_avx512(C + (size_t)(i +  1) * n + j + 16, c11, bj1, has_bias, act_tag, add_to_dst);
                            upml_epilogue_store16_avx512(C + (size_t)(i +  2) * n + j, c20, bj0, has_bias, act_tag, add_to_dst);
                            upml_epilogue_store16_avx512(C + (size_t)(i +  2) * n + j + 16, c21, bj1, has_bias, act_tag, add_to_dst);
                            upml_epilogue_store16_avx512(C + (size_t)(i +  3) * n + j, c30, bj0, has_bias, act_tag, add_to_dst);
                            upml_epilogue_store16_avx512(C + (size_t)(i +  3) * n + j + 16, c31, bj1, has_bias, act_tag, add_to_dst);
                            upml_epilogue_store16_avx512(C + (size_t)(i +  4) * n + j, c40, bj0, has_bias, act_tag, add_to_dst);
                            upml_epilogue_store16_avx512(C + (size_t)(i +  4) * n + j + 16, c41, bj1, has_bias, act_tag, add_to_dst);
                            upml_epilogue_store16_avx512(C + (size_t)(i +  5) * n + j, c50, bj0, has_bias, act_tag, add_to_dst);
                            upml_epilogue_store16_avx512(C + (size_t)(i +  5) * n + j + 16, c51, bj1, has_bias, act_tag, add_to_dst);
                            upml_epilogue_store16_avx512(C + (size_t)(i +  6) * n + j, c60, bj0, has_bias, act_tag, add_to_dst);
                            upml_epilogue_store16_avx512(C + (size_t)(i +  6) * n + j + 16, c61, bj1, has_bias, act_tag, add_to_dst);
                            upml_epilogue_store16_avx512(C + (size_t)(i +  7) * n + j, c70, bj0, has_bias, act_tag, add_to_dst);
                            upml_epilogue_store16_avx512(C + (size_t)(i +  7) * n + j + 16, c71, bj1, has_bias, act_tag, add_to_dst);
                            upml_epilogue_store16_avx512(C + (size_t)(i +  8) * n + j, c80, bj0, has_bias, act_tag, add_to_dst);
                            upml_epilogue_store16_avx512(C + (size_t)(i +  8) * n + j + 16, c81, bj1, has_bias, act_tag, add_to_dst);
                            upml_epilogue_store16_avx512(C + (size_t)(i +  9) * n + j, c90, bj0, has_bias, act_tag, add_to_dst);
                            upml_epilogue_store16_avx512(C + (size_t)(i +  9) * n + j + 16, c91, bj1, has_bias, act_tag, add_to_dst);
                            upml_epilogue_store16_avx512(C + (size_t)(i + 10) * n + j, ca0, bj0, has_bias, act_tag, add_to_dst);
                            upml_epilogue_store16_avx512(C + (size_t)(i + 10) * n + j + 16, ca1, bj1, has_bias, act_tag, add_to_dst);
                            upml_epilogue_store16_avx512(C + (size_t)(i + 11) * n + j, cb0, bj0, has_bias, act_tag, add_to_dst);
                            upml_epilogue_store16_avx512(C + (size_t)(i + 11) * n + j + 16, cb1, bj1, has_bias, act_tag, add_to_dst);
                        } else {
                            _mm512_storeu_ps(pc_buf + (size_t)(i +  0) * n + j, c00); _mm512_storeu_ps(pc_buf + (size_t)(i +  0) * n + j + 16, c01);
                            _mm512_storeu_ps(pc_buf + (size_t)(i +  1) * n + j, c10); _mm512_storeu_ps(pc_buf + (size_t)(i +  1) * n + j + 16, c11);
                            _mm512_storeu_ps(pc_buf + (size_t)(i +  2) * n + j, c20); _mm512_storeu_ps(pc_buf + (size_t)(i +  2) * n + j + 16, c21);
                            _mm512_storeu_ps(pc_buf + (size_t)(i +  3) * n + j, c30); _mm512_storeu_ps(pc_buf + (size_t)(i +  3) * n + j + 16, c31);
                            _mm512_storeu_ps(pc_buf + (size_t)(i +  4) * n + j, c40); _mm512_storeu_ps(pc_buf + (size_t)(i +  4) * n + j + 16, c41);
                            _mm512_storeu_ps(pc_buf + (size_t)(i +  5) * n + j, c50); _mm512_storeu_ps(pc_buf + (size_t)(i +  5) * n + j + 16, c51);
                            _mm512_storeu_ps(pc_buf + (size_t)(i +  6) * n + j, c60); _mm512_storeu_ps(pc_buf + (size_t)(i +  6) * n + j + 16, c61);
                            _mm512_storeu_ps(pc_buf + (size_t)(i +  7) * n + j, c70); _mm512_storeu_ps(pc_buf + (size_t)(i +  7) * n + j + 16, c71);
                            _mm512_storeu_ps(pc_buf + (size_t)(i +  8) * n + j, c80); _mm512_storeu_ps(pc_buf + (size_t)(i +  8) * n + j + 16, c81);
                            _mm512_storeu_ps(pc_buf + (size_t)(i +  9) * n + j, c90); _mm512_storeu_ps(pc_buf + (size_t)(i +  9) * n + j + 16, c91);
                            _mm512_storeu_ps(pc_buf + (size_t)(i + 10) * n + j, ca0); _mm512_storeu_ps(pc_buf + (size_t)(i + 10) * n + j + 16, ca1);
                            _mm512_storeu_ps(pc_buf + (size_t)(i + 11) * n + j, cb0); _mm512_storeu_ps(pc_buf + (size_t)(i + 11) * n + j + 16, cb1);
                        }
                    }
                }
                for (; i + 8 <= m; i += 8) {
                    const float *a0 = pa + (size_t)(i + 0) * lda;
                    const float *a1 = pa + (size_t)(i + 1) * lda;
                    const float *a2 = pa + (size_t)(i + 2) * lda;
                    const float *a3 = pa + (size_t)(i + 3) * lda;
                    const float *a4 = pa + (size_t)(i + 4) * lda;
                    const float *a5 = pa + (size_t)(i + 5) * lda;
                    const float *a6 = pa + (size_t)(i + 6) * lda;
                    const float *a7 = pa + (size_t)(i + 7) * lda;
                    __m512 c00, c01, c10, c11, c20, c21, c30, c31;
                    __m512 c40, c41, c50, c51, c60, c61, c70, c71;
                    if (first_k) {
                        c00 = c01 = c10 = c11 = _mm512_setzero_ps();
                        c20 = c21 = c30 = c31 = _mm512_setzero_ps();
                        c40 = c41 = c50 = c51 = _mm512_setzero_ps();
                        c60 = c61 = c70 = c71 = _mm512_setzero_ps();
                    } else {
                        c00 = _mm512_loadu_ps(pc_buf + (size_t)(i + 0) * n + j); c01 = _mm512_loadu_ps(pc_buf + (size_t)(i + 0) * n + j + 16);
                        c10 = _mm512_loadu_ps(pc_buf + (size_t)(i + 1) * n + j); c11 = _mm512_loadu_ps(pc_buf + (size_t)(i + 1) * n + j + 16);
                        c20 = _mm512_loadu_ps(pc_buf + (size_t)(i + 2) * n + j); c21 = _mm512_loadu_ps(pc_buf + (size_t)(i + 2) * n + j + 16);
                        c30 = _mm512_loadu_ps(pc_buf + (size_t)(i + 3) * n + j); c31 = _mm512_loadu_ps(pc_buf + (size_t)(i + 3) * n + j + 16);
                        c40 = _mm512_loadu_ps(pc_buf + (size_t)(i + 4) * n + j); c41 = _mm512_loadu_ps(pc_buf + (size_t)(i + 4) * n + j + 16);
                        c50 = _mm512_loadu_ps(pc_buf + (size_t)(i + 5) * n + j); c51 = _mm512_loadu_ps(pc_buf + (size_t)(i + 5) * n + j + 16);
                        c60 = _mm512_loadu_ps(pc_buf + (size_t)(i + 6) * n + j); c61 = _mm512_loadu_ps(pc_buf + (size_t)(i + 6) * n + j + 16);
                        c70 = _mm512_loadu_ps(pc_buf + (size_t)(i + 7) * n + j); c71 = _mm512_loadu_ps(pc_buf + (size_t)(i + 7) * n + j + 16);
                    }
                    const float *bp = bp_panel;
                    for (int32_t p = 0; p < kc; ++p, bp += 32) {
                        __m512 b0 = _mm512_load_ps(bp);
                        __m512 b1 = _mm512_load_ps(bp + 16);
                        __m512 va;
                        va = _mm512_set1_ps(a0[p]); c00 = _mm512_fmadd_ps(va, b0, c00); c01 = _mm512_fmadd_ps(va, b1, c01);
                        va = _mm512_set1_ps(a1[p]); c10 = _mm512_fmadd_ps(va, b0, c10); c11 = _mm512_fmadd_ps(va, b1, c11);
                        va = _mm512_set1_ps(a2[p]); c20 = _mm512_fmadd_ps(va, b0, c20); c21 = _mm512_fmadd_ps(va, b1, c21);
                        va = _mm512_set1_ps(a3[p]); c30 = _mm512_fmadd_ps(va, b0, c30); c31 = _mm512_fmadd_ps(va, b1, c31);
                        va = _mm512_set1_ps(a4[p]); c40 = _mm512_fmadd_ps(va, b0, c40); c41 = _mm512_fmadd_ps(va, b1, c41);
                        va = _mm512_set1_ps(a5[p]); c50 = _mm512_fmadd_ps(va, b0, c50); c51 = _mm512_fmadd_ps(va, b1, c51);
                        va = _mm512_set1_ps(a6[p]); c60 = _mm512_fmadd_ps(va, b0, c60); c61 = _mm512_fmadd_ps(va, b1, c61);
                        va = _mm512_set1_ps(a7[p]); c70 = _mm512_fmadd_ps(va, b0, c70); c71 = _mm512_fmadd_ps(va, b1, c71);
                    }
                    if (last_k) {
                        const double *bj0 = has_bias ? (bias + j) : NULL;
                        const double *bj1 = has_bias ? (bias + j + 16) : NULL;
                        upml_epilogue_store16_avx512(C + (size_t)(i + 0) * n + j, c00, bj0, has_bias, act_tag, add_to_dst);
                        upml_epilogue_store16_avx512(C + (size_t)(i + 0) * n + j + 16, c01, bj1, has_bias, act_tag, add_to_dst);
                        upml_epilogue_store16_avx512(C + (size_t)(i + 1) * n + j, c10, bj0, has_bias, act_tag, add_to_dst);
                        upml_epilogue_store16_avx512(C + (size_t)(i + 1) * n + j + 16, c11, bj1, has_bias, act_tag, add_to_dst);
                        upml_epilogue_store16_avx512(C + (size_t)(i + 2) * n + j, c20, bj0, has_bias, act_tag, add_to_dst);
                        upml_epilogue_store16_avx512(C + (size_t)(i + 2) * n + j + 16, c21, bj1, has_bias, act_tag, add_to_dst);
                        upml_epilogue_store16_avx512(C + (size_t)(i + 3) * n + j, c30, bj0, has_bias, act_tag, add_to_dst);
                        upml_epilogue_store16_avx512(C + (size_t)(i + 3) * n + j + 16, c31, bj1, has_bias, act_tag, add_to_dst);
                        upml_epilogue_store16_avx512(C + (size_t)(i + 4) * n + j, c40, bj0, has_bias, act_tag, add_to_dst);
                        upml_epilogue_store16_avx512(C + (size_t)(i + 4) * n + j + 16, c41, bj1, has_bias, act_tag, add_to_dst);
                        upml_epilogue_store16_avx512(C + (size_t)(i + 5) * n + j, c50, bj0, has_bias, act_tag, add_to_dst);
                        upml_epilogue_store16_avx512(C + (size_t)(i + 5) * n + j + 16, c51, bj1, has_bias, act_tag, add_to_dst);
                        upml_epilogue_store16_avx512(C + (size_t)(i + 6) * n + j, c60, bj0, has_bias, act_tag, add_to_dst);
                        upml_epilogue_store16_avx512(C + (size_t)(i + 6) * n + j + 16, c61, bj1, has_bias, act_tag, add_to_dst);
                        upml_epilogue_store16_avx512(C + (size_t)(i + 7) * n + j, c70, bj0, has_bias, act_tag, add_to_dst);
                        upml_epilogue_store16_avx512(C + (size_t)(i + 7) * n + j + 16, c71, bj1, has_bias, act_tag, add_to_dst);
                    } else {
                        _mm512_storeu_ps(pc_buf + (size_t)(i + 0) * n + j, c00); _mm512_storeu_ps(pc_buf + (size_t)(i + 0) * n + j + 16, c01);
                        _mm512_storeu_ps(pc_buf + (size_t)(i + 1) * n + j, c10); _mm512_storeu_ps(pc_buf + (size_t)(i + 1) * n + j + 16, c11);
                        _mm512_storeu_ps(pc_buf + (size_t)(i + 2) * n + j, c20); _mm512_storeu_ps(pc_buf + (size_t)(i + 2) * n + j + 16, c21);
                        _mm512_storeu_ps(pc_buf + (size_t)(i + 3) * n + j, c30); _mm512_storeu_ps(pc_buf + (size_t)(i + 3) * n + j + 16, c31);
                        _mm512_storeu_ps(pc_buf + (size_t)(i + 4) * n + j, c40); _mm512_storeu_ps(pc_buf + (size_t)(i + 4) * n + j + 16, c41);
                        _mm512_storeu_ps(pc_buf + (size_t)(i + 5) * n + j, c50); _mm512_storeu_ps(pc_buf + (size_t)(i + 5) * n + j + 16, c51);
                        _mm512_storeu_ps(pc_buf + (size_t)(i + 6) * n + j, c60); _mm512_storeu_ps(pc_buf + (size_t)(i + 6) * n + j + 16, c61);
                        _mm512_storeu_ps(pc_buf + (size_t)(i + 7) * n + j, c70); _mm512_storeu_ps(pc_buf + (size_t)(i + 7) * n + j + 16, c71);
                    }
                }
                for (; i < m; ++i) {
                    const float *ar = pa + (size_t)i * lda;
                    __m512 c0 = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(pc_buf + (size_t)i * n + j);
                    __m512 c1 = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(pc_buf + (size_t)i * n + j + 16);
                    const float *bp = bp_panel;
                    for (int32_t p = 0; p < kc; ++p, bp += 32) {
                        __m512 va = _mm512_set1_ps(ar[p]);
                        c0 = _mm512_fmadd_ps(va, _mm512_load_ps(bp), c0);
                        c1 = _mm512_fmadd_ps(va, _mm512_load_ps(bp + 16), c1);
                    }
                    if (last_k) {
                        upml_epilogue_store16_avx512(C + (size_t)i * n + j, c0, has_bias ? (bias + j) : NULL, has_bias, act_tag, add_to_dst);
                        upml_epilogue_store16_avx512(C + (size_t)i * n + j + 16, c1, has_bias ? (bias + j + 16) : NULL, has_bias, act_tag, add_to_dst);
                    } else {
                        _mm512_storeu_ps(pc_buf + (size_t)i * n + j, c0);
                        _mm512_storeu_ps(pc_buf + (size_t)i * n + j + 16, c1);
                    }
                }
            }
            for (; j < j_end; ++j) {
                for (int32_t i = 0; i < m; ++i) {
                    float acc = first_k ? 0.0f : pc_buf[(size_t)i * n + j];
                    const float *ar = pa + (size_t)i * lda;
                    for (int32_t p = 0; p < kc; ++p) acc += ar[p] * (float)B[(size_t)(pc + p) * n + j];
                    if (last_k) {
                        double v = (double)acc + (has_bias ? bias[j] : 0.0);
                        if (act_tag != 0) C[(size_t)i * n + j] = upml_apply_act_f64(v, act_tag);
                        else if (add_to_dst) C[(size_t)i * n + j] += v;
                        else C[(size_t)i * n + j] = v;
                    } else {
                        pc_buf[(size_t)i * n + j] = acc;
                    }
                }
            }
        }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const int32_t KC = 128;
    const int32_t NC = 128;
    const int single_k = (k <= KC);
    int32_t lda = (single_k ? k : KC);
    if ((lda & 63) == 0) lda += 8;
    __attribute__((aligned(32))) float pa_stack[4096];
    size_t pa_need = (size_t)m * (size_t)lda + 64u;
    float *pa = (pa_need <= 4096u) ? pa_stack : upml_ensure_buf(&g_tls_a, &g_tls_a_cap, pa_need);
    float *pc_buf = single_k ? NULL : upml_ensure_buf(&g_tls_c, &g_tls_c_cap, (size_t)m * (size_t)n);
    __attribute__((aligned(32))) float bp_panel[128 * 16];

    for (int32_t pc = 0; pc < k; pc += KC) {
        int32_t kc = (pc + KC <= k) ? KC : (k - pc);
        int first_k = (pc == 0);
        int last_k = (pc + kc >= k);

        for (int32_t r = 0; r < m; ++r) {
            upml_cvt_f64_to_f32_rowmajor(A + (size_t)r * (size_t)k + pc, pa + (size_t)r * (size_t)lda, kc);
        }

        for (int32_t jc = 0; jc < n; jc += NC) {
            int32_t j_end = (jc + NC <= n) ? (jc + NC) : n;
            int32_t j = jc;
            for (; j + 16 <= j_end; j += 16) {
                for (int32_t p = 0; p < kc; ++p) {
                    const double *bs = B + (size_t)(pc + p) * (size_t)n + j;
                    float *bd = bp_panel + (size_t)p * 16;
                    _mm_store_ps(bd +  0, _mm256_cvtpd_ps(_mm256_loadu_pd(bs +  0)));
                    _mm_store_ps(bd +  4, _mm256_cvtpd_ps(_mm256_loadu_pd(bs +  4)));
                    _mm_store_ps(bd +  8, _mm256_cvtpd_ps(_mm256_loadu_pd(bs +  8)));
                    _mm_store_ps(bd + 12, _mm256_cvtpd_ps(_mm256_loadu_pd(bs + 12)));
                }
                int32_t i = 0;
                for (; i + 6 <= m; i += 6) {
                    const float *a0 = pa + (size_t)(i + 0) * lda;
                    const float *a1 = pa + (size_t)(i + 1) * lda;
                    const float *a2 = pa + (size_t)(i + 2) * lda;
                    const float *a3 = pa + (size_t)(i + 3) * lda;
                    const float *a4 = pa + (size_t)(i + 4) * lda;
                    const float *a5 = pa + (size_t)(i + 5) * lda;
                    __m256 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
                    if (first_k) {
                        c00 = c01 = c10 = c11 = _mm256_setzero_ps();
                        c20 = c21 = c30 = c31 = _mm256_setzero_ps();
                        c40 = c41 = c50 = c51 = _mm256_setzero_ps();
                    } else {
                        c00 = _mm256_loadu_ps(pc_buf + (size_t)(i + 0) * n + j); c01 = _mm256_loadu_ps(pc_buf + (size_t)(i + 0) * n + j + 8);
                        c10 = _mm256_loadu_ps(pc_buf + (size_t)(i + 1) * n + j); c11 = _mm256_loadu_ps(pc_buf + (size_t)(i + 1) * n + j + 8);
                        c20 = _mm256_loadu_ps(pc_buf + (size_t)(i + 2) * n + j); c21 = _mm256_loadu_ps(pc_buf + (size_t)(i + 2) * n + j + 8);
                        c30 = _mm256_loadu_ps(pc_buf + (size_t)(i + 3) * n + j); c31 = _mm256_loadu_ps(pc_buf + (size_t)(i + 3) * n + j + 8);
                        c40 = _mm256_loadu_ps(pc_buf + (size_t)(i + 4) * n + j); c41 = _mm256_loadu_ps(pc_buf + (size_t)(i + 4) * n + j + 8);
                        c50 = _mm256_loadu_ps(pc_buf + (size_t)(i + 5) * n + j); c51 = _mm256_loadu_ps(pc_buf + (size_t)(i + 5) * n + j + 8);
                    }
                    const float *bp = bp_panel;
                    int32_t p = 0;
                    for (; p + 4 <= kc; p += 4, bp += 64) {
                        for (int u = 0; u < 4; ++u) {
                            const float *bu = bp + u * 16;
                            __m256 b0 = _mm256_load_ps(bu);
                            __m256 b1 = _mm256_load_ps(bu + 8);
                            __m256 va;
                            va = _mm256_set1_ps(a0[p + u]); c00 = _mm256_fmadd_ps(va, b0, c00); c01 = _mm256_fmadd_ps(va, b1, c01);
                            va = _mm256_set1_ps(a1[p + u]); c10 = _mm256_fmadd_ps(va, b0, c10); c11 = _mm256_fmadd_ps(va, b1, c11);
                            va = _mm256_set1_ps(a2[p + u]); c20 = _mm256_fmadd_ps(va, b0, c20); c21 = _mm256_fmadd_ps(va, b1, c21);
                            va = _mm256_set1_ps(a3[p + u]); c30 = _mm256_fmadd_ps(va, b0, c30); c31 = _mm256_fmadd_ps(va, b1, c31);
                            va = _mm256_set1_ps(a4[p + u]); c40 = _mm256_fmadd_ps(va, b0, c40); c41 = _mm256_fmadd_ps(va, b1, c41);
                            va = _mm256_set1_ps(a5[p + u]); c50 = _mm256_fmadd_ps(va, b0, c50); c51 = _mm256_fmadd_ps(va, b1, c51);
                        }
                    }
                    for (; p < kc; ++p, bp += 16) {
                        __m256 b0 = _mm256_load_ps(bp);
                        __m256 b1 = _mm256_load_ps(bp + 8);
                        __m256 va;
                        va = _mm256_set1_ps(a0[p]); c00 = _mm256_fmadd_ps(va, b0, c00); c01 = _mm256_fmadd_ps(va, b1, c01);
                        va = _mm256_set1_ps(a1[p]); c10 = _mm256_fmadd_ps(va, b0, c10); c11 = _mm256_fmadd_ps(va, b1, c11);
                        va = _mm256_set1_ps(a2[p]); c20 = _mm256_fmadd_ps(va, b0, c20); c21 = _mm256_fmadd_ps(va, b1, c21);
                        va = _mm256_set1_ps(a3[p]); c30 = _mm256_fmadd_ps(va, b0, c30); c31 = _mm256_fmadd_ps(va, b1, c31);
                        va = _mm256_set1_ps(a4[p]); c40 = _mm256_fmadd_ps(va, b0, c40); c41 = _mm256_fmadd_ps(va, b1, c41);
                        va = _mm256_set1_ps(a5[p]); c50 = _mm256_fmadd_ps(va, b0, c50); c51 = _mm256_fmadd_ps(va, b1, c51);
                    }
                    if (last_k) {
                        const double *bj0 = has_bias ? (bias + j) : NULL;
                        const double *bj1 = has_bias ? (bias + j + 8) : NULL;
                        upml_epilogue_store8_avx2(C + (size_t)(i + 0) * n + j, c00, bj0, has_bias, act_tag, add_to_dst);
                        upml_epilogue_store8_avx2(C + (size_t)(i + 0) * n + j + 8, c01, bj1, has_bias, act_tag, add_to_dst);
                        upml_epilogue_store8_avx2(C + (size_t)(i + 1) * n + j, c10, bj0, has_bias, act_tag, add_to_dst);
                        upml_epilogue_store8_avx2(C + (size_t)(i + 1) * n + j + 8, c11, bj1, has_bias, act_tag, add_to_dst);
                        upml_epilogue_store8_avx2(C + (size_t)(i + 2) * n + j, c20, bj0, has_bias, act_tag, add_to_dst);
                        upml_epilogue_store8_avx2(C + (size_t)(i + 2) * n + j + 8, c21, bj1, has_bias, act_tag, add_to_dst);
                        upml_epilogue_store8_avx2(C + (size_t)(i + 3) * n + j, c30, bj0, has_bias, act_tag, add_to_dst);
                        upml_epilogue_store8_avx2(C + (size_t)(i + 3) * n + j + 8, c31, bj1, has_bias, act_tag, add_to_dst);
                        upml_epilogue_store8_avx2(C + (size_t)(i + 4) * n + j, c40, bj0, has_bias, act_tag, add_to_dst);
                        upml_epilogue_store8_avx2(C + (size_t)(i + 4) * n + j + 8, c41, bj1, has_bias, act_tag, add_to_dst);
                        upml_epilogue_store8_avx2(C + (size_t)(i + 5) * n + j, c50, bj0, has_bias, act_tag, add_to_dst);
                        upml_epilogue_store8_avx2(C + (size_t)(i + 5) * n + j + 8, c51, bj1, has_bias, act_tag, add_to_dst);
                    } else {
                        _mm256_storeu_ps(pc_buf + (size_t)(i + 0) * n + j, c00); _mm256_storeu_ps(pc_buf + (size_t)(i + 0) * n + j + 8, c01);
                        _mm256_storeu_ps(pc_buf + (size_t)(i + 1) * n + j, c10); _mm256_storeu_ps(pc_buf + (size_t)(i + 1) * n + j + 8, c11);
                        _mm256_storeu_ps(pc_buf + (size_t)(i + 2) * n + j, c20); _mm256_storeu_ps(pc_buf + (size_t)(i + 2) * n + j + 8, c21);
                        _mm256_storeu_ps(pc_buf + (size_t)(i + 3) * n + j, c30); _mm256_storeu_ps(pc_buf + (size_t)(i + 3) * n + j + 8, c31);
                        _mm256_storeu_ps(pc_buf + (size_t)(i + 4) * n + j, c40); _mm256_storeu_ps(pc_buf + (size_t)(i + 4) * n + j + 8, c41);
                        _mm256_storeu_ps(pc_buf + (size_t)(i + 5) * n + j, c50); _mm256_storeu_ps(pc_buf + (size_t)(i + 5) * n + j + 8, c51);
                    }
                }
                for (; i < m; ++i) {
                    const float *ar = pa + (size_t)i * lda;
                    __m256 c0 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(pc_buf + (size_t)i * n + j);
                    __m256 c1 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(pc_buf + (size_t)i * n + j + 8);
                    const float *bp = bp_panel;
                    for (int32_t p = 0; p < kc; ++p, bp += 16) {
                        __m256 va = _mm256_set1_ps(ar[p]);
                        c0 = _mm256_fmadd_ps(va, _mm256_load_ps(bp), c0);
                        c1 = _mm256_fmadd_ps(va, _mm256_load_ps(bp + 8), c1);
                    }
                    if (last_k) {
                        upml_epilogue_store8_avx2(C + (size_t)i * n + j, c0, has_bias ? (bias + j) : NULL, has_bias, act_tag, add_to_dst);
                        upml_epilogue_store8_avx2(C + (size_t)i * n + j + 8, c1, has_bias ? (bias + j + 8) : NULL, has_bias, act_tag, add_to_dst);
                    } else {
                        _mm256_storeu_ps(pc_buf + (size_t)i * n + j, c0);
                        _mm256_storeu_ps(pc_buf + (size_t)i * n + j + 8, c1);
                    }
                }
            }
            for (; j < j_end; ++j) {
                for (int32_t i = 0; i < m; ++i) {
                    float acc = first_k ? 0.0f : pc_buf[(size_t)i * n + j];
                    const float *ar = pa + (size_t)i * lda;
                    for (int32_t p = 0; p < kc; ++p) acc += ar[p] * (float)B[(size_t)(pc + p) * n + j];
                    if (last_k) {
                        double v = (double)acc + (has_bias ? bias[j] : 0.0);
                        if (act_tag != 0) C[(size_t)i * n + j] = upml_apply_act_f64(v, act_tag);
                        else if (add_to_dst) C[(size_t)i * n + j] += v;
                        else C[(size_t)i * n + j] = v;
                    } else {
                        pc_buf[(size_t)i * n + j] = acc;
                    }
                }
            }
        }
    }
#else
    upml_dgemm_small(m, n, k, 0, 0, 1.0, add_to_dst ? 1.0 : 0.0, A, B, C);
    if (has_bias || act_tag != 0) {
        for (int32_t i = 0; i < m; ++i) {
            double *cr = C + (size_t)i * n;
            for (int32_t j = 0; j < n; ++j) {
                double v = cr[j] + (has_bias ? bias[j] : 0.0);
                cr[j] = act_tag != 0 ? upml_apply_act_f64(v, act_tag) : v;
            }
        }
    }
#endif
}

/* ---- Zero-transpose TN GEMM from pre-converted FP32 pa [k, m] and pb [k, n] -> FP64 C [m, n] ---- */
static void upml_gemm_tn_f32_to_f64(int32_t m, int32_t n, int32_t k,
                                    const float *pa, const float *pb, int32_t add_to_dst, double *C) {
    int32_t j = 0;
#if defined(__AVX512F__)
    for (; j + 32 <= n; j += 32) {
        int32_t i = 0;
        /* 12x32 AVX-512 microkernel (cuts pb loads by 1.5x vs 8x32 for dW matrices) */
        if (m >= 24) {
            for (; i + 12 <= m; i += 12) {
                __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps();
                __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
                __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps();
                __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps();
                __m512 c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps();
                __m512 c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps();
                __m512 c60 = _mm512_setzero_ps(), c61 = _mm512_setzero_ps();
                __m512 c70 = _mm512_setzero_ps(), c71 = _mm512_setzero_ps();
                __m512 c80 = _mm512_setzero_ps(), c81 = _mm512_setzero_ps();
                __m512 c90 = _mm512_setzero_ps(), c91 = _mm512_setzero_ps();
                __m512 ca0 = _mm512_setzero_ps(), ca1 = _mm512_setzero_ps();
                __m512 cb0 = _mm512_setzero_ps(), cb1 = _mm512_setzero_ps();
                for (int32_t p = 0; p < k; ++p) {
                    const float *ap = pa + (size_t)p * m + i;
                    const float *bp = pb + (size_t)p * n + j;
                    __m512 b0 = _mm512_loadu_ps(bp);
                    __m512 b1 = _mm512_loadu_ps(bp + 16);
                    __m512 va;
                    va = _mm512_set1_ps(ap[ 0]); c00 = _mm512_fmadd_ps(va, b0, c00); c01 = _mm512_fmadd_ps(va, b1, c01);
                    va = _mm512_set1_ps(ap[ 1]); c10 = _mm512_fmadd_ps(va, b0, c10); c11 = _mm512_fmadd_ps(va, b1, c11);
                    va = _mm512_set1_ps(ap[ 2]); c20 = _mm512_fmadd_ps(va, b0, c20); c21 = _mm512_fmadd_ps(va, b1, c21);
                    va = _mm512_set1_ps(ap[ 3]); c30 = _mm512_fmadd_ps(va, b0, c30); c31 = _mm512_fmadd_ps(va, b1, c31);
                    va = _mm512_set1_ps(ap[ 4]); c40 = _mm512_fmadd_ps(va, b0, c40); c41 = _mm512_fmadd_ps(va, b1, c41);
                    va = _mm512_set1_ps(ap[ 5]); c50 = _mm512_fmadd_ps(va, b0, c50); c51 = _mm512_fmadd_ps(va, b1, c51);
                    va = _mm512_set1_ps(ap[ 6]); c60 = _mm512_fmadd_ps(va, b0, c60); c61 = _mm512_fmadd_ps(va, b1, c61);
                    va = _mm512_set1_ps(ap[ 7]); c70 = _mm512_fmadd_ps(va, b0, c70); c71 = _mm512_fmadd_ps(va, b1, c71);
                    va = _mm512_set1_ps(ap[ 8]); c80 = _mm512_fmadd_ps(va, b0, c80); c81 = _mm512_fmadd_ps(va, b1, c81);
                    va = _mm512_set1_ps(ap[ 9]); c90 = _mm512_fmadd_ps(va, b0, c90); c91 = _mm512_fmadd_ps(va, b1, c91);
                    va = _mm512_set1_ps(ap[10]); ca0 = _mm512_fmadd_ps(va, b0, ca0); ca1 = _mm512_fmadd_ps(va, b1, ca1);
                    va = _mm512_set1_ps(ap[11]); cb0 = _mm512_fmadd_ps(va, b0, cb0); cb1 = _mm512_fmadd_ps(va, b1, cb1);
                }
                if (add_to_dst) {
                    upml_store16_add_avx512(C + (size_t)(i +  0) * n + j, c00); upml_store16_add_avx512(C + (size_t)(i +  0) * n + j + 16, c01);
                    upml_store16_add_avx512(C + (size_t)(i +  1) * n + j, c10); upml_store16_add_avx512(C + (size_t)(i +  1) * n + j + 16, c11);
                    upml_store16_add_avx512(C + (size_t)(i +  2) * n + j, c20); upml_store16_add_avx512(C + (size_t)(i +  2) * n + j + 16, c21);
                    upml_store16_add_avx512(C + (size_t)(i +  3) * n + j, c30); upml_store16_add_avx512(C + (size_t)(i +  3) * n + j + 16, c31);
                    upml_store16_add_avx512(C + (size_t)(i +  4) * n + j, c40); upml_store16_add_avx512(C + (size_t)(i +  4) * n + j + 16, c41);
                    upml_store16_add_avx512(C + (size_t)(i +  5) * n + j, c50); upml_store16_add_avx512(C + (size_t)(i +  5) * n + j + 16, c51);
                    upml_store16_add_avx512(C + (size_t)(i +  6) * n + j, c60); upml_store16_add_avx512(C + (size_t)(i +  6) * n + j + 16, c61);
                    upml_store16_add_avx512(C + (size_t)(i +  7) * n + j, c70); upml_store16_add_avx512(C + (size_t)(i +  7) * n + j + 16, c71);
                    upml_store16_add_avx512(C + (size_t)(i +  8) * n + j, c80); upml_store16_add_avx512(C + (size_t)(i +  8) * n + j + 16, c81);
                    upml_store16_add_avx512(C + (size_t)(i +  9) * n + j, c90); upml_store16_add_avx512(C + (size_t)(i +  9) * n + j + 16, c91);
                    upml_store16_add_avx512(C + (size_t)(i + 10) * n + j, ca0); upml_store16_add_avx512(C + (size_t)(i + 10) * n + j + 16, ca1);
                    upml_store16_add_avx512(C + (size_t)(i + 11) * n + j, cb0); upml_store16_add_avx512(C + (size_t)(i + 11) * n + j + 16, cb1);
                } else {
                    upml_store16_direct_avx512(C + (size_t)(i +  0) * n + j, c00); upml_store16_direct_avx512(C + (size_t)(i +  0) * n + j + 16, c01);
                    upml_store16_direct_avx512(C + (size_t)(i +  1) * n + j, c10); upml_store16_direct_avx512(C + (size_t)(i +  1) * n + j + 16, c11);
                    upml_store16_direct_avx512(C + (size_t)(i +  2) * n + j, c20); upml_store16_direct_avx512(C + (size_t)(i +  2) * n + j + 16, c21);
                    upml_store16_direct_avx512(C + (size_t)(i +  3) * n + j, c30); upml_store16_direct_avx512(C + (size_t)(i +  3) * n + j + 16, c31);
                    upml_store16_direct_avx512(C + (size_t)(i +  4) * n + j, c40); upml_store16_direct_avx512(C + (size_t)(i +  4) * n + j + 16, c41);
                    upml_store16_direct_avx512(C + (size_t)(i +  5) * n + j, c50); upml_store16_direct_avx512(C + (size_t)(i +  5) * n + j + 16, c51);
                    upml_store16_direct_avx512(C + (size_t)(i +  6) * n + j, c60); upml_store16_direct_avx512(C + (size_t)(i +  6) * n + j + 16, c61);
                    upml_store16_direct_avx512(C + (size_t)(i +  7) * n + j, c70); upml_store16_direct_avx512(C + (size_t)(i +  7) * n + j + 16, c71);
                    upml_store16_direct_avx512(C + (size_t)(i +  8) * n + j, c80); upml_store16_direct_avx512(C + (size_t)(i +  8) * n + j + 16, c81);
                    upml_store16_direct_avx512(C + (size_t)(i +  9) * n + j, c90); upml_store16_direct_avx512(C + (size_t)(i +  9) * n + j + 16, c91);
                    upml_store16_direct_avx512(C + (size_t)(i + 10) * n + j, ca0); upml_store16_direct_avx512(C + (size_t)(i + 10) * n + j + 16, ca1);
                    upml_store16_direct_avx512(C + (size_t)(i + 11) * n + j, cb0); upml_store16_direct_avx512(C + (size_t)(i + 11) * n + j + 16, cb1);
                }
            }
        }
        for (; i + 8 <= m; i += 8) {
            __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps();
            __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
            __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps();
            __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps();
            __m512 c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps();
            __m512 c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps();
            __m512 c60 = _mm512_setzero_ps(), c61 = _mm512_setzero_ps();
            __m512 c70 = _mm512_setzero_ps(), c71 = _mm512_setzero_ps();
            for (int32_t p = 0; p < k; ++p) {
                const float *ap = pa + (size_t)p * m + i;
                const float *bp = pb + (size_t)p * n + j;
                __m512 b0 = _mm512_loadu_ps(bp);
                __m512 b1 = _mm512_loadu_ps(bp + 16);
                __m512 va;
                va = _mm512_set1_ps(ap[0]); c00 = _mm512_fmadd_ps(va, b0, c00); c01 = _mm512_fmadd_ps(va, b1, c01);
                va = _mm512_set1_ps(ap[1]); c10 = _mm512_fmadd_ps(va, b0, c10); c11 = _mm512_fmadd_ps(va, b1, c11);
                va = _mm512_set1_ps(ap[2]); c20 = _mm512_fmadd_ps(va, b0, c20); c21 = _mm512_fmadd_ps(va, b1, c21);
                va = _mm512_set1_ps(ap[3]); c30 = _mm512_fmadd_ps(va, b0, c30); c31 = _mm512_fmadd_ps(va, b1, c31);
                va = _mm512_set1_ps(ap[4]); c40 = _mm512_fmadd_ps(va, b0, c40); c41 = _mm512_fmadd_ps(va, b1, c41);
                va = _mm512_set1_ps(ap[5]); c50 = _mm512_fmadd_ps(va, b0, c50); c51 = _mm512_fmadd_ps(va, b1, c51);
                va = _mm512_set1_ps(ap[6]); c60 = _mm512_fmadd_ps(va, b0, c60); c61 = _mm512_fmadd_ps(va, b1, c61);
                va = _mm512_set1_ps(ap[7]); c70 = _mm512_fmadd_ps(va, b0, c70); c71 = _mm512_fmadd_ps(va, b1, c71);
            }
            if (add_to_dst) {
                upml_store16_add_avx512(C + (size_t)(i + 0) * n + j, c00); upml_store16_add_avx512(C + (size_t)(i + 0) * n + j + 16, c01);
                upml_store16_add_avx512(C + (size_t)(i + 1) * n + j, c10); upml_store16_add_avx512(C + (size_t)(i + 1) * n + j + 16, c11);
                upml_store16_add_avx512(C + (size_t)(i + 2) * n + j, c20); upml_store16_add_avx512(C + (size_t)(i + 2) * n + j + 16, c21);
                upml_store16_add_avx512(C + (size_t)(i + 3) * n + j, c30); upml_store16_add_avx512(C + (size_t)(i + 3) * n + j + 16, c31);
                upml_store16_add_avx512(C + (size_t)(i + 4) * n + j, c40); upml_store16_add_avx512(C + (size_t)(i + 4) * n + j + 16, c41);
                upml_store16_add_avx512(C + (size_t)(i + 5) * n + j, c50); upml_store16_add_avx512(C + (size_t)(i + 5) * n + j + 16, c51);
                upml_store16_add_avx512(C + (size_t)(i + 6) * n + j, c60); upml_store16_add_avx512(C + (size_t)(i + 6) * n + j + 16, c61);
                upml_store16_add_avx512(C + (size_t)(i + 7) * n + j, c70); upml_store16_add_avx512(C + (size_t)(i + 7) * n + j + 16, c71);
            } else {
                upml_store16_direct_avx512(C + (size_t)(i + 0) * n + j, c00); upml_store16_direct_avx512(C + (size_t)(i + 0) * n + j + 16, c01);
                upml_store16_direct_avx512(C + (size_t)(i + 1) * n + j, c10); upml_store16_direct_avx512(C + (size_t)(i + 1) * n + j + 16, c11);
                upml_store16_direct_avx512(C + (size_t)(i + 2) * n + j, c20); upml_store16_direct_avx512(C + (size_t)(i + 2) * n + j + 16, c21);
                upml_store16_direct_avx512(C + (size_t)(i + 3) * n + j, c30); upml_store16_direct_avx512(C + (size_t)(i + 3) * n + j + 16, c31);
                upml_store16_direct_avx512(C + (size_t)(i + 4) * n + j, c40); upml_store16_direct_avx512(C + (size_t)(i + 4) * n + j + 16, c41);
                upml_store16_direct_avx512(C + (size_t)(i + 5) * n + j, c50); upml_store16_direct_avx512(C + (size_t)(i + 5) * n + j + 16, c51);
                upml_store16_direct_avx512(C + (size_t)(i + 6) * n + j, c60); upml_store16_direct_avx512(C + (size_t)(i + 6) * n + j + 16, c61);
                upml_store16_direct_avx512(C + (size_t)(i + 7) * n + j, c70); upml_store16_direct_avx512(C + (size_t)(i + 7) * n + j + 16, c71);
            }
        }
        for (; i < m; ++i) {
            __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps();
            for (int32_t p = 0; p < k; ++p) {
                __m512 va = _mm512_set1_ps(pa[(size_t)p * m + i]);
                const float *bp = pb + (size_t)p * n + j;
                c0 = _mm512_fmadd_ps(va, _mm512_loadu_ps(bp), c0);
                c1 = _mm512_fmadd_ps(va, _mm512_loadu_ps(bp + 16), c1);
            }
            if (add_to_dst) {
                upml_store16_add_avx512(C + (size_t)i * n + j, c0);
                upml_store16_add_avx512(C + (size_t)i * n + j + 16, c1);
            } else {
                upml_store16_direct_avx512(C + (size_t)i * n + j, c0);
                upml_store16_direct_avx512(C + (size_t)i * n + j + 16, c1);
            }
        }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (; j + 16 <= n; j += 16) {
        int32_t i = 0;
        for (; i + 6 <= m; i += 6) {
            __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
            __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
            __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
            __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
            __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();
            for (int32_t p = 0; p < k; ++p) {
                const float *ap = pa + (size_t)p * m + i;
                const float *bp = pb + (size_t)p * n + j;
                __m256 b0 = _mm256_loadu_ps(bp);
                __m256 b1 = _mm256_loadu_ps(bp + 8);
                __m256 va;
                va = _mm256_set1_ps(ap[0]); c00 = _mm256_fmadd_ps(va, b0, c00); c01 = _mm256_fmadd_ps(va, b1, c01);
                va = _mm256_set1_ps(ap[1]); c10 = _mm256_fmadd_ps(va, b0, c10); c11 = _mm256_fmadd_ps(va, b1, c11);
                va = _mm256_set1_ps(ap[2]); c20 = _mm256_fmadd_ps(va, b0, c20); c21 = _mm256_fmadd_ps(va, b1, c21);
                va = _mm256_set1_ps(ap[3]); c30 = _mm256_fmadd_ps(va, b0, c30); c31 = _mm256_fmadd_ps(va, b1, c31);
                va = _mm256_set1_ps(ap[4]); c40 = _mm256_fmadd_ps(va, b0, c40); c41 = _mm256_fmadd_ps(va, b1, c41);
                va = _mm256_set1_ps(ap[5]); c50 = _mm256_fmadd_ps(va, b0, c50); c51 = _mm256_fmadd_ps(va, b1, c51);
            }
            if (add_to_dst) {
                upml_store8_add_avx2(C + (size_t)(i + 0) * n + j, c00); upml_store8_add_avx2(C + (size_t)(i + 0) * n + j + 8, c01);
                upml_store8_add_avx2(C + (size_t)(i + 1) * n + j, c10); upml_store8_add_avx2(C + (size_t)(i + 1) * n + j + 8, c11);
                upml_store8_add_avx2(C + (size_t)(i + 2) * n + j, c20); upml_store8_add_avx2(C + (size_t)(i + 2) * n + j + 8, c21);
                upml_store8_add_avx2(C + (size_t)(i + 3) * n + j, c30); upml_store8_add_avx2(C + (size_t)(i + 3) * n + j + 8, c31);
                upml_store8_add_avx2(C + (size_t)(i + 4) * n + j, c40); upml_store8_add_avx2(C + (size_t)(i + 4) * n + j + 8, c41);
                upml_store8_add_avx2(C + (size_t)(i + 5) * n + j, c50); upml_store8_add_avx2(C + (size_t)(i + 5) * n + j + 8, c51);
            } else {
                upml_store8_direct_avx2(C + (size_t)(i + 0) * n + j, c00); upml_store8_direct_avx2(C + (size_t)(i + 0) * n + j + 8, c01);
                upml_store8_direct_avx2(C + (size_t)(i + 1) * n + j, c10); upml_store8_direct_avx2(C + (size_t)(i + 1) * n + j + 8, c11);
                upml_store8_direct_avx2(C + (size_t)(i + 2) * n + j, c20); upml_store8_direct_avx2(C + (size_t)(i + 2) * n + j + 8, c21);
                upml_store8_direct_avx2(C + (size_t)(i + 3) * n + j, c30); upml_store8_direct_avx2(C + (size_t)(i + 3) * n + j + 8, c31);
                upml_store8_direct_avx2(C + (size_t)(i + 4) * n + j, c40); upml_store8_direct_avx2(C + (size_t)(i + 4) * n + j + 8, c41);
                upml_store8_direct_avx2(C + (size_t)(i + 5) * n + j, c50); upml_store8_direct_avx2(C + (size_t)(i + 5) * n + j + 8, c51);
            }
        }
        for (; i < m; ++i) {
            __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
            for (int32_t p = 0; p < k; ++p) {
                __m256 va = _mm256_set1_ps(pa[(size_t)p * m + i]);
                const float *bp = pb + (size_t)p * n + j;
                c0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(bp), c0);
                c1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(bp + 8), c1);
            }
            if (add_to_dst) {
                upml_store8_add_avx2(C + (size_t)i * n + j, c0);
                upml_store8_add_avx2(C + (size_t)i * n + j + 8, c1);
            } else {
                upml_store8_direct_avx2(C + (size_t)i * n + j, c0);
                upml_store8_direct_avx2(C + (size_t)i * n + j + 8, c1);
            }
        }
    }
#endif
    for (; j < n; ++j) {
        for (int32_t i = 0; i < m; ++i) {
            float acc = 0.0f;
            for (int32_t p = 0; p < k; ++p) acc += pa[(size_t)p * m + i] * pb[(size_t)p * n + j];
            if (add_to_dst) C[(size_t)i * n + j] += (double)acc;
            else C[(size_t)i * n + j] = (double)acc;
        }
    }
}

static void upml_gemm_tn_f64(int32_t m, int32_t n, int32_t k,
                             const double *A, const double *B, int32_t add_to_dst, double *C) {
    __attribute__((aligned(64))) float sa[4096], sb[4096];
    size_t na = (size_t)k * (size_t)m, nb = (size_t)k * (size_t)n;
    float *pa = (na <= 4096u) ? sa : upml_ensure_buf(&g_tls_a, &g_tls_a_cap, na);
    float *pb = (nb <= 4096u) ? sb : upml_ensure_buf(&g_tls_b, &g_tls_b_cap, nb);
    upml_cvt_f64_to_f32_rowmajor(A, pa, (int64_t)na);
    upml_cvt_f64_to_f32_rowmajor(B, pb, (int64_t)nb);
    upml_gemm_tn_f32_to_f64(m, n, k, pa, pb, add_to_dst, C);
}

/* ---- Direct-pack NT GEMM: C = (add_to_dst ? C : 0) + pa @ B^T (pa is [m, k] f32, B is [n, k] f64) ---- */
static void upml_gemm_nt_f32_f64_to_f64(int32_t m, int32_t n, int32_t k,
                                        const float *pa, const double *B, int32_t add_to_dst, double *C) {
#if defined(__AVX512F__)
    const int32_t KC = 128;
    const int single_k = (k <= KC);
    float *pc_buf = single_k ? NULL : upml_ensure_buf(&g_tls_c, &g_tls_c_cap, (size_t)m * (size_t)n);
    __attribute__((aligned(64))) float bp_panel[128 * 32];
    __attribute__((aligned(64))) float tmp8x8[64];

    for (int32_t pc = 0; pc < k; pc += KC) {
        int32_t kc = (pc + KC <= k) ? KC : (k - pc);
        int first_k = (pc == 0);
        int last_k = (pc + kc >= k);
        int32_t j = 0;
        for (; j + 32 <= n; j += 32) {
            int32_t p = 0;
            /* Direct double -> L1 bp_panel transpose (zero pb 32KB intermediate traffic) */
            for (; p + 8 <= kc; p += 8) {
                for (int32_t jj = 0; jj < 32; jj += 8) {
                    for (int32_t r = 0; r < 8; ++r) {
                        _mm256_store_ps(tmp8x8 + r * 8, _mm512_cvtpd_ps(_mm512_loadu_pd(B + (size_t)(j + jj + r) * k + pc + p)));
                    }
                    upml_transpose_8x8_ps(tmp8x8, 8, bp_panel + (size_t)p * 32 + jj, 32);
                }
            }
            for (; p < kc; ++p) {
                for (int32_t jj = 0; jj < 32; ++jj) bp_panel[(size_t)p * 32 + jj] = (float)B[(size_t)(j + jj) * k + pc + p];
            }
            int32_t i = 0;
            for (; i + 8 <= m; i += 8) {
                const float *a0 = pa + (size_t)(i + 0) * k + pc;
                const float *a1 = pa + (size_t)(i + 1) * k + pc;
                const float *a2 = pa + (size_t)(i + 2) * k + pc;
                const float *a3 = pa + (size_t)(i + 3) * k + pc;
                const float *a4 = pa + (size_t)(i + 4) * k + pc;
                const float *a5 = pa + (size_t)(i + 5) * k + pc;
                const float *a6 = pa + (size_t)(i + 6) * k + pc;
                const float *a7 = pa + (size_t)(i + 7) * k + pc;
                __m512 c00, c01, c10, c11, c20, c21, c30, c31;
                __m512 c40, c41, c50, c51, c60, c61, c70, c71;
                if (first_k) {
                    c00 = c01 = c10 = c11 = _mm512_setzero_ps();
                    c20 = c21 = c30 = c31 = _mm512_setzero_ps();
                    c40 = c41 = c50 = c51 = _mm512_setzero_ps();
                    c60 = c61 = c70 = c71 = _mm512_setzero_ps();
                } else {
                    c00 = _mm512_loadu_ps(pc_buf + (size_t)(i + 0) * n + j); c01 = _mm512_loadu_ps(pc_buf + (size_t)(i + 0) * n + j + 16);
                    c10 = _mm512_loadu_ps(pc_buf + (size_t)(i + 1) * n + j); c11 = _mm512_loadu_ps(pc_buf + (size_t)(i + 1) * n + j + 16);
                    c20 = _mm512_loadu_ps(pc_buf + (size_t)(i + 2) * n + j); c21 = _mm512_loadu_ps(pc_buf + (size_t)(i + 2) * n + j + 16);
                    c30 = _mm512_loadu_ps(pc_buf + (size_t)(i + 3) * n + j); c31 = _mm512_loadu_ps(pc_buf + (size_t)(i + 3) * n + j + 16);
                    c40 = _mm512_loadu_ps(pc_buf + (size_t)(i + 4) * n + j); c41 = _mm512_loadu_ps(pc_buf + (size_t)(i + 4) * n + j + 16);
                    c50 = _mm512_loadu_ps(pc_buf + (size_t)(i + 5) * n + j); c51 = _mm512_loadu_ps(pc_buf + (size_t)(i + 5) * n + j + 16);
                    c60 = _mm512_loadu_ps(pc_buf + (size_t)(i + 6) * n + j); c61 = _mm512_loadu_ps(pc_buf + (size_t)(i + 6) * n + j + 16);
                    c70 = _mm512_loadu_ps(pc_buf + (size_t)(i + 7) * n + j); c71 = _mm512_loadu_ps(pc_buf + (size_t)(i + 7) * n + j + 16);
                }
                const float *bp = bp_panel;
                for (int32_t q = 0; q < kc; ++q, bp += 32) {
                    __m512 b0 = _mm512_load_ps(bp);
                    __m512 b1 = _mm512_load_ps(bp + 16);
                    __m512 va;
                    va = _mm512_set1_ps(a0[q]); c00 = _mm512_fmadd_ps(va, b0, c00); c01 = _mm512_fmadd_ps(va, b1, c01);
                    va = _mm512_set1_ps(a1[q]); c10 = _mm512_fmadd_ps(va, b0, c10); c11 = _mm512_fmadd_ps(va, b1, c11);
                    va = _mm512_set1_ps(a2[q]); c20 = _mm512_fmadd_ps(va, b0, c20); c21 = _mm512_fmadd_ps(va, b1, c21);
                    va = _mm512_set1_ps(a3[q]); c30 = _mm512_fmadd_ps(va, b0, c30); c31 = _mm512_fmadd_ps(va, b1, c31);
                    va = _mm512_set1_ps(a4[q]); c40 = _mm512_fmadd_ps(va, b0, c40); c41 = _mm512_fmadd_ps(va, b1, c41);
                    va = _mm512_set1_ps(a5[q]); c50 = _mm512_fmadd_ps(va, b0, c50); c51 = _mm512_fmadd_ps(va, b1, c51);
                    va = _mm512_set1_ps(a6[q]); c60 = _mm512_fmadd_ps(va, b0, c60); c61 = _mm512_fmadd_ps(va, b1, c61);
                    va = _mm512_set1_ps(a7[q]); c70 = _mm512_fmadd_ps(va, b0, c70); c71 = _mm512_fmadd_ps(va, b1, c71);
                }
                if (last_k) {
                    if (add_to_dst) {
                        upml_store16_add_avx512(C + (size_t)(i + 0) * n + j, c00); upml_store16_add_avx512(C + (size_t)(i + 0) * n + j + 16, c01);
                        upml_store16_add_avx512(C + (size_t)(i + 1) * n + j, c10); upml_store16_add_avx512(C + (size_t)(i + 1) * n + j + 16, c11);
                        upml_store16_add_avx512(C + (size_t)(i + 2) * n + j, c20); upml_store16_add_avx512(C + (size_t)(i + 2) * n + j + 16, c21);
                        upml_store16_add_avx512(C + (size_t)(i + 3) * n + j, c30); upml_store16_add_avx512(C + (size_t)(i + 3) * n + j + 16, c31);
                        upml_store16_add_avx512(C + (size_t)(i + 4) * n + j, c40); upml_store16_add_avx512(C + (size_t)(i + 4) * n + j + 16, c41);
                        upml_store16_add_avx512(C + (size_t)(i + 5) * n + j, c50); upml_store16_add_avx512(C + (size_t)(i + 5) * n + j + 16, c51);
                        upml_store16_add_avx512(C + (size_t)(i + 6) * n + j, c60); upml_store16_add_avx512(C + (size_t)(i + 6) * n + j + 16, c61);
                        upml_store16_add_avx512(C + (size_t)(i + 7) * n + j, c70); upml_store16_add_avx512(C + (size_t)(i + 7) * n + j + 16, c71);
                    } else {
                        upml_store16_direct_avx512(C + (size_t)(i + 0) * n + j, c00); upml_store16_direct_avx512(C + (size_t)(i + 0) * n + j + 16, c01);
                        upml_store16_direct_avx512(C + (size_t)(i + 1) * n + j, c10); upml_store16_direct_avx512(C + (size_t)(i + 1) * n + j + 16, c11);
                        upml_store16_direct_avx512(C + (size_t)(i + 2) * n + j, c20); upml_store16_direct_avx512(C + (size_t)(i + 2) * n + j + 16, c21);
                        upml_store16_direct_avx512(C + (size_t)(i + 3) * n + j, c30); upml_store16_direct_avx512(C + (size_t)(i + 3) * n + j + 16, c31);
                        upml_store16_direct_avx512(C + (size_t)(i + 4) * n + j, c40); upml_store16_direct_avx512(C + (size_t)(i + 4) * n + j + 16, c41);
                        upml_store16_direct_avx512(C + (size_t)(i + 5) * n + j, c50); upml_store16_direct_avx512(C + (size_t)(i + 5) * n + j + 16, c51);
                        upml_store16_direct_avx512(C + (size_t)(i + 6) * n + j, c60); upml_store16_direct_avx512(C + (size_t)(i + 6) * n + j + 16, c61);
                        upml_store16_direct_avx512(C + (size_t)(i + 7) * n + j, c70); upml_store16_direct_avx512(C + (size_t)(i + 7) * n + j + 16, c71);
                    }
                } else {
                    _mm512_storeu_ps(pc_buf + (size_t)(i + 0) * n + j, c00); _mm512_storeu_ps(pc_buf + (size_t)(i + 0) * n + j + 16, c01);
                    _mm512_storeu_ps(pc_buf + (size_t)(i + 1) * n + j, c10); _mm512_storeu_ps(pc_buf + (size_t)(i + 1) * n + j + 16, c11);
                    _mm512_storeu_ps(pc_buf + (size_t)(i + 2) * n + j, c20); _mm512_storeu_ps(pc_buf + (size_t)(i + 2) * n + j + 16, c21);
                    _mm512_storeu_ps(pc_buf + (size_t)(i + 3) * n + j, c30); _mm512_storeu_ps(pc_buf + (size_t)(i + 3) * n + j + 16, c31);
                    _mm512_storeu_ps(pc_buf + (size_t)(i + 4) * n + j, c40); _mm512_storeu_ps(pc_buf + (size_t)(i + 4) * n + j + 16, c41);
                    _mm512_storeu_ps(pc_buf + (size_t)(i + 5) * n + j, c50); _mm512_storeu_ps(pc_buf + (size_t)(i + 5) * n + j + 16, c51);
                    _mm512_storeu_ps(pc_buf + (size_t)(i + 6) * n + j, c60); _mm512_storeu_ps(pc_buf + (size_t)(i + 6) * n + j + 16, c61);
                    _mm512_storeu_ps(pc_buf + (size_t)(i + 7) * n + j, c70); _mm512_storeu_ps(pc_buf + (size_t)(i + 7) * n + j + 16, c71);
                }
            }
            for (; i < m; ++i) {
                const float *ar = pa + (size_t)i * k + pc;
                __m512 c0 = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(pc_buf + (size_t)i * n + j);
                __m512 c1 = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(pc_buf + (size_t)i * n + j + 16);
                const float *bp = bp_panel;
                for (int32_t q = 0; q < kc; ++q, bp += 32) {
                    __m512 va = _mm512_set1_ps(ar[q]);
                    c0 = _mm512_fmadd_ps(va, _mm512_load_ps(bp), c0);
                    c1 = _mm512_fmadd_ps(va, _mm512_load_ps(bp + 16), c1);
                }
                if (last_k) {
                    if (add_to_dst) {
                        upml_store16_add_avx512(C + (size_t)i * n + j, c0);
                        upml_store16_add_avx512(C + (size_t)i * n + j + 16, c1);
                    } else {
                        upml_store16_direct_avx512(C + (size_t)i * n + j, c0);
                        upml_store16_direct_avx512(C + (size_t)i * n + j + 16, c1);
                    }
                } else {
                    _mm512_storeu_ps(pc_buf + (size_t)i * n + j, c0);
                    _mm512_storeu_ps(pc_buf + (size_t)i * n + j + 16, c1);
                }
            }
        }
        for (; j < n; ++j) {
            const double *bj = B + (size_t)j * k + pc;
            for (int32_t i = 0; i < m; ++i) {
                float acc = first_k ? 0.0f : pc_buf[(size_t)i * n + j];
                const float *ar = pa + (size_t)i * k + pc;
                for (int32_t q = 0; q < kc; ++q) acc += ar[q] * (float)bj[q];
                if (last_k) {
                    if (add_to_dst) C[(size_t)i * n + j] += (double)acc;
                    else C[(size_t)i * n + j] = (double)acc;
                } else {
                    pc_buf[(size_t)i * n + j] = acc;
                }
            }
        }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const int32_t KC = 128;
    const int single_k = (k <= KC);
    float *pc_buf = single_k ? NULL : upml_ensure_buf(&g_tls_c, &g_tls_c_cap, (size_t)m * (size_t)n);
    __attribute__((aligned(32))) float bp_panel[128 * 16];
    __attribute__((aligned(32))) float tmp8x8[64];

    for (int32_t pc = 0; pc < k; pc += KC) {
        int32_t kc = (pc + KC <= k) ? KC : (k - pc);
        int first_k = (pc == 0);
        int last_k = (pc + kc >= k);
        int32_t j = 0;
        for (; j + 16 <= n; j += 16) {
            int32_t p = 0;
            for (; p + 8 <= kc; p += 8) {
                for (int32_t jj = 0; jj < 16; jj += 8) {
                    for (int32_t r = 0; r < 8; ++r) {
                        const double *br = B + (size_t)(j + jj + r) * k + pc + p;
                        _mm_store_ps(tmp8x8 + r * 8 + 0, _mm256_cvtpd_ps(_mm256_loadu_pd(br + 0)));
                        _mm_store_ps(tmp8x8 + r * 8 + 4, _mm256_cvtpd_ps(_mm256_loadu_pd(br + 4)));
                    }
                    upml_transpose_8x8_ps(tmp8x8, 8, bp_panel + (size_t)p * 16 + jj, 16);
                }
            }
            for (; p < kc; ++p) {
                for (int32_t jj = 0; jj < 16; ++jj) bp_panel[(size_t)p * 16 + jj] = (float)B[(size_t)(j + jj) * k + pc + p];
            }
            int32_t i = 0;
            for (; i + 6 <= m; i += 6) {
                const float *a0 = pa + (size_t)(i + 0) * k + pc;
                const float *a1 = pa + (size_t)(i + 1) * k + pc;
                const float *a2 = pa + (size_t)(i + 2) * k + pc;
                const float *a3 = pa + (size_t)(i + 3) * k + pc;
                const float *a4 = pa + (size_t)(i + 4) * k + pc;
                const float *a5 = pa + (size_t)(i + 5) * k + pc;
                __m256 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
                if (first_k) {
                    c00 = c01 = c10 = c11 = _mm256_setzero_ps();
                    c20 = c21 = c30 = c31 = _mm256_setzero_ps();
                    c40 = c41 = c50 = c51 = _mm256_setzero_ps();
                } else {
                    c00 = _mm256_loadu_ps(pc_buf + (size_t)(i + 0) * n + j); c01 = _mm256_loadu_ps(pc_buf + (size_t)(i + 0) * n + j + 8);
                    c10 = _mm256_loadu_ps(pc_buf + (size_t)(i + 1) * n + j); c11 = _mm256_loadu_ps(pc_buf + (size_t)(i + 1) * n + j + 8);
                    c20 = _mm256_loadu_ps(pc_buf + (size_t)(i + 2) * n + j); c21 = _mm256_loadu_ps(pc_buf + (size_t)(i + 2) * n + j + 8);
                    c30 = _mm256_loadu_ps(pc_buf + (size_t)(i + 3) * n + j); c31 = _mm256_loadu_ps(pc_buf + (size_t)(i + 3) * n + j + 8);
                    c40 = _mm256_loadu_ps(pc_buf + (size_t)(i + 4) * n + j); c41 = _mm256_loadu_ps(pc_buf + (size_t)(i + 4) * n + j + 8);
                    c50 = _mm256_loadu_ps(pc_buf + (size_t)(i + 5) * n + j); c51 = _mm256_loadu_ps(pc_buf + (size_t)(i + 5) * n + j + 8);
                }
                const float *bp = bp_panel;
                for (int32_t q = 0; q < kc; ++q, bp += 16) {
                    __m256 b0 = _mm256_load_ps(bp);
                    __m256 b1 = _mm256_load_ps(bp + 8);
                    __m256 va;
                    va = _mm256_set1_ps(a0[q]); c00 = _mm256_fmadd_ps(va, b0, c00); c01 = _mm256_fmadd_ps(va, b1, c01);
                    va = _mm256_set1_ps(a1[q]); c10 = _mm256_fmadd_ps(va, b0, c10); c11 = _mm256_fmadd_ps(va, b1, c11);
                    va = _mm256_set1_ps(a2[q]); c20 = _mm256_fmadd_ps(va, b0, c20); c21 = _mm256_fmadd_ps(va, b1, c21);
                    va = _mm256_set1_ps(a3[q]); c30 = _mm256_fmadd_ps(va, b0, c30); c31 = _mm256_fmadd_ps(va, b1, c31);
                    va = _mm256_set1_ps(a4[q]); c40 = _mm256_fmadd_ps(va, b0, c40); c41 = _mm256_fmadd_ps(va, b1, c41);
                    va = _mm256_set1_ps(a5[q]); c50 = _mm256_fmadd_ps(va, b0, c50); c51 = _mm256_fmadd_ps(va, b1, c51);
                }
                if (last_k) {
                    if (add_to_dst) {
                        upml_store8_add_avx2(C + (size_t)(i + 0) * n + j, c00); upml_store8_add_avx2(C + (size_t)(i + 0) * n + j + 8, c01);
                        upml_store8_add_avx2(C + (size_t)(i + 1) * n + j, c10); upml_store8_add_avx2(C + (size_t)(i + 1) * n + j + 8, c11);
                        upml_store8_add_avx2(C + (size_t)(i + 2) * n + j, c20); upml_store8_add_avx2(C + (size_t)(i + 2) * n + j + 8, c21);
                        upml_store8_add_avx2(C + (size_t)(i + 3) * n + j, c30); upml_store8_add_avx2(C + (size_t)(i + 3) * n + j + 8, c31);
                        upml_store8_add_avx2(C + (size_t)(i + 4) * n + j, c40); upml_store8_add_avx2(C + (size_t)(i + 4) * n + j + 8, c41);
                        upml_store8_add_avx2(C + (size_t)(i + 5) * n + j, c50); upml_store8_add_avx2(C + (size_t)(i + 5) * n + j + 8, c51);
                    } else {
                        upml_store8_direct_avx2(C + (size_t)(i + 0) * n + j, c00); upml_store8_direct_avx2(C + (size_t)(i + 0) * n + j + 8, c01);
                        upml_store8_direct_avx2(C + (size_t)(i + 1) * n + j, c10); upml_store8_direct_avx2(C + (size_t)(i + 1) * n + j + 8, c11);
                        upml_store8_direct_avx2(C + (size_t)(i + 2) * n + j, c20); upml_store8_direct_avx2(C + (size_t)(i + 2) * n + j + 8, c21);
                        upml_store8_direct_avx2(C + (size_t)(i + 3) * n + j, c30); upml_store8_direct_avx2(C + (size_t)(i + 3) * n + j + 8, c31);
                        upml_store8_direct_avx2(C + (size_t)(i + 4) * n + j, c40); upml_store8_direct_avx2(C + (size_t)(i + 4) * n + j + 8, c41);
                        upml_store8_direct_avx2(C + (size_t)(i + 5) * n + j, c50); upml_store8_direct_avx2(C + (size_t)(i + 5) * n + j + 8, c51);
                    }
                } else {
                    _mm256_storeu_ps(pc_buf + (size_t)(i + 0) * n + j, c00); _mm256_storeu_ps(pc_buf + (size_t)(i + 0) * n + j + 8, c01);
                    _mm256_storeu_ps(pc_buf + (size_t)(i + 1) * n + j, c10); _mm256_storeu_ps(pc_buf + (size_t)(i + 1) * n + j + 8, c11);
                    _mm256_storeu_ps(pc_buf + (size_t)(i + 2) * n + j, c20); _mm256_storeu_ps(pc_buf + (size_t)(i + 2) * n + j + 8, c21);
                    _mm256_storeu_ps(pc_buf + (size_t)(i + 3) * n + j, c30); _mm256_storeu_ps(pc_buf + (size_t)(i + 3) * n + j + 8, c31);
                    _mm256_storeu_ps(pc_buf + (size_t)(i + 4) * n + j, c40); _mm256_storeu_ps(pc_buf + (size_t)(i + 4) * n + j + 8, c41);
                    _mm256_storeu_ps(pc_buf + (size_t)(i + 5) * n + j, c50); _mm256_storeu_ps(pc_buf + (size_t)(i + 5) * n + j + 8, c51);
                }
            }
            for (; i < m; ++i) {
                const float *ar = pa + (size_t)i * k + pc;
                __m256 c0 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(pc_buf + (size_t)i * n + j);
                __m256 c1 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(pc_buf + (size_t)i * n + j + 8);
                const float *bp = bp_panel;
                for (int32_t q = 0; q < kc; ++q, bp += 16) {
                    __m256 va = _mm256_set1_ps(ar[q]);
                    c0 = _mm256_fmadd_ps(va, _mm256_load_ps(bp), c0);
                    c1 = _mm256_fmadd_ps(va, _mm256_load_ps(bp + 8), c1);
                }
                if (last_k) {
                    if (add_to_dst) {
                        upml_store8_add_avx2(C + (size_t)i * n + j, c0);
                        upml_store8_add_avx2(C + (size_t)i * n + j + 8, c1);
                    } else {
                        upml_store8_direct_avx2(C + (size_t)i * n + j, c0);
                        upml_store8_direct_avx2(C + (size_t)i * n + j + 8, c1);
                    }
                } else {
                    _mm256_storeu_ps(pc_buf + (size_t)i * n + j, c0);
                    _mm256_storeu_ps(pc_buf + (size_t)i * n + j + 8, c1);
                }
            }
        }
        for (; j < n; ++j) {
            const double *bj = B + (size_t)j * k + pc;
            for (int32_t i = 0; i < m; ++i) {
                float acc = first_k ? 0.0f : pc_buf[(size_t)i * n + j];
                const float *ar = pa + (size_t)i * k + pc;
                for (int32_t q = 0; q < kc; ++q) acc += ar[q] * (float)bj[q];
                if (last_k) {
                    if (add_to_dst) C[(size_t)i * n + j] += (double)acc;
                    else C[(size_t)i * n + j] = (double)acc;
                } else {
                    pc_buf[(size_t)i * n + j] = acc;
                }
            }
        }
    }
#else
    for (int32_t i = 0; i < m; ++i) {
        double *cr = C + (size_t)i * n;
        const float *ar = pa + (size_t)i * k;
        for (int32_t j = 0; j < n; ++j) {
            const double *bj = B + (size_t)j * k;
            double acc = 0.0;
            for (int32_t q = 0; q < k; ++q) acc += (double)ar[q] * bj[q];
            if (add_to_dst) cr[j] += acc;
            else cr[j] = acc;
        }
    }
#endif
}

static void upml_gemm_nt_f64(int32_t m, int32_t n, int32_t k,
                             const double *A, const double *B, int32_t add_to_dst, double *C) {
    __attribute__((aligned(64))) float sa[4096];
    size_t na = (size_t)m * (size_t)k;
    float *pa = (na <= 4096u) ? sa : upml_ensure_buf(&g_tls_a, &g_tls_a_cap, na);
    upml_cvt_f64_to_f32_rowmajor(A, pa, (int64_t)na);
    upml_gemm_nt_f32_f64_to_f64(m, n, k, pa, B, add_to_dst, C);
}

#endif /* UP_ML_GEMM_H */
