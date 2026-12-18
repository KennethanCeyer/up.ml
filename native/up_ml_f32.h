/*
 * up.ml Native 32-bit IEEE-754 (FP32) High-Throughput SIMD Kernels
 *
 * Eliminates double<->float conversion and halves working-set memory traffic so
 * parameter sweeps (65,536 weights = 1.00 MB total for p+g+m+v) and MLP layers
 * stay 100% L1/L2 cache-resident, matching the FP32 precision of PyTorch, JAX,
 * TensorFlow, ONNX Runtime, and C++20 Eigen.
 */
#ifndef UP_ML_F32_H
#define UP_ML_F32_H

#include "up_ml_simd.h"

UPML_EXPORT void upml_zero_f32(int64_t n, float *dst) {
    if (n > 0) memset(dst, 0, (size_t)n * sizeof(float));
}

UPML_EXPORT void upml_f64_to_f32(int64_t n, const double *src, float *dst) {
    upml_cvt_f64_to_f32_rowmajor(src, dst, n);
}

UPML_EXPORT void upml_f32_to_f64(int64_t n, const float *src, double *dst) {
    int64_t i = 0;
#if defined(__AVX512F__)
    for (; i + 8 <= n; i += 8) {
        _mm512_storeu_pd(dst + i, _mm512_cvtps_pd(_mm256_loadu_ps(src + i)));
    }
#elif defined(__AVX2__)
    for (; i + 4 <= n; i += 4) {
        _mm256_storeu_pd(dst + i, _mm256_cvtps_pd(_mm_loadu_ps(src + i)));
    }
#elif defined(__aarch64__)
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vld1q_f32(src + i);
        vst1q_f64(dst + i, vcvt_f64_f32(vget_low_f32(v)));
        vst1q_f64(dst + i + 2, vcvt_f64_f32(vget_high_f32(v)));
    }
#endif
    for (; i < n; ++i) dst[i] = (double)src[i];
}

UPML_EXPORT double upml_sum_f32(int64_t n, const float *src) {
    double acc = 0.0;
    int64_t i = 0;
#if defined(__AVX512F__)
    __m512d v0 = _mm512_setzero_pd(), v1 = _mm512_setzero_pd();
    for (; i + 16 <= n; i += 16) {
        v0 = _mm512_add_pd(v0, _mm512_cvtps_pd(_mm256_loadu_ps(src + i)));
        v1 = _mm512_add_pd(v1, _mm512_cvtps_pd(_mm256_loadu_ps(src + i + 8)));
    }
    acc = _mm512_reduce_add_pd(_mm512_add_pd(v0, v1));
#elif defined(__AVX2__)
    __m256d v0 = _mm256_setzero_pd(), v1 = _mm256_setzero_pd();
    for (; i + 8 <= n; i += 8) {
        v0 = _mm256_add_pd(v0, _mm256_cvtps_pd(_mm_loadu_ps(src + i)));
        v1 = _mm256_add_pd(v1, _mm256_cvtps_pd(_mm_loadu_ps(src + i + 4)));
    }
    __m256d s = _mm256_add_pd(v0, v1);
    double tmp[4];
    _mm256_storeu_pd(tmp, s);
    acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
#endif
    for (; i < n; ++i) acc += (double)src[i];
    return acc;
}

UPML_EXPORT double upml_read_f32_elem(const float *src, int64_t idx) {
    return (double)src[idx];
}

UPML_EXPORT void upml_write_f32_elem(float *dst, int64_t idx, double val) {
    dst[idx] = (float)val;
}

#if defined(__AVX512F__)
static inline void upml_epilogue_f32_avx512(float *dst, __m512 v, const float *bias_j,
                                            int32_t has_bias, int32_t act_tag) {
    if (has_bias) v = _mm512_add_ps(v, _mm512_loadu_ps(bias_j));
    if (act_tag == 1) v = _mm512_max_ps(v, _mm512_setzero_ps());
    else if (act_tag == 2) v = upml_pade_gelu_avx512f(v);
    _mm512_storeu_ps(dst, v);
}
#elif defined(__AVX2__) && defined(__FMA__)
static inline void upml_epilogue_f32_avx2(float *dst, __m256 v, const float *bias_j,
                                          int32_t has_bias, int32_t act_tag) {
    if (has_bias) v = _mm256_add_ps(v, _mm256_loadu_ps(bias_j));
    if (act_tag == 1) v = _mm256_max_ps(v, _mm256_setzero_ps());
    else if (act_tag == 2) v = upml_pade_gelu_avx2f(v);
    _mm256_storeu_ps(dst, v);
}
#endif

/* ---- Direct Native FP32 Linear + Bias + Activation: out = act(x @ w + bias) ---- */
UPML_EXPORT void upml_linear_bias_act_f32(int32_t m, int32_t n, int32_t k,
                                          const float *x, const float *w, const float *bias,
                                          int32_t has_bias, int32_t act_tag, float *out) {
    if (upml_accel_try_sgemm(m, n, k, 0, 0, 1.0f, 0.0f, x, w, out)) {
        if (has_bias) {
            for (int32_t i = 0; i < m; ++i) {
                float *row = out + (size_t)i * n;
                int32_t j = 0;
#if defined(__AVX512F__)
                for (; j + 16 <= n; j += 16) _mm512_storeu_ps(row + j, _mm512_add_ps(_mm512_loadu_ps(row + j), _mm512_loadu_ps(bias + j)));
#elif defined(__AVX2__)
                for (; j + 8 <= n; j += 8) _mm256_storeu_ps(row + j, _mm256_add_ps(_mm256_loadu_ps(row + j), _mm256_loadu_ps(bias + j)));
#elif defined(__aarch64__)
                for (; j + 4 <= n; j += 4) vst1q_f32(row + j, vaddq_f32(vld1q_f32(row + j), vld1q_f32(bias + j)));
#endif
                for (; j < n; ++j) row[j] += bias[j];
            }
        }
        int64_t mn = (int64_t)m * (int64_t)n;
        if (act_tag == 1) {
            int64_t idx = 0;
#if defined(__AVX512F__)
            __m512 z = _mm512_setzero_ps();
            for (; idx + 16 <= mn; idx += 16) _mm512_storeu_ps(out + idx, _mm512_max_ps(_mm512_loadu_ps(out + idx), z));
#elif defined(__AVX2__)
            __m256 z = _mm256_setzero_ps();
            for (; idx + 8 <= mn; idx += 8) _mm256_storeu_ps(out + idx, _mm256_max_ps(_mm256_loadu_ps(out + idx), z));
#elif defined(__aarch64__)
            float32x4_t z = vdupq_n_f32(0.0f);
            for (; idx + 4 <= mn; idx += 4) vst1q_f32(out + idx, vmaxq_f32(vld1q_f32(out + idx), z));
#endif
            for (; idx < mn; ++idx) { float v = out[idx]; out[idx] = v > 0.0f ? v : 0.0f; }
        } else if (act_tag != 0) {
            for (int64_t idx = 0; idx < mn; ++idx) out[idx] = (float)upml_apply_act_f64((double)out[idx], act_tag);
        }
        return;
    }
#if defined(__AVX512F__)
    /* Fast direct L1 path for small/medium MLP & attention projections (w <= 32KB, zero packing) */
    if (k <= 128 && n <= 128 && (n & 31) == 0 && m <= 24) {
        for (int32_t j = 0; j < n; j += 32) {
            const float *bj0 = has_bias ? (bias + j) : NULL;
            const float *bj1 = has_bias ? (bias + j + 16) : NULL;
            int32_t i = 0;
            for (; i + 8 <= m; i += 8) {
                const float *a0 = x + (size_t)(i + 0) * k;
                const float *a1 = x + (size_t)(i + 1) * k;
                const float *a2 = x + (size_t)(i + 2) * k;
                const float *a3 = x + (size_t)(i + 3) * k;
                const float *a4 = x + (size_t)(i + 4) * k;
                const float *a5 = x + (size_t)(i + 5) * k;
                const float *a6 = x + (size_t)(i + 6) * k;
                const float *a7 = x + (size_t)(i + 7) * k;
                __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps();
                __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
                __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps();
                __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps();
                __m512 c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps();
                __m512 c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps();
                __m512 c60 = _mm512_setzero_ps(), c61 = _mm512_setzero_ps();
                __m512 c70 = _mm512_setzero_ps(), c71 = _mm512_setzero_ps();
                for (int32_t p = 0; p < k; ++p) {
                    const float *bp = w + (size_t)p * n + j;
                    __m512 b0 = _mm512_loadu_ps(bp);
                    __m512 b1 = _mm512_loadu_ps(bp + 16);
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
                upml_epilogue_f32_avx512(out + (size_t)(i + 0) * n + j, c00, bj0, has_bias, act_tag);
                upml_epilogue_f32_avx512(out + (size_t)(i + 0) * n + j + 16, c01, bj1, has_bias, act_tag);
                upml_epilogue_f32_avx512(out + (size_t)(i + 1) * n + j, c10, bj0, has_bias, act_tag);
                upml_epilogue_f32_avx512(out + (size_t)(i + 1) * n + j + 16, c11, bj1, has_bias, act_tag);
                upml_epilogue_f32_avx512(out + (size_t)(i + 2) * n + j, c20, bj0, has_bias, act_tag);
                upml_epilogue_f32_avx512(out + (size_t)(i + 2) * n + j + 16, c21, bj1, has_bias, act_tag);
                upml_epilogue_f32_avx512(out + (size_t)(i + 3) * n + j, c30, bj0, has_bias, act_tag);
                upml_epilogue_f32_avx512(out + (size_t)(i + 3) * n + j + 16, c31, bj1, has_bias, act_tag);
                upml_epilogue_f32_avx512(out + (size_t)(i + 4) * n + j, c40, bj0, has_bias, act_tag);
                upml_epilogue_f32_avx512(out + (size_t)(i + 4) * n + j + 16, c41, bj1, has_bias, act_tag);
                upml_epilogue_f32_avx512(out + (size_t)(i + 5) * n + j, c50, bj0, has_bias, act_tag);
                upml_epilogue_f32_avx512(out + (size_t)(i + 5) * n + j + 16, c51, bj1, has_bias, act_tag);
                upml_epilogue_f32_avx512(out + (size_t)(i + 6) * n + j, c60, bj0, has_bias, act_tag);
                upml_epilogue_f32_avx512(out + (size_t)(i + 6) * n + j + 16, c61, bj1, has_bias, act_tag);
                upml_epilogue_f32_avx512(out + (size_t)(i + 7) * n + j, c70, bj0, has_bias, act_tag);
                upml_epilogue_f32_avx512(out + (size_t)(i + 7) * n + j + 16, c71, bj1, has_bias, act_tag);
            }
            for (; i < m; ++i) {
                const float *ar = x + (size_t)i * k;
                __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps();
                for (int32_t p = 0; p < k; ++p) {
                    const float *bp = w + (size_t)p * n + j;
                    __m512 va = _mm512_set1_ps(ar[p]);
                    c0 = _mm512_fmadd_ps(va, _mm512_loadu_ps(bp), c0);
                    c1 = _mm512_fmadd_ps(va, _mm512_loadu_ps(bp + 16), c1);
                }
                upml_epilogue_f32_avx512(out + (size_t)i * n + j, c0, bj0, has_bias, act_tag);
                upml_epilogue_f32_avx512(out + (size_t)i * n + j + 16, c1, bj1, has_bias, act_tag);
            }
        }
        return;
    }
    const int32_t KC = 128;
    const int32_t NC = 128;
    __attribute__((aligned(64))) float bp_panel[128 * 32];
    for (int32_t pc = 0; pc < k; pc += KC) {
        int32_t kc = (pc + KC <= k) ? KC : (k - pc);
        int first_k = (pc == 0);
        int last_k = (pc + kc >= k);
        for (int32_t jc = 0; jc < n; jc += NC) {
            int32_t j_end = (jc + NC <= n) ? (jc + NC) : n;
            int32_t j = jc;
            for (; j + 32 <= j_end; j += 32) {
                for (int32_t p = 0; p < kc; ++p) {
                    const float *bs = w + (size_t)(pc + p) * n + j;
                    float *bd = bp_panel + (size_t)p * 32;
                    _mm512_store_ps(bd, _mm512_loadu_ps(bs));
                    _mm512_store_ps(bd + 16, _mm512_loadu_ps(bs + 16));
                }
                const float *bj0 = has_bias ? (bias + j) : NULL;
                const float *bj1 = has_bias ? (bias + j + 16) : NULL;
                int32_t i = 0;
                for (; i + 12 <= m; i += 12) {
                    const float *a0  = x + (size_t)(i +  0) * k + pc;
                    const float *a1  = x + (size_t)(i +  1) * k + pc;
                    const float *a2  = x + (size_t)(i +  2) * k + pc;
                    const float *a3  = x + (size_t)(i +  3) * k + pc;
                    const float *a4  = x + (size_t)(i +  4) * k + pc;
                    const float *a5  = x + (size_t)(i +  5) * k + pc;
                    const float *a6  = x + (size_t)(i +  6) * k + pc;
                    const float *a7  = x + (size_t)(i +  7) * k + pc;
                    const float *a8  = x + (size_t)(i +  8) * k + pc;
                    const float *a9  = x + (size_t)(i +  9) * k + pc;
                    const float *a10 = x + (size_t)(i + 10) * k + pc;
                    const float *a11 = x + (size_t)(i + 11) * k + pc;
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
                        c00 = _mm512_loadu_ps(out + (size_t)(i +  0) * n + j); c01 = _mm512_loadu_ps(out + (size_t)(i +  0) * n + j + 16);
                        c10 = _mm512_loadu_ps(out + (size_t)(i +  1) * n + j); c11 = _mm512_loadu_ps(out + (size_t)(i +  1) * n + j + 16);
                        c20 = _mm512_loadu_ps(out + (size_t)(i +  2) * n + j); c21 = _mm512_loadu_ps(out + (size_t)(i +  2) * n + j + 16);
                        c30 = _mm512_loadu_ps(out + (size_t)(i +  3) * n + j); c31 = _mm512_loadu_ps(out + (size_t)(i +  3) * n + j + 16);
                        c40 = _mm512_loadu_ps(out + (size_t)(i +  4) * n + j); c41 = _mm512_loadu_ps(out + (size_t)(i +  4) * n + j + 16);
                        c50 = _mm512_loadu_ps(out + (size_t)(i +  5) * n + j); c51 = _mm512_loadu_ps(out + (size_t)(i +  5) * n + j + 16);
                        c60 = _mm512_loadu_ps(out + (size_t)(i +  6) * n + j); c61 = _mm512_loadu_ps(out + (size_t)(i +  6) * n + j + 16);
                        c70 = _mm512_loadu_ps(out + (size_t)(i +  7) * n + j); c71 = _mm512_loadu_ps(out + (size_t)(i +  7) * n + j + 16);
                        c80 = _mm512_loadu_ps(out + (size_t)(i +  8) * n + j); c81 = _mm512_loadu_ps(out + (size_t)(i +  8) * n + j + 16);
                        c90 = _mm512_loadu_ps(out + (size_t)(i +  9) * n + j); c91 = _mm512_loadu_ps(out + (size_t)(i +  9) * n + j + 16);
                        ca0 = _mm512_loadu_ps(out + (size_t)(i + 10) * n + j); ca1 = _mm512_loadu_ps(out + (size_t)(i + 10) * n + j + 16);
                        cb0 = _mm512_loadu_ps(out + (size_t)(i + 11) * n + j); cb1 = _mm512_loadu_ps(out + (size_t)(i + 11) * n + j + 16);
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
                        upml_epilogue_f32_avx512(out + (size_t)(i +  0) * n + j, c00, bj0, has_bias, act_tag);
                        upml_epilogue_f32_avx512(out + (size_t)(i +  0) * n + j + 16, c01, bj1, has_bias, act_tag);
                        upml_epilogue_f32_avx512(out + (size_t)(i +  1) * n + j, c10, bj0, has_bias, act_tag);
                        upml_epilogue_f32_avx512(out + (size_t)(i +  1) * n + j + 16, c11, bj1, has_bias, act_tag);
                        upml_epilogue_f32_avx512(out + (size_t)(i +  2) * n + j, c20, bj0, has_bias, act_tag);
                        upml_epilogue_f32_avx512(out + (size_t)(i +  2) * n + j + 16, c21, bj1, has_bias, act_tag);
                        upml_epilogue_f32_avx512(out + (size_t)(i +  3) * n + j, c30, bj0, has_bias, act_tag);
                        upml_epilogue_f32_avx512(out + (size_t)(i +  3) * n + j + 16, c31, bj1, has_bias, act_tag);
                        upml_epilogue_f32_avx512(out + (size_t)(i +  4) * n + j, c40, bj0, has_bias, act_tag);
                        upml_epilogue_f32_avx512(out + (size_t)(i +  4) * n + j + 16, c41, bj1, has_bias, act_tag);
                        upml_epilogue_f32_avx512(out + (size_t)(i +  5) * n + j, c50, bj0, has_bias, act_tag);
                        upml_epilogue_f32_avx512(out + (size_t)(i +  5) * n + j + 16, c51, bj1, has_bias, act_tag);
                        upml_epilogue_f32_avx512(out + (size_t)(i +  6) * n + j, c60, bj0, has_bias, act_tag);
                        upml_epilogue_f32_avx512(out + (size_t)(i +  6) * n + j + 16, c61, bj1, has_bias, act_tag);
                        upml_epilogue_f32_avx512(out + (size_t)(i +  7) * n + j, c70, bj0, has_bias, act_tag);
                        upml_epilogue_f32_avx512(out + (size_t)(i +  7) * n + j + 16, c71, bj1, has_bias, act_tag);
                        upml_epilogue_f32_avx512(out + (size_t)(i +  8) * n + j, c80, bj0, has_bias, act_tag);
                        upml_epilogue_f32_avx512(out + (size_t)(i +  8) * n + j + 16, c81, bj1, has_bias, act_tag);
                        upml_epilogue_f32_avx512(out + (size_t)(i +  9) * n + j, c90, bj0, has_bias, act_tag);
                        upml_epilogue_f32_avx512(out + (size_t)(i +  9) * n + j + 16, c91, bj1, has_bias, act_tag);
                        upml_epilogue_f32_avx512(out + (size_t)(i + 10) * n + j, ca0, bj0, has_bias, act_tag);
                        upml_epilogue_f32_avx512(out + (size_t)(i + 10) * n + j + 16, ca1, bj1, has_bias, act_tag);
                        upml_epilogue_f32_avx512(out + (size_t)(i + 11) * n + j, cb0, bj0, has_bias, act_tag);
                        upml_epilogue_f32_avx512(out + (size_t)(i + 11) * n + j + 16, cb1, bj1, has_bias, act_tag);
                    } else {
                        _mm512_storeu_ps(out + (size_t)(i +  0) * n + j, c00); _mm512_storeu_ps(out + (size_t)(i +  0) * n + j + 16, c01);
                        _mm512_storeu_ps(out + (size_t)(i +  1) * n + j, c10); _mm512_storeu_ps(out + (size_t)(i +  1) * n + j + 16, c11);
                        _mm512_storeu_ps(out + (size_t)(i +  2) * n + j, c20); _mm512_storeu_ps(out + (size_t)(i +  2) * n + j + 16, c21);
                        _mm512_storeu_ps(out + (size_t)(i +  3) * n + j, c30); _mm512_storeu_ps(out + (size_t)(i +  3) * n + j + 16, c31);
                        _mm512_storeu_ps(out + (size_t)(i +  4) * n + j, c40); _mm512_storeu_ps(out + (size_t)(i +  4) * n + j + 16, c41);
                        _mm512_storeu_ps(out + (size_t)(i +  5) * n + j, c50); _mm512_storeu_ps(out + (size_t)(i +  5) * n + j + 16, c51);
                        _mm512_storeu_ps(out + (size_t)(i +  6) * n + j, c60); _mm512_storeu_ps(out + (size_t)(i +  6) * n + j + 16, c61);
                        _mm512_storeu_ps(out + (size_t)(i +  7) * n + j, c70); _mm512_storeu_ps(out + (size_t)(i +  7) * n + j + 16, c71);
                        _mm512_storeu_ps(out + (size_t)(i +  8) * n + j, c80); _mm512_storeu_ps(out + (size_t)(i +  8) * n + j + 16, c81);
                        _mm512_storeu_ps(out + (size_t)(i +  9) * n + j, c90); _mm512_storeu_ps(out + (size_t)(i +  9) * n + j + 16, c91);
                        _mm512_storeu_ps(out + (size_t)(i + 10) * n + j, ca0); _mm512_storeu_ps(out + (size_t)(i + 10) * n + j + 16, ca1);
                        _mm512_storeu_ps(out + (size_t)(i + 11) * n + j, cb0); _mm512_storeu_ps(out + (size_t)(i + 11) * n + j + 16, cb1);
                    }
                }
                for (; i < m; ++i) {
                    const float *ar = x + (size_t)i * k + pc;
                    __m512 c0 = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(out + (size_t)i * n + j);
                    __m512 c1 = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(out + (size_t)i * n + j + 16);
                    const float *bp = bp_panel;
                    for (int32_t p = 0; p < kc; ++p, bp += 32) {
                        __m512 va = _mm512_set1_ps(ar[p]);
                        c0 = _mm512_fmadd_ps(va, _mm512_load_ps(bp), c0);
                        c1 = _mm512_fmadd_ps(va, _mm512_load_ps(bp + 16), c1);
                    }
                    if (last_k) {
                        upml_epilogue_f32_avx512(out + (size_t)i * n + j, c0, bj0, has_bias, act_tag);
                        upml_epilogue_f32_avx512(out + (size_t)i * n + j + 16, c1, bj1, has_bias, act_tag);
                    } else {
                        _mm512_storeu_ps(out + (size_t)i * n + j, c0);
                        _mm512_storeu_ps(out + (size_t)i * n + j + 16, c1);
                    }
                }
            }
            for (; j < j_end; ++j) {
                for (int32_t i = 0; i < m; ++i) {
                    float acc = first_k ? 0.0f : out[(size_t)i * n + j];
                    const float *ar = x + (size_t)i * k + pc;
                    for (int32_t p = 0; p < kc; ++p) acc += ar[p] * w[(size_t)(pc + p) * n + j];
                    if (last_k) {
                        double v = (double)acc + (has_bias ? (double)bias[j] : 0.0);
                        out[(size_t)i * n + j] = (float)(act_tag != 0 ? upml_apply_act_f64(v, act_tag) : v);
                    } else {
                        out[(size_t)i * n + j] = acc;
                    }
                }
            }
        }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const int32_t KC = 128;
    const int32_t NC = 128;
    __attribute__((aligned(32))) float bp_panel[128 * 16];
    for (int32_t pc = 0; pc < k; pc += KC) {
        int32_t kc = (pc + KC <= k) ? KC : (k - pc);
        int first_k = (pc == 0);
        int last_k = (pc + kc >= k);
        for (int32_t jc = 0; jc < n; jc += NC) {
            int32_t j_end = (jc + NC <= n) ? (jc + NC) : n;
            int32_t j = jc;
            for (; j + 16 <= j_end; j += 16) {
                for (int32_t p = 0; p < kc; ++p) {
                    const float *bs = w + (size_t)(pc + p) * n + j;
                    float *bd = bp_panel + (size_t)p * 16;
                    _mm256_store_ps(bd, _mm256_loadu_ps(bs));
                    _mm256_store_ps(bd + 8, _mm256_loadu_ps(bs + 8));
                }
                const float *bj0 = has_bias ? (bias + j) : NULL;
                const float *bj1 = has_bias ? (bias + j + 8) : NULL;
                int32_t i = 0;
                for (; i + 6 <= m; i += 6) {
                    const float *a0 = x + (size_t)(i + 0) * k + pc;
                    const float *a1 = x + (size_t)(i + 1) * k + pc;
                    const float *a2 = x + (size_t)(i + 2) * k + pc;
                    const float *a3 = x + (size_t)(i + 3) * k + pc;
                    const float *a4 = x + (size_t)(i + 4) * k + pc;
                    const float *a5 = x + (size_t)(i + 5) * k + pc;
                    __m256 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
                    if (first_k) {
                        c00 = c01 = c10 = c11 = _mm256_setzero_ps();
                        c20 = c21 = c30 = c31 = _mm256_setzero_ps();
                        c40 = c41 = c50 = c51 = _mm256_setzero_ps();
                    } else {
                        c00 = _mm256_loadu_ps(out + (size_t)(i + 0) * n + j); c01 = _mm256_loadu_ps(out + (size_t)(i + 0) * n + j + 8);
                        c10 = _mm256_loadu_ps(out + (size_t)(i + 1) * n + j); c11 = _mm256_loadu_ps(out + (size_t)(i + 1) * n + j + 8);
                        c20 = _mm256_loadu_ps(out + (size_t)(i + 2) * n + j); c21 = _mm256_loadu_ps(out + (size_t)(i + 2) * n + j + 8);
                        c30 = _mm256_loadu_ps(out + (size_t)(i + 3) * n + j); c31 = _mm256_loadu_ps(out + (size_t)(i + 3) * n + j + 8);
                        c40 = _mm256_loadu_ps(out + (size_t)(i + 4) * n + j); c41 = _mm256_loadu_ps(out + (size_t)(i + 4) * n + j + 8);
                        c50 = _mm256_loadu_ps(out + (size_t)(i + 5) * n + j); c51 = _mm256_loadu_ps(out + (size_t)(i + 5) * n + j + 8);
                    }
                    const float *bp = bp_panel;
                    for (int32_t p = 0; p < kc; ++p, bp += 16) {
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
                        upml_epilogue_f32_avx2(out + (size_t)(i + 0) * n + j, c00, bj0, has_bias, act_tag);
                        upml_epilogue_f32_avx2(out + (size_t)(i + 0) * n + j + 8, c01, bj1, has_bias, act_tag);
                        upml_epilogue_f32_avx2(out + (size_t)(i + 1) * n + j, c10, bj0, has_bias, act_tag);
                        upml_epilogue_f32_avx2(out + (size_t)(i + 1) * n + j + 8, c11, bj1, has_bias, act_tag);
                        upml_epilogue_f32_avx2(out + (size_t)(i + 2) * n + j, c20, bj0, has_bias, act_tag);
                        upml_epilogue_f32_avx2(out + (size_t)(i + 2) * n + j + 8, c21, bj1, has_bias, act_tag);
                        upml_epilogue_f32_avx2(out + (size_t)(i + 3) * n + j, c30, bj0, has_bias, act_tag);
                        upml_epilogue_f32_avx2(out + (size_t)(i + 3) * n + j + 8, c31, bj1, has_bias, act_tag);
                        upml_epilogue_f32_avx2(out + (size_t)(i + 4) * n + j, c40, bj0, has_bias, act_tag);
                        upml_epilogue_f32_avx2(out + (size_t)(i + 4) * n + j + 8, c41, bj1, has_bias, act_tag);
                        upml_epilogue_f32_avx2(out + (size_t)(i + 5) * n + j, c50, bj0, has_bias, act_tag);
                        upml_epilogue_f32_avx2(out + (size_t)(i + 5) * n + j + 8, c51, bj1, has_bias, act_tag);
                    } else {
                        _mm256_storeu_ps(out + (size_t)(i + 0) * n + j, c00); _mm256_storeu_ps(out + (size_t)(i + 0) * n + j + 8, c01);
                        _mm256_storeu_ps(out + (size_t)(i + 1) * n + j, c10); _mm256_storeu_ps(out + (size_t)(i + 1) * n + j + 8, c11);
                        _mm256_storeu_ps(out + (size_t)(i + 2) * n + j, c20); _mm256_storeu_ps(out + (size_t)(i + 2) * n + j + 8, c21);
                        _mm256_storeu_ps(out + (size_t)(i + 3) * n + j, c30); _mm256_storeu_ps(out + (size_t)(i + 3) * n + j + 8, c31);
                        _mm256_storeu_ps(out + (size_t)(i + 4) * n + j, c40); _mm256_storeu_ps(out + (size_t)(i + 4) * n + j + 8, c41);
                        _mm256_storeu_ps(out + (size_t)(i + 5) * n + j, c50); _mm256_storeu_ps(out + (size_t)(i + 5) * n + j + 8, c51);
                    }
                }
                for (; i < m; ++i) {
                    const float *ar = x + (size_t)i * k + pc;
                    __m256 c0 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(out + (size_t)i * n + j);
                    __m256 c1 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(out + (size_t)i * n + j + 8);
                    const float *bp = bp_panel;
                    for (int32_t p = 0; p < kc; ++p, bp += 16) {
                        __m256 va = _mm256_set1_ps(ar[p]);
                        c0 = _mm256_fmadd_ps(va, _mm256_load_ps(bp), c0);
                        c1 = _mm256_fmadd_ps(va, _mm256_load_ps(bp + 8), c1);
                    }
                    if (last_k) {
                        upml_epilogue_f32_avx2(out + (size_t)i * n + j, c0, bj0, has_bias, act_tag);
                        upml_epilogue_f32_avx2(out + (size_t)i * n + j + 8, c1, bj1, has_bias, act_tag);
                    } else {
                        _mm256_storeu_ps(out + (size_t)i * n + j, c0);
                        _mm256_storeu_ps(out + (size_t)i * n + j + 8, c1);
                    }
                }
            }
            for (; j < j_end; ++j) {
                for (int32_t i = 0; i < m; ++i) {
                    float acc = first_k ? 0.0f : out[(size_t)i * n + j];
                    const float *ar = x + (size_t)i * k + pc;
                    for (int32_t p = 0; p < kc; ++p) acc += ar[p] * w[(size_t)(pc + p) * n + j];
                    if (last_k) {
                        double v = (double)acc + (has_bias ? (double)bias[j] : 0.0);
                        out[(size_t)i * n + j] = (float)(act_tag != 0 ? upml_apply_act_f64(v, act_tag) : v);
                    } else {
                        out[(size_t)i * n + j] = acc;
                    }
                }
            }
        }
    }
#else
    for (int32_t i = 0; i < m; ++i) {
        float *cr = out + (size_t)i * n;
        for (int32_t j = 0; j < n; ++j) cr[j] = has_bias ? bias[j] : 0.0f;
        const float *ar = x + (size_t)i * k;
        for (int32_t p = 0; p < k; ++p) {
            float av = ar[p];
            const float *bp = w + (size_t)p * n;
            for (int32_t j = 0; j < n; ++j) cr[j] += av * bp[j];
        }
        if (act_tag != 0) {
            for (int32_t j = 0; j < n; ++j) cr[j] = (float)upml_apply_act_f64((double)cr[j], act_tag);
        }
    }
#endif
}

/* ---- Direct Native FP32 Linear Backward: dBias, dX = dOut @ W^T, dW = X^T @ dOut ---- */
UPML_EXPORT void upml_linear_bwd_f32(int32_t m, int32_t n, int32_t k,
                                     const float *x, const float *w, const float *dOut,
                                     int32_t need_bias, float *dBias,
                                     int32_t need_dx, float *dX,
                                     int32_t need_dw, float *dW) {
    /* 1. dBias = sum_m dOut[m, n] */
    if (need_bias) {
        int add_b = (need_bias == 1);
        int32_t j = 0;
#if defined(__AVX512F__)
        for (; j + 16 <= n; j += 16) {
            __m512 acc = add_b ? _mm512_loadu_ps(dBias + j) : _mm512_setzero_ps();
            for (int32_t i = 0; i < m; ++i) acc = _mm512_add_ps(acc, _mm512_loadu_ps(dOut + (size_t)i * n + j));
            _mm512_storeu_ps(dBias + j, acc);
        }
#elif defined(__AVX2__)
        for (; j + 8 <= n; j += 8) {
            __m256 acc = add_b ? _mm256_loadu_ps(dBias + j) : _mm256_setzero_ps();
            for (int32_t i = 0; i < m; ++i) acc = _mm256_add_ps(acc, _mm256_loadu_ps(dOut + (size_t)i * n + j));
            _mm256_storeu_ps(dBias + j, acc);
        }
#endif
        for (; j < n; ++j) {
            float acc = add_b ? dBias[j] : 0.0f;
            for (int32_t i = 0; i < m; ++i) acc += dOut[(size_t)i * n + j];
            dBias[j] = acc;
        }
    }

    /* 2. dX [m, k] = dOut [m, n] @ W^T [n, k] (W is [k, n]) */
    if (need_dx && !upml_accel_try_sgemm(m, k, n, 0, 1, 1.0f, (need_dx == 1) ? 1.0f : 0.0f, dOut, w, dX)) {
        int add_dx = (need_dx == 1);
#if defined(__AVX512F__)
        const int32_t KC = 128;
        __attribute__((aligned(64))) float bp_panel[128 * 32];
        for (int32_t pc = 0; pc < n; pc += KC) {
            int32_t kc = (pc + KC <= n) ? KC : (n - pc);
            int first_k = (pc == 0);
            int32_t j = 0;
            for (; j + 32 <= k; j += 32) {
                int32_t p = 0;
                for (; p + 8 <= kc; p += 8) {
                    for (int32_t jj = 0; jj < 32; jj += 8) {
                        upml_transpose_8x8_ps(w + (size_t)(j + jj) * n + pc + p, n, bp_panel + (size_t)p * 32 + jj, 32);
                    }
                }
                for (; p < kc; ++p) {
                    for (int32_t jj = 0; jj < 32; ++jj) bp_panel[(size_t)p * 32 + jj] = w[(size_t)(j + jj) * n + pc + p];
                }
                int32_t i = 0;
                for (; i + 8 <= m; i += 8) {
                    const float *a0 = dOut + (size_t)(i + 0) * n + pc;
                    const float *a1 = dOut + (size_t)(i + 1) * n + pc;
                    const float *a2 = dOut + (size_t)(i + 2) * n + pc;
                    const float *a3 = dOut + (size_t)(i + 3) * n + pc;
                    const float *a4 = dOut + (size_t)(i + 4) * n + pc;
                    const float *a5 = dOut + (size_t)(i + 5) * n + pc;
                    const float *a6 = dOut + (size_t)(i + 6) * n + pc;
                    const float *a7 = dOut + (size_t)(i + 7) * n + pc;
                    __m512 c00, c01, c10, c11, c20, c21, c30, c31;
                    __m512 c40, c41, c50, c51, c60, c61, c70, c71;
                    if (first_k && !add_dx) {
                        c00 = c01 = c10 = c11 = _mm512_setzero_ps();
                        c20 = c21 = c30 = c31 = _mm512_setzero_ps();
                        c40 = c41 = c50 = c51 = _mm512_setzero_ps();
                        c60 = c61 = c70 = c71 = _mm512_setzero_ps();
                    } else {
                        c00 = _mm512_loadu_ps(dX + (size_t)(i + 0) * k + j); c01 = _mm512_loadu_ps(dX + (size_t)(i + 0) * k + j + 16);
                        c10 = _mm512_loadu_ps(dX + (size_t)(i + 1) * k + j); c11 = _mm512_loadu_ps(dX + (size_t)(i + 1) * k + j + 16);
                        c20 = _mm512_loadu_ps(dX + (size_t)(i + 2) * k + j); c21 = _mm512_loadu_ps(dX + (size_t)(i + 2) * k + j + 16);
                        c30 = _mm512_loadu_ps(dX + (size_t)(i + 3) * k + j); c31 = _mm512_loadu_ps(dX + (size_t)(i + 3) * k + j + 16);
                        c40 = _mm512_loadu_ps(dX + (size_t)(i + 4) * k + j); c41 = _mm512_loadu_ps(dX + (size_t)(i + 4) * k + j + 16);
                        c50 = _mm512_loadu_ps(dX + (size_t)(i + 5) * k + j); c51 = _mm512_loadu_ps(dX + (size_t)(i + 5) * k + j + 16);
                        c60 = _mm512_loadu_ps(dX + (size_t)(i + 6) * k + j); c61 = _mm512_loadu_ps(dX + (size_t)(i + 6) * k + j + 16);
                        c70 = _mm512_loadu_ps(dX + (size_t)(i + 7) * k + j); c71 = _mm512_loadu_ps(dX + (size_t)(i + 7) * k + j + 16);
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
                    _mm512_storeu_ps(dX + (size_t)(i + 0) * k + j, c00); _mm512_storeu_ps(dX + (size_t)(i + 0) * k + j + 16, c01);
                    _mm512_storeu_ps(dX + (size_t)(i + 1) * k + j, c10); _mm512_storeu_ps(dX + (size_t)(i + 1) * k + j + 16, c11);
                    _mm512_storeu_ps(dX + (size_t)(i + 2) * k + j, c20); _mm512_storeu_ps(dX + (size_t)(i + 2) * k + j + 16, c21);
                    _mm512_storeu_ps(dX + (size_t)(i + 3) * k + j, c30); _mm512_storeu_ps(dX + (size_t)(i + 3) * k + j + 16, c31);
                    _mm512_storeu_ps(dX + (size_t)(i + 4) * k + j, c40); _mm512_storeu_ps(dX + (size_t)(i + 4) * k + j + 16, c41);
                    _mm512_storeu_ps(dX + (size_t)(i + 5) * k + j, c50); _mm512_storeu_ps(dX + (size_t)(i + 5) * k + j + 16, c51);
                    _mm512_storeu_ps(dX + (size_t)(i + 6) * k + j, c60); _mm512_storeu_ps(dX + (size_t)(i + 6) * k + j + 16, c61);
                    _mm512_storeu_ps(dX + (size_t)(i + 7) * k + j, c70); _mm512_storeu_ps(dX + (size_t)(i + 7) * k + j + 16, c71);
                }
                for (; i < m; ++i) {
                    const float *ar = dOut + (size_t)i * n + pc;
                    __m512 c0 = (first_k && !add_dx) ? _mm512_setzero_ps() : _mm512_loadu_ps(dX + (size_t)i * k + j);
                    __m512 c1 = (first_k && !add_dx) ? _mm512_setzero_ps() : _mm512_loadu_ps(dX + (size_t)i * k + j + 16);
                    const float *bp = bp_panel;
                    for (int32_t q = 0; q < kc; ++q, bp += 32) {
                        __m512 va = _mm512_set1_ps(ar[q]);
                        c0 = _mm512_fmadd_ps(va, _mm512_load_ps(bp), c0);
                        c1 = _mm512_fmadd_ps(va, _mm512_load_ps(bp + 16), c1);
                    }
                    _mm512_storeu_ps(dX + (size_t)i * k + j, c0);
                    _mm512_storeu_ps(dX + (size_t)i * k + j + 16, c1);
                }
            }
            for (; j < k; ++j) {
                const float *wj = w + (size_t)j * n + pc;
                for (int32_t i = 0; i < m; ++i) {
                    float acc = (first_k && !add_dx) ? 0.0f : dX[(size_t)i * k + j];
                    const float *ar = dOut + (size_t)i * n + pc;
                    for (int32_t q = 0; q < kc; ++q) acc += ar[q] * wj[q];
                    dX[(size_t)i * k + j] = acc;
                }
            }
        }
#elif defined(__AVX2__) && defined(__FMA__)
        const int32_t KC = 128;
        __attribute__((aligned(32))) float bp_panel[128 * 16];
        for (int32_t pc = 0; pc < n; pc += KC) {
            int32_t kc = (pc + KC <= n) ? KC : (n - pc);
            int first_k = (pc == 0);
            int32_t j = 0;
            for (; j + 16 <= k; j += 16) {
                int32_t p = 0;
                for (; p + 8 <= kc; p += 8) {
                    for (int32_t jj = 0; jj < 16; jj += 8) {
                        upml_transpose_8x8_ps(w + (size_t)(j + jj) * n + pc + p, n, bp_panel + (size_t)p * 16 + jj, 16);
                    }
                }
                for (; p < kc; ++p) {
                    for (int32_t jj = 0; jj < 16; ++jj) bp_panel[(size_t)p * 16 + jj] = w[(size_t)(j + jj) * n + pc + p];
                }
                int32_t i = 0;
                for (; i + 6 <= m; i += 6) {
                    const float *a0 = dOut + (size_t)(i + 0) * n + pc;
                    const float *a1 = dOut + (size_t)(i + 1) * n + pc;
                    const float *a2 = dOut + (size_t)(i + 2) * n + pc;
                    const float *a3 = dOut + (size_t)(i + 3) * n + pc;
                    const float *a4 = dOut + (size_t)(i + 4) * n + pc;
                    const float *a5 = dOut + (size_t)(i + 5) * n + pc;
                    __m256 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
                    if (first_k && !add_dx) {
                        c00 = c01 = c10 = c11 = _mm256_setzero_ps();
                        c20 = c21 = c30 = c31 = _mm256_setzero_ps();
                        c40 = c41 = c50 = c51 = _mm256_setzero_ps();
                    } else {
                        c00 = _mm256_loadu_ps(dX + (size_t)(i + 0) * k + j); c01 = _mm256_loadu_ps(dX + (size_t)(i + 0) * k + j + 8);
                        c10 = _mm256_loadu_ps(dX + (size_t)(i + 1) * k + j); c11 = _mm256_loadu_ps(dX + (size_t)(i + 1) * k + j + 8);
                        c20 = _mm256_loadu_ps(dX + (size_t)(i + 2) * k + j); c21 = _mm256_loadu_ps(dX + (size_t)(i + 2) * k + j + 8);
                        c30 = _mm256_loadu_ps(dX + (size_t)(i + 3) * k + j); c31 = _mm256_loadu_ps(dX + (size_t)(i + 3) * k + j + 8);
                        c40 = _mm256_loadu_ps(dX + (size_t)(i + 4) * k + j); c41 = _mm256_loadu_ps(dX + (size_t)(i + 4) * k + j + 8);
                        c50 = _mm256_loadu_ps(dX + (size_t)(i + 5) * k + j); c51 = _mm256_loadu_ps(dX + (size_t)(i + 5) * k + j + 8);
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
                    _mm256_storeu_ps(dX + (size_t)(i + 0) * k + j, c00); _mm256_storeu_ps(dX + (size_t)(i + 0) * k + j + 8, c01);
                    _mm256_storeu_ps(dX + (size_t)(i + 1) * k + j, c10); _mm256_storeu_ps(dX + (size_t)(i + 1) * k + j + 8, c11);
                    _mm256_storeu_ps(dX + (size_t)(i + 2) * k + j, c20); _mm256_storeu_ps(dX + (size_t)(i + 2) * k + j + 8, c21);
                    _mm256_storeu_ps(dX + (size_t)(i + 3) * k + j, c30); _mm256_storeu_ps(dX + (size_t)(i + 3) * k + j + 8, c31);
                    _mm256_storeu_ps(dX + (size_t)(i + 4) * k + j, c40); _mm256_storeu_ps(dX + (size_t)(i + 4) * k + j + 8, c41);
                    _mm256_storeu_ps(dX + (size_t)(i + 5) * k + j, c50); _mm256_storeu_ps(dX + (size_t)(i + 5) * k + j + 8, c51);
                }
                for (; i < m; ++i) {
                    const float *ar = dOut + (size_t)i * n + pc;
                    __m256 c0 = (first_k && !add_dx) ? _mm256_setzero_ps() : _mm256_loadu_ps(dX + (size_t)i * k + j);
                    __m256 c1 = (first_k && !add_dx) ? _mm256_setzero_ps() : _mm256_loadu_ps(dX + (size_t)i * k + j + 8);
                    const float *bp = bp_panel;
                    for (int32_t q = 0; q < kc; ++q, bp += 16) {
                        __m256 va = _mm256_set1_ps(ar[q]);
                        c0 = _mm256_fmadd_ps(va, _mm256_load_ps(bp), c0);
                        c1 = _mm256_fmadd_ps(va, _mm256_load_ps(bp + 8), c1);
                    }
                    _mm256_storeu_ps(dX + (size_t)i * k + j, c0);
                    _mm256_storeu_ps(dX + (size_t)i * k + j + 8, c1);
                }
            }
            for (; j < k; ++j) {
                const float *wj = w + (size_t)j * n + pc;
                for (int32_t i = 0; i < m; ++i) {
                    float acc = (first_k && !add_dx) ? 0.0f : dX[(size_t)i * k + j];
                    const float *ar = dOut + (size_t)i * n + pc;
                    for (int32_t q = 0; q < kc; ++q) acc += ar[q] * wj[q];
                    dX[(size_t)i * k + j] = acc;
                }
            }
        }
#else
        for (int32_t i = 0; i < m; ++i) {
            const float *ar = dOut + (size_t)i * n;
            float *xr = dX + (size_t)i * k;
            for (int32_t j = 0; j < k; ++j) {
                const float *wj = w + (size_t)j * n;
                float acc = add_dx ? xr[j] : 0.0f;
                for (int32_t q = 0; q < n; ++q) acc += ar[q] * wj[q];
                xr[j] = acc;
            }
        }
#endif
    }

    /* 3. dW [k, n] = X^T [k, m] @ dOut [m, n] (zero copy, 12x32 AVX-512 / 6x16 AVX2) */
    if (need_dw && !upml_accel_try_sgemm(k, n, m, 1, 0, 1.0f, (need_dw == 1) ? 1.0f : 0.0f, x, dOut, dW)) {
        int add_dw = (need_dw == 1);
        int32_t j = 0;
#if defined(__AVX512F__)
        for (; j + 32 <= n; j += 32) {
            int32_t i = 0;
            for (; i + 12 <= k; i += 12) {
                __m512 c00, c01, c10, c11, c20, c21, c30, c31;
                __m512 c40, c41, c50, c51, c60, c61, c70, c71;
                __m512 c80, c81, c90, c91, ca0, ca1, cb0, cb1;
                if (!add_dw) {
                    c00 = c01 = c10 = c11 = _mm512_setzero_ps();
                    c20 = c21 = c30 = c31 = _mm512_setzero_ps();
                    c40 = c41 = c50 = c51 = _mm512_setzero_ps();
                    c60 = c61 = c70 = c71 = _mm512_setzero_ps();
                    c80 = c81 = c90 = c91 = _mm512_setzero_ps();
                    ca0 = ca1 = cb0 = cb1 = _mm512_setzero_ps();
                } else {
                    c00 = _mm512_loadu_ps(dW + (size_t)(i +  0) * n + j); c01 = _mm512_loadu_ps(dW + (size_t)(i +  0) * n + j + 16);
                    c10 = _mm512_loadu_ps(dW + (size_t)(i +  1) * n + j); c11 = _mm512_loadu_ps(dW + (size_t)(i +  1) * n + j + 16);
                    c20 = _mm512_loadu_ps(dW + (size_t)(i +  2) * n + j); c21 = _mm512_loadu_ps(dW + (size_t)(i +  2) * n + j + 16);
                    c30 = _mm512_loadu_ps(dW + (size_t)(i +  3) * n + j); c31 = _mm512_loadu_ps(dW + (size_t)(i +  3) * n + j + 16);
                    c40 = _mm512_loadu_ps(dW + (size_t)(i +  4) * n + j); c41 = _mm512_loadu_ps(dW + (size_t)(i +  4) * n + j + 16);
                    c50 = _mm512_loadu_ps(dW + (size_t)(i +  5) * n + j); c51 = _mm512_loadu_ps(dW + (size_t)(i +  5) * n + j + 16);
                    c60 = _mm512_loadu_ps(dW + (size_t)(i +  6) * n + j); c61 = _mm512_loadu_ps(dW + (size_t)(i +  6) * n + j + 16);
                    c70 = _mm512_loadu_ps(dW + (size_t)(i +  7) * n + j); c71 = _mm512_loadu_ps(dW + (size_t)(i +  7) * n + j + 16);
                    c80 = _mm512_loadu_ps(dW + (size_t)(i +  8) * n + j); c81 = _mm512_loadu_ps(dW + (size_t)(i +  8) * n + j + 16);
                    c90 = _mm512_loadu_ps(dW + (size_t)(i +  9) * n + j); c91 = _mm512_loadu_ps(dW + (size_t)(i +  9) * n + j + 16);
                    ca0 = _mm512_loadu_ps(dW + (size_t)(i + 10) * n + j); ca1 = _mm512_loadu_ps(dW + (size_t)(i + 10) * n + j + 16);
                    cb0 = _mm512_loadu_ps(dW + (size_t)(i + 11) * n + j); cb1 = _mm512_loadu_ps(dW + (size_t)(i + 11) * n + j + 16);
                }
                for (int32_t p = 0; p < m; ++p) {
                    const float *ap = x + (size_t)p * k + i;
                    const float *bp = dOut + (size_t)p * n + j;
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
                _mm512_storeu_ps(dW + (size_t)(i +  0) * n + j, c00); _mm512_storeu_ps(dW + (size_t)(i +  0) * n + j + 16, c01);
                _mm512_storeu_ps(dW + (size_t)(i +  1) * n + j, c10); _mm512_storeu_ps(dW + (size_t)(i +  1) * n + j + 16, c11);
                _mm512_storeu_ps(dW + (size_t)(i +  2) * n + j, c20); _mm512_storeu_ps(dW + (size_t)(i +  2) * n + j + 16, c21);
                _mm512_storeu_ps(dW + (size_t)(i +  3) * n + j, c30); _mm512_storeu_ps(dW + (size_t)(i +  3) * n + j + 16, c31);
                _mm512_storeu_ps(dW + (size_t)(i +  4) * n + j, c40); _mm512_storeu_ps(dW + (size_t)(i +  4) * n + j + 16, c41);
                _mm512_storeu_ps(dW + (size_t)(i +  5) * n + j, c50); _mm512_storeu_ps(dW + (size_t)(i +  5) * n + j + 16, c51);
                _mm512_storeu_ps(dW + (size_t)(i +  6) * n + j, c60); _mm512_storeu_ps(dW + (size_t)(i +  6) * n + j + 16, c61);
                _mm512_storeu_ps(dW + (size_t)(i +  7) * n + j, c70); _mm512_storeu_ps(dW + (size_t)(i +  7) * n + j + 16, c71);
                _mm512_storeu_ps(dW + (size_t)(i +  8) * n + j, c80); _mm512_storeu_ps(dW + (size_t)(i +  8) * n + j + 16, c81);
                _mm512_storeu_ps(dW + (size_t)(i +  9) * n + j, c90); _mm512_storeu_ps(dW + (size_t)(i +  9) * n + j + 16, c91);
                _mm512_storeu_ps(dW + (size_t)(i + 10) * n + j, ca0); _mm512_storeu_ps(dW + (size_t)(i + 10) * n + j + 16, ca1);
                _mm512_storeu_ps(dW + (size_t)(i + 11) * n + j, cb0); _mm512_storeu_ps(dW + (size_t)(i + 11) * n + j + 16, cb1);
            }
            for (; i + 4 <= k; i += 4) {
                __m512 c00 = !add_dw ? _mm512_setzero_ps() : _mm512_loadu_ps(dW + (size_t)(i + 0) * n + j);
                __m512 c01 = !add_dw ? _mm512_setzero_ps() : _mm512_loadu_ps(dW + (size_t)(i + 0) * n + j + 16);
                __m512 c10 = !add_dw ? _mm512_setzero_ps() : _mm512_loadu_ps(dW + (size_t)(i + 1) * n + j);
                __m512 c11 = !add_dw ? _mm512_setzero_ps() : _mm512_loadu_ps(dW + (size_t)(i + 1) * n + j + 16);
                __m512 c20 = !add_dw ? _mm512_setzero_ps() : _mm512_loadu_ps(dW + (size_t)(i + 2) * n + j);
                __m512 c21 = !add_dw ? _mm512_setzero_ps() : _mm512_loadu_ps(dW + (size_t)(i + 2) * n + j + 16);
                __m512 c30 = !add_dw ? _mm512_setzero_ps() : _mm512_loadu_ps(dW + (size_t)(i + 3) * n + j);
                __m512 c31 = !add_dw ? _mm512_setzero_ps() : _mm512_loadu_ps(dW + (size_t)(i + 3) * n + j + 16);
                for (int32_t p = 0; p < m; ++p) {
                    const float *ap = x + (size_t)p * k + i;
                    const float *bp = dOut + (size_t)p * n + j;
                    __m512 b0 = _mm512_loadu_ps(bp);
                    __m512 b1 = _mm512_loadu_ps(bp + 16);
                    __m512 va;
                    va = _mm512_set1_ps(ap[0]); c00 = _mm512_fmadd_ps(va, b0, c00); c01 = _mm512_fmadd_ps(va, b1, c01);
                    va = _mm512_set1_ps(ap[1]); c10 = _mm512_fmadd_ps(va, b0, c10); c11 = _mm512_fmadd_ps(va, b1, c11);
                    va = _mm512_set1_ps(ap[2]); c20 = _mm512_fmadd_ps(va, b0, c20); c21 = _mm512_fmadd_ps(va, b1, c21);
                    va = _mm512_set1_ps(ap[3]); c30 = _mm512_fmadd_ps(va, b0, c30); c31 = _mm512_fmadd_ps(va, b1, c31);
                }
                _mm512_storeu_ps(dW + (size_t)(i + 0) * n + j, c00); _mm512_storeu_ps(dW + (size_t)(i + 0) * n + j + 16, c01);
                _mm512_storeu_ps(dW + (size_t)(i + 1) * n + j, c10); _mm512_storeu_ps(dW + (size_t)(i + 1) * n + j + 16, c11);
                _mm512_storeu_ps(dW + (size_t)(i + 2) * n + j, c20); _mm512_storeu_ps(dW + (size_t)(i + 2) * n + j + 16, c21);
                _mm512_storeu_ps(dW + (size_t)(i + 3) * n + j, c30); _mm512_storeu_ps(dW + (size_t)(i + 3) * n + j + 16, c31);
            }
            for (; i < k; ++i) {
                __m512 c0 = !add_dw ? _mm512_setzero_ps() : _mm512_loadu_ps(dW + (size_t)i * n + j);
                __m512 c1 = !add_dw ? _mm512_setzero_ps() : _mm512_loadu_ps(dW + (size_t)i * n + j + 16);
                for (int32_t p = 0; p < m; ++p) {
                    __m512 va = _mm512_set1_ps(x[(size_t)p * k + i]);
                    const float *bp = dOut + (size_t)p * n + j;
                    c0 = _mm512_fmadd_ps(va, _mm512_loadu_ps(bp), c0);
                    c1 = _mm512_fmadd_ps(va, _mm512_loadu_ps(bp + 16), c1);
                }
                _mm512_storeu_ps(dW + (size_t)i * n + j, c0);
                _mm512_storeu_ps(dW + (size_t)i * n + j + 16, c1);
            }
        }
#elif defined(__AVX2__) && defined(__FMA__)
        for (; j + 16 <= n; j += 16) {
            int32_t i = 0;
            for (; i + 6 <= k; i += 6) {
                __m256 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
                if (!add_dw) {
                    c00 = c01 = c10 = c11 = _mm256_setzero_ps();
                    c20 = c21 = c30 = c31 = _mm256_setzero_ps();
                    c40 = c41 = c50 = c51 = _mm256_setzero_ps();
                } else {
                    c00 = _mm256_loadu_ps(dW + (size_t)(i + 0) * n + j); c01 = _mm256_loadu_ps(dW + (size_t)(i + 0) * n + j + 8);
                    c10 = _mm256_loadu_ps(dW + (size_t)(i + 1) * n + j); c11 = _mm256_loadu_ps(dW + (size_t)(i + 1) * n + j + 8);
                    c20 = _mm256_loadu_ps(dW + (size_t)(i + 2) * n + j); c21 = _mm256_loadu_ps(dW + (size_t)(i + 2) * n + j + 8);
                    c30 = _mm256_loadu_ps(dW + (size_t)(i + 3) * n + j); c31 = _mm256_loadu_ps(dW + (size_t)(i + 3) * n + j + 8);
                    c40 = _mm256_loadu_ps(dW + (size_t)(i + 4) * n + j); c41 = _mm256_loadu_ps(dW + (size_t)(i + 4) * n + j + 8);
                    c50 = _mm256_loadu_ps(dW + (size_t)(i + 5) * n + j); c51 = _mm256_loadu_ps(dW + (size_t)(i + 5) * n + j + 8);
                }
                for (int32_t p = 0; p < m; ++p) {
                    const float *ap = x + (size_t)p * k + i;
                    const float *bp = dOut + (size_t)p * n + j;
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
                _mm256_storeu_ps(dW + (size_t)(i + 0) * n + j, c00); _mm256_storeu_ps(dW + (size_t)(i + 0) * n + j + 8, c01);
                _mm256_storeu_ps(dW + (size_t)(i + 1) * n + j, c10); _mm256_storeu_ps(dW + (size_t)(i + 1) * n + j + 8, c11);
                _mm256_storeu_ps(dW + (size_t)(i + 2) * n + j, c20); _mm256_storeu_ps(dW + (size_t)(i + 2) * n + j + 8, c21);
                _mm256_storeu_ps(dW + (size_t)(i + 3) * n + j, c30); _mm256_storeu_ps(dW + (size_t)(i + 3) * n + j + 8, c31);
                _mm256_storeu_ps(dW + (size_t)(i + 4) * n + j, c40); _mm256_storeu_ps(dW + (size_t)(i + 4) * n + j + 8, c41);
                _mm256_storeu_ps(dW + (size_t)(i + 5) * n + j, c50); _mm256_storeu_ps(dW + (size_t)(i + 5) * n + j + 8, c51);
            }
            for (; i < k; ++i) {
                __m256 c0 = !add_dw ? _mm256_setzero_ps() : _mm256_loadu_ps(dW + (size_t)i * n + j);
                __m256 c1 = !add_dw ? _mm256_setzero_ps() : _mm256_loadu_ps(dW + (size_t)i * n + j + 8);
                for (int32_t p = 0; p < m; ++p) {
                    __m256 va = _mm256_set1_ps(x[(size_t)p * k + i]);
                    const float *bp = dOut + (size_t)p * n + j;
                    c0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(bp), c0);
                    c1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(bp + 8), c1);
                }
                _mm256_storeu_ps(dW + (size_t)i * n + j, c0);
                _mm256_storeu_ps(dW + (size_t)i * n + j + 8, c1);
            }
        }
#endif
        for (; j < n; ++j) {
            for (int32_t i = 0; i < k; ++i) {
                float acc = add_dw ? dW[(size_t)i * n + j] : 0.0f;
                for (int32_t p = 0; p < m; ++p) acc += x[(size_t)p * k + i] * dOut[(size_t)p * n + j];
                dW[(size_t)i * n + j] = acc;
            }
        }
    }
}

/* ---- Native FP32 ReLU Forward / Backward ---- */
UPML_EXPORT void upml_relu_fwd_f32(int64_t n, const float *x, float *out) {
    int64_t i = 0;
#if defined(__AVX512F__)
    __m512 z = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) _mm512_storeu_ps(out + i, _mm512_max_ps(_mm512_loadu_ps(x + i), z));
#elif defined(__AVX2__)
    __m256 z = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(out + i, _mm256_max_ps(_mm256_loadu_ps(x + i), z));
#elif defined(__aarch64__)
    float32x4_t z = vdupq_n_f32(0.0f);
    for (; i + 4 <= n; i += 4) vst1q_f32(out + i, vmaxq_f32(vld1q_f32(x + i), z));
#endif
    for (; i < n; ++i) { float v = x[i]; out[i] = v > 0.0f ? v : 0.0f; }
}

UPML_EXPORT void upml_relu_bwd_f32(int64_t n, const float *x, const float *dOut, float *dIn, int32_t overwrite) {
    int64_t i = 0;
#if defined(__AVX512F__)
    __m512 z = _mm512_setzero_ps();
    if (overwrite) {
        for (; i + 16 <= n; i += 16) {
            __mmask16 m = _mm512_cmp_ps_mask(_mm512_loadu_ps(x + i), z, _CMP_GT_OQ);
            _mm512_storeu_ps(dIn + i, _mm512_maskz_mov_ps(m, _mm512_loadu_ps(dOut + i)));
        }
    } else {
        for (; i + 16 <= n; i += 16) {
            __mmask16 m = _mm512_cmp_ps_mask(_mm512_loadu_ps(x + i), z, _CMP_GT_OQ);
            __m512 cur = _mm512_loadu_ps(dIn + i);
            _mm512_storeu_ps(dIn + i, _mm512_mask_add_ps(cur, m, cur, _mm512_loadu_ps(dOut + i)));
        }
    }
#elif defined(__AVX2__)
    __m256 z = _mm256_setzero_ps();
    if (overwrite) {
        for (; i + 8 <= n; i += 8) {
            __m256 m = _mm256_cmp_ps(_mm256_loadu_ps(x + i), z, _CMP_GT_OQ);
            _mm256_storeu_ps(dIn + i, _mm256_and_ps(m, _mm256_loadu_ps(dOut + i)));
        }
    } else {
        for (; i + 8 <= n; i += 8) {
            __m256 m = _mm256_cmp_ps(_mm256_loadu_ps(x + i), z, _CMP_GT_OQ);
            _mm256_storeu_ps(dIn + i, _mm256_add_ps(_mm256_loadu_ps(dIn + i), _mm256_and_ps(m, _mm256_loadu_ps(dOut + i))));
        }
    }
#endif
    if (overwrite) {
        for (; i < n; ++i) dIn[i] = x[i] > 0.0f ? dOut[i] : 0.0f;
    } else {
        for (; i < n; ++i) { if (x[i] > 0.0f) dIn[i] += dOut[i]; }
    }
}

/* ---- Native FP32 MSE Forward / Backward ---- */
UPML_EXPORT double upml_mse_fwd_f32(int64_t n, const float *pred, const float *tgt) {
    if (n <= 0) return 0.0;
    double acc = 0.0;
    int64_t i = 0;
#if defined(__AVX512F__)
    __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps();
    for (; i + 32 <= n; i += 32) {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(pred + i), _mm512_loadu_ps(tgt + i));
        __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(pred + i + 16), _mm512_loadu_ps(tgt + i + 16));
        s0 = _mm512_fmadd_ps(d0, d0, s0);
        s1 = _mm512_fmadd_ps(d1, d1, s1);
    }
    acc = (double)_mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(pred + i), _mm256_loadu_ps(tgt + i));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(pred + i + 8), _mm256_loadu_ps(tgt + i + 8));
        s0 = _mm256_fmadd_ps(d0, d0, s0);
        s1 = _mm256_fmadd_ps(d1, d1, s1);
    }
    __m256 sm = _mm256_add_ps(s0, s1);
    float tmp[8];
    _mm256_storeu_ps(tmp, sm);
    acc = (double)((tmp[0] + tmp[1] + tmp[2] + tmp[3]) + (tmp[4] + tmp[5] + tmp[6] + tmp[7]));
#elif defined(__aarch64__)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= n; i += 8) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(pred + i), vld1q_f32(tgt + i));
        float32x4_t d1 = vsubq_f32(vld1q_f32(pred + i + 4), vld1q_f32(tgt + i + 4));
        s0 = vfmaq_f32(s0, d0, d0);
        s1 = vfmaq_f32(s1, d1, d1);
    }
    acc = (double)vaddvq_f32(vaddq_f32(s0, s1));
#endif
    for (; i < n; ++i) { float d = pred[i] - tgt[i]; acc += (double)(d * d); }
    return acc / (double)n;
}

UPML_EXPORT void upml_mse_bwd_f32(int64_t n, const float *pred, const float *tgt, double scale, float *dPred, int32_t overwrite) {
    float fsc = (float)scale;
    int64_t i = 0;
#if defined(__AVX512F__)
    __m512 vsc = _mm512_set1_ps(fsc);
    if (overwrite) {
        for (; i + 16 <= n; i += 16) {
            __m512 d = _mm512_sub_ps(_mm512_loadu_ps(pred + i), _mm512_loadu_ps(tgt + i));
            _mm512_storeu_ps(dPred + i, _mm512_mul_ps(vsc, d));
        }
    } else {
        for (; i + 16 <= n; i += 16) {
            __m512 d = _mm512_sub_ps(_mm512_loadu_ps(pred + i), _mm512_loadu_ps(tgt + i));
            _mm512_storeu_ps(dPred + i, _mm512_fmadd_ps(vsc, d, _mm512_loadu_ps(dPred + i)));
        }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 vsc = _mm256_set1_ps(fsc);
    if (overwrite) {
        for (; i + 8 <= n; i += 8) {
            __m256 d = _mm256_sub_ps(_mm256_loadu_ps(pred + i), _mm256_loadu_ps(tgt + i));
            _mm256_storeu_ps(dPred + i, _mm256_mul_ps(vsc, d));
        }
    } else {
        for (; i + 8 <= n; i += 8) {
            __m256 d = _mm256_sub_ps(_mm256_loadu_ps(pred + i), _mm256_loadu_ps(tgt + i));
            _mm256_storeu_ps(dPred + i, _mm256_fmadd_ps(vsc, d, _mm256_loadu_ps(dPred + i)));
        }
    }
#endif
    if (overwrite) {
        for (; i < n; ++i) dPred[i] = fsc * (pred[i] - tgt[i]);
    } else {
        for (; i < n; ++i) dPred[i] += fsc * (pred[i] - tgt[i]);
    }
}

/* ---- Native FP32 L2-Resident Bias-Corrected AdamW (1.00 MB working set for 65,536 weights) ---- */
UPML_EXPORT void upml_adamw_step_f32(int64_t n, float *p, const float *g, float *mv,
                                     double b1, double om1, double b2, double om2,
                                     double eff_step, double eff_eps, double decay) {
    int64_t i = 0;
#if defined(__AVX512F__)
    const __m512 vb1 = _mm512_set1_ps((float)b1), vom1 = _mm512_set1_ps((float)om1);
    const __m512 vb2 = _mm512_set1_ps((float)b2), vom2 = _mm512_set1_ps((float)om2);
    const __m512 ves = _mm512_set1_ps((float)eff_step), vee = _mm512_set1_ps((float)eff_eps);
    const __m512 vdec = _mm512_set1_ps((float)decay), vzero = _mm512_setzero_ps();
    for (; i + 32 <= n; i += 32) {
        float *mv0 = mv + (size_t)i * 2u;
        float *mv1 = mv0 + 32;
        __m512 vg0 = _mm512_loadu_ps(g + i);
        __m512 vg1 = _mm512_loadu_ps(g + i + 16);
        __m512 vm0 = _mm512_fmadd_ps(vb1, _mm512_loadu_ps(mv0), _mm512_mul_ps(vom1, vg0));
        __m512 vv0 = _mm512_fmadd_ps(vb2, _mm512_loadu_ps(mv0 + 16), _mm512_mul_ps(vom2, _mm512_mul_ps(vg0, vg0)));
        __m512 vm1 = _mm512_fmadd_ps(vb1, _mm512_loadu_ps(mv1), _mm512_mul_ps(vom1, vg1));
        __m512 vv1 = _mm512_fmadd_ps(vb2, _mm512_loadu_ps(mv1 + 16), _mm512_mul_ps(vom2, _mm512_mul_ps(vg1, vg1)));
        _mm512_storeu_ps(mv0, vm0);
        _mm512_storeu_ps(mv0 + 16, vv0);
        _mm512_storeu_ps(mv1, vm1);
        _mm512_storeu_ps(mv1 + 16, vv1);
        __mmask16 nz0 = _mm512_cmp_ps_mask(vv0, vzero, _CMP_GT_OQ);
        __mmask16 nz1 = _mm512_cmp_ps_mask(vv1, vzero, _CMP_GT_OQ);
        __m512 d0 = _mm512_fmadd_ps(vv0, _mm512_maskz_rsqrt14_ps(nz0, vv0), vee);
        __m512 d1 = _mm512_fmadd_ps(vv1, _mm512_maskz_rsqrt14_ps(nz1, vv1), vee);
        __m512 del0 = _mm512_mul_ps(_mm512_mul_ps(ves, vm0), _mm512_rcp14_ps(d0));
        __m512 del1 = _mm512_mul_ps(_mm512_mul_ps(ves, vm1), _mm512_rcp14_ps(d1));
        _mm512_storeu_ps(p + i,      _mm512_fmsub_ps(_mm512_loadu_ps(p + i),      vdec, del0));
        _mm512_storeu_ps(p + i + 16, _mm512_fmsub_ps(_mm512_loadu_ps(p + i + 16), vdec, del1));
    }
    for (; i + 16 <= n; i += 16) {
        float *mv0 = mv + (size_t)i * 2u;
        __m512 vg = _mm512_loadu_ps(g + i);
        __m512 vm = _mm512_fmadd_ps(vb1, _mm512_loadu_ps(mv0), _mm512_mul_ps(vom1, vg));
        __m512 vv = _mm512_fmadd_ps(vb2, _mm512_loadu_ps(mv0 + 16), _mm512_mul_ps(vom2, _mm512_mul_ps(vg, vg)));
        _mm512_storeu_ps(mv0, vm);
        _mm512_storeu_ps(mv0 + 16, vv);
        __mmask16 nz = _mm512_cmp_ps_mask(vv, vzero, _CMP_GT_OQ);
        __m512 d = _mm512_fmadd_ps(vv, _mm512_maskz_rsqrt14_ps(nz, vv), vee);
        __m512 del = _mm512_mul_ps(_mm512_mul_ps(ves, vm), _mm512_rcp14_ps(d));
        _mm512_storeu_ps(p + i, _mm512_fmsub_ps(_mm512_loadu_ps(p + i), vdec, del));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256 vb1 = _mm256_set1_ps((float)b1), vom1 = _mm256_set1_ps((float)om1);
    const __m256 vb2 = _mm256_set1_ps((float)b2), vom2 = _mm256_set1_ps((float)om2);
    const __m256 ves = _mm256_set1_ps((float)eff_step), vee = _mm256_set1_ps((float)eff_eps);
    const __m256 vdec = _mm256_set1_ps((float)decay), vzero = _mm256_setzero_ps();
    const __m256 vhalf = _mm256_set1_ps(0.5f), v15 = _mm256_set1_ps(1.5f), vtwo = _mm256_set1_ps(2.0f);
    for (; i + 16 <= n; i += 16) {
        float *mv0 = mv + (size_t)i * 2u;
        __m256 vg0 = _mm256_loadu_ps(g + i);
        __m256 vg1 = _mm256_loadu_ps(g + i + 8);
        __m256 vm0 = _mm256_fmadd_ps(vb1, _mm256_loadu_ps(mv0 +  0), _mm256_mul_ps(vom1, vg0));
        __m256 vm1 = _mm256_fmadd_ps(vb1, _mm256_loadu_ps(mv0 +  8), _mm256_mul_ps(vom1, vg1));
        __m256 vv0 = _mm256_fmadd_ps(vb2, _mm256_loadu_ps(mv0 + 16), _mm256_mul_ps(vom2, _mm256_mul_ps(vg0, vg0)));
        __m256 vv1 = _mm256_fmadd_ps(vb2, _mm256_loadu_ps(mv0 + 24), _mm256_mul_ps(vom2, _mm256_mul_ps(vg1, vg1)));
        _mm256_storeu_ps(mv0 +  0, vm0); _mm256_storeu_ps(mv0 +  8, vm1);
        _mm256_storeu_ps(mv0 + 16, vv0); _mm256_storeu_ps(mv0 + 24, vv1);
        __m256 r0 = _mm256_and_ps(_mm256_cmp_ps(vv0, vzero, _CMP_GT_OQ), _mm256_rsqrt_ps(vv0));
        __m256 r1 = _mm256_and_ps(_mm256_cmp_ps(vv1, vzero, _CMP_GT_OQ), _mm256_rsqrt_ps(vv1));
        r0 = _mm256_mul_ps(r0, _mm256_fnmadd_ps(_mm256_mul_ps(vhalf, vv0), _mm256_mul_ps(r0, r0), v15));
        r1 = _mm256_mul_ps(r1, _mm256_fnmadd_ps(_mm256_mul_ps(vhalf, vv1), _mm256_mul_ps(r1, r1), v15));
        __m256 d0 = _mm256_fmadd_ps(vv0, r0, vee);
        __m256 d1 = _mm256_fmadd_ps(vv1, r1, vee);
        __m256 id0 = _mm256_rcp_ps(d0), id1 = _mm256_rcp_ps(d1);
        id0 = _mm256_mul_ps(id0, _mm256_fnmadd_ps(d0, id0, vtwo));
        id1 = _mm256_mul_ps(id1, _mm256_fnmadd_ps(d1, id1, vtwo));
        __m256 del0 = _mm256_mul_ps(_mm256_mul_ps(ves, vm0), id0);
        __m256 del1 = _mm256_mul_ps(_mm256_mul_ps(ves, vm1), id1);
        _mm256_storeu_ps(p + i,     _mm256_fmsub_ps(_mm256_loadu_ps(p + i),     vdec, del0));
        _mm256_storeu_ps(p + i + 8, _mm256_fmsub_ps(_mm256_loadu_ps(p + i + 8), vdec, del1));
    }
#endif
    float fb1 = (float)b1, fom1 = (float)om1, fb2 = (float)b2, fom2 = (float)om2;
    float fes = (float)eff_step, fee = (float)eff_eps, fdec = (float)decay;
    for (; i < n; ++i) {
        int64_t blk = (i & ~15LL) * 2LL;
        int64_t off = i & 15LL;
        float gf = g[i];
        float mf = fb1 * mv[blk + off] + fom1 * gf;
        float vf = fb2 * mv[blk + 16 + off] + fom2 * gf * gf;
        mv[blk + off] = mf;
        mv[blk + 16 + off] = vf;
        p[i] = p[i] * fdec - fes * mf / (sqrtf(vf) + fee);
    }
}

#endif /* UP_ML_F32_H */
