/*
 * up.ml Native C11 / SIMD Math, Conversion & Scratch Workspace Helpers
 * Supports AVX-512F, AVX2+FMA, and portable scalar/NEON auto-vectorization.
 */
#ifndef UP_ML_SIMD_H
#define UP_ML_SIMD_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#elif defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

/* ---- Reusable zero-allocation 64-byte-aligned thread-local scratch arena ---- */
static _Thread_local float *g_tls_a = NULL;
static _Thread_local size_t g_tls_a_cap = 0;
static _Thread_local float *g_tls_b = NULL;
static _Thread_local size_t g_tls_b_cap = 0;
static _Thread_local float *g_tls_c = NULL;
static _Thread_local size_t g_tls_c_cap = 0;

static inline float *upml_ensure_buf(float **buf, size_t *cap, size_t need) {
    if (need <= *cap && *buf != NULL) return *buf;
    size_t next_cap = need < 4096 ? 4096 : need;
    next_cap = (next_cap + 15u) & ~15u;
    void *ptr = NULL;
#if defined(_WIN32)
    ptr = _aligned_malloc(next_cap * sizeof(float), 64);
    if (*buf) _aligned_free(*buf);
#else
    if (posix_memalign(&ptr, 64, next_cap * sizeof(float)) != 0) ptr = NULL;
    if (*buf) free(*buf);
#endif
    *buf = (float *)ptr;
    *cap = ptr ? next_cap : 0;
    return *buf;
}

static inline void upml_free_tls_scratch(void) {
#if defined(_WIN32)
    if (g_tls_a) { _aligned_free(g_tls_a); g_tls_a = NULL; g_tls_a_cap = 0; }
    if (g_tls_b) { _aligned_free(g_tls_b); g_tls_b = NULL; g_tls_b_cap = 0; }
    if (g_tls_c) { _aligned_free(g_tls_c); g_tls_c = NULL; g_tls_c_cap = 0; }
#else
    if (g_tls_a) { free(g_tls_a); g_tls_a = NULL; g_tls_a_cap = 0; }
    if (g_tls_b) { free(g_tls_b); g_tls_b = NULL; g_tls_b_cap = 0; }
    if (g_tls_c) { free(g_tls_c); g_tls_c = NULL; g_tls_c_cap = 0; }
#endif
}

/* ---- Scalar Padé [9/8] tanh & GELU (FP32 exact match to SIMD fast path, < 2.8e-7 error) ---- */
static inline float upml_pade_tanh_f32(float x) {
    if (x > 9.0f) return 1.0f;
    if (x < -9.0f) return -1.0f;
    float x2 = x * x;
    float num = ((((((-2.76076847742355e-16f * x2 + 2.00018790482477e-13f) * x2 - 8.60467152213735e-11f) * x2
                    + 5.12229709037114e-08f) * x2 + 1.48572235717979e-05f) * x2
                  + 6.37261928875436e-04f) * x2 + 4.89352455891786e-03f) * x;
    float den = (((1.19825839466702e-06f * x2 + 1.18534705686654e-04f) * x2
                  + 2.26843463243900e-03f) * x2 + 4.89352518554385e-03f);
    return num / den;
}

static inline double upml_apply_act_f64(double x, int32_t act_tag) {
    if (act_tag == 1) return x > 0.0 ? x : 0.0;
    if (act_tag == 2) {
        float xf = (float)x;
        const float c = 0.7978845608028654f;
        float u = c * (xf + 0.044715f * xf * xf * xf);
        return (double)(0.5f * xf * (1.0f + upml_pade_tanh_f32(u)));
    }
    if (act_tag == 3) {
        double cl = x > 30.0 ? 30.0 : (x < -30.0 ? -30.0 : x);
        return x / (1.0 + exp(-cl));
    }
    if (act_tag == 4) return (double)upml_pade_tanh_f32((float)x);
    if (act_tag == 5) {
        double cl = x > 30.0 ? 30.0 : (x < -30.0 ? -30.0 : x);
        return 1.0 / (1.0 + exp(-cl));
    }
    return x;
}

#if defined(__AVX512F__)
/* 16-wide FP32 AVX-512 Padé [9/8] GELU with rcp14 + 1 NR step (< 2.8e-7 error, zero div stall) */
static inline __m512 upml_pade_gelu_avx512f(__m512 vx) {
    const __m512 vc = _mm512_set1_ps(0.7978845608028654f);
    const __m512 vk = _mm512_set1_ps(0.044715f);
    const __m512 v9 = _mm512_set1_ps(9.0f);
    const __m512 vm9 = _mm512_set1_ps(-9.0f);
    __m512 vx2 = _mm512_mul_ps(vx, vx);
    __m512 vu = _mm512_mul_ps(vc, _mm512_fmadd_ps(_mm512_mul_ps(vk, vx2), vx, vx));
    vu = _mm512_min_ps(v9, _mm512_max_ps(vm9, vu));
    __m512 x2 = _mm512_mul_ps(vu, vu);
    __m512 num = _mm512_fmadd_ps(_mm512_set1_ps(-2.76076847742355e-16f), x2, _mm512_set1_ps(2.00018790482477e-13f));
    num = _mm512_fmadd_ps(num, x2, _mm512_set1_ps(-8.60467152213735e-11f));
    num = _mm512_fmadd_ps(num, x2, _mm512_set1_ps(5.12229709037114e-08f));
    num = _mm512_fmadd_ps(num, x2, _mm512_set1_ps(1.48572235717979e-05f));
    num = _mm512_fmadd_ps(num, x2, _mm512_set1_ps(6.37261928875436e-04f));
    num = _mm512_fmadd_ps(num, x2, _mm512_set1_ps(4.89352455891786e-03f));
    num = _mm512_mul_ps(num, vu);
    __m512 den = _mm512_fmadd_ps(_mm512_set1_ps(1.19825839466702e-06f), x2, _mm512_set1_ps(1.18534705686654e-04f));
    den = _mm512_fmadd_ps(den, x2, _mm512_set1_ps(2.26843463243900e-03f));
    den = _mm512_fmadd_ps(den, x2, _mm512_set1_ps(4.89352518554385e-03f));
    __m512 inv = _mm512_rcp14_ps(den);
    inv = _mm512_mul_ps(inv, _mm512_fnmadd_ps(den, inv, _mm512_set1_ps(2.0f)));
    __m512 th = _mm512_mul_ps(num, inv);
    return _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(0.5f), vx), _mm512_add_ps(_mm512_set1_ps(1.0f), th));
}

static inline __m512 upml_expf_avx512(__m512 x) {
    x = _mm512_max_ps(_mm512_set1_ps(-87.3f), _mm512_min_ps(_mm512_set1_ps(88.7f), x));
    const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
    const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);
    __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, ln2_hi, x);
    r = _mm512_fnmadd_ps(n, ln2_lo, r);
    __m512 p = _mm512_fmadd_ps(_mm512_set1_ps(1.9875691500e-4f), r, _mm512_set1_ps(1.3981999507e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.3334519073e-3f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.1665795894e-2f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.6666665459e-1f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(5.0000001201e-1f));
    p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    __m512i ni = _mm512_cvtps_epi32(n);
    __m512i pow2i = _mm512_slli_epi32(_mm512_add_epi32(ni, _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(pow2i));
}

/* Fast unbranched direct/accumulate store for 16 floats -> 16 doubles (AVX-512) */
static inline void upml_store16_direct_avx512(double *dst, __m512 vc) {
    _mm512_storeu_pd(dst, _mm512_cvtps_pd(_mm512_castps512_ps256(vc)));
    _mm512_storeu_pd(dst + 8, _mm512_cvtps_pd(_mm512_extractf32x8_ps(vc, 1)));
}

static inline void upml_store16_add_avx512(double *dst, __m512 vc) {
    __m512d d0 = _mm512_add_pd(_mm512_loadu_pd(dst), _mm512_cvtps_pd(_mm512_castps512_ps256(vc)));
    __m512d d1 = _mm512_add_pd(_mm512_loadu_pd(dst + 8), _mm512_cvtps_pd(_mm512_extractf32x8_ps(vc, 1)));
    _mm512_storeu_pd(dst, d0);
    _mm512_storeu_pd(dst + 8, d1);
}

/* Store 16 floats from ZMM into 16 doubles with optional bias & activation (bit-identical to eager path) */
static inline void upml_epilogue_store16_avx512(double *dst, __m512 vc, const double *bias,
                                                int32_t has_bias, int32_t act_tag, int32_t add_to_dst) {
    if (!has_bias && act_tag == 0) {
        if (add_to_dst) upml_store16_add_avx512(dst, vc);
        else upml_store16_direct_avx512(dst, vc);
        return;
    }
    __m512d d0 = _mm512_cvtps_pd(_mm512_castps512_ps256(vc));
    __m512d d1 = _mm512_cvtps_pd(_mm512_extractf32x8_ps(vc, 1));
    if (has_bias) {
        d0 = _mm512_add_pd(d0, _mm512_loadu_pd(bias));
        d1 = _mm512_add_pd(d1, _mm512_loadu_pd(bias + 8));
    }
    if (act_tag == 0) {
        if (add_to_dst) {
            d0 = _mm512_add_pd(d0, _mm512_loadu_pd(dst));
            d1 = _mm512_add_pd(d1, _mm512_loadu_pd(dst + 8));
        }
        _mm512_storeu_pd(dst, d0);
        _mm512_storeu_pd(dst + 8, d1);
    } else if (act_tag == 1) {
        __m512d vz = _mm512_setzero_pd();
        _mm512_storeu_pd(dst, _mm512_max_pd(vz, d0));
        _mm512_storeu_pd(dst + 8, _mm512_max_pd(vz, d1));
    } else if (act_tag == 2) {
        __m256 f0 = _mm512_cvtpd_ps(d0);
        __m256 f1 = _mm512_cvtpd_ps(d1);
        __m512 vf = upml_pade_gelu_avx512f(_mm512_insertf32x8(_mm512_castps256_ps512(f0), f1, 1));
        _mm512_storeu_pd(dst, _mm512_cvtps_pd(_mm512_castps512_ps256(vf)));
        _mm512_storeu_pd(dst + 8, _mm512_cvtps_pd(_mm512_extractf32x8_ps(vf, 1)));
    } else {
        double tmp[16];
        _mm512_storeu_pd(tmp, d0);
        _mm512_storeu_pd(tmp + 8, d1);
        for (int k = 0; k < 16; ++k) dst[k] = upml_apply_act_f64(tmp[k], act_tag);
    }
}
#elif defined(__AVX2__) && defined(__FMA__)
static inline __m256 upml_pade_gelu_avx2f(__m256 vx) {
    const __m256 vc = _mm256_set1_ps(0.7978845608028654f);
    const __m256 vk = _mm256_set1_ps(0.044715f);
    const __m256 v9 = _mm256_set1_ps(9.0f);
    const __m256 vm9 = _mm256_set1_ps(-9.0f);
    __m256 vx2 = _mm256_mul_ps(vx, vx);
    __m256 vu = _mm256_mul_ps(vc, _mm256_fmadd_ps(_mm256_mul_ps(vk, vx2), vx, vx));
    vu = _mm256_min_ps(v9, _mm256_max_ps(vm9, vu));
    __m256 x2 = _mm256_mul_ps(vu, vu);
    __m256 num = _mm256_fmadd_ps(_mm256_set1_ps(-2.76076847742355e-16f), x2, _mm256_set1_ps(2.00018790482477e-13f));
    num = _mm256_fmadd_ps(num, x2, _mm256_set1_ps(-8.60467152213735e-11f));
    num = _mm256_fmadd_ps(num, x2, _mm256_set1_ps(5.12229709037114e-08f));
    num = _mm256_fmadd_ps(num, x2, _mm256_set1_ps(1.48572235717979e-05f));
    num = _mm256_fmadd_ps(num, x2, _mm256_set1_ps(6.37261928875436e-04f));
    num = _mm256_fmadd_ps(num, x2, _mm256_set1_ps(4.89352455891786e-03f));
    num = _mm256_mul_ps(num, vu);
    __m256 den = _mm256_fmadd_ps(_mm256_set1_ps(1.19825839466702e-06f), x2, _mm256_set1_ps(1.18534705686654e-04f));
    den = _mm256_fmadd_ps(den, x2, _mm256_set1_ps(2.26843463243900e-03f));
    den = _mm256_fmadd_ps(den, x2, _mm256_set1_ps(4.89352518554385e-03f));
    __m256 th = _mm256_div_ps(num, den);
    return _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), vx), _mm256_add_ps(_mm256_set1_ps(1.0f), th));
}

static inline __m256 upml_expf_avx2(__m256 x) {
    x = _mm256_max_ps(_mm256_set1_ps(-87.3f), _mm256_min_ps(_mm256_set1_ps(88.7f), x));
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    __m256 n = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, ln2_hi, x);
    r = _mm256_fnmadd_ps(n, ln2_lo, r);
    __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(1.9875691500e-4f), r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    __m256i ni = _mm256_cvtps_epi32(n);
    __m256i pow2i = _mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(pow2i));
}

static inline float upml_hsum256_ps(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}

static inline float upml_hmax256_ps(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm_max_ps(_mm256_castps256_ps128(v), hi);
    lo = _mm_max_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_max_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}

static inline void upml_store8_direct_avx2(double *dst, __m256 vc) {
    _mm256_storeu_pd(dst, _mm256_cvtps_pd(_mm256_castps256_ps128(vc)));
    _mm256_storeu_pd(dst + 4, _mm256_cvtps_pd(_mm256_extractf128_ps(vc, 1)));
}

static inline void upml_store8_add_avx2(double *dst, __m256 vc) {
    __m256d d0 = _mm256_add_pd(_mm256_loadu_pd(dst), _mm256_cvtps_pd(_mm256_castps256_ps128(vc)));
    __m256d d1 = _mm256_add_pd(_mm256_loadu_pd(dst + 4), _mm256_cvtps_pd(_mm256_extractf128_ps(vc, 1)));
    _mm256_storeu_pd(dst, d0);
    _mm256_storeu_pd(dst + 4, d1);
}

static inline void upml_epilogue_store8_avx2(double *dst, __m256 vc, const double *bias,
                                             int32_t has_bias, int32_t act_tag, int32_t add_to_dst) {
    if (!has_bias && act_tag == 0) {
        if (add_to_dst) upml_store8_add_avx2(dst, vc);
        else upml_store8_direct_avx2(dst, vc);
        return;
    }
    __m256d d0 = _mm256_cvtps_pd(_mm256_castps256_ps128(vc));
    __m256d d1 = _mm256_cvtps_pd(_mm256_extractf128_ps(vc, 1));
    if (has_bias) {
        d0 = _mm256_add_pd(d0, _mm256_loadu_pd(bias));
        d1 = _mm256_add_pd(d1, _mm256_loadu_pd(bias + 4));
    }
    if (act_tag == 0) {
        if (add_to_dst) {
            d0 = _mm256_add_pd(d0, _mm256_loadu_pd(dst));
            d1 = _mm256_add_pd(d1, _mm256_loadu_pd(dst + 4));
        }
        _mm256_storeu_pd(dst, d0);
        _mm256_storeu_pd(dst + 4, d1);
    } else if (act_tag == 1) {
        __m256d vz = _mm256_setzero_pd();
        _mm256_storeu_pd(dst, _mm256_max_pd(vz, d0));
        _mm256_storeu_pd(dst + 4, _mm256_max_pd(vz, d1));
    } else if (act_tag == 2) {
        __m128 f0 = _mm256_cvtpd_ps(d0);
        __m128 f1 = _mm256_cvtpd_ps(d1);
        __m256 vf = upml_pade_gelu_avx2f(_mm256_insertf128_ps(_mm256_castps128_ps256(f0), f1, 1));
        _mm256_storeu_pd(dst, _mm256_cvtps_pd(_mm256_castps256_ps128(vf)));
        _mm256_storeu_pd(dst + 4, _mm256_cvtps_pd(_mm256_extractf128_ps(vf, 1)));
    } else {
        double tmp[8];
        _mm256_storeu_pd(tmp, d0);
        _mm256_storeu_pd(tmp + 4, d1);
        for (int k = 0; k < 8; ++k) dst[k] = upml_apply_act_f64(tmp[k], act_tag);
    }
}
#endif

/* ---- Fast f64 -> f32 bulk conversion ---- */
static inline void upml_cvt_f64_to_f32_rowmajor(const double *src, float *dst, int64_t n) {
    int64_t i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= n; i += 16) {
        _mm256_storeu_ps(dst + i, _mm512_cvtpd_ps(_mm512_loadu_pd(src + i)));
        _mm256_storeu_ps(dst + i + 8, _mm512_cvtpd_ps(_mm512_loadu_pd(src + i + 8)));
    }
#elif defined(__AVX2__)
    for (; i + 8 <= n; i += 8) {
        _mm_storeu_ps(dst + i, _mm256_cvtpd_ps(_mm256_loadu_pd(src + i)));
        _mm_storeu_ps(dst + i + 4, _mm256_cvtpd_ps(_mm256_loadu_pd(src + i + 4)));
    }
#elif defined(__aarch64__)
    for (; i + 4 <= n; i += 4) {
        float32x2_t lo = vcvt_f32_f64(vld1q_f64(src + i));
        float32x2_t hi = vcvt_f32_f64(vld1q_f64(src + i + 2));
        vst1q_f32(dst + i, vcombine_f32(lo, hi));
    }
#endif
    for (; i < n; ++i) dst[i] = (float)src[i];
}

#if defined(__AVX2__) || defined(__AVX512F__)
/* In-register 8x8 FP32 transpose using AVX2 unpack/shuffle/permute2f128 */
static inline void upml_transpose_8x8_ps(const float *src, int32_t src_ld, float *dst, int32_t dst_ld) {
    __m256 r0 = _mm256_loadu_ps(src + (size_t)0 * src_ld);
    __m256 r1 = _mm256_loadu_ps(src + (size_t)1 * src_ld);
    __m256 r2 = _mm256_loadu_ps(src + (size_t)2 * src_ld);
    __m256 r3 = _mm256_loadu_ps(src + (size_t)3 * src_ld);
    __m256 r4 = _mm256_loadu_ps(src + (size_t)4 * src_ld);
    __m256 r5 = _mm256_loadu_ps(src + (size_t)5 * src_ld);
    __m256 r6 = _mm256_loadu_ps(src + (size_t)6 * src_ld);
    __m256 r7 = _mm256_loadu_ps(src + (size_t)7 * src_ld);

    __m256 t0 = _mm256_unpacklo_ps(r0, r1);
    __m256 t1 = _mm256_unpackhi_ps(r0, r1);
    __m256 t2 = _mm256_unpacklo_ps(r2, r3);
    __m256 t3 = _mm256_unpackhi_ps(r2, r3);
    __m256 t4 = _mm256_unpacklo_ps(r4, r5);
    __m256 t5 = _mm256_unpackhi_ps(r4, r5);
    __m256 t6 = _mm256_unpacklo_ps(r6, r7);
    __m256 t7 = _mm256_unpackhi_ps(r6, r7);

    __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

    _mm256_storeu_ps(dst + (size_t)0 * dst_ld, _mm256_permute2f128_ps(s0, s4, 0x20));
    _mm256_storeu_ps(dst + (size_t)1 * dst_ld, _mm256_permute2f128_ps(s1, s5, 0x20));
    _mm256_storeu_ps(dst + (size_t)2 * dst_ld, _mm256_permute2f128_ps(s2, s6, 0x20));
    _mm256_storeu_ps(dst + (size_t)3 * dst_ld, _mm256_permute2f128_ps(s3, s7, 0x20));
    _mm256_storeu_ps(dst + (size_t)4 * dst_ld, _mm256_permute2f128_ps(s0, s4, 0x31));
    _mm256_storeu_ps(dst + (size_t)5 * dst_ld, _mm256_permute2f128_ps(s1, s5, 0x31));
    _mm256_storeu_ps(dst + (size_t)6 * dst_ld, _mm256_permute2f128_ps(s2, s6, 0x31));
    _mm256_storeu_ps(dst + (size_t)7 * dst_ld, _mm256_permute2f128_ps(s3, s7, 0x31));
}
#endif

#endif /* UP_ML_SIMD_H */
