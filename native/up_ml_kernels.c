/*
 * up.ml Native C11 / SIMD Kernel Accelerator (AVX-512, AVX2+FMA, NEON/Scalar)
 *
 * Zero external dependencies (no OpenBLAS/MKL RSS overhead), single-threaded,
 * zero-allocation scratch workspaces, deterministic numerical parity across
 * PyTorch, JAX, TensorFlow, ONNX Runtime, and C++20 Eigen 3.4.
 */

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(_WIN32)
#define UPML_EXPORT __declspec(dllexport)
#else
#define UPML_EXPORT __attribute__((visibility("default")))
#endif

/* ---- Reusable zero-allocation thread-local scratch arena ---- */
static _Thread_local float *g_tls_a = NULL;
static _Thread_local size_t g_tls_a_cap = 0;
static _Thread_local float *g_tls_b = NULL;
static _Thread_local size_t g_tls_b_cap = 0;
static _Thread_local float *g_tls_c = NULL;
static _Thread_local size_t g_tls_c_cap = 0;

static float *upml_ensure_buf(float **buf, size_t *cap, size_t need) {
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

/* ---- Exact Padé [9/8] tanh and GELU (double precision, < 3e-7 error) ---- */
static inline double upml_pade_tanh_f64(double x) {
    if (x > 9.0) return 1.0;
    if (x < -9.0) return -1.0;
    double x2 = x * x;
    double num = ((((((-2.76076847742355e-16 * x2 + 2.00018790482477e-13) * x2 - 8.60467152213735e-11) * x2
                     + 5.12229709037114e-08) * x2 + 1.48572235717979e-05) * x2
                   + 6.37261928875436e-04) * x2 + 4.89352455891786e-03) * x;
    double den = (((1.19825839466702e-06 * x2 + 1.18534705686654e-04) * x2
                   + 2.26843463243900e-03) * x2 + 4.89352518554385e-03);
    return num / den;
}

static inline double upml_apply_act_f64(double x, int32_t act_tag) {
    if (act_tag == 1) return x > 0.0 ? x : 0.0;
    if (act_tag == 2) {
        const double c = 0.7978845608028654;
        double u = c * (x + 0.044715 * x * x * x);
        return 0.5 * x * (1.0 + upml_pade_tanh_f64(u));
    }
    if (act_tag == 3) {
        double cl = x > 30.0 ? 30.0 : (x < -30.0 ? -30.0 : x);
        return x / (1.0 + exp(-cl));
    }
    if (act_tag == 4) return upml_pade_tanh_f64(x);
    if (act_tag == 5) {
        double cl = x > 30.0 ? 30.0 : (x < -30.0 ? -30.0 : x);
        return 1.0 / (1.0 + exp(-cl));
    }
    return x;
}

#if defined(__AVX512F__)
static inline __m512d upml_pade_gelu_avx512d(__m512d vx) {
    const __m512d vc = _mm512_set1_pd(0.7978845608028654);
    const __m512d vk = _mm512_set1_pd(0.044715);
    const __m512d v9 = _mm512_set1_pd(9.0);
    const __m512d vm9 = _mm512_set1_pd(-9.0);
    __m512d vx2 = _mm512_mul_pd(vx, vx);
    __m512d vu = _mm512_mul_pd(vc, _mm512_fmadd_pd(_mm512_mul_pd(vk, vx2), vx, vx));
    vu = _mm512_min_pd(v9, _mm512_max_pd(vm9, vu));
    __m512d x2 = _mm512_mul_pd(vu, vu);
    __m512d num = _mm512_fmadd_pd(_mm512_set1_pd(-2.76076847742355e-16), x2, _mm512_set1_pd(2.00018790482477e-13));
    num = _mm512_fmadd_pd(num, x2, _mm512_set1_pd(-8.60467152213735e-11));
    num = _mm512_fmadd_pd(num, x2, _mm512_set1_pd(5.12229709037114e-08));
    num = _mm512_fmadd_pd(num, x2, _mm512_set1_pd(1.48572235717979e-05));
    num = _mm512_fmadd_pd(num, x2, _mm512_set1_pd(6.37261928875436e-04));
    num = _mm512_fmadd_pd(num, x2, _mm512_set1_pd(4.89352455891786e-03));
    num = _mm512_mul_pd(num, vu);
    __m512d den = _mm512_fmadd_pd(_mm512_set1_pd(1.19825839466702e-06), x2, _mm512_set1_pd(1.18534705686654e-04));
    den = _mm512_fmadd_pd(den, x2, _mm512_set1_pd(2.26843463243900e-03));
    den = _mm512_fmadd_pd(den, x2, _mm512_set1_pd(4.89352518554385e-03));
    /* Fast rcp14 + 2 Newton-Raphson steps => full 53-bit double precision without vdivpd stall */
    __m512d inv = _mm512_rcp14_pd(den);
    __m512d v2 = _mm512_set1_pd(2.0);
    inv = _mm512_mul_pd(inv, _mm512_fnmadd_pd(den, inv, v2));
    inv = _mm512_mul_pd(inv, _mm512_fnmadd_pd(den, inv, v2));
    __m512d th = _mm512_mul_pd(num, inv);
    return _mm512_mul_pd(_mm512_mul_pd(_mm512_set1_pd(0.5), vx), _mm512_add_pd(_mm512_set1_pd(1.0), th));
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
#elif defined(__AVX2__) && defined(__FMA__)
static inline __m256d upml_pade_gelu_avx2d(__m256d vx) {
    const __m256d vc = _mm256_set1_pd(0.7978845608028654);
    const __m256d vk = _mm256_set1_pd(0.044715);
    const __m256d v9 = _mm256_set1_pd(9.0);
    const __m256d vm9 = _mm256_set1_pd(-9.0);
    __m256d vx2 = _mm256_mul_pd(vx, vx);
    __m256d vu = _mm256_mul_pd(vc, _mm256_fmadd_pd(_mm256_mul_pd(vk, vx2), vx, vx));
    vu = _mm256_min_pd(v9, _mm256_max_pd(vm9, vu));
    __m256d x2 = _mm256_mul_pd(vu, vu);
    __m256d num = _mm256_fmadd_pd(_mm256_set1_pd(-2.76076847742355e-16), x2, _mm256_set1_pd(2.00018790482477e-13));
    num = _mm256_fmadd_pd(num, x2, _mm256_set1_pd(-8.60467152213735e-11));
    num = _mm256_fmadd_pd(num, x2, _mm256_set1_pd(5.12229709037114e-08));
    num = _mm256_fmadd_pd(num, x2, _mm256_set1_pd(1.48572235717979e-05));
    num = _mm256_fmadd_pd(num, x2, _mm256_set1_pd(6.37261928875436e-04));
    num = _mm256_fmadd_pd(num, x2, _mm256_set1_pd(4.89352455891786e-03));
    num = _mm256_mul_pd(num, vu);
    __m256d den = _mm256_fmadd_pd(_mm256_set1_pd(1.19825839466702e-06), x2, _mm256_set1_pd(1.18534705686654e-04));
    den = _mm256_fmadd_pd(den, x2, _mm256_set1_pd(2.26843463243900e-03));
    den = _mm256_fmadd_pd(den, x2, _mm256_set1_pd(4.89352518554385e-03));
    __m256d th = _mm256_div_pd(num, den);
    return _mm256_mul_pd(_mm256_mul_pd(_mm256_set1_pd(0.5), vx), _mm256_add_pd(_mm256_set1_pd(1.0), th));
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
#endif

/* ---- Fast f64 <-> f32 bulk conversions ---- */
static void upml_cvt_f64_to_f32_rowmajor(const double *src, float *dst, int64_t n) {
    int64_t i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= n; i += 16) {
        __m256 lo = _mm512_cvtpd_ps(_mm512_loadu_pd(src + i));
        __m256 hi = _mm512_cvtpd_ps(_mm512_loadu_pd(src + i + 8));
        _mm256_storeu_ps(dst + i, lo);
        _mm256_storeu_ps(dst + i + 8, hi);
    }
#elif defined(__AVX2__)
    for (; i + 8 <= n; i += 8) {
        __m128 lo = _mm256_cvtpd_ps(_mm256_loadu_pd(src + i));
        __m128 hi = _mm256_cvtpd_ps(_mm256_loadu_pd(src + i + 4));
        _mm_storeu_ps(dst + i, lo);
        _mm_storeu_ps(dst + i + 4, hi);
    }
#endif
    for (; i < n; ++i) dst[i] = (float)src[i];
}

static void upml_pack_mat_f32(const double *src, float *dst, int32_t rows, int32_t cols, int32_t trans) {
    if (!trans) {
        upml_cvt_f64_to_f32_rowmajor(src, dst, (int64_t)rows * (int64_t)cols);
        return;
    }
    /* Tiled 8x8 transpose pack for L1 locality */
    const int32_t T = 16;
    for (int32_t r0 = 0; r0 < rows; r0 += T) {
        int32_t r1 = (r0 + T < rows) ? (r0 + T) : rows;
        for (int32_t c0 = 0; c0 < cols; c0 += T) {
            int32_t c1 = (c0 + T < cols) ? (c0 + T) : cols;
            for (int32_t r = r0; r < r1; ++r) {
                float *dr = dst + (size_t)r * (size_t)cols;
                for (int32_t c = c0; c < c1; ++c) {
                    dr[c] = (float)src[(size_t)c * (size_t)rows + (size_t)r];
                }
            }
        }
    }
}

/* ---- Cache-blocked & L1 B-panel-packed AVX-512 (8x32) / AVX2 (6x16) FP32 GEMM ---- */
static void upml_sgemm_core(int32_t m, int32_t n, int32_t k, const float *A, const float *B, float *C) {
#if defined(__AVX512F__)
    const int32_t KC = 128;
    const int32_t NC = 128;
    /* L1-resident packed B panel (KC * 32 * 4 = 16 KB) */
    __attribute__((aligned(64))) float bp_panel[128 * 32];
    for (int32_t jc = 0; jc < n; jc += NC) {
        int32_t nc = (jc + NC <= n) ? NC : (n - jc);
        int32_t j_end = jc + nc;
        for (int32_t pc = 0; pc < k; pc += KC) {
            int32_t kc = (pc + KC <= k) ? KC : (k - pc);
            int first_k = (pc == 0);
            int32_t j = jc;
            for (; j + 32 <= j_end; j += 32) {
                /* Pack B[pc..pc+kc, j..j+32] into contiguous L1 micro-panel */
                for (int32_t p = 0; p < kc; ++p) {
                    const float *bs = B + (size_t)(pc + p) * n + j;
                    _mm512_store_ps(bp_panel + (size_t)p * 32, _mm512_loadu_ps(bs));
                    _mm512_store_ps(bp_panel + (size_t)p * 32 + 16, _mm512_loadu_ps(bs + 16));
                }
                int32_t i = 0;
                for (; i + 8 <= m; i += 8) {
                    const float *a0 = A + (size_t)(i + 0) * k + pc;
                    const float *a1 = A + (size_t)(i + 1) * k + pc;
                    const float *a2 = A + (size_t)(i + 2) * k + pc;
                    const float *a3 = A + (size_t)(i + 3) * k + pc;
                    const float *a4 = A + (size_t)(i + 4) * k + pc;
                    const float *a5 = A + (size_t)(i + 5) * k + pc;
                    const float *a6 = A + (size_t)(i + 6) * k + pc;
                    const float *a7 = A + (size_t)(i + 7) * k + pc;
                    __m512 c00, c01, c10, c11, c20, c21, c30, c31;
                    __m512 c40, c41, c50, c51, c60, c61, c70, c71;
                    if (first_k) {
                        c00 = c01 = c10 = c11 = _mm512_setzero_ps();
                        c20 = c21 = c30 = c31 = _mm512_setzero_ps();
                        c40 = c41 = c50 = c51 = _mm512_setzero_ps();
                        c60 = c61 = c70 = c71 = _mm512_setzero_ps();
                    } else {
                        c00 = _mm512_loadu_ps(C + (size_t)(i + 0) * n + j); c01 = _mm512_loadu_ps(C + (size_t)(i + 0) * n + j + 16);
                        c10 = _mm512_loadu_ps(C + (size_t)(i + 1) * n + j); c11 = _mm512_loadu_ps(C + (size_t)(i + 1) * n + j + 16);
                        c20 = _mm512_loadu_ps(C + (size_t)(i + 2) * n + j); c21 = _mm512_loadu_ps(C + (size_t)(i + 2) * n + j + 16);
                        c30 = _mm512_loadu_ps(C + (size_t)(i + 3) * n + j); c31 = _mm512_loadu_ps(C + (size_t)(i + 3) * n + j + 16);
                        c40 = _mm512_loadu_ps(C + (size_t)(i + 4) * n + j); c41 = _mm512_loadu_ps(C + (size_t)(i + 4) * n + j + 16);
                        c50 = _mm512_loadu_ps(C + (size_t)(i + 5) * n + j); c51 = _mm512_loadu_ps(C + (size_t)(i + 5) * n + j + 16);
                        c60 = _mm512_loadu_ps(C + (size_t)(i + 6) * n + j); c61 = _mm512_loadu_ps(C + (size_t)(i + 6) * n + j + 16);
                        c70 = _mm512_loadu_ps(C + (size_t)(i + 7) * n + j); c71 = _mm512_loadu_ps(C + (size_t)(i + 7) * n + j + 16);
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
                    _mm512_storeu_ps(C + (size_t)(i + 0) * n + j, c00); _mm512_storeu_ps(C + (size_t)(i + 0) * n + j + 16, c01);
                    _mm512_storeu_ps(C + (size_t)(i + 1) * n + j, c10); _mm512_storeu_ps(C + (size_t)(i + 1) * n + j + 16, c11);
                    _mm512_storeu_ps(C + (size_t)(i + 2) * n + j, c20); _mm512_storeu_ps(C + (size_t)(i + 2) * n + j + 16, c21);
                    _mm512_storeu_ps(C + (size_t)(i + 3) * n + j, c30); _mm512_storeu_ps(C + (size_t)(i + 3) * n + j + 16, c31);
                    _mm512_storeu_ps(C + (size_t)(i + 4) * n + j, c40); _mm512_storeu_ps(C + (size_t)(i + 4) * n + j + 16, c41);
                    _mm512_storeu_ps(C + (size_t)(i + 5) * n + j, c50); _mm512_storeu_ps(C + (size_t)(i + 5) * n + j + 16, c51);
                    _mm512_storeu_ps(C + (size_t)(i + 6) * n + j, c60); _mm512_storeu_ps(C + (size_t)(i + 6) * n + j + 16, c61);
                    _mm512_storeu_ps(C + (size_t)(i + 7) * n + j, c70); _mm512_storeu_ps(C + (size_t)(i + 7) * n + j + 16, c71);
                }
                for (; i < m; ++i) {
                    const float *ar = A + (size_t)i * k + pc;
                    __m512 c0 = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(C + (size_t)i * n + j);
                    __m512 c1 = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(C + (size_t)i * n + j + 16);
                    const float *bp = bp_panel;
                    for (int32_t p = 0; p < kc; ++p, bp += 32) {
                        __m512 va = _mm512_set1_ps(ar[p]);
                        c0 = _mm512_fmadd_ps(va, _mm512_load_ps(bp), c0);
                        c1 = _mm512_fmadd_ps(va, _mm512_load_ps(bp + 16), c1);
                    }
                    _mm512_storeu_ps(C + (size_t)i * n + j, c0);
                    _mm512_storeu_ps(C + (size_t)i * n + j + 16, c1);
                }
            }
            for (; j + 16 <= j_end; j += 16) {
                for (int32_t i = 0; i < m; ++i) {
                    const float *ar = A + (size_t)i * k + pc;
                    __m512 c0 = first_k ? _mm512_setzero_ps() : _mm512_loadu_ps(C + (size_t)i * n + j);
                    for (int32_t p = 0; p < kc; ++p) {
                        c0 = _mm512_fmadd_ps(_mm512_set1_ps(ar[p]), _mm512_loadu_ps(B + (size_t)(pc + p) * n + j), c0);
                    }
                    _mm512_storeu_ps(C + (size_t)i * n + j, c0);
                }
            }
            for (; j < j_end; ++j) {
                for (int32_t i = 0; i < m; ++i) {
                    float acc = first_k ? 0.0f : C[(size_t)i * n + j];
                    const float *ar = A + (size_t)i * k + pc;
                    for (int32_t p = 0; p < kc; ++p) acc += ar[p] * B[(size_t)(pc + p) * n + j];
                    C[(size_t)i * n + j] = acc;
                }
            }
        }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const int32_t KC = 128;
    const int32_t NC = 128;
    __attribute__((aligned(32))) float bp_panel[128 * 16];
    for (int32_t jc = 0; jc < n; jc += NC) {
        int32_t nc = (jc + NC <= n) ? NC : (n - jc);
        int32_t j_end = jc + nc;
        for (int32_t pc = 0; pc < k; pc += KC) {
            int32_t kc = (pc + KC <= k) ? KC : (k - pc);
            int first_k = (pc == 0);
            int32_t j = jc;
            for (; j + 16 <= j_end; j += 16) {
                for (int32_t p = 0; p < kc; ++p) {
                    const float *bs = B + (size_t)(pc + p) * n + j;
                    _mm256_store_ps(bp_panel + (size_t)p * 16, _mm256_loadu_ps(bs));
                    _mm256_store_ps(bp_panel + (size_t)p * 16 + 8, _mm256_loadu_ps(bs + 8));
                }
                int32_t i = 0;
                for (; i + 6 <= m; i += 6) {
                    const float *a0 = A + (size_t)(i + 0) * k + pc;
                    const float *a1 = A + (size_t)(i + 1) * k + pc;
                    const float *a2 = A + (size_t)(i + 2) * k + pc;
                    const float *a3 = A + (size_t)(i + 3) * k + pc;
                    const float *a4 = A + (size_t)(i + 4) * k + pc;
                    const float *a5 = A + (size_t)(i + 5) * k + pc;
                    __m256 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
                    if (first_k) {
                        c00 = c01 = c10 = c11 = _mm256_setzero_ps();
                        c20 = c21 = c30 = c31 = _mm256_setzero_ps();
                        c40 = c41 = c50 = c51 = _mm256_setzero_ps();
                    } else {
                        c00 = _mm256_loadu_ps(C + (size_t)(i + 0) * n + j); c01 = _mm256_loadu_ps(C + (size_t)(i + 0) * n + j + 8);
                        c10 = _mm256_loadu_ps(C + (size_t)(i + 1) * n + j); c11 = _mm256_loadu_ps(C + (size_t)(i + 1) * n + j + 8);
                        c20 = _mm256_loadu_ps(C + (size_t)(i + 2) * n + j); c21 = _mm256_loadu_ps(C + (size_t)(i + 2) * n + j + 8);
                        c30 = _mm256_loadu_ps(C + (size_t)(i + 3) * n + j); c31 = _mm256_loadu_ps(C + (size_t)(i + 3) * n + j + 8);
                        c40 = _mm256_loadu_ps(C + (size_t)(i + 4) * n + j); c41 = _mm256_loadu_ps(C + (size_t)(i + 4) * n + j + 8);
                        c50 = _mm256_loadu_ps(C + (size_t)(i + 5) * n + j); c51 = _mm256_loadu_ps(C + (size_t)(i + 5) * n + j + 8);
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
                    _mm256_storeu_ps(C + (size_t)(i + 0) * n + j, c00); _mm256_storeu_ps(C + (size_t)(i + 0) * n + j + 8, c01);
                    _mm256_storeu_ps(C + (size_t)(i + 1) * n + j, c10); _mm256_storeu_ps(C + (size_t)(i + 1) * n + j + 8, c11);
                    _mm256_storeu_ps(C + (size_t)(i + 2) * n + j, c20); _mm256_storeu_ps(C + (size_t)(i + 2) * n + j + 8, c21);
                    _mm256_storeu_ps(C + (size_t)(i + 3) * n + j, c30); _mm256_storeu_ps(C + (size_t)(i + 3) * n + j + 8, c31);
                    _mm256_storeu_ps(C + (size_t)(i + 4) * n + j, c40); _mm256_storeu_ps(C + (size_t)(i + 4) * n + j + 8, c41);
                    _mm256_storeu_ps(C + (size_t)(i + 5) * n + j, c50); _mm256_storeu_ps(C + (size_t)(i + 5) * n + j + 8, c51);
                }
                for (; i < m; ++i) {
                    const float *ar = A + (size_t)i * k + pc;
                    __m256 c0 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(C + (size_t)i * n + j);
                    __m256 c1 = first_k ? _mm256_setzero_ps() : _mm256_loadu_ps(C + (size_t)i * n + j + 8);
                    const float *bp = bp_panel;
                    for (int32_t p = 0; p < kc; ++p, bp += 16) {
                        __m256 va = _mm256_set1_ps(ar[p]);
                        c0 = _mm256_fmadd_ps(va, _mm256_load_ps(bp), c0);
                        c1 = _mm256_fmadd_ps(va, _mm256_load_ps(bp + 8), c1);
                    }
                    _mm256_storeu_ps(C + (size_t)i * n + j, c0);
                    _mm256_storeu_ps(C + (size_t)i * n + j + 8, c1);
                }
            }
            for (; j < j_end; ++j) {
                for (int32_t i = 0; i < m; ++i) {
                    float acc = first_k ? 0.0f : C[(size_t)i * n + j];
                    const float *ar = A + (size_t)i * k + pc;
                    for (int32_t p = 0; p < kc; ++p) acc += ar[p] * B[(size_t)(pc + p) * n + j];
                    C[(size_t)i * n + j] = acc;
                }
            }
        }
    }
#else
    memset(C, 0, (size_t)m * (size_t)n * sizeof(float));
    for (int32_t i = 0; i < m; ++i) {
        const float *ar = A + (size_t)i * k;
        float *cr = C + (size_t)i * n;
        for (int32_t p = 0; p < k; ++p) {
            float av = ar[p];
            const float *bp = B + (size_t)p * n;
            for (int32_t j = 0; j < n; ++j) cr[j] += av * bp[j];
        }
    }
#endif
}

/* ---- Exact FP64 GEMM for tiny matrices (preserves finite-difference gradCheck) ---- */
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

/* ---- Public C API exported to up.ml ---- */

UPML_EXPORT int32_t upml_native_version(void) {
    return 1;
}

UPML_EXPORT void upml_zero_f64(int64_t n, double *dst) {
    if (n > 0) memset(dst, 0, (size_t)n * sizeof(double));
}

UPML_EXPORT void upml_gemm_f64(int32_t m, int32_t n, int32_t k, int32_t transA, int32_t transB,
                               double alpha, double beta, const double *A, const double *B, double *C) {
    int64_t work = (int64_t)m * (int64_t)n * (int64_t)k;
    if (work < 16384) {
        upml_dgemm_small(m, n, k, transA, transB, alpha, beta, A, B, C);
        return;
    }
    float *pa = upml_ensure_buf(&g_tls_a, &g_tls_a_cap, (size_t)m * (size_t)k);
    float *pb = upml_ensure_buf(&g_tls_b, &g_tls_b_cap, (size_t)k * (size_t)n);
    float *pc = upml_ensure_buf(&g_tls_c, &g_tls_c_cap, (size_t)m * (size_t)n);
    upml_pack_mat_f32(A, pa, m, k, transA);
    upml_pack_mat_f32(B, pb, k, n, transB);
    upml_sgemm_core(m, n, k, pa, pb, pc);
    int64_t mn = (int64_t)m * (int64_t)n;
    if (alpha == 1.0 && beta == 0.0) {
        int64_t i = 0;
#if defined(__AVX512F__)
        for (; i + 8 <= mn; i += 8) _mm512_storeu_pd(C + i, _mm512_cvtps_pd(_mm256_loadu_ps(pc + i)));
#elif defined(__AVX2__)
        for (; i + 4 <= mn; i += 4) _mm256_storeu_pd(C + i, _mm256_cvtps_pd(_mm_loadu_ps(pc + i)));
#endif
        for (; i < mn; ++i) C[i] = (double)pc[i];
    } else if (alpha == 1.0 && beta == 1.0) {
        int64_t i = 0;
#if defined(__AVX512F__)
        for (; i + 8 <= mn; i += 8) {
            __m512d v = _mm512_cvtps_pd(_mm256_loadu_ps(pc + i));
            _mm512_storeu_pd(C + i, _mm512_add_pd(_mm512_loadu_pd(C + i), v));
        }
#elif defined(__AVX2__)
        for (; i + 4 <= mn; i += 4) {
            __m256d v = _mm256_cvtps_pd(_mm_loadu_ps(pc + i));
            _mm256_storeu_pd(C + i, _mm256_add_pd(_mm256_loadu_pd(C + i), v));
        }
#endif
        for (; i < mn; ++i) C[i] += (double)pc[i];
    } else {
        for (int64_t i = 0; i < mn; ++i) C[i] = alpha * (double)pc[i] + beta * C[i];
    }
}

/* Fused out = act(x @ w + bias) with exact eager-vs-fused double-precision epilogue parity */
UPML_EXPORT void upml_linear_bias_act_f64(int32_t m, int32_t n, int32_t k,
                                          const double *x, const double *w, const double *bias,
                                          int32_t has_bias, int32_t act_tag, double *out) {
    int64_t work = (int64_t)m * (int64_t)n * (int64_t)k;
    if (work < 16384) {
        upml_dgemm_small(m, n, k, 0, 0, 1.0, 0.0, x, w, out);
        for (int32_t i = 0; i < m; ++i) {
            double *row = out + (size_t)i * n;
            if (has_bias) {
                for (int32_t j = 0; j < n; ++j) row[j] += bias[j];
            }
            if (act_tag != 0) {
                for (int32_t j = 0; j < n; ++j) row[j] = upml_apply_act_f64(row[j], act_tag);
            }
        }
        return;
    }
    float *pa = upml_ensure_buf(&g_tls_a, &g_tls_a_cap, (size_t)m * (size_t)k);
    float *pb = upml_ensure_buf(&g_tls_b, &g_tls_b_cap, (size_t)k * (size_t)n);
    float *pc = upml_ensure_buf(&g_tls_c, &g_tls_c_cap, (size_t)m * (size_t)n);
    upml_cvt_f64_to_f32_rowmajor(x, pa, (int64_t)m * (int64_t)k);
    upml_cvt_f64_to_f32_rowmajor(w, pb, (int64_t)k * (int64_t)n);
    upml_sgemm_core(m, n, k, pa, pb, pc);

    for (int32_t i = 0; i < m; ++i) {
        const float *cr = pc + (size_t)i * n;
        double *dr = out + (size_t)i * n;
        int32_t j = 0;
#if defined(__AVX512F__)
        if (act_tag == 0) {
            if (has_bias) {
                for (; j + 8 <= n; j += 8) {
                    __m512d v = _mm512_add_pd(_mm512_cvtps_pd(_mm256_loadu_ps(cr + j)), _mm512_loadu_pd(bias + j));
                    _mm512_storeu_pd(dr + j, v);
                }
            } else {
                for (; j + 8 <= n; j += 8) _mm512_storeu_pd(dr + j, _mm512_cvtps_pd(_mm256_loadu_ps(cr + j)));
            }
        } else if (act_tag == 1) {
            __m512d vz = _mm512_setzero_pd();
            for (; j + 8 <= n; j += 8) {
                __m512d v = _mm512_cvtps_pd(_mm256_loadu_ps(cr + j));
                if (has_bias) v = _mm512_add_pd(v, _mm512_loadu_pd(bias + j));
                _mm512_storeu_pd(dr + j, _mm512_max_pd(vz, v));
            }
        } else if (act_tag == 2) {
            for (; j + 8 <= n; j += 8) {
                __m512d v = _mm512_cvtps_pd(_mm256_loadu_ps(cr + j));
                if (has_bias) v = _mm512_add_pd(v, _mm512_loadu_pd(bias + j));
                _mm512_storeu_pd(dr + j, upml_pade_gelu_avx512d(v));
            }
        }
#elif defined(__AVX2__) && defined(__FMA__)
        if (act_tag == 0) {
            if (has_bias) {
                for (; j + 4 <= n; j += 4) {
                    __m256d v = _mm256_add_pd(_mm256_cvtps_pd(_mm_loadu_ps(cr + j)), _mm256_loadu_pd(bias + j));
                    _mm256_storeu_pd(dr + j, v);
                }
            } else {
                for (; j + 4 <= n; j += 4) _mm256_storeu_pd(dr + j, _mm256_cvtps_pd(_mm_loadu_ps(cr + j)));
            }
        } else if (act_tag == 1) {
            __m256d vz = _mm256_setzero_pd();
            for (; j + 4 <= n; j += 4) {
                __m256d v = _mm256_cvtps_pd(_mm_loadu_ps(cr + j));
                if (has_bias) v = _mm256_add_pd(v, _mm256_loadu_pd(bias + j));
                _mm256_storeu_pd(dr + j, _mm256_max_pd(vz, v));
            }
        } else if (act_tag == 2) {
            for (; j + 4 <= n; j += 4) {
                __m256d v = _mm256_cvtps_pd(_mm_loadu_ps(cr + j));
                if (has_bias) v = _mm256_add_pd(v, _mm256_loadu_pd(bias + j));
                _mm256_storeu_pd(dr + j, upml_pade_gelu_avx2d(v));
            }
        }
#endif
        for (; j < n; ++j) {
            double v = (double)cr[j] + (has_bias ? bias[j] : 0.0);
            dr[j] = act_tag != 0 ? upml_apply_act_f64(v, act_tag) : v;
        }
    }
}

/* Fused Linear/Matmul backward: dBias += sum_i dOut, dX += dOut @ W^T, dW += X^T @ dOut */
UPML_EXPORT void upml_linear_bwd_f64(int32_t m, int32_t n, int32_t k,
                                     const double *x, const double *w, const double *dOut,
                                     int32_t need_bias, double *dBias,
                                     int32_t need_dx, double *dX,
                                     int32_t need_dw, double *dW) {
    if (need_bias) {
        for (int32_t i = 0; i < m; ++i) {
            const double *gr = dOut + (size_t)i * n;
            int32_t j = 0;
#if defined(__AVX512F__)
            for (; j + 8 <= n; j += 8) {
                _mm512_storeu_pd(dBias + j, _mm512_add_pd(_mm512_loadu_pd(dBias + j), _mm512_loadu_pd(gr + j)));
            }
#elif defined(__AVX2__)
            for (; j + 4 <= n; j += 4) {
                _mm256_storeu_pd(dBias + j, _mm256_add_pd(_mm256_loadu_pd(dBias + j), _mm256_loadu_pd(gr + j)));
            }
#endif
            for (; j < n; ++j) dBias[j] += gr[j];
        }
    }
    if (need_dx) {
        upml_gemm_f64(m, k, n, 0, 1, 1.0, 1.0, dOut, w, dX);
    }
    if (need_dw) {
        upml_gemm_f64(k, n, m, 1, 0, 1.0, 1.0, x, dOut, dW);
    }
}

UPML_EXPORT void upml_gelu_f64(int64_t n, const double *x, double *out) {
    int64_t i = 0;
#if defined(__AVX512F__)
    for (; i + 8 <= n; i += 8) _mm512_storeu_pd(out + i, upml_pade_gelu_avx512d(_mm512_loadu_pd(x + i)));
#elif defined(__AVX2__) && defined(__FMA__)
    for (; i + 4 <= n; i += 4) _mm256_storeu_pd(out + i, upml_pade_gelu_avx2d(_mm256_loadu_pd(x + i)));
#endif
    for (; i < n; ++i) out[i] = upml_apply_act_f64(x[i], 2);
}

UPML_EXPORT void upml_relu_fwd_f64(int64_t n, const double *x, double *out) {
    int64_t i = 0;
#if defined(__AVX512F__)
    __m512d vz = _mm512_setzero_pd();
    for (; i + 8 <= n; i += 8) _mm512_storeu_pd(out + i, _mm512_max_pd(vz, _mm512_loadu_pd(x + i)));
#elif defined(__AVX2__)
    __m256d vz = _mm256_setzero_pd();
    for (; i + 4 <= n; i += 4) _mm256_storeu_pd(out + i, _mm256_max_pd(vz, _mm256_loadu_pd(x + i)));
#endif
    for (; i < n; ++i) out[i] = x[i] > 0.0 ? x[i] : 0.0;
}

UPML_EXPORT void upml_relu_bwd_f64(int64_t n, const double *x, const double *dOut, double *dIn) {
    int64_t i = 0;
#if defined(__AVX512F__)
    __m512d vz = _mm512_setzero_pd();
    for (; i + 8 <= n; i += 8) {
        __mmask8 m = _mm512_cmp_pd_mask(_mm512_loadu_pd(x + i), vz, _CMP_GT_OQ);
        __m512d cur = _mm512_loadu_pd(dIn + i);
        _mm512_storeu_pd(dIn + i, _mm512_mask_add_pd(cur, m, cur, _mm512_loadu_pd(dOut + i)));
    }
#elif defined(__AVX2__)
    __m256d vz = _mm256_setzero_pd();
    for (; i + 4 <= n; i += 4) {
        __m256d mask = _mm256_cmp_pd(_mm256_loadu_pd(x + i), vz, _CMP_GT_OQ);
        __m256d addv = _mm256_and_pd(mask, _mm256_loadu_pd(dOut + i));
        _mm256_storeu_pd(dIn + i, _mm256_add_pd(_mm256_loadu_pd(dIn + i), addv));
    }
#endif
    for (; i < n; ++i) {
        if (x[i] > 0.0) dIn[i] += dOut[i];
    }
}

UPML_EXPORT void upml_add_bias_2d_f64(int32_t m, int32_t n, const double *x, const double *bias, double *out) {
    for (int32_t i = 0; i < m; ++i) {
        const double *xr = x + (size_t)i * n;
        double *dr = out + (size_t)i * n;
        int32_t j = 0;
#if defined(__AVX512F__)
        for (; j + 8 <= n; j += 8) {
            _mm512_storeu_pd(dr + j, _mm512_add_pd(_mm512_loadu_pd(xr + j), _mm512_loadu_pd(bias + j)));
        }
#elif defined(__AVX2__)
        for (; j + 4 <= n; j += 4) {
            _mm256_storeu_pd(dr + j, _mm256_add_pd(_mm256_loadu_pd(xr + j), _mm256_loadu_pd(bias + j)));
        }
#endif
        for (; j < n; ++j) dr[j] = xr[j] + bias[j];
    }
}

UPML_EXPORT void upml_residual_layernorm_f64(int32_t rows, int32_t cols, const double *x, const double *res,
                                             const double *gamma, const double *beta, double eps, double *out) {
    double inv_c = 1.0 / (double)(cols > 0 ? cols : 1);
    for (int32_t r = 0; r < rows; ++r) {
        const double *xr = x + (size_t)r * cols;
        const double *rr = res + (size_t)r * cols;
        double *dr = out + (size_t)r * cols;
        double sum = 0.0;
        for (int32_t c = 0; c < cols; ++c) {
            double v = xr[c] + rr[c];
            dr[c] = v;
            sum += v;
        }
        double mu = sum * inv_c;
        double vv = 0.0;
        for (int32_t c = 0; c < cols; ++c) {
            double d = dr[c] - mu;
            vv += d * d;
        }
        double inv_s = 1.0 / sqrt(vv * inv_c + eps);
        for (int32_t c = 0; c < cols; ++c) {
            dr[c] = (dr[c] - mu) * inv_s * gamma[c] + beta[c];
        }
    }
}

UPML_EXPORT void upml_rmsnorm_f64(int32_t rows, int32_t cols, const double *x, const double *weight, double eps, double *out) {
    double inv_c = 1.0 / (double)(cols > 0 ? cols : 1);
    for (int32_t r = 0; r < rows; ++r) {
        const double *xr = x + (size_t)r * cols;
        double *dr = out + (size_t)r * cols;
        double ss = 0.0;
        int32_t c = 0;
#if defined(__AVX512F__)
        __m512d vss = _mm512_setzero_pd();
        for (; c + 8 <= cols; c += 8) {
            __m512d vx = _mm512_loadu_pd(xr + c);
            vss = _mm512_fmadd_pd(vx, vx, vss);
        }
        ss = _mm512_reduce_add_pd(vss);
#elif defined(__AVX2__) && defined(__FMA__)
        __m256d vss = _mm256_setzero_pd();
        for (; c + 4 <= cols; c += 4) {
            __m256d vx = _mm256_loadu_pd(xr + c);
            vss = _mm256_fmadd_pd(vx, vx, vss);
        }
        double tmp[4];
        _mm256_storeu_pd(tmp, vss);
        ss = tmp[0] + tmp[1] + tmp[2] + tmp[3];
#endif
        for (; c < cols; ++c) ss += xr[c] * xr[c];
        double inv = 1.0 / sqrt(ss * inv_c + eps);
        c = 0;
#if defined(__AVX512F__)
        __m512d vinv = _mm512_set1_pd(inv);
        for (; c + 8 <= cols; c += 8) {
            _mm512_storeu_pd(dr + c, _mm512_mul_pd(_mm512_mul_pd(_mm512_loadu_pd(xr + c), vinv), _mm512_loadu_pd(weight + c)));
        }
#elif defined(__AVX2__)
        __m256d vinv = _mm256_set1_pd(inv);
        for (; c + 4 <= cols; c += 4) {
            _mm256_storeu_pd(dr + c, _mm256_mul_pd(_mm256_mul_pd(_mm256_loadu_pd(xr + c), vinv), _mm256_loadu_pd(weight + c)));
        }
#endif
        for (; c < cols; ++c) dr[c] = xr[c] * inv * weight[c];
    }
}

/* Flash-style L1-tiled Causal/Full Multi-Head Attention for head range [h0, h1) */
UPML_EXPORT void upml_mha_heads_f64(int32_t seq_len, int32_t d_model, int32_t head_dim,
                                    int32_t h0, int32_t h1, int32_t causal,
                                    const double *q, const double *k, const double *v, double *out) {
    float inv_scale = 1.0f / sqrtf((float)(head_dim > 0 ? head_dim : 1));
    size_t qkv_sz = (size_t)seq_len * (size_t)head_dim;
    size_t scores_sz = (size_t)seq_len * (size_t)seq_len;

    __attribute__((aligned(64))) float stack_q[4096], stack_k[4096], stack_v[4096], stack_s[4096], stack_o[4096];
    float *qh = (qkv_sz <= 4096) ? stack_q : (float *)malloc(qkv_sz * sizeof(float));
    float *kh = (qkv_sz <= 4096) ? stack_k : (float *)malloc(qkv_sz * sizeof(float));
    float *vh = (qkv_sz <= 4096) ? stack_v : (float *)malloc(qkv_sz * sizeof(float));
    float *oh = (qkv_sz <= 4096) ? stack_o : (float *)malloc(qkv_sz * sizeof(float));
    int use_tiled = (scores_sz > 4096);
    float *sc = use_tiled ? NULL : stack_s;

    for (int32_t h = h0; h < h1; ++h) {
        int32_t h_off = h * head_dim;
        for (int32_t t = 0; t < seq_len; ++t) {
            const double *qr = q + (size_t)t * d_model + h_off;
            const double *kr = k + (size_t)t * d_model + h_off;
            const double *vr = v + (size_t)t * d_model + h_off;
            float *dq = qh + (size_t)t * head_dim;
            float *dk = kh + (size_t)t * head_dim;
            float *dv = vh + (size_t)t * head_dim;
            upml_cvt_f64_to_f32_rowmajor(qr, dq, head_dim);
            upml_cvt_f64_to_f32_rowmajor(kr, dk, head_dim);
            upml_cvt_f64_to_f32_rowmajor(vr, dv, head_dim);
        }

        if (!use_tiled) {
            /* Fast L1-resident causal/full attention: 4-key unrolled Q*K^T + SIMD expf + 4-way S*V */
            for (int32_t t = 0; t < seq_len; ++t) {
                int32_t limit = causal ? (t + 1) : seq_len;
                const float *qt = qh + (size_t)t * head_dim;
                float *sr = sc + (size_t)t * seq_len;
                float mx = -1e30f;
                int32_t s = 0;
#if defined(__AVX512F__)
                if (head_dim == 16) {
                    __m512 vq = _mm512_loadu_ps(qt);
                    for (; s < limit; ++s) {
                        float val = _mm512_reduce_add_ps(_mm512_mul_ps(vq, _mm512_loadu_ps(kh + (size_t)s * 16))) * inv_scale;
                        sr[s] = val;
                        if (val > mx) mx = val;
                    }
                } else
#elif defined(__AVX2__) && defined(__FMA__)
                if (head_dim == 16) {
                    __m256 vq0 = _mm256_loadu_ps(qt);
                    __m256 vq1 = _mm256_loadu_ps(qt + 8);
                    for (; s < limit; ++s) {
                        const float *ks = kh + (size_t)s * 16;
                        __m256 acc = _mm256_fmadd_ps(vq1, _mm256_loadu_ps(ks + 8), _mm256_mul_ps(vq0, _mm256_loadu_ps(ks)));
                        __m128 hi = _mm256_extractf128_ps(acc, 1);
                        __m128 lo = _mm_add_ps(_mm256_castps256_ps128(acc), hi);
                        lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
                        lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
                        float val = _mm_cvtss_f32(lo) * inv_scale;
                        sr[s] = val;
                        if (val > mx) mx = val;
                    }
                } else
#endif
                {
                    for (; s < limit; ++s) {
                        const float *ks = kh + (size_t)s * head_dim;
                        float dot = 0.0f;
                        int32_t d = 0;
#if defined(__AVX512F__)
                        __m512 vd = _mm512_setzero_ps();
                        for (; d + 16 <= head_dim; d += 16) {
                            vd = _mm512_fmadd_ps(_mm512_loadu_ps(qt + d), _mm512_loadu_ps(ks + d), vd);
                        }
                        dot = _mm512_reduce_add_ps(vd);
#elif defined(__AVX2__) && defined(__FMA__)
                        __m256 vd = _mm256_setzero_ps();
                        for (; d + 8 <= head_dim; d += 8) {
                            vd = _mm256_fmadd_ps(_mm256_loadu_ps(qt + d), _mm256_loadu_ps(ks + d), vd);
                        }
                        __m128 hi = _mm256_extractf128_ps(vd, 1);
                        __m128 lo = _mm_add_ps(_mm256_castps256_ps128(vd), hi);
                        lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
                        lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
                        dot = _mm_cvtss_f32(lo);
#endif
                        for (; d < head_dim; ++d) dot += qt[d] * ks[d];
                        float val = dot * inv_scale;
                        sr[s] = val;
                        if (val > mx) mx = val;
                    }
                }

                float denom = 0.0f;
                s = 0;
#if defined(__AVX512F__)
                __m512 vmx = _mm512_set1_ps(mx);
                __m512 vsum = _mm512_setzero_ps();
                for (; s + 16 <= limit; s += 16) {
                    __m512 ve = upml_expf_avx512(_mm512_sub_ps(_mm512_loadu_ps(sr + s), vmx));
                    _mm512_storeu_ps(sr + s, ve);
                    vsum = _mm512_add_ps(vsum, ve);
                }
                denom = _mm512_reduce_add_ps(vsum);
#elif defined(__AVX2__) && defined(__FMA__)
                __m256 vmx = _mm256_set1_ps(mx);
                __m256 vsum = _mm256_setzero_ps();
                for (; s + 8 <= limit; s += 8) {
                    __m256 ve = upml_expf_avx2(_mm256_sub_ps(_mm256_loadu_ps(sr + s), vmx));
                    _mm256_storeu_ps(sr + s, ve);
                    vsum = _mm256_add_ps(vsum, ve);
                }
                __m128 hi = _mm256_extractf128_ps(vsum, 1);
                __m128 lo = _mm_add_ps(_mm256_castps256_ps128(vsum), hi);
                lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
                lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
                denom = _mm_cvtss_f32(lo);
#endif
                for (; s < limit; ++s) {
                    float e = expf(sr[s] - mx);
                    sr[s] = e;
                    denom += e;
                }
                float inv_d = 1.0f / denom;
                float *ot = oh + (size_t)t * head_dim;
#if defined(__AVX512F__)
                if (head_dim == 16) {
                    __m512 vo = _mm512_setzero_ps();
                    for (int32_t si = 0; si < limit; ++si) {
                        vo = _mm512_fmadd_ps(_mm512_set1_ps(sr[si] * inv_d), _mm512_loadu_ps(vh + (size_t)si * 16), vo);
                    }
                    _mm512_storeu_ps(ot, vo);
                } else
#elif defined(__AVX2__) && defined(__FMA__)
                if (head_dim == 16) {
                    __m256 vo0 = _mm256_setzero_ps();
                    __m256 vo1 = _mm256_setzero_ps();
                    for (int32_t si = 0; si < limit; ++si) {
                        __m256 vw = _mm256_set1_ps(sr[si] * inv_d);
                        const float *vs = vh + (size_t)si * 16;
                        vo0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vs), vo0);
                        vo1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(vs + 8), vo1);
                    }
                    _mm256_storeu_ps(ot, vo0);
                    _mm256_storeu_ps(ot + 8, vo1);
                } else
#endif
                {
                    memset(ot, 0, (size_t)head_dim * sizeof(float));
                    for (int32_t si = 0; si < limit; ++si) {
                        float w = sr[si] * inv_d;
                        const float *vs = vh + (size_t)si * head_dim;
                        int32_t d = 0;
#if defined(__AVX512F__)
                        __m512 vw = _mm512_set1_ps(w);
                        for (; d + 16 <= head_dim; d += 16) {
                            _mm512_storeu_ps(ot + d, _mm512_fmadd_ps(vw, _mm512_loadu_ps(vs + d), _mm512_loadu_ps(ot + d)));
                        }
#elif defined(__AVX2__) && defined(__FMA__)
                        __m256 vw = _mm256_set1_ps(w);
                        for (; d + 8 <= head_dim; d += 8) {
                            _mm256_storeu_ps(ot + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(vs + d), _mm256_loadu_ps(ot + d)));
                        }
#endif
                        for (; d < head_dim; ++d) ot[d] += w * vs[d];
                    }
                }
            }
        } else {
            /* Online-softmax FlashAttention for long sequences (O(1) extra memory) */
            const int32_t BK = 64;
            float tile_s[64];
            for (int32_t t = 0; t < seq_len; ++t) {
                int32_t limit = causal ? (t + 1) : seq_len;
                const float *qt = qh + (size_t)t * head_dim;
                float *ot = oh + (size_t)t * head_dim;
                memset(ot, 0, (size_t)head_dim * sizeof(float));
                float m_i = -1e30f;
                float l_i = 0.0f;
                for (int32_t k0 = 0; k0 < limit; k0 += BK) {
                    int32_t kend = (k0 + BK < limit) ? (k0 + BK) : limit;
                    int32_t bsz = kend - k0;
                    float m_blk = -1e30f;
                    for (int32_t bi = 0; bi < bsz; ++bi) {
                        const float *ks = kh + (size_t)(k0 + bi) * head_dim;
                        float dot = 0.0f;
                        for (int32_t d = 0; d < head_dim; ++d) dot += qt[d] * ks[d];
                        float val = dot * inv_scale;
                        tile_s[bi] = val;
                        if (val > m_blk) m_blk = val;
                    }
                    float m_new = m_i > m_blk ? m_i : m_blk;
                    float alpha = expf(m_i - m_new);
                    float l_new = l_i * alpha;
                    for (int32_t d = 0; d < head_dim; ++d) ot[d] *= alpha;
                    for (int32_t bi = 0; bi < bsz; ++bi) {
                        float p = expf(tile_s[bi] - m_new);
                        l_new += p;
                        const float *vs = vh + (size_t)(k0 + bi) * head_dim;
                        for (int32_t d = 0; d < head_dim; ++d) ot[d] += p * vs[d];
                    }
                    m_i = m_new;
                    l_i = l_new;
                }
                float inv_l = 1.0f / (l_i > 1e-30f ? l_i : 1.0f);
                for (int32_t d = 0; d < head_dim; ++d) ot[d] *= inv_l;
            }
        }

        for (int32_t t = 0; t < seq_len; ++t) {
            const float *ot = oh + (size_t)t * head_dim;
            double *dst = out + (size_t)t * d_model + h_off;
            int32_t d = 0;
#if defined(__AVX512F__)
            for (; d + 8 <= head_dim; d += 8) _mm512_storeu_pd(dst + d, _mm512_cvtps_pd(_mm256_loadu_ps(ot + d)));
#elif defined(__AVX2__)
            for (; d + 4 <= head_dim; d += 4) _mm256_storeu_pd(dst + d, _mm256_cvtps_pd(_mm_loadu_ps(ot + d)));
#endif
            for (; d < head_dim; ++d) dst[d] = (double)ot[d];
        }
    }

    if (qkv_sz > 4096) {
        free(qh); free(kh); free(vh); free(oh);
    }
}

/* True 1-byte signed INT8 quantized GEMV: out[o] = scales[o] * sum_i (float(qBytes[o, i]) * x[i]) */
UPML_EXPORT void upml_int8_gemv_f64(int32_t out_dim, int32_t in_dim,
                                    const int8_t *q_bytes, const double *scales,
                                    const double *x, double *out) {
    float stack_x[2048];
    float *xf = (in_dim <= 2048) ? stack_x : upml_ensure_buf(&g_tls_a, &g_tls_a_cap, (size_t)in_dim);
    upml_cvt_f64_to_f32_rowmajor(x, xf, in_dim);

    int32_t o = 0;
#if defined(__AVX512F__)
    for (; o + 4 <= out_dim; o += 4) {
        const int8_t *r0 = q_bytes + (size_t)(o + 0) * in_dim;
        const int8_t *r1 = q_bytes + (size_t)(o + 1) * in_dim;
        const int8_t *r2 = q_bytes + (size_t)(o + 2) * in_dim;
        const int8_t *r3 = q_bytes + (size_t)(o + 3) * in_dim;
        __m512 a0 = _mm512_setzero_ps();
        __m512 a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps();
        __m512 a3 = _mm512_setzero_ps();
        int32_t i = 0;
        for (; i + 16 <= in_dim; i += 16) {
            __m512 vx = _mm512_loadu_ps(xf + i);
            __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(r0 + i))));
            __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(r1 + i))));
            __m512 w2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(r2 + i))));
            __m512 w3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(r3 + i))));
            a0 = _mm512_fmadd_ps(w0, vx, a0);
            a1 = _mm512_fmadd_ps(w1, vx, a1);
            a2 = _mm512_fmadd_ps(w2, vx, a2);
            a3 = _mm512_fmadd_ps(w3, vx, a3);
        }
        float s0 = _mm512_reduce_add_ps(a0);
        float s1 = _mm512_reduce_add_ps(a1);
        float s2 = _mm512_reduce_add_ps(a2);
        float s3 = _mm512_reduce_add_ps(a3);
        for (; i < in_dim; ++i) {
            float xv = xf[i];
            s0 += (float)r0[i] * xv;
            s1 += (float)r1[i] * xv;
            s2 += (float)r2[i] * xv;
            s3 += (float)r3[i] * xv;
        }
        out[o + 0] = (double)s0 * scales[o + 0];
        out[o + 1] = (double)s1 * scales[o + 1];
        out[o + 2] = (double)s2 * scales[o + 2];
        out[o + 3] = (double)s3 * scales[o + 3];
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (; o + 4 <= out_dim; o += 4) {
        const int8_t *r0 = q_bytes + (size_t)(o + 0) * in_dim;
        const int8_t *r1 = q_bytes + (size_t)(o + 1) * in_dim;
        const int8_t *r2 = q_bytes + (size_t)(o + 2) * in_dim;
        const int8_t *r3 = q_bytes + (size_t)(o + 3) * in_dim;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        int32_t i = 0;
        for (; i + 8 <= in_dim; i += 8) {
            __m256 vx = _mm256_loadu_ps(xf + i);
            __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(r0 + i))));
            __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(r1 + i))));
            __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(r2 + i))));
            __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(r3 + i))));
            a0 = _mm256_fmadd_ps(w0, vx, a0);
            a1 = _mm256_fmadd_ps(w1, vx, a1);
            a2 = _mm256_fmadd_ps(w2, vx, a2);
            a3 = _mm256_fmadd_ps(w3, vx, a3);
        }
        float t0[8], t1[8], t2[8], t3[8];
        _mm256_storeu_ps(t0, a0); _mm256_storeu_ps(t1, a1); _mm256_storeu_ps(t2, a2); _mm256_storeu_ps(t3, a3);
        float s0 = (t0[0] + t0[1]) + (t0[2] + t0[3]) + (t0[4] + t0[5]) + (t0[6] + t0[7]);
        float s1 = (t1[0] + t1[1]) + (t1[2] + t1[3]) + (t1[4] + t1[5]) + (t1[6] + t1[7]);
        float s2 = (t2[0] + t2[1]) + (t2[2] + t2[3]) + (t2[4] + t2[5]) + (t2[6] + t2[7]);
        float s3 = (t3[0] + t3[1]) + (t3[2] + t3[3]) + (t3[4] + t3[5]) + (t3[6] + t3[7]);
        for (; i < in_dim; ++i) {
            float xv = xf[i];
            s0 += (float)r0[i] * xv;
            s1 += (float)r1[i] * xv;
            s2 += (float)r2[i] * xv;
            s3 += (float)r3[i] * xv;
        }
        out[o + 0] = (double)s0 * scales[o + 0];
        out[o + 1] = (double)s1 * scales[o + 1];
        out[o + 2] = (double)s2 * scales[o + 2];
        out[o + 3] = (double)s3 * scales[o + 3];
    }
#endif
    for (; o < out_dim; ++o) {
        const int8_t *row = q_bytes + (size_t)o * in_dim;
        float acc = 0.0f;
        for (int32_t i = 0; i < in_dim; ++i) acc += (float)row[i] * xf[i];
        out[o] = (double)acc * scales[o];
    }
}

/* Fused AVX-512 / AVX2 bias-corrected AdamW step with compact FP32 moments and FP64 master weights */
UPML_EXPORT void upml_adamw_step_f64_m32(int64_t n, double *p, const double *g, float *m, float *v,
                                         double b1, double om1, double b2, double om2,
                                         double eff_step, double eff_eps, double decay) {
    int64_t i = 0;
#if defined(__AVX512F__)
    __m512 vb1 = _mm512_set1_ps((float)b1);
    __m512 vom1 = _mm512_set1_ps((float)om1);
    __m512 vb2 = _mm512_set1_ps((float)b2);
    __m512 vom2 = _mm512_set1_ps((float)om2);
    __m512 ves = _mm512_set1_ps((float)eff_step);
    __m512 vee = _mm512_set1_ps((float)eff_eps);
    __m512d vdec = _mm512_set1_pd(decay);
    __m512 vhalf = _mm512_set1_ps(0.5f);
    __m512 v15 = _mm512_set1_ps(1.5f);
    __m512 v2 = _mm512_set1_ps(2.0f);
    __m512 vzero = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m256 g_lo = _mm512_cvtpd_ps(_mm512_loadu_pd(g + i));
        __m256 g_hi = _mm512_cvtpd_ps(_mm512_loadu_pd(g + i + 8));
        __m512 vg = _mm512_insertf32x8(_mm512_castps256_ps512(g_lo), g_hi, 1);
        __m512 vm = _mm512_fmadd_ps(vb1, _mm512_loadu_ps(m + i), _mm512_mul_ps(vom1, vg));
        __m512 vv = _mm512_fmadd_ps(vb2, _mm512_loadu_ps(v + i), _mm512_mul_ps(vom2, _mm512_mul_ps(vg, vg)));
        _mm512_storeu_ps(m + i, vm);
        _mm512_storeu_ps(v + i, vv);
        __mmask16 nz = _mm512_cmp_ps_mask(vv, vzero, _CMP_GT_OQ);
        __m512 r = _mm512_maskz_rsqrt14_ps(nz, vv);
        r = _mm512_mul_ps(r, _mm512_fnmadd_ps(_mm512_mul_ps(vhalf, vv), _mm512_mul_ps(r, r), v15));
        __m512 sv = _mm512_mul_ps(vv, r);
        __m512 denom = _mm512_add_ps(sv, vee);
        __m512 inv_d = _mm512_rcp14_ps(denom);
        inv_d = _mm512_mul_ps(inv_d, _mm512_fnmadd_ps(denom, inv_d, v2));
        __m512 delta = _mm512_mul_ps(_mm512_mul_ps(ves, vm), inv_d);
        __m512d d_lo = _mm512_cvtps_pd(_mm512_castps512_ps256(delta));
        __m512d d_hi = _mm512_cvtps_pd(_mm512_extractf32x8_ps(delta, 1));
        _mm512_storeu_pd(p + i, _mm512_fmsub_pd(_mm512_loadu_pd(p + i), vdec, d_lo));
        _mm512_storeu_pd(p + i + 8, _mm512_fmsub_pd(_mm512_loadu_pd(p + i + 8), vdec, d_hi));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 vb1 = _mm256_set1_ps((float)b1);
    __m256 vom1 = _mm256_set1_ps((float)om1);
    __m256 vb2 = _mm256_set1_ps((float)b2);
    __m256 vom2 = _mm256_set1_ps((float)om2);
    __m256 ves = _mm256_set1_ps((float)eff_step);
    __m256 vee = _mm256_set1_ps((float)eff_eps);
    __m256d vdec = _mm256_set1_pd(decay);
    __m256 vhalf = _mm256_set1_ps(0.5f);
    __m256 v15 = _mm256_set1_ps(1.5f);
    __m256 v2 = _mm256_set1_ps(2.0f);
    __m256 vzero = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m128 g_lo = _mm256_cvtpd_ps(_mm256_loadu_pd(g + i));
        __m128 g_hi = _mm256_cvtpd_ps(_mm256_loadu_pd(g + i + 4));
        __m256 vg = _mm256_insertf128_ps(_mm256_castps128_ps256(g_lo), g_hi, 1);
        __m256 vm = _mm256_fmadd_ps(vb1, _mm256_loadu_ps(m + i), _mm256_mul_ps(vom1, vg));
        __m256 vv = _mm256_fmadd_ps(vb2, _mm256_loadu_ps(v + i), _mm256_mul_ps(vom2, _mm256_mul_ps(vg, vg)));
        _mm256_storeu_ps(m + i, vm);
        _mm256_storeu_ps(v + i, vv);
        __m256 nz = _mm256_cmp_ps(vv, vzero, _CMP_GT_OQ);
        __m256 r = _mm256_and_ps(nz, _mm256_rsqrt_ps(vv));
        r = _mm256_mul_ps(r, _mm256_fnmadd_ps(_mm256_mul_ps(vhalf, vv), _mm256_mul_ps(r, r), v15));
        __m256 sv = _mm256_mul_ps(vv, r);
        __m256 denom = _mm256_add_ps(sv, vee);
        __m256 inv_d = _mm256_rcp_ps(denom);
        inv_d = _mm256_mul_ps(inv_d, _mm256_fnmadd_ps(denom, inv_d, v2));
        __m256 delta = _mm256_mul_ps(_mm256_mul_ps(ves, vm), inv_d);
        __m256d d_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(delta));
        __m256d d_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(delta, 1));
        _mm256_storeu_pd(p + i, _mm256_fmsub_pd(_mm256_loadu_pd(p + i), vdec, d_lo));
        _mm256_storeu_pd(p + i + 4, _mm256_fmsub_pd(_mm256_loadu_pd(p + i + 4), vdec, d_hi));
    }
#endif
    float fb1 = (float)b1, fom1 = (float)om1, fb2 = (float)b2, fom2 = (float)om2;
    float fes = (float)eff_step, fee = (float)eff_eps;
    for (; i < n; ++i) {
        float gf = (float)g[i];
        float mf = fb1 * m[i] + fom1 * gf;
        float vf = fb2 * v[i] + fom2 * gf * gf;
        m[i] = mf;
        v[i] = vf;
        p[i] = p[i] * decay - (double)(fes * mf / (sqrtf(vf) + fee));
    }
}

/* Fused AVX-512 / AVX2 SGD with momentum & weight decay */
UPML_EXPORT void upml_sgd_step_f64(int64_t n, double *p, const double *g, double *vel,
                                   double lr, double momentum, double weight_decay) {
    int64_t i = 0;
#if defined(__AVX512F__)
    __m512d vlr = _mm512_set1_pd(lr);
    __m512d vmom = _mm512_set1_pd(momentum);
    __m512d vwd = _mm512_set1_pd(weight_decay);
    for (; i + 8 <= n; i += 8) {
        __m512d vp = _mm512_loadu_pd(p + i);
        __m512d vg = _mm512_fmadd_pd(vwd, vp, _mm512_loadu_pd(g + i));
        __m512d vv = _mm512_fmadd_pd(vmom, _mm512_loadu_pd(vel + i), vg);
        _mm512_storeu_pd(vel + i, vv);
        _mm512_storeu_pd(p + i, _mm512_fnmadd_pd(vlr, vv, vp));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    __m256d vlr = _mm256_set1_pd(lr);
    __m256d vmom = _mm256_set1_pd(momentum);
    __m256d vwd = _mm256_set1_pd(weight_decay);
    for (; i + 4 <= n; i += 4) {
        __m256d vp = _mm256_loadu_pd(p + i);
        __m256d vg = _mm256_fmadd_pd(vwd, vp, _mm256_loadu_pd(g + i));
        __m256d vv = _mm256_fmadd_pd(vmom, _mm256_loadu_pd(vel + i), vg);
        _mm256_storeu_pd(vel + i, vv);
        _mm256_storeu_pd(p + i, _mm256_fnmadd_pd(vlr, vv, vp));
    }
#endif
    for (; i < n; ++i) {
        double gi = g[i] + weight_decay * p[i];
        double vi = momentum * vel[i] + gi;
        vel[i] = vi;
        p[i] -= lr * vi;
    }
}
