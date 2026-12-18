/*
 * up.ml Native C11 / SIMD Kernel Accelerator (AVX-512, AVX2+FMA, NEON/Scalar)
 *
 * Zero external dependencies (no OpenBLAS/MKL RSS overhead), single-threaded,
 * zero-allocation scratch workspaces, deterministic numerical parity across
 * PyTorch, JAX, TensorFlow, ONNX Runtime, and C++20 Eigen 3.4.
 */

#include "up_ml_simd.h"
#include "up_ml_gemm.h"
#include "up_ml_accel.h"

#if defined(_WIN32)
#define UPML_EXPORT __declspec(dllexport)
#else
#define UPML_EXPORT __attribute__((visibility("default")))
#endif

#include "up_ml_f32.h"

#if defined(_WIN32)
BOOL WINAPI DllMain(HINSTANCE hinstDLL, DWORD fdwReason, LPVOID lpvReserved) {
    (void)hinstDLL;
    (void)lpvReserved;
    if (fdwReason == DLL_PROCESS_DETACH) {
        upml_accel_shutdown();
        upml_free_tls_scratch();
    }
    return TRUE;
}
#else
__attribute__((destructor))
static void upml_library_cleanup(void) {
    upml_accel_shutdown();
    upml_free_tls_scratch();
}
#endif

UPML_EXPORT int32_t upml_native_version(void) {
    return 3;
}

UPML_EXPORT int32_t upml_accel_kind(void) {
    upml_accel_init_once();
    return (int32_t)g_upml_accel_kind;
}

UPML_EXPORT int32_t upml_accel_cuda_available(void) {
    upml_accel_init_once();
    return (int32_t)g_upml_cuda_avail;
}

UPML_EXPORT int32_t upml_accel_mps_available(void) {
    upml_accel_init_once();
    return (int32_t)g_upml_mps_avail;
}

UPML_EXPORT int32_t upml_accel_name(char *buf, int32_t cap) {
    upml_accel_init_once();
    if (buf == NULL || cap <= 0) return (int32_t)strlen(g_upml_accel_name);
    int n = snprintf(buf, (size_t)cap, "%s", g_upml_accel_name);
    if (n < 0) return 0;
    return (n >= cap) ? (cap - 1) : n;
}

UPML_EXPORT int64_t upml_accel_dispatch_count(void) {
    return g_upml_accel_dispatches;
}

UPML_EXPORT void upml_accel_reset_stats(void) {
    g_upml_accel_dispatches = 0;
}

UPML_EXPORT void upml_accel_set_gpu_threshold(int64_t threshold) {
    upml_accel_init_once();
    if (threshold >= 1) g_upml_gpu_threshold = threshold;
}

UPML_EXPORT void upml_zero_f64(int64_t n, double *dst) {
    if (n > 0) memset(dst, 0, (size_t)n * sizeof(double));
}

UPML_EXPORT void upml_gemm_f64(int32_t m, int32_t n, int32_t k, int32_t transA, int32_t transB,
                               double alpha, double beta, const double *A, const double *B, double *C) {
    if (upml_accel_try_dgemm(m, n, k, transA, transB, alpha, beta, A, B, C)) {
        return;
    }
    int64_t work = (int64_t)m * (int64_t)n * (int64_t)k;
    if (work < 16384 || alpha != 1.0 || (beta != 0.0 && beta != 1.0)) {
        upml_dgemm_small(m, n, k, transA, transB, alpha, beta, A, B, C);
        return;
    }
    int32_t add_to_dst = (beta == 1.0) ? 1 : 0;
    if (!transA && !transB) {
        upml_gemm_nn_fused_f64(m, n, k, A, B, NULL, 0, 0, add_to_dst, C);
    } else if (transA && !transB) {
        upml_gemm_tn_f64(m, n, k, A, B, add_to_dst, C);
    } else if (!transA && transB) {
        upml_gemm_nt_f64(m, n, k, A, B, add_to_dst, C);
    } else {
        upml_dgemm_small(m, n, k, transA, transB, alpha, beta, A, B, C);
    }
}

/* Forward declaration for small-matrix exact eager-vs-fused GELU parity */
UPML_EXPORT void upml_gelu_f64(int64_t n, const double *x, double *out);
UPML_EXPORT void upml_relu_fwd_f64(int64_t n, const double *x, double *out);
UPML_EXPORT void upml_add_bias_2d_f64(int32_t m, int32_t n, const double *x, const double *bias, double *out);

/* Fused out = act(x @ w + bias) with exact eager-vs-fused parity */
UPML_EXPORT void upml_linear_bias_act_f64(int32_t m, int32_t n, int32_t k,
                                          const double *x, const double *w, const double *bias,
                                          int32_t has_bias, int32_t act_tag, double *out) {
    if (upml_accel_try_dgemm(m, n, k, 0, 0, 1.0, 0.0, x, w, out)) {
        if (has_bias && bias != NULL) {
            upml_add_bias_2d_f64(m, n, out, bias, out);
        }
        int64_t mn = (int64_t)m * (int64_t)n;
        if (act_tag == 1) {
            upml_relu_fwd_f64(mn, out, out);
        } else if (act_tag == 2) {
            upml_gelu_f64(mn, out, out);
        } else if (act_tag != 0) {
            for (int64_t i = 0; i < mn; ++i) out[i] = upml_apply_act_f64(out[i], act_tag);
        }
        return;
    }
    int64_t work = (int64_t)m * (int64_t)n * (int64_t)k;
    if (work < 16384) {
        upml_dgemm_small(m, n, k, 0, 0, 1.0, 0.0, x, w, out);
        if (has_bias) {
            for (int32_t i = 0; i < m; ++i) {
                double *row = out + (size_t)i * n;
                for (int32_t j = 0; j < n; ++j) row[j] += bias[j];
            }
        }
        if (act_tag == 2) {
            upml_gelu_f64((int64_t)m * (int64_t)n, out, out);
        } else if (act_tag != 0) {
            int64_t mn = (int64_t)m * (int64_t)n;
            for (int64_t i = 0; i < mn; ++i) out[i] = upml_apply_act_f64(out[i], act_tag);
        }
        return;
    }
    upml_gemm_nn_fused_f64(m, n, k, x, w, bias, has_bias, act_tag, 0, out);
}

/* Fused Linear/Matmul backward:
 * need_*: 0 = skip, 1 = accumulate (+=), 2 = direct overwrite (=, zero RFO read when grad was zeroed).
 * Converts dOut once and fuses dBias into the same pass; direct-packs W for dX and uses 12x32 TN for dW. */
UPML_EXPORT void upml_linear_bwd_f64(int32_t m, int32_t n, int32_t k,
                                     const double *x, const double *w, const double *dOut,
                                     int32_t need_bias, double *dBias,
                                     int32_t need_dx, double *dX,
                                     int32_t need_dw, double *dW) {
    upml_accel_init_once();
    int64_t work = (int64_t)m * (int64_t)n * (int64_t)k;
    if ((g_upml_blas_avail && work >= 4096) || (g_upml_cuda_avail && work >= g_upml_gpu_threshold)) {
        if (need_bias) {
            if (need_bias == 2) memset(dBias, 0, (size_t)n * sizeof(double));
            for (int32_t i = 0; i < m; ++i) {
                const double *gr = dOut + (size_t)i * n;
                for (int32_t j = 0; j < n; ++j) dBias[j] += gr[j];
            }
        }
        int dx_done = !need_dx || upml_accel_try_dgemm(m, k, n, 0, 1, 1.0, (need_dx == 1) ? 1.0 : 0.0, dOut, w, dX);
        int dw_done = !need_dw || upml_accel_try_dgemm(k, n, m, 1, 0, 1.0, (need_dw == 1) ? 1.0 : 0.0, x, dOut, dW);
        if (dx_done && dw_done) return;
        if (!dx_done) upml_gemm_f64(m, k, n, 0, 1, 1.0, (need_dx == 1) ? 1.0 : 0.0, dOut, w, dX);
        if (!dw_done) upml_gemm_f64(k, n, m, 1, 0, 1.0, (need_dw == 1) ? 1.0 : 0.0, x, dOut, dW);
        return;
    }
    if (work < 16384) {
        if (need_bias) {
            if (need_bias == 2) memset(dBias, 0, (size_t)n * sizeof(double));
            for (int32_t i = 0; i < m; ++i) {
                const double *gr = dOut + (size_t)i * n;
                for (int32_t j = 0; j < n; ++j) dBias[j] += gr[j];
            }
        }
        if (need_dx) upml_dgemm_small(m, k, n, 0, 1, 1.0, (need_dx == 1) ? 1.0 : 0.0, dOut, w, dX);
        if (need_dw) upml_dgemm_small(k, n, m, 1, 0, 1.0, (need_dw == 1) ? 1.0 : 0.0, x, dOut, dW);
        return;
    }

    __attribute__((aligned(64))) float sd_stack[4096], sx_stack[4096];
    size_t nd = (size_t)m * (size_t)n;
    float *pd = (nd <= 4096u) ? sd_stack : upml_ensure_buf(&g_tls_b, &g_tls_b_cap, nd);

    /* Single pass over dOut: convert dOut -> FP32 pd AND compute dBias simultaneously */
    if (need_bias) {
        if (need_bias == 2) {
            const double *gr0 = dOut;
            float *pd0 = pd;
            int32_t j = 0;
#if defined(__AVX512F__)
            for (; j + 8 <= n; j += 8) {
                __m512d v = _mm512_loadu_pd(gr0 + j);
                _mm512_storeu_pd(dBias + j, v);
                _mm256_storeu_ps(pd0 + j, _mm512_cvtpd_ps(v));
            }
#elif defined(__AVX2__)
            for (; j + 4 <= n; j += 4) {
                __m256d v = _mm256_loadu_pd(gr0 + j);
                _mm256_storeu_pd(dBias + j, v);
                _mm_storeu_ps(pd0 + j, _mm256_cvtpd_ps(v));
            }
#endif
            for (; j < n; ++j) { double v = gr0[j]; dBias[j] = v; pd0[j] = (float)v; }
            for (int32_t i = 1; i < m; ++i) {
                const double *gr = dOut + (size_t)i * n;
                float *pdr = pd + (size_t)i * n;
                j = 0;
#if defined(__AVX512F__)
                for (; j + 8 <= n; j += 8) {
                    __m512d v = _mm512_loadu_pd(gr + j);
                    _mm512_storeu_pd(dBias + j, _mm512_add_pd(_mm512_loadu_pd(dBias + j), v));
                    _mm256_storeu_ps(pdr + j, _mm512_cvtpd_ps(v));
                }
#elif defined(__AVX2__)
                for (; j + 4 <= n; j += 4) {
                    __m256d v = _mm256_loadu_pd(gr + j);
                    _mm256_storeu_pd(dBias + j, _mm256_add_pd(_mm256_loadu_pd(dBias + j), v));
                    _mm_storeu_ps(pdr + j, _mm256_cvtpd_ps(v));
                }
#endif
                for (; j < n; ++j) { double v = gr[j]; dBias[j] += v; pdr[j] = (float)v; }
            }
        } else {
            for (int32_t i = 0; i < m; ++i) {
                const double *gr = dOut + (size_t)i * n;
                float *pdr = pd + (size_t)i * n;
                int32_t j = 0;
#if defined(__AVX512F__)
                for (; j + 8 <= n; j += 8) {
                    __m512d v = _mm512_loadu_pd(gr + j);
                    _mm512_storeu_pd(dBias + j, _mm512_add_pd(_mm512_loadu_pd(dBias + j), v));
                    _mm256_storeu_ps(pdr + j, _mm512_cvtpd_ps(v));
                }
#elif defined(__AVX2__)
                for (; j + 4 <= n; j += 4) {
                    __m256d v = _mm256_loadu_pd(gr + j);
                    _mm256_storeu_pd(dBias + j, _mm256_add_pd(_mm256_loadu_pd(dBias + j), v));
                    _mm_storeu_ps(pdr + j, _mm256_cvtpd_ps(v));
                }
#endif
                for (; j < n; ++j) { double v = gr[j]; dBias[j] += v; pdr[j] = (float)v; }
            }
        }
    } else if (need_dx || need_dw) {
        upml_cvt_f64_to_f32_rowmajor(dOut, pd, (int64_t)nd);
    }

    if (need_dx) {
        upml_gemm_nt_f32_f64_to_f64(m, k, n, pd, w, (need_dx == 1) ? 1 : 0, dX);
    }
    if (need_dw) {
        size_t nx = (size_t)m * (size_t)k;
        float *px = (nx <= 4096u) ? sx_stack : upml_ensure_buf(&g_tls_a, &g_tls_a_cap, nx);
        upml_cvt_f64_to_f32_rowmajor(x, px, (int64_t)nx);
        upml_gemm_tn_f32_to_f64(k, n, m, px, pd, (need_dw == 1) ? 1 : 0, dW);
    }
}

UPML_EXPORT void upml_gelu_f64(int64_t n, const double *x, double *out) {
    int64_t i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= n; i += 16) {
        __m256 f0 = _mm512_cvtpd_ps(_mm512_loadu_pd(x + i));
        __m256 f1 = _mm512_cvtpd_ps(_mm512_loadu_pd(x + i + 8));
        __m512 vy = upml_pade_gelu_avx512f(_mm512_insertf32x8(_mm512_castps256_ps512(f0), f1, 1));
        _mm512_storeu_pd(out + i, _mm512_cvtps_pd(_mm512_castps512_ps256(vy)));
        _mm512_storeu_pd(out + i + 8, _mm512_cvtps_pd(_mm512_extractf32x8_ps(vy, 1)));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (; i + 8 <= n; i += 8) {
        __m128 f0 = _mm256_cvtpd_ps(_mm256_loadu_pd(x + i));
        __m128 f1 = _mm256_cvtpd_ps(_mm256_loadu_pd(x + i + 4));
        __m256 vy = upml_pade_gelu_avx2f(_mm256_insertf128_ps(_mm256_castps128_ps256(f0), f1, 1));
        _mm256_storeu_pd(out + i, _mm256_cvtps_pd(_mm256_castps256_ps128(vy)));
        _mm256_storeu_pd(out + i + 4, _mm256_cvtps_pd(_mm256_extractf128_ps(vy, 1)));
    }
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
#elif defined(__aarch64__)
    float64x2_t vz = vdupq_n_f64(0.0);
    for (; i + 2 <= n; i += 2) vst1q_f64(out + i, vmaxq_f64(vz, vld1q_f64(x + i)));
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

UPML_EXPORT double upml_mse_fwd_f64(int64_t n, const double *pred, const double *tgt) {
    double acc = 0.0;
    int64_t i = 0;
#if defined(__AVX512F__)
    __m512d vacc = _mm512_setzero_pd();
    for (; i + 8 <= n; i += 8) {
        __m512d d = _mm512_sub_pd(_mm512_loadu_pd(pred + i), _mm512_loadu_pd(tgt + i));
        vacc = _mm512_fmadd_pd(d, d, vacc);
    }
    acc = _mm512_reduce_add_pd(vacc);
#elif defined(__AVX2__) && defined(__FMA__)
    __m256d vacc = _mm256_setzero_pd();
    for (; i + 4 <= n; i += 4) {
        __m256d d = _mm256_sub_pd(_mm256_loadu_pd(pred + i), _mm256_loadu_pd(tgt + i));
        vacc = _mm256_fmadd_pd(d, d, vacc);
    }
    double tmp[4];
    _mm256_storeu_pd(tmp, vacc);
    acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
#elif defined(__aarch64__)
    float64x2_t vacc = vdupq_n_f64(0.0);
    for (; i + 2 <= n; i += 2) {
        float64x2_t d = vsubq_f64(vld1q_f64(pred + i), vld1q_f64(tgt + i));
        vacc = vfmaq_f64(vacc, d, d);
    }
    acc = vaddvq_f64(vacc);
#endif
    for (; i < n; ++i) {
        double d = pred[i] - tgt[i];
        acc += d * d;
    }
    return acc / (double)(n > 0 ? n : 1);
}

UPML_EXPORT void upml_mse_bwd_f64(int64_t n, const double *pred, const double *tgt, double scale, double *dPred) {
    int64_t i = 0;
#if defined(__AVX512F__)
    __m512d vsc = _mm512_set1_pd(scale);
    for (; i + 8 <= n; i += 8) {
        __m512d d = _mm512_sub_pd(_mm512_loadu_pd(pred + i), _mm512_loadu_pd(tgt + i));
        _mm512_storeu_pd(dPred + i, _mm512_fmadd_pd(vsc, d, _mm512_loadu_pd(dPred + i)));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    __m256d vsc = _mm256_set1_pd(scale);
    for (; i + 4 <= n; i += 4) {
        __m256d d = _mm256_sub_pd(_mm256_loadu_pd(pred + i), _mm256_loadu_pd(tgt + i));
        _mm256_storeu_pd(dPred + i, _mm256_fmadd_pd(vsc, d, _mm256_loadu_pd(dPred + i)));
    }
#elif defined(__aarch64__)
    float64x2_t vsc = vdupq_n_f64(scale);
    for (; i + 2 <= n; i += 2) {
        float64x2_t d = vsubq_f64(vld1q_f64(pred + i), vld1q_f64(tgt + i));
        vst1q_f64(dPred + i, vfmaq_f64(vld1q_f64(dPred + i), vsc, d));
    }
#endif
    for (; i < n; ++i) dPred[i] += scale * (pred[i] - tgt[i]);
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
#elif defined(__aarch64__)
        for (; j + 2 <= n; j += 2) {
            vst1q_f64(dr + j, vaddq_f64(vld1q_f64(xr + j), vld1q_f64(bias + j)));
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
        for (int32_t c = 0; c < cols; ++c) dr[c] = (dr[c] - mu) * inv_s * gamma[c] + beta[c];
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
        ss = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
#elif defined(__aarch64__)
        float64x2_t vss = vdupq_n_f64(0.0);
        for (; c + 2 <= cols; c += 2) {
            float64x2_t vx = vld1q_f64(xr + c);
            vss = vfmaq_f64(vss, vx, vx);
        }
        ss = vaddvq_f64(vss);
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
#elif defined(__aarch64__)
        float64x2_t vinv = vdupq_n_f64(inv);
        for (; c + 2 <= cols; c += 2) {
            vst1q_f64(dr + c, vmulq_f64(vmulq_f64(vld1q_f64(xr + c), vinv), vld1q_f64(weight + c)));
        }
#endif
        for (; c < cols; ++c) dr[c] = xr[c] * inv * weight[c];
    }
}

/* Im2Col + Hardware-Accelerated GEMM Conv2D (Accelerate AMX / CUDA cuBLAS / AVX-512 / AVX2 / NEON) */
UPML_EXPORT void upml_conv2d_f64(int32_t batch, int32_t cin, int32_t h, int32_t w,
                                 int32_t cout, int32_t kh, int32_t kw,
                                 int32_t stride, int32_t pad,
                                 const double *inp, const double *weight, double *out) {
    if (batch <= 0 || cin <= 0 || h <= 0 || w <= 0 || cout <= 0 || kh <= 0 || kw <= 0 || stride <= 0) return;
    int32_t oh = (h + 2 * pad - kh) / stride + 1;
    int32_t ow = (w + 2 * pad - kw) / stride + 1;
    if (oh <= 0 || ow <= 0) return;

    int32_t k_dim = cin * kh * kw;
    int32_t n_dim = oh * ow;
    size_t col_sz = (size_t)k_dim * (size_t)n_dim;
    double stack_col[4096];
    double *col = (col_sz <= 4096u) ? stack_col : (double *)malloc(col_sz * sizeof(double));
    if (col == NULL) return;

    size_t in_stride = (size_t)cin * (size_t)h * (size_t)w;
    size_t out_stride = (size_t)cout * (size_t)n_dim;

    for (int32_t b = 0; b < batch; ++b) {
        const double *in_b = inp + (size_t)b * in_stride;
        double *out_b = out + (size_t)b * out_stride;
        int32_t row_idx = 0;
        for (int32_t ic = 0; ic < cin; ++ic) {
            const double *in_c = in_b + (size_t)ic * (size_t)h * (size_t)w;
            for (int32_t ky = 0; ky < kh; ++ky) {
                for (int32_t kx = 0; kx < kw; ++kx) {
                    double *col_r = col + (size_t)row_idx * (size_t)n_dim;
                    int32_t col_pos = 0;
                    for (int32_t oy = 0; oy < oh; ++oy) {
                        int32_t iy = oy * stride + ky - pad;
                        if (iy < 0 || iy >= h) {
                            memset(col_r + col_pos, 0, (size_t)ow * sizeof(double));
                            col_pos += ow;
                        } else {
                            const double *in_row = in_c + (size_t)iy * (size_t)w;
                            for (int32_t ox = 0; ox < ow; ++ox) {
                                int32_t ix = ox * stride + kx - pad;
                                col_r[col_pos++] = (ix >= 0 && ix < w) ? in_row[ix] : 0.0;
                            }
                        }
                    }
                    row_idx++;
                }
            }
        }
        upml_gemm_f64(cout, n_dim, k_dim, 0, 0, 1.0, 0.0, weight, col, out_b);
    }

    if (col_sz > 4096u) free(col);
}

/* Zero-reduction 4-row-blocked transposed-K + masked SIMD expf Flash/L1 Causal/Full Multi-Head Attention */
UPML_EXPORT void upml_mha_heads_f64(int32_t seq_len, int32_t d_model, int32_t head_dim,
                                    int32_t h0, int32_t h1, int32_t causal,
                                    const double *q, const double *k, const double *v, double *out) {
    float inv_scale = 1.0f / sqrtf((float)(head_dim > 0 ? head_dim : 1));
    size_t qkv_sz = (size_t)seq_len * (size_t)head_dim;

    __attribute__((aligned(64))) float stack_q[4096], stack_k[4096], stack_v[4096], stack_o[4096];
    float *qh = (qkv_sz <= 4096) ? stack_q : (float *)malloc(qkv_sz * sizeof(float));
    float *kh = (qkv_sz <= 4096) ? stack_k : (float *)malloc(qkv_sz * sizeof(float));
    float *vh = (qkv_sz <= 4096) ? stack_v : (float *)malloc(qkv_sz * sizeof(float));
    float *oh = (qkv_sz <= 4096) ? stack_o : (float *)malloc(qkv_sz * sizeof(float));

    const int fast_short = (seq_len <= 64 && head_dim <= 64);

    for (int32_t h = h0; h < h1; ++h) {
        int32_t h_off = h * head_dim;
#if defined(__AVX512F__)
        if (head_dim == 16) {
            for (int32_t t = 0; t < seq_len; ++t) {
                size_t src_off = (size_t)t * d_model + h_off;
                size_t dst_off = (size_t)t * 16;
                _mm256_store_ps(qh + dst_off + 0, _mm512_cvtpd_ps(_mm512_loadu_pd(q + src_off + 0)));
                _mm256_store_ps(qh + dst_off + 8, _mm512_cvtpd_ps(_mm512_loadu_pd(q + src_off + 8)));
                _mm256_store_ps(kh + dst_off + 0, _mm512_cvtpd_ps(_mm512_loadu_pd(k + src_off + 0)));
                _mm256_store_ps(kh + dst_off + 8, _mm512_cvtpd_ps(_mm512_loadu_pd(k + src_off + 8)));
                _mm256_store_ps(vh + dst_off + 0, _mm512_cvtpd_ps(_mm512_loadu_pd(v + src_off + 0)));
                _mm256_store_ps(vh + dst_off + 8, _mm512_cvtpd_ps(_mm512_loadu_pd(v + src_off + 8)));
            }
        } else {
            for (int32_t t = 0; t < seq_len; ++t) {
                upml_cvt_f64_to_f32_rowmajor(q + (size_t)t * d_model + h_off, qh + (size_t)t * head_dim, head_dim);
                upml_cvt_f64_to_f32_rowmajor(k + (size_t)t * d_model + h_off, kh + (size_t)t * head_dim, head_dim);
                upml_cvt_f64_to_f32_rowmajor(v + (size_t)t * d_model + h_off, vh + (size_t)t * head_dim, head_dim);
            }
        }
#elif defined(__AVX2__)
        if (head_dim == 16) {
            for (int32_t t = 0; t < seq_len; ++t) {
                size_t src_off = (size_t)t * d_model + h_off;
                size_t dst_off = (size_t)t * 16;
                _mm_store_ps(qh + dst_off +  0, _mm256_cvtpd_ps(_mm256_loadu_pd(q + src_off +  0)));
                _mm_store_ps(qh + dst_off +  4, _mm256_cvtpd_ps(_mm256_loadu_pd(q + src_off +  4)));
                _mm_store_ps(qh + dst_off +  8, _mm256_cvtpd_ps(_mm256_loadu_pd(q + src_off +  8)));
                _mm_store_ps(qh + dst_off + 12, _mm256_cvtpd_ps(_mm256_loadu_pd(q + src_off + 12)));
                _mm_store_ps(kh + dst_off +  0, _mm256_cvtpd_ps(_mm256_loadu_pd(k + src_off +  0)));
                _mm_store_ps(kh + dst_off +  4, _mm256_cvtpd_ps(_mm256_loadu_pd(k + src_off +  4)));
                _mm_store_ps(kh + dst_off +  8, _mm256_cvtpd_ps(_mm256_loadu_pd(k + src_off +  8)));
                _mm_store_ps(kh + dst_off + 12, _mm256_cvtpd_ps(_mm256_loadu_pd(k + src_off + 12)));
                _mm_store_ps(vh + dst_off +  0, _mm256_cvtpd_ps(_mm256_loadu_pd(v + src_off +  0)));
                _mm_store_ps(vh + dst_off +  4, _mm256_cvtpd_ps(_mm256_loadu_pd(v + src_off +  4)));
                _mm_store_ps(vh + dst_off +  8, _mm256_cvtpd_ps(_mm256_loadu_pd(v + src_off +  8)));
                _mm_store_ps(vh + dst_off + 12, _mm256_cvtpd_ps(_mm256_loadu_pd(v + src_off + 12)));
            }
        } else {
            for (int32_t t = 0; t < seq_len; ++t) {
                upml_cvt_f64_to_f32_rowmajor(q + (size_t)t * d_model + h_off, qh + (size_t)t * head_dim, head_dim);
                upml_cvt_f64_to_f32_rowmajor(k + (size_t)t * d_model + h_off, kh + (size_t)t * head_dim, head_dim);
                upml_cvt_f64_to_f32_rowmajor(v + (size_t)t * d_model + h_off, vh + (size_t)t * head_dim, head_dim);
            }
        }
#else
        for (int32_t t = 0; t < seq_len; ++t) {
            upml_cvt_f64_to_f32_rowmajor(q + (size_t)t * d_model + h_off, qh + (size_t)t * head_dim, head_dim);
            upml_cvt_f64_to_f32_rowmajor(k + (size_t)t * d_model + h_off, kh + (size_t)t * head_dim, head_dim);
            upml_cvt_f64_to_f32_rowmajor(v + (size_t)t * d_model + h_off, vh + (size_t)t * head_dim, head_dim);
        }
#endif

        int stored_direct = 0;
        int accel_done = 0;
        upml_accel_init_once();
        int64_t mha_work = (int64_t)seq_len * (int64_t)seq_len * (int64_t)head_dim;
        if ((g_upml_blas_avail && mha_work >= 4096) || (g_upml_cuda_avail && mha_work >= g_upml_gpu_threshold)) {
            size_t sc_sz = (size_t)seq_len * (size_t)seq_len;
            float stack_sc[4096];
            float *sc = (sc_sz <= 4096u) ? stack_sc : (float *)malloc(sc_sz * sizeof(float));
            if (sc != NULL) {
                if (upml_accel_try_sgemm(seq_len, seq_len, head_dim, 0, 1, inv_scale, 0.0f, qh, kh, sc)) {
                    for (int32_t t = 0; t < seq_len; ++t) {
                        int32_t limit = causal ? (t + 1) : seq_len;
                        float *row = sc + (size_t)t * (size_t)seq_len;
                        float mx = -1e30f;
                        for (int32_t s = 0; s < limit; ++s) {
                            if (row[s] > mx) mx = row[s];
                        }
                        float denom = 0.0f;
                        for (int32_t s = 0; s < limit; ++s) {
                            float e = expf(row[s] - mx);
                            row[s] = e;
                            denom += e;
                        }
                        float inv_d = 1.0f / (denom > 1e-30f ? denom : 1.0f);
                        for (int32_t s = 0; s < limit; ++s) row[s] *= inv_d;
                        for (int32_t s = limit; s < seq_len; ++s) row[s] = 0.0f;
                    }
                    if (upml_accel_try_sgemm(seq_len, head_dim, seq_len, 0, 0, 1.0f, 0.0f, sc, vh, oh)) {
                        accel_done = 1;
                    }
                }
                if (sc_sz > 4096u) free(sc);
            }
        }
        if (accel_done) {
            /* Output already computed in oh via Apple Accelerate AMX or NVIDIA cuBLAS */
        } else if (fast_short) {
#if defined(__AVX512F__)
            int32_t sp = (seq_len + 15) & ~15;
            __attribute__((aligned(64))) float kt[64 * 64];
            if ((seq_len & 7) == 0 && (head_dim & 7) == 0) {
                for (int32_t s0 = 0; s0 < seq_len; s0 += 8) {
                    for (int32_t d0 = 0; d0 < head_dim; d0 += 8) {
                        upml_transpose_8x8_ps(kh + (size_t)s0 * head_dim + d0, head_dim, kt + (size_t)d0 * sp + s0, sp);
                    }
                }
            } else {
                for (int32_t d = 0; d < head_dim; ++d) {
                    float *ktd = kt + (size_t)d * sp;
                    for (int32_t s = 0; s < seq_len; ++s) ktd[s] = kh[(size_t)s * head_dim + d];
                    for (int32_t s = seq_len; s < sp; ++s) ktd[s] = 0.0f;
                }
            }
            const __m512 vscale = _mm512_set1_ps(inv_scale);
            const __m512 vneg = _mm512_set1_ps(-1e30f);
            const __m512 vzero = _mm512_setzero_ps();

            if (head_dim == 16 && (seq_len & 3) == 0) {
                /* 4-row blocked AVX-512 causal/full MHA: 4x fewer K/V loads, zero FMA latency stalls, direct f64 output */
                __attribute__((aligned(64))) float wrows[4][64];
                for (int32_t t = 0; t < seq_len; t += 4) {
                    int32_t lim[4];
                    lim[0] = causal ? (t + 1) : seq_len;
                    lim[1] = causal ? (t + 2) : seq_len;
                    lim[2] = causal ? (t + 3) : seq_len;
                    lim[3] = causal ? (t + 4) : seq_len;
                    int32_t max_lim = lim[3];
                    int32_t ablk = (max_lim + 15) >> 4;
                    const float *qt0 = qh + (size_t)(t + 0) * 16;
                    const float *qt1 = qh + (size_t)(t + 1) * 16;
                    const float *qt2 = qh + (size_t)(t + 2) * 16;
                    const float *qt3 = qh + (size_t)(t + 3) * 16;
                    __m512 sb[4][4];
                    for (int32_t b = 0; b < ablk; ++b) {
                        sb[0][b] = vzero; sb[1][b] = vzero; sb[2][b] = vzero; sb[3][b] = vzero;
                    }
                    for (int32_t d = 0; d < 16; ++d) {
                        const float *ktd = kt + (size_t)d * sp;
                        __m512 q0 = _mm512_set1_ps(qt0[d]);
                        __m512 q1 = _mm512_set1_ps(qt1[d]);
                        __m512 q2 = _mm512_set1_ps(qt2[d]);
                        __m512 q3 = _mm512_set1_ps(qt3[d]);
                        for (int32_t b = 0; b < ablk; ++b) {
                            __m512 vk = _mm512_load_ps(ktd + b * 16);
                            sb[0][b] = _mm512_fmadd_ps(q0, vk, sb[0][b]);
                            sb[1][b] = _mm512_fmadd_ps(q1, vk, sb[1][b]);
                            sb[2][b] = _mm512_fmadd_ps(q2, vk, sb[2][b]);
                            sb[3][b] = _mm512_fmadd_ps(q3, vk, sb[3][b]);
                        }
                    }
                    for (int r = 0; r < 4; ++r) {
                        __m512 vmax = vneg;
                        for (int32_t b = 0; b < ablk; ++b) {
                            int32_t rem = lim[r] - b * 16;
                            __mmask16 km = (rem >= 16) ? 0xFFFFu : (rem > 0 ? (uint16_t)((1u << rem) - 1u) : 0u);
                            sb[r][b] = _mm512_mask_mov_ps(vneg, km, _mm512_mul_ps(sb[r][b], vscale));
                            vmax = _mm512_max_ps(vmax, sb[r][b]);
                        }
                        __m512 vmx = _mm512_set1_ps(_mm512_reduce_max_ps(vmax));
                        __m512 vsum = vzero;
                        for (int32_t b = 0; b < ablk; ++b) {
                            int32_t rem = lim[r] - b * 16;
                            __mmask16 km = (rem >= 16) ? 0xFFFFu : (rem > 0 ? (uint16_t)((1u << rem) - 1u) : 0u);
                            __m512 ve = _mm512_maskz_mov_ps(km, upml_expf_avx512(_mm512_sub_ps(sb[r][b], vmx)));
                            sb[r][b] = ve;
                            vsum = _mm512_add_ps(vsum, ve);
                        }
                        __m512 vinv = _mm512_set1_ps(1.0f / _mm512_reduce_add_ps(vsum));
                        for (int32_t b = 0; b < ablk; ++b) _mm512_store_ps(wrows[r] + b * 16, _mm512_mul_ps(sb[r][b], vinv));
                    }
                    __m512 vo0 = vzero, vo1 = vzero, vo2 = vzero, vo3 = vzero;
                    for (int32_t si = 0; si < max_lim; ++si) {
                        __m512 vv = _mm512_load_ps(vh + (size_t)si * 16);
                        vo0 = _mm512_fmadd_ps(_mm512_set1_ps(wrows[0][si]), vv, vo0);
                        vo1 = _mm512_fmadd_ps(_mm512_set1_ps(wrows[1][si]), vv, vo1);
                        vo2 = _mm512_fmadd_ps(_mm512_set1_ps(wrows[2][si]), vv, vo2);
                        vo3 = _mm512_fmadd_ps(_mm512_set1_ps(wrows[3][si]), vv, vo3);
                    }
                    upml_store16_direct_avx512(out + (size_t)(t + 0) * d_model + h_off, vo0);
                    upml_store16_direct_avx512(out + (size_t)(t + 1) * d_model + h_off, vo1);
                    upml_store16_direct_avx512(out + (size_t)(t + 2) * d_model + h_off, vo2);
                    upml_store16_direct_avx512(out + (size_t)(t + 3) * d_model + h_off, vo3);
                }
                stored_direct = 1;
            } else {
                __attribute__((aligned(64))) float wrow[64];
                for (int32_t t = 0; t < seq_len; ++t) {
                    int32_t limit = causal ? (t + 1) : seq_len;
                    int32_t ablk = (limit + 15) >> 4;
                    const float *qt = qh + (size_t)t * head_dim;
                    __m512 sb[4];
                    __m512 vmax = vneg;
                    for (int32_t b = 0; b < ablk; ++b) sb[b] = vzero;
                    for (int32_t d = 0; d < head_dim; ++d) {
                        __m512 vq = _mm512_set1_ps(qt[d]);
                        const float *ktd = kt + (size_t)d * sp;
                        for (int32_t b = 0; b < ablk; ++b) {
                            sb[b] = _mm512_fmadd_ps(vq, _mm512_load_ps(ktd + b * 16), sb[b]);
                        }
                    }
                    for (int32_t b = 0; b < ablk; ++b) {
                        int32_t rem = limit - b * 16;
                        __mmask16 km = (rem >= 16) ? 0xFFFFu : (uint16_t)((1u << rem) - 1u);
                        sb[b] = _mm512_mask_mov_ps(vneg, km, _mm512_mul_ps(sb[b], vscale));
                        vmax = _mm512_max_ps(vmax, sb[b]);
                    }
                    __m512 vmx = _mm512_set1_ps(_mm512_reduce_max_ps(vmax));
                    __m512 vsum = vzero;
                    for (int32_t b = 0; b < ablk; ++b) {
                        int32_t rem = limit - b * 16;
                        __mmask16 km = (rem >= 16) ? 0xFFFFu : (uint16_t)((1u << rem) - 1u);
                        __m512 ve = _mm512_maskz_mov_ps(km, upml_expf_avx512(_mm512_sub_ps(sb[b], vmx)));
                        sb[b] = ve;
                        vsum = _mm512_add_ps(vsum, ve);
                    }
                    __m512 vinv = _mm512_set1_ps(1.0f / _mm512_reduce_add_ps(vsum));
                    for (int32_t b = 0; b < ablk; ++b) _mm512_store_ps(wrow + b * 16, _mm512_mul_ps(sb[b], vinv));

                    float *ot = oh + (size_t)t * head_dim;
                    memset(ot, 0, (size_t)head_dim * sizeof(float));
                    for (int32_t si = 0; si < limit; ++si) {
                        float w = wrow[si];
                        const float *vs = vh + (size_t)si * head_dim;
                        int32_t d = 0;
                        __m512 vw = _mm512_set1_ps(w);
                        for (; d + 16 <= head_dim; d += 16) {
                            _mm512_storeu_ps(ot + d, _mm512_fmadd_ps(vw, _mm512_loadu_ps(vs + d), _mm512_loadu_ps(ot + d)));
                        }
                        for (; d < head_dim; ++d) ot[d] += w * vs[d];
                    }
                }
            }
#elif defined(__AVX2__) && defined(__FMA__)
            int32_t sp = (seq_len + 7) & ~7;
            __attribute__((aligned(32))) float kt[64 * 64];
            if ((seq_len & 7) == 0 && (head_dim & 7) == 0) {
                for (int32_t s0 = 0; s0 < seq_len; s0 += 8) {
                    for (int32_t d0 = 0; d0 < head_dim; d0 += 8) {
                        upml_transpose_8x8_ps(kh + (size_t)s0 * head_dim + d0, head_dim, kt + (size_t)d0 * sp + s0, sp);
                    }
                }
            } else {
                for (int32_t d = 0; d < head_dim; ++d) {
                    float *ktd = kt + (size_t)d * sp;
                    for (int32_t s = 0; s < seq_len; ++s) ktd[s] = kh[(size_t)s * head_dim + d];
                    for (int32_t s = seq_len; s < sp; ++s) ktd[s] = 0.0f;
                }
            }
            const __m256 vscale = _mm256_set1_ps(inv_scale);
            const __m256 vneg = _mm256_set1_ps(-1e30f);
            const __m256 vzero = _mm256_setzero_ps();
            const __m256 vlanes = _mm256_setr_ps(0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f);

            if (head_dim == 16 && (seq_len & 3) == 0 && seq_len <= 32) {
                __attribute__((aligned(32))) float wrows[4][32];
                for (int32_t t = 0; t < seq_len; t += 4) {
                    int32_t lim[4];
                    lim[0] = causal ? (t + 1) : seq_len;
                    lim[1] = causal ? (t + 2) : seq_len;
                    lim[2] = causal ? (t + 3) : seq_len;
                    lim[3] = causal ? (t + 4) : seq_len;
                    int32_t max_lim = lim[3];
                    int32_t ablk = (max_lim + 7) >> 3;
                    const float *qt0 = qh + (size_t)(t + 0) * 16;
                    const float *qt1 = qh + (size_t)(t + 1) * 16;
                    const float *qt2 = qh + (size_t)(t + 2) * 16;
                    const float *qt3 = qh + (size_t)(t + 3) * 16;
                    __m256 sb[4][4];
                    for (int32_t b = 0; b < ablk; ++b) {
                        sb[0][b] = vzero; sb[1][b] = vzero; sb[2][b] = vzero; sb[3][b] = vzero;
                    }
                    for (int32_t d = 0; d < 16; ++d) {
                        const float *ktd = kt + (size_t)d * sp;
                        __m256 q0 = _mm256_set1_ps(qt0[d]);
                        __m256 q1 = _mm256_set1_ps(qt1[d]);
                        __m256 q2 = _mm256_set1_ps(qt2[d]);
                        __m256 q3 = _mm256_set1_ps(qt3[d]);
                        for (int32_t b = 0; b < ablk; ++b) {
                            __m256 vk = _mm256_load_ps(ktd + b * 8);
                            sb[0][b] = _mm256_fmadd_ps(q0, vk, sb[0][b]);
                            sb[1][b] = _mm256_fmadd_ps(q1, vk, sb[1][b]);
                            sb[2][b] = _mm256_fmadd_ps(q2, vk, sb[2][b]);
                            sb[3][b] = _mm256_fmadd_ps(q3, vk, sb[3][b]);
                        }
                    }
                    for (int r = 0; r < 4; ++r) {
                        __m256 vmax = vneg;
                        for (int32_t b = 0; b < ablk; ++b) {
                            __m256 vlim = _mm256_set1_ps((float)(lim[r] - b * 8));
                            __m256 msk = _mm256_cmp_ps(vlanes, vlim, _CMP_LT_OQ);
                            sb[r][b] = _mm256_blendv_ps(vneg, _mm256_mul_ps(sb[r][b], vscale), msk);
                            vmax = _mm256_max_ps(vmax, sb[r][b]);
                        }
                        __m256 vmx = _mm256_set1_ps(upml_hmax256_ps(vmax));
                        __m256 vsum = vzero;
                        for (int32_t b = 0; b < ablk; ++b) {
                            __m256 vlim = _mm256_set1_ps((float)(lim[r] - b * 8));
                            __m256 msk = _mm256_cmp_ps(vlanes, vlim, _CMP_LT_OQ);
                            __m256 ve = _mm256_and_ps(msk, upml_expf_avx2(_mm256_sub_ps(sb[r][b], vmx)));
                            sb[r][b] = ve;
                            vsum = _mm256_add_ps(vsum, ve);
                        }
                        __m256 vinv = _mm256_set1_ps(1.0f / upml_hsum256_ps(vsum));
                        for (int32_t b = 0; b < ablk; ++b) _mm256_store_ps(wrows[r] + b * 8, _mm256_mul_ps(sb[r][b], vinv));
                    }
                    __m256 vo00 = vzero, vo01 = vzero, vo10 = vzero, vo11 = vzero;
                    __m256 vo20 = vzero, vo21 = vzero, vo30 = vzero, vo31 = vzero;
                    for (int32_t si = 0; si < max_lim; ++si) {
                        const float *vs = vh + (size_t)si * 16;
                        __m256 vv0 = _mm256_load_ps(vs);
                        __m256 vv1 = _mm256_load_ps(vs + 8);
                        __m256 w0 = _mm256_set1_ps(wrows[0][si]);
                        __m256 w1 = _mm256_set1_ps(wrows[1][si]);
                        __m256 w2 = _mm256_set1_ps(wrows[2][si]);
                        __m256 w3 = _mm256_set1_ps(wrows[3][si]);
                        vo00 = _mm256_fmadd_ps(w0, vv0, vo00); vo01 = _mm256_fmadd_ps(w0, vv1, vo01);
                        vo10 = _mm256_fmadd_ps(w1, vv0, vo10); vo11 = _mm256_fmadd_ps(w1, vv1, vo11);
                        vo20 = _mm256_fmadd_ps(w2, vv0, vo20); vo21 = _mm256_fmadd_ps(w2, vv1, vo21);
                        vo30 = _mm256_fmadd_ps(w3, vv0, vo30); vo31 = _mm256_fmadd_ps(w3, vv1, vo31);
                    }
                    upml_store8_direct_avx2(out + (size_t)(t + 0) * d_model + h_off + 0, vo00);
                    upml_store8_direct_avx2(out + (size_t)(t + 0) * d_model + h_off + 8, vo01);
                    upml_store8_direct_avx2(out + (size_t)(t + 1) * d_model + h_off + 0, vo10);
                    upml_store8_direct_avx2(out + (size_t)(t + 1) * d_model + h_off + 8, vo11);
                    upml_store8_direct_avx2(out + (size_t)(t + 2) * d_model + h_off + 0, vo20);
                    upml_store8_direct_avx2(out + (size_t)(t + 2) * d_model + h_off + 8, vo21);
                    upml_store8_direct_avx2(out + (size_t)(t + 3) * d_model + h_off + 0, vo30);
                    upml_store8_direct_avx2(out + (size_t)(t + 3) * d_model + h_off + 8, vo31);
                }
                stored_direct = 1;
            } else {
                __attribute__((aligned(32))) float wrow[64];
                for (int32_t t = 0; t < seq_len; ++t) {
                    int32_t limit = causal ? (t + 1) : seq_len;
                    int32_t ablk = (limit + 7) >> 3;
                    const float *qt = qh + (size_t)t * head_dim;
                    __m256 sb[8];
                    __m256 vmax = vneg;
                    for (int32_t b = 0; b < ablk; ++b) sb[b] = vzero;
                    for (int32_t d = 0; d < head_dim; ++d) {
                        __m256 vq = _mm256_set1_ps(qt[d]);
                        const float *ktd = kt + (size_t)d * sp;
                        for (int32_t b = 0; b < ablk; ++b) {
                            sb[b] = _mm256_fmadd_ps(vq, _mm256_load_ps(ktd + b * 8), sb[b]);
                        }
                    }
                    for (int32_t b = 0; b < ablk; ++b) {
                        __m256 vlim = _mm256_set1_ps((float)(limit - b * 8));
                        __m256 msk = _mm256_cmp_ps(vlanes, vlim, _CMP_LT_OQ);
                        sb[b] = _mm256_blendv_ps(vneg, _mm256_mul_ps(sb[b], vscale), msk);
                        vmax = _mm256_max_ps(vmax, sb[b]);
                    }
                    __m256 vmx = _mm256_set1_ps(upml_hmax256_ps(vmax));
                    __m256 vsum = vzero;
                    for (int32_t b = 0; b < ablk; ++b) {
                        __m256 vlim = _mm256_set1_ps((float)(limit - b * 8));
                        __m256 msk = _mm256_cmp_ps(vlanes, vlim, _CMP_LT_OQ);
                        __m256 ve = _mm256_and_ps(msk, upml_expf_avx2(_mm256_sub_ps(sb[b], vmx)));
                        sb[b] = ve;
                        vsum = _mm256_add_ps(vsum, ve);
                    }
                    __m256 vinv = _mm256_set1_ps(1.0f / upml_hsum256_ps(vsum));
                    for (int32_t b = 0; b < ablk; ++b) _mm256_store_ps(wrow + b * 8, _mm256_mul_ps(sb[b], vinv));

                    float *ot = oh + (size_t)t * head_dim;
                    memset(ot, 0, (size_t)head_dim * sizeof(float));
                    for (int32_t si = 0; si < limit; ++si) {
                        float w = wrow[si];
                        const float *vs = vh + (size_t)si * head_dim;
                        int32_t d = 0;
                        __m256 vw = _mm256_set1_ps(w);
                        for (; d + 8 <= head_dim; d += 8) {
                            _mm256_storeu_ps(ot + d, _mm256_fmadd_ps(vw, _mm256_loadu_ps(vs + d), _mm256_loadu_ps(ot + d)));
                        }
                        for (; d < head_dim; ++d) ot[d] += w * vs[d];
                    }
                }
            }
#else
            float sr[64];
            for (int32_t t = 0; t < seq_len; ++t) {
                int32_t limit = causal ? (t + 1) : seq_len;
                const float *qt = qh + (size_t)t * head_dim;
                float mx = -1e30f;
                for (int32_t s = 0; s < limit; ++s) {
                    const float *ks = kh + (size_t)s * head_dim;
                    float dot = 0.0f;
                    for (int32_t d = 0; d < head_dim; ++d) dot += qt[d] * ks[d];
                    float val = dot * inv_scale;
                    sr[s] = val;
                    if (val > mx) mx = val;
                }
                float denom = 0.0f;
                for (int32_t s = 0; s < limit; ++s) { float e = expf(sr[s] - mx); sr[s] = e; denom += e; }
                float inv_d = 1.0f / denom;
                float *ot = oh + (size_t)t * head_dim;
                memset(ot, 0, (size_t)head_dim * sizeof(float));
                for (int32_t si = 0; si < limit; ++si) {
                    float w = sr[si] * inv_d;
                    const float *vs = vh + (size_t)si * head_dim;
                    for (int32_t d = 0; d < head_dim; ++d) ot[d] += w * vs[d];
                }
            }
#endif
        } else {
            /* Online-softmax FlashAttention for long sequences (O(1) extra memory) */
            const int32_t BK = 64;
            float tile_s[64];
            for (int32_t t = 0; t < seq_len; ++t) {
                int32_t limit = causal ? (t + 1) : seq_len;
                const float *qt = qh + (size_t)t * head_dim;
                float *ot = oh + (size_t)t * head_dim;
                memset(ot, 0, (size_t)head_dim * sizeof(float));
                float m_i = -1e30f, l_i = 0.0f;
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

        if (!stored_direct) {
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
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        int32_t i = 0;
        for (; i + 16 <= in_dim; i += 16) {
            __m512 vx = _mm512_loadu_ps(xf + i);
            a0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(r0 + i)))), vx, a0);
            a1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(r1 + i)))), vx, a1);
            a2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(r2 + i)))), vx, a2);
            a3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(r3 + i)))), vx, a3);
        }
        float s0 = _mm512_reduce_add_ps(a0), s1 = _mm512_reduce_add_ps(a1);
        float s2 = _mm512_reduce_add_ps(a2), s3 = _mm512_reduce_add_ps(a3);
        for (; i < in_dim; ++i) {
            float xv = xf[i];
            s0 += (float)r0[i] * xv; s1 += (float)r1[i] * xv;
            s2 += (float)r2[i] * xv; s3 += (float)r3[i] * xv;
        }
        out[o + 0] = (double)s0 * scales[o + 0]; out[o + 1] = (double)s1 * scales[o + 1];
        out[o + 2] = (double)s2 * scales[o + 2]; out[o + 3] = (double)s3 * scales[o + 3];
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (; o + 4 <= out_dim; o += 4) {
        const int8_t *r0 = q_bytes + (size_t)(o + 0) * in_dim;
        const int8_t *r1 = q_bytes + (size_t)(o + 1) * in_dim;
        const int8_t *r2 = q_bytes + (size_t)(o + 2) * in_dim;
        const int8_t *r3 = q_bytes + (size_t)(o + 3) * in_dim;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        int32_t i = 0;
        for (; i + 8 <= in_dim; i += 8) {
            __m256 vx = _mm256_loadu_ps(xf + i);
            a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(r0 + i)))), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(r1 + i)))), vx, a1);
            a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(r2 + i)))), vx, a2);
            a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(r3 + i)))), vx, a3);
        }
        float s0 = upml_hsum256_ps(a0), s1 = upml_hsum256_ps(a1);
        float s2 = upml_hsum256_ps(a2), s3 = upml_hsum256_ps(a3);
        for (; i < in_dim; ++i) {
            float xv = xf[i];
            s0 += (float)r0[i] * xv; s1 += (float)r1[i] * xv;
            s2 += (float)r2[i] * xv; s3 += (float)r3[i] * xv;
        }
        out[o + 0] = (double)s0 * scales[o + 0]; out[o + 1] = (double)s1 * scales[o + 1];
        out[o + 2] = (double)s2 * scales[o + 2]; out[o + 3] = (double)s3 * scales[o + 3];
    }
#endif
    for (; o < out_dim; ++o) {
        const int8_t *row = q_bytes + (size_t)o * in_dim;
        float acc = 0.0f;
        for (int32_t i = 0; i < in_dim; ++i) acc += (float)row[i] * xf[i];
        out[o] = (double)acc * scales[o];
    }
}

/* Fused 2x-unrolled L2-resident AVX-512 / AVX2 bias-corrected AdamW step with interleaved FP32 (m, v) tile buffer */
UPML_EXPORT void upml_adamw_step_f64_mv32(int64_t n, double *p, const double *g, float *mv,
                                          double b1, double om1, double b2, double om2,
                                          double eff_step, double eff_eps, double decay) {
    int64_t i = 0;
#if defined(__AVX512F__)
    const __m512 vb1 = _mm512_set1_ps((float)b1), vom1 = _mm512_set1_ps((float)om1);
    const __m512 vb2 = _mm512_set1_ps((float)b2), vom2 = _mm512_set1_ps((float)om2);
    const __m512 ves = _mm512_set1_ps((float)eff_step), vee = _mm512_set1_ps((float)eff_eps);
    const __m512d vdec = _mm512_set1_pd(decay);
    const __m512 vzero = _mm512_setzero_ps();
    for (; i + 32 <= n; i += 32) {
        float *mv0 = mv + (size_t)i * 2u;
        float *mv1 = mv0 + 32;

        __m512 vg0 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm512_cvtpd_ps(_mm512_loadu_pd(g + i +  0))),
                                        _mm512_cvtpd_ps(_mm512_loadu_pd(g + i +  8)), 1);
        __m512 vg1 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm512_cvtpd_ps(_mm512_loadu_pd(g + i + 16))),
                                        _mm512_cvtpd_ps(_mm512_loadu_pd(g + i + 24)), 1);

        __m512 vm0 = _mm512_fmadd_ps(vb1, _mm512_loadu_ps(mv0 +  0), _mm512_mul_ps(vom1, vg0));
        __m512 vv0 = _mm512_fmadd_ps(vb2, _mm512_loadu_ps(mv0 + 16), _mm512_mul_ps(vom2, _mm512_mul_ps(vg0, vg0)));
        __m512 vm1 = _mm512_fmadd_ps(vb1, _mm512_loadu_ps(mv1 +  0), _mm512_mul_ps(vom1, vg1));
        __m512 vv1 = _mm512_fmadd_ps(vb2, _mm512_loadu_ps(mv1 + 16), _mm512_mul_ps(vom2, _mm512_mul_ps(vg1, vg1)));
        _mm512_storeu_ps(mv0 +  0, vm0);
        _mm512_storeu_ps(mv0 + 16, vv0);
        _mm512_storeu_ps(mv1 +  0, vm1);
        _mm512_storeu_ps(mv1 + 16, vv1);

        __mmask16 nz0 = _mm512_cmp_ps_mask(vv0, vzero, _CMP_GT_OQ);
        __mmask16 nz1 = _mm512_cmp_ps_mask(vv1, vzero, _CMP_GT_OQ);
        __m512 d0 = _mm512_fmadd_ps(vv0, _mm512_maskz_rsqrt14_ps(nz0, vv0), vee);
        __m512 d1 = _mm512_fmadd_ps(vv1, _mm512_maskz_rsqrt14_ps(nz1, vv1), vee);
        __m512 del0 = _mm512_mul_ps(_mm512_mul_ps(ves, vm0), _mm512_rcp14_ps(d0));
        __m512 del1 = _mm512_mul_ps(_mm512_mul_ps(ves, vm1), _mm512_rcp14_ps(d1));

        _mm512_storeu_pd(p + i +  0, _mm512_fmsub_pd(_mm512_loadu_pd(p + i +  0), vdec, _mm512_cvtps_pd(_mm512_castps512_ps256(del0))));
        _mm512_storeu_pd(p + i +  8, _mm512_fmsub_pd(_mm512_loadu_pd(p + i +  8), vdec, _mm512_cvtps_pd(_mm512_extractf32x8_ps(del0, 1))));
        _mm512_storeu_pd(p + i + 16, _mm512_fmsub_pd(_mm512_loadu_pd(p + i + 16), vdec, _mm512_cvtps_pd(_mm512_castps512_ps256(del1))));
        _mm512_storeu_pd(p + i + 24, _mm512_fmsub_pd(_mm512_loadu_pd(p + i + 24), vdec, _mm512_cvtps_pd(_mm512_extractf32x8_ps(del1, 1))));
    }
    for (; i + 16 <= n; i += 16) {
        float *mv0 = mv + (size_t)i * 2u;
        __m512 vg = _mm512_insertf32x8(_mm512_castps256_ps512(_mm512_cvtpd_ps(_mm512_loadu_pd(g + i))),
                                       _mm512_cvtpd_ps(_mm512_loadu_pd(g + i + 8)), 1);
        __m512 vm = _mm512_fmadd_ps(vb1, _mm512_loadu_ps(mv0), _mm512_mul_ps(vom1, vg));
        __m512 vv = _mm512_fmadd_ps(vb2, _mm512_loadu_ps(mv0 + 16), _mm512_mul_ps(vom2, _mm512_mul_ps(vg, vg)));
        _mm512_storeu_ps(mv0, vm);
        _mm512_storeu_ps(mv0 + 16, vv);
        __mmask16 nz = _mm512_cmp_ps_mask(vv, vzero, _CMP_GT_OQ);
        __m512 d = _mm512_fmadd_ps(vv, _mm512_maskz_rsqrt14_ps(nz, vv), vee);
        __m512 del = _mm512_mul_ps(_mm512_mul_ps(ves, vm), _mm512_rcp14_ps(d));
        _mm512_storeu_pd(p + i + 0, _mm512_fmsub_pd(_mm512_loadu_pd(p + i + 0), vdec, _mm512_cvtps_pd(_mm512_castps512_ps256(del))));
        _mm512_storeu_pd(p + i + 8, _mm512_fmsub_pd(_mm512_loadu_pd(p + i + 8), vdec, _mm512_cvtps_pd(_mm512_extractf32x8_ps(del, 1))));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256 vb1 = _mm256_set1_ps((float)b1), vom1 = _mm256_set1_ps((float)om1);
    const __m256 vb2 = _mm256_set1_ps((float)b2), vom2 = _mm256_set1_ps((float)om2);
    const __m256 ves = _mm256_set1_ps((float)eff_step), vee = _mm256_set1_ps((float)eff_eps);
    const __m256d vdec = _mm256_set1_pd(decay);
    const __m256 vhalf = _mm256_set1_ps(0.5f), v15 = _mm256_set1_ps(1.5f), vzero = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        float *mv0 = mv + (size_t)i * 2u;
        __m256 vg0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(_mm256_loadu_pd(g + i +  0))),
                                          _mm256_cvtpd_ps(_mm256_loadu_pd(g + i +  4)), 1);
        __m256 vg1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(_mm256_loadu_pd(g + i +  8))),
                                          _mm256_cvtpd_ps(_mm256_loadu_pd(g + i + 12)), 1);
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
        __m256 del0 = _mm256_div_ps(_mm256_mul_ps(ves, vm0), d0);
        __m256 del1 = _mm256_div_ps(_mm256_mul_ps(ves, vm1), d1);
        _mm256_storeu_pd(p + i +  0, _mm256_fmsub_pd(_mm256_loadu_pd(p + i +  0), vdec, _mm256_cvtps_pd(_mm256_castps256_ps128(del0))));
        _mm256_storeu_pd(p + i +  4, _mm256_fmsub_pd(_mm256_loadu_pd(p + i +  4), vdec, _mm256_cvtps_pd(_mm256_extractf128_ps(del0, 1))));
        _mm256_storeu_pd(p + i +  8, _mm256_fmsub_pd(_mm256_loadu_pd(p + i +  8), vdec, _mm256_cvtps_pd(_mm256_castps256_ps128(del1))));
        _mm256_storeu_pd(p + i + 12, _mm256_fmsub_pd(_mm256_loadu_pd(p + i + 12), vdec, _mm256_cvtps_pd(_mm256_extractf128_ps(del1, 1))));
    }
#endif
    float fb1 = (float)b1, fom1 = (float)om1, fb2 = (float)b2, fom2 = (float)om2;
    float fes = (float)eff_step, fee = (float)eff_eps;
    for (; i < n; ++i) {
        int64_t blk = (i & ~15LL) * 2LL;
        int64_t off = i & 15LL;
        float gf = (float)g[i];
        float mf = fb1 * mv[blk + off] + fom1 * gf;
        float vf = fb2 * mv[blk + 16 + off] + fom2 * gf * gf;
        mv[blk + off] = mf;
        mv[blk + 16 + off] = vf;
        p[i] = p[i] * decay - (double)(fes * mf / (sqrtf(vf) + fee));
    }
}

/* Fused AVX-512 / AVX2 bias-corrected AdamW step with compact FP32 moments and FP64 master weights */
UPML_EXPORT void upml_adamw_step_f64_m32(int64_t n, double *p, const double *g, float *m, float *v,
                                         double b1, double om1, double b2, double om2,
                                         double eff_step, double eff_eps, double decay) {
    int64_t i = 0;
#if defined(__AVX512F__)
    __m512 vb1 = _mm512_set1_ps((float)b1), vom1 = _mm512_set1_ps((float)om1);
    __m512 vb2 = _mm512_set1_ps((float)b2), vom2 = _mm512_set1_ps((float)om2);
    __m512 ves = _mm512_set1_ps((float)eff_step), vee = _mm512_set1_ps((float)eff_eps);
    __m512d vdec = _mm512_set1_pd(decay);
    __m512 vzero = _mm512_setzero_ps();
    const int stream_g = (n >= 32768);
    for (; i + 16 <= n; i += 16) {
        if (stream_g) {
            _mm_prefetch((const char *)(g + i + 64), _MM_HINT_NTA);
            _mm_prefetch((const char *)(g + i + 72), _MM_HINT_NTA);
        }
        __m256 g_lo = _mm512_cvtpd_ps(_mm512_loadu_pd(g + i));
        __m256 g_hi = _mm512_cvtpd_ps(_mm512_loadu_pd(g + i + 8));
        __m512 vg = _mm512_insertf32x8(_mm512_castps256_ps512(g_lo), g_hi, 1);
        __m512 vm = _mm512_fmadd_ps(vb1, _mm512_loadu_ps(m + i), _mm512_mul_ps(vom1, vg));
        __m512 vv = _mm512_fmadd_ps(vb2, _mm512_loadu_ps(v + i), _mm512_mul_ps(vom2, _mm512_mul_ps(vg, vg)));
        _mm512_storeu_ps(m + i, vm);
        _mm512_storeu_ps(v + i, vv);
        __mmask16 nz = _mm512_cmp_ps_mask(vv, vzero, _CMP_GT_OQ);
        __m512 denom = _mm512_fmadd_ps(vv, _mm512_maskz_rsqrt14_ps(nz, vv), vee);
        __m512 delta = _mm512_mul_ps(_mm512_mul_ps(ves, vm), _mm512_rcp14_ps(denom));
        _mm512_storeu_pd(p + i, _mm512_fmsub_pd(_mm512_loadu_pd(p + i), vdec, _mm512_cvtps_pd(_mm512_castps512_ps256(delta))));
        _mm512_storeu_pd(p + i + 8, _mm512_fmsub_pd(_mm512_loadu_pd(p + i + 8), vdec, _mm512_cvtps_pd(_mm512_extractf32x8_ps(delta, 1))));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 vb1 = _mm256_set1_ps((float)b1), vom1 = _mm256_set1_ps((float)om1);
    __m256 vb2 = _mm256_set1_ps((float)b2), vom2 = _mm256_set1_ps((float)om2);
    __m256 ves = _mm256_set1_ps((float)eff_step), vee = _mm256_set1_ps((float)eff_eps);
    __m256d vdec = _mm256_set1_pd(decay);
    __m256 vhalf = _mm256_set1_ps(0.5f), v15 = _mm256_set1_ps(1.5f), v2 = _mm256_set1_ps(2.0f), vzero = _mm256_setzero_ps();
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
        __m256 denom = _mm256_add_ps(_mm256_mul_ps(vv, r), vee);
        __m256 inv_d = _mm256_rcp_ps(denom);
        inv_d = _mm256_mul_ps(inv_d, _mm256_fnmadd_ps(denom, inv_d, v2));
        __m256 delta = _mm256_mul_ps(_mm256_mul_ps(ves, vm), inv_d);
        _mm256_storeu_pd(p + i, _mm256_fmsub_pd(_mm256_loadu_pd(p + i), vdec, _mm256_cvtps_pd(_mm256_castps256_ps128(delta))));
        _mm256_storeu_pd(p + i + 4, _mm256_fmsub_pd(_mm256_loadu_pd(p + i + 4), vdec, _mm256_cvtps_pd(_mm256_extractf128_ps(delta, 1))));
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
    __m512d vlr = _mm512_set1_pd(lr), vmom = _mm512_set1_pd(momentum), vwd = _mm512_set1_pd(weight_decay);
    for (; i + 8 <= n; i += 8) {
        __m512d vp = _mm512_loadu_pd(p + i);
        __m512d vg = _mm512_fmadd_pd(vwd, vp, _mm512_loadu_pd(g + i));
        __m512d vv = _mm512_fmadd_pd(vmom, _mm512_loadu_pd(vel + i), vg);
        _mm512_storeu_pd(vel + i, vv);
        _mm512_storeu_pd(p + i, _mm512_fnmadd_pd(vlr, vv, vp));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    __m256d vlr = _mm256_set1_pd(lr), vmom = _mm256_set1_pd(momentum), vwd = _mm256_set1_pd(weight_decay);
    for (; i + 4 <= n; i += 4) {
        __m256d vp = _mm256_loadu_pd(p + i);
        __m256d vg = _mm256_fmadd_pd(vwd, vp, _mm256_loadu_pd(g + i));
        __m256d vv = _mm256_fmadd_pd(vmom, _mm256_loadu_pd(vel + i), vg);
        _mm256_storeu_pd(vel + i, vv);
        _mm256_storeu_pd(p + i, _mm256_fnmadd_pd(vlr, vv, vp));
    }
#elif defined(__aarch64__)
    float64x2_t vlr = vdupq_n_f64(lr), vmom = vdupq_n_f64(momentum), vwd = vdupq_n_f64(weight_decay);
    for (; i + 2 <= n; i += 2) {
        float64x2_t vp = vld1q_f64(p + i);
        float64x2_t vg = vfmaq_f64(vld1q_f64(g + i), vwd, vp);
        float64x2_t vv = vfmaq_f64(vg, vmom, vld1q_f64(vel + i));
        vst1q_f64(vel + i, vv);
        vst1q_f64(p + i, vfmsq_f64(vp, vlr, vv));
    }
#endif
    for (; i < n; ++i) {
        double gi = g[i] + weight_decay * p[i];
        double vi = momentum * vel[i] + gi;
        vel[i] = vi;
        p[i] -= lr * vi;
    }
}
