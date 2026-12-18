/*
 * up.ml Runtime Hardware Accelerator Layer (Zero Compile-Time Dependencies)
 *
 * Dynamically loads and dispatches core tensor/ML compute kernels to:
 *  - Apple Silicon Accelerate (AMX coprocessor via cblas_dgemm / cblas_sgemm) + Metal/MPS probe
 *  - NVIDIA CUDA / cuBLAS (dynamic FFI via libcudart + libcublas / cudart64 + cublas64)
 *  - Automatic zero-error fallback to CPU SIMD (AVX-512 / AVX2+FMA / ARM64 NEON)
 *
 * Environment overrides:
 *  - UP_ML_DISABLE_GPU=1        Disable all GPU/AMX accelerators (CPU SIMD only)
 *  - UP_ML_DISABLE_CUDA=1       Disable NVIDIA CUDA/cuBLAS backend
 *  - UP_ML_DISABLE_MPS=1        Disable Apple Accelerate AMX / Metal/MPS backend
 *  - UP_ML_GPU_THRESHOLD=<N>    Override m*n*k work threshold for CUDA offload (default 4194304)
 *  - UP_ML_CUDA_FP64=1          Use cublasDgemm_v2 directly for FP64 GEMM on CUDA
 */
#ifndef UP_ML_ACCEL_H
#define UP_ML_ACCEL_H

#include "up_ml_simd.h"
#include <stdio.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#define UPML_CUDA_API __stdcall
#else
#include <dlfcn.h>
#include <unistd.h>
#define UPML_CUDA_API
#endif

#define UPML_ACCEL_NONE           0
#define UPML_ACCEL_CUDA           1
#define UPML_ACCEL_MPS_ACCELERATE 2

/* ---- Lightweight portable spinlock (zero -lpthread dependency) ---- */
#if defined(_WIN32)
static volatile LONG g_upml_accel_lock = 0;
static inline void upml_accel_lock(void) {
    while (InterlockedExchange(&g_upml_accel_lock, 1) != 0) {
        YieldProcessor();
    }
}
static inline void upml_accel_unlock(void) {
    InterlockedExchange(&g_upml_accel_lock, 0);
}
#else
static volatile int g_upml_accel_lock = 0;
static inline void upml_accel_lock(void) {
    while (__atomic_test_and_set(&g_upml_accel_lock, __ATOMIC_ACQUIRE)) {
    }
}
static inline void upml_accel_unlock(void) {
    __atomic_clear(&g_upml_accel_lock, __ATOMIC_RELEASE);
}
#endif

static int g_upml_accel_inited = 0;
static int g_upml_accel_kind = UPML_ACCEL_NONE;
static int g_upml_cuda_avail = 0;
static int g_upml_mps_avail = 0;
static int g_upml_blas_avail = 0;
static int g_upml_cuda_fp64 = 0;
static int64_t g_upml_gpu_threshold = 4194304;
static int64_t g_upml_accel_dispatches = 0;
static char g_upml_accel_name[160] = "CPU";

static inline void upml_copy_sym(void *dst_fn_ptr, void *sym) {
    memcpy(dst_fn_ptr, &sym, sizeof(void *));
}

static inline int upml_env_is_one(const char *name) {
    const char *v = getenv(name);
    return (v != NULL && v[0] == '1' && v[1] == '\0') ? 1 : 0;
}

static inline void upml_record_dispatch(void) {
#if defined(_WIN32)
    InterlockedIncrement64((volatile LONG64 *)&g_upml_accel_dispatches);
#else
    __atomic_fetch_add(&g_upml_accel_dispatches, 1, __ATOMIC_RELAXED);
#endif
}

static inline void upml_set_default_cpu_name(void) {
#if defined(__AVX512F__)
    snprintf(g_upml_accel_name, sizeof(g_upml_accel_name), "CPU AVX-512F");
#elif defined(__AVX2__) && defined(__FMA__)
    snprintf(g_upml_accel_name, sizeof(g_upml_accel_name), "CPU AVX2+FMA");
#elif defined(__aarch64__) || defined(__ARM_NEON)
    snprintf(g_upml_accel_name, sizeof(g_upml_accel_name), "CPU ARM64 NEON");
#else
    snprintf(g_upml_accel_name, sizeof(g_upml_accel_name), "CPU Scalar");
#endif
}

/* ============================================================================
 * Apple Silicon Accelerate (AMX) + Metal/MPS Dynamic FFI Backend
 * ============================================================================ */
#if defined(__APPLE__)

typedef void (*upml_cblas_sgemm_fn)(
    int order, int transA, int transB,
    int M, int N, int K, float alpha,
    const float *A, int lda, const float *B, int ldb,
    float beta, float *C, int ldc);

typedef void (*upml_cblas_dgemm_fn)(
    int order, int transA, int transB,
    int M, int N, int K, double alpha,
    const double *A, int lda, const double *B, int ldb,
    double beta, double *C, int ldc);

typedef void *(*upml_mtl_create_dev_fn)(void);
typedef void *(*upml_sel_reg_fn)(const char *);
typedef void *(*upml_objc_msg0_fn)(void *, void *);
typedef const char *(*upml_objc_utf8_fn)(void *, void *);
typedef void (*upml_objc_void_fn)(void *, void *);

static upml_cblas_sgemm_fn g_cblas_sgemm = NULL;
static upml_cblas_dgemm_fn g_cblas_dgemm = NULL;

static void upml_init_apple_accel(void) {
    if (upml_env_is_one("UP_ML_DISABLE_GPU") || upml_env_is_one("UP_ML_DISABLE_MPS") ||
        upml_env_is_one("UP_ML_DISABLE_ACCELERATE")) {
        return;
    }

    void *acc = dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate", RTLD_LAZY | RTLD_LOCAL);
    if (acc != NULL) {
        void *s_sym = dlsym(acc, "cblas_sgemm");
        void *d_sym = dlsym(acc, "cblas_dgemm");
        if (s_sym != NULL && d_sym != NULL) {
            upml_copy_sym(&g_cblas_sgemm, s_sym);
            upml_copy_sym(&g_cblas_dgemm, d_sym);
            g_upml_blas_avail = 1;
        }
    }

    char gpu_name[96];
    gpu_name[0] = '\0';
    int has_metal = 0;

    void *mtl = dlopen("/System/Library/Frameworks/Metal.framework/Metal", RTLD_LAZY | RTLD_LOCAL);
    void *objc = dlopen("/usr/lib/libobjc.A.dylib", RTLD_LAZY | RTLD_LOCAL);
    if (mtl != NULL && objc != NULL) {
        void *create_sym = dlsym(mtl, "MTLCreateSystemDefaultDevice");
        void *sel_sym = dlsym(objc, "sel_registerName");
        void *msg_sym = dlsym(objc, "objc_msgSend");
        if (create_sym != NULL && sel_sym != NULL && msg_sym != NULL) {
            upml_mtl_create_dev_fn create_fn = NULL;
            upml_sel_reg_fn sel_fn = NULL;
            upml_objc_msg0_fn msg0_fn = NULL;
            upml_objc_utf8_fn utf8_fn = NULL;
            upml_objc_void_fn void_fn = NULL;
            upml_copy_sym(&create_fn, create_sym);
            upml_copy_sym(&sel_fn, sel_sym);
            upml_copy_sym(&msg0_fn, msg_sym);
            upml_copy_sym(&utf8_fn, msg_sym);
            upml_copy_sym(&void_fn, msg_sym);
            void *dev = create_fn();
            if (dev != NULL) {
                has_metal = 1;
                void *name_obj = msg0_fn(dev, sel_fn("name"));
                if (name_obj != NULL) {
                    const char *utf8 = utf8_fn(name_obj, sel_fn("UTF8String"));
                    if (utf8 != NULL && utf8[0] != '\0') {
                        snprintf(gpu_name, sizeof(gpu_name), "%s", utf8);
                    }
                }
                void_fn(dev, sel_fn("release"));
            }
        }
    }

    if (has_metal && g_upml_blas_avail) {
        g_upml_mps_avail = 1;
        g_upml_accel_kind = UPML_ACCEL_MPS_ACCELERATE;
        if (gpu_name[0] != '\0') {
            snprintf(g_upml_accel_name, sizeof(g_upml_accel_name), "%s (Accelerate AMX + Metal/MPS)", gpu_name);
        } else {
            snprintf(g_upml_accel_name, sizeof(g_upml_accel_name), "Apple Silicon (Accelerate AMX + Metal/MPS)");
        }
    } else if (g_upml_blas_avail) {
        g_upml_accel_kind = UPML_ACCEL_MPS_ACCELERATE;
        snprintf(g_upml_accel_name, sizeof(g_upml_accel_name), "Apple Accelerate AMX");
    } else if (has_metal) {
        g_upml_mps_avail = 1;
        g_upml_accel_kind = UPML_ACCEL_MPS_ACCELERATE;
        snprintf(g_upml_accel_name, sizeof(g_upml_accel_name), "%s (Metal/MPS)",
                 gpu_name[0] ? gpu_name : "Apple GPU");
    }
}

static inline int upml_apple_dgemm(int32_t m, int32_t n, int32_t k,
                                   int32_t transA, int32_t transB,
                                   double alpha, double beta,
                                   const double *A, const double *B, double *C) {
    if (!g_upml_blas_avail || g_cblas_dgemm == NULL) return 0;
    int ta = transA ? 112 : 111; /* CblasTrans : CblasNoTrans */
    int tb = transB ? 112 : 111;
    int lda = transA ? m : k;
    int ldb = transB ? k : n;
    g_cblas_dgemm(101 /* CblasRowMajor */, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, n);
    upml_record_dispatch();
    return 1;
}

static inline int upml_apple_sgemm(int32_t m, int32_t n, int32_t k,
                                   int32_t transA, int32_t transB,
                                   float alpha, float beta,
                                   const float *A, const float *B, float *C) {
    if (!g_upml_blas_avail || g_cblas_sgemm == NULL) return 0;
    int ta = transA ? 112 : 111;
    int tb = transB ? 112 : 111;
    int lda = transA ? m : k;
    int ldb = transB ? k : n;
    g_cblas_sgemm(101 /* CblasRowMajor */, ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, n);
    upml_record_dispatch();
    return 1;
}

#endif /* __APPLE__ */

/* ============================================================================
 * NVIDIA CUDA + cuBLAS Dynamic FFI Backend (Linux / WSL2 / Windows)
 * ============================================================================ */
#if defined(__linux__) || defined(_WIN32)

typedef int (UPML_CUDA_API *upml_cuda_get_dev_cnt_fn)(int *count);
typedef int (UPML_CUDA_API *upml_cuda_set_dev_fn)(int device);
typedef int (UPML_CUDA_API *upml_cuda_get_prop_fn)(void *prop, int device);
typedef int (UPML_CUDA_API *upml_cuda_malloc_fn)(void **devPtr, size_t size);
typedef int (UPML_CUDA_API *upml_cuda_free_fn)(void *devPtr);
typedef int (UPML_CUDA_API *upml_cuda_memcpy_fn)(void *dst, const void *src, size_t count, int kind);
typedef int (UPML_CUDA_API *upml_cublas_create_fn)(void **handle);
typedef int (UPML_CUDA_API *upml_cublas_destroy_fn)(void *handle);
typedef int (UPML_CUDA_API *upml_cublas_sgemm_fn)(
    void *handle, int transa, int transb,
    int m, int n, int k,
    const float *alpha, const float *A, int lda,
    const float *B, int ldb,
    const float *beta, float *C, int ldc);
typedef int (UPML_CUDA_API *upml_cublas_dgemm_fn)(
    void *handle, int transa, int transb,
    int m, int n, int k,
    const double *alpha, const double *A, int lda,
    const double *B, int ldb,
    const double *beta, double *C, int ldc);

static upml_cuda_get_dev_cnt_fn g_cuda_get_dev_cnt = NULL;
static upml_cuda_set_dev_fn g_cuda_set_dev = NULL;
static upml_cuda_get_prop_fn g_cuda_get_prop = NULL;
static upml_cuda_malloc_fn g_cuda_malloc = NULL;
static upml_cuda_free_fn g_cuda_free = NULL;
static upml_cuda_memcpy_fn g_cuda_memcpy = NULL;
static upml_cublas_create_fn g_cublas_create = NULL;
static upml_cublas_destroy_fn g_cublas_destroy = NULL;
static upml_cublas_sgemm_fn g_cublas_sgemm = NULL;
static upml_cublas_dgemm_fn g_cublas_dgemm = NULL;

static void *g_cublas_handle = NULL;
static void *g_cuda_da = NULL;
static size_t g_cuda_da_bytes = 0;
static void *g_cuda_db = NULL;
static size_t g_cuda_db_bytes = 0;
static void *g_cuda_dc = NULL;
static size_t g_cuda_dc_bytes = 0;

static void *upml_open_lib(const char *path) {
    if (path == NULL || path[0] == '\0') return NULL;
#if defined(_WIN32)
    return (void *)LoadLibraryA(path);
#else
    return dlopen(path, RTLD_LAZY | RTLD_LOCAL);
#endif
}

static void *upml_load_sym(void *lib, const char *name) {
    if (lib == NULL) return NULL;
#if defined(_WIN32)
    FARPROC p = GetProcAddress((HMODULE)lib, name);
    void *out = NULL;
    memcpy(&out, &p, sizeof(void *));
    return out;
#else
    return dlsym(lib, name);
#endif
}

static int upml_cuda_ensure_buf(void **dev_ptr, size_t *cap_bytes, size_t need_bytes) {
    if (need_bytes <= *cap_bytes && *dev_ptr != NULL) return 1;
    size_t next_bytes = need_bytes < 65536u ? 65536u : need_bytes;
    next_bytes = (next_bytes + 4095u) & ~4095u;
    void *new_ptr = NULL;
    if (g_cuda_malloc(&new_ptr, next_bytes) != 0 || new_ptr == NULL) return 0;
    if (*dev_ptr != NULL) g_cuda_free(*dev_ptr);
    *dev_ptr = new_ptr;
    *cap_bytes = next_bytes;
    return 1;
}

static void upml_init_cuda_accel(void) {
    if (upml_env_is_one("UP_ML_DISABLE_GPU") || upml_env_is_one("UP_ML_DISABLE_CUDA")) {
        return;
    }

#if defined(__linux__)
    /* Fast zero-allocation guard: skip dlopen on CPU-only Linux hosts (preserves 0-byte strict leak checks) */
    const char *override_lib = getenv("UP_ML_CUDA_LIB");
    if (override_lib == NULL &&
        access("/dev/nvidia0", F_OK) != 0 &&
        access("/usr/lib/wsl/lib/libcuda.so.1", F_OK) != 0) {
        return;
    }
    const char *rt_cands[] = {
        "libcudart.so.12",
        "libcudart.so",
        "libcudart.so.11.0",
        "/usr/local/cuda/lib64/libcudart.so",
        "/usr/local/cuda-12.8/targets/x86_64-linux/lib/libcudart.so.12",
        "/usr/local/cuda-12/targets/x86_64-linux/lib/libcudart.so.12"
    };
    const char *blas_cands[] = {
        "libcublas.so.12",
        "libcublas.so",
        "libcublas.so.11",
        "/usr/local/cuda/lib64/libcublas.so",
        "/usr/local/cuda-12.8/targets/x86_64-linux/lib/libcublas.so.12",
        "/usr/local/cuda-12/targets/x86_64-linux/lib/libcublas.so.12"
    };
    void *rt_lib = NULL;
    void *blas_lib = NULL;
    for (size_t i = 0; i < sizeof(rt_cands) / sizeof(rt_cands[0]) && rt_lib == NULL; ++i) {
        rt_lib = upml_open_lib(rt_cands[i]);
    }
    for (size_t i = 0; i < sizeof(blas_cands) / sizeof(blas_cands[0]) && blas_lib == NULL; ++i) {
        blas_lib = upml_open_lib(blas_cands[i]);
    }
#elif defined(_WIN32)
    const char *rt_cands[] = {
        "cudart64_12.dll",
        "cudart64_110.dll"
    };
    const char *blas_cands[] = {
        "cublas64_12.dll",
        "cublas64_11.dll"
    };
    void *rt_lib = NULL;
    void *blas_lib = NULL;
    for (size_t i = 0; i < sizeof(rt_cands) / sizeof(rt_cands[0]) && rt_lib == NULL; ++i) {
        rt_lib = upml_open_lib(rt_cands[i]);
    }
    for (size_t i = 0; i < sizeof(blas_cands) / sizeof(blas_cands[0]) && blas_lib == NULL; ++i) {
        blas_lib = upml_open_lib(blas_cands[i]);
    }
    if (rt_lib == NULL || blas_lib == NULL) {
        const char *cuda_path = getenv("CUDA_PATH");
        if (cuda_path != NULL && cuda_path[0] != '\0') {
            char buf[512];
            for (size_t i = 0; i < sizeof(rt_cands) / sizeof(rt_cands[0]) && rt_lib == NULL; ++i) {
                snprintf(buf, sizeof(buf), "%s\\bin\\%s", cuda_path, rt_cands[i]);
                rt_lib = upml_open_lib(buf);
            }
            for (size_t i = 0; i < sizeof(blas_cands) / sizeof(blas_cands[0]) && blas_lib == NULL; ++i) {
                snprintf(buf, sizeof(buf), "%s\\bin\\%s", cuda_path, blas_cands[i]);
                blas_lib = upml_open_lib(buf);
            }
        }
    }
#endif

    if (rt_lib == NULL || blas_lib == NULL) return;

    void *s_cnt = upml_load_sym(rt_lib, "cudaGetDeviceCount");
    void *s_set = upml_load_sym(rt_lib, "cudaSetDevice");
    void *s_prop = upml_load_sym(rt_lib, "cudaGetDeviceProperties");
    void *s_mal = upml_load_sym(rt_lib, "cudaMalloc");
    void *s_fre = upml_load_sym(rt_lib, "cudaFree");
    void *s_cpy = upml_load_sym(rt_lib, "cudaMemcpy");
    void *s_cre = upml_load_sym(blas_lib, "cublasCreate_v2");
    void *s_des = upml_load_sym(blas_lib, "cublasDestroy_v2");
    void *s_sgm = upml_load_sym(blas_lib, "cublasSgemm_v2");
    void *s_dgm = upml_load_sym(blas_lib, "cublasDgemm_v2");

    if (!s_cnt || !s_set || !s_mal || !s_fre || !s_cpy || !s_cre || !s_des || !s_sgm || !s_dgm) {
        return;
    }

    upml_copy_sym(&g_cuda_get_dev_cnt, s_cnt);
    upml_copy_sym(&g_cuda_set_dev, s_set);
    if (s_prop) upml_copy_sym(&g_cuda_get_prop, s_prop);
    upml_copy_sym(&g_cuda_malloc, s_mal);
    upml_copy_sym(&g_cuda_free, s_fre);
    upml_copy_sym(&g_cuda_memcpy, s_cpy);
    upml_copy_sym(&g_cublas_create, s_cre);
    upml_copy_sym(&g_cublas_destroy, s_des);
    upml_copy_sym(&g_cublas_sgemm, s_sgm);
    upml_copy_sym(&g_cublas_dgemm, s_dgm);

    int dev_count = 0;
    if (g_cuda_get_dev_cnt(&dev_count) != 0 || dev_count <= 0) return;
    if (g_cuda_set_dev(0) != 0) return;
    if (g_cublas_create(&g_cublas_handle) != 0 || g_cublas_handle == NULL) return;

    g_upml_cuda_avail = 1;
    g_upml_accel_kind = UPML_ACCEL_CUDA;
    g_upml_cuda_fp64 = upml_env_is_one("UP_ML_CUDA_FP64");

    char dev_name[96];
    dev_name[0] = '\0';
    if (g_cuda_get_prop != NULL) {
        /* cudaDeviceProp.name[256] is at offset 0 in every CUDA ABI version; 4096 bytes exceeds struct size */
        char prop_buf[4096];
        memset(prop_buf, 0, sizeof(prop_buf));
        if (g_cuda_get_prop(prop_buf, 0) == 0 && prop_buf[0] != '\0') {
            prop_buf[95] = '\0';
            snprintf(dev_name, sizeof(dev_name), "%s", prop_buf);
        }
    }
    if (dev_name[0] != '\0') {
        snprintf(g_upml_accel_name, sizeof(g_upml_accel_name), "%s (CUDA cuBLAS)", dev_name);
    } else {
        snprintf(g_upml_accel_name, sizeof(g_upml_accel_name), "NVIDIA CUDA GPU (cuBLAS)");
    }
}

/* Row-major C[m,n] = alpha * op(A) @ op(B) + beta * C via zero-transpose cuBLAS column-major identity */
static int upml_cuda_sgemm(int32_t m, int32_t n, int32_t k,
                           int32_t transA, int32_t transB,
                           float alpha, float beta,
                           const float *A, const float *B, float *C) {
    if (!g_upml_cuda_avail || g_cublas_handle == NULL) return 0;
    size_t bytes_a = (size_t)m * (size_t)k * sizeof(float);
    size_t bytes_b = (size_t)k * (size_t)n * sizeof(float);
    size_t bytes_c = (size_t)m * (size_t)n * sizeof(float);

    upml_accel_lock();
    int ok = upml_cuda_ensure_buf(&g_cuda_da, &g_cuda_da_bytes, bytes_a) &&
             upml_cuda_ensure_buf(&g_cuda_db, &g_cuda_db_bytes, bytes_b) &&
             upml_cuda_ensure_buf(&g_cuda_dc, &g_cuda_dc_bytes, bytes_c);
    if (ok) {
        if (g_cuda_memcpy(g_cuda_da, A, bytes_a, 1 /* H2D */) != 0 ||
            g_cuda_memcpy(g_cuda_db, B, bytes_b, 1 /* H2D */) != 0) {
            ok = 0;
        }
        if (ok && beta != 0.0f) {
            if (g_cuda_memcpy(g_cuda_dc, C, bytes_c, 1 /* H2D */) != 0) ok = 0;
        }
    }
    if (ok) {
        int opA = transA ? 1 : 0; /* CUBLAS_OP_T : CUBLAS_OP_N */
        int opB = transB ? 1 : 0;
        int lda = transA ? m : k;
        int ldb = transB ? k : n;
        int st = g_cublas_sgemm(g_cublas_handle, opB, opA, n, m, k,
                                &alpha, (const float *)g_cuda_db, ldb,
                                (const float *)g_cuda_da, lda,
                                &beta, (float *)g_cuda_dc, n);
        if (st != 0 || g_cuda_memcpy(C, g_cuda_dc, bytes_c, 2 /* D2H */) != 0) {
            ok = 0;
        }
    }
    upml_accel_unlock();
    if (ok) upml_record_dispatch();
    return ok;
}

static int upml_cuda_dgemm(int32_t m, int32_t n, int32_t k,
                           int32_t transA, int32_t transB,
                           double alpha, double beta,
                           const double *A, const double *B, double *C) {
    if (!g_upml_cuda_avail || g_cublas_handle == NULL) return 0;
    size_t bytes_a = (size_t)m * (size_t)k * sizeof(double);
    size_t bytes_b = (size_t)k * (size_t)n * sizeof(double);
    size_t bytes_c = (size_t)m * (size_t)n * sizeof(double);

    upml_accel_lock();
    int ok = upml_cuda_ensure_buf(&g_cuda_da, &g_cuda_da_bytes, bytes_a) &&
             upml_cuda_ensure_buf(&g_cuda_db, &g_cuda_db_bytes, bytes_b) &&
             upml_cuda_ensure_buf(&g_cuda_dc, &g_cuda_dc_bytes, bytes_c);
    if (ok) {
        if (g_cuda_memcpy(g_cuda_da, A, bytes_a, 1 /* H2D */) != 0 ||
            g_cuda_memcpy(g_cuda_db, B, bytes_b, 1 /* H2D */) != 0) {
            ok = 0;
        }
        if (ok && beta != 0.0) {
            if (g_cuda_memcpy(g_cuda_dc, C, bytes_c, 1 /* H2D */) != 0) ok = 0;
        }
    }
    if (ok) {
        int opA = transA ? 1 : 0;
        int opB = transB ? 1 : 0;
        int lda = transA ? m : k;
        int ldb = transB ? k : n;
        int st = g_cublas_dgemm(g_cublas_handle, opB, opA, n, m, k,
                                &alpha, (const double *)g_cuda_db, ldb,
                                (const double *)g_cuda_da, lda,
                                &beta, (double *)g_cuda_dc, n);
        if (st != 0 || g_cuda_memcpy(C, g_cuda_dc, bytes_c, 2 /* D2H */) != 0) {
            ok = 0;
        }
    }
    upml_accel_unlock();
    if (ok) upml_record_dispatch();
    return ok;
}

#endif /* __linux__ || _WIN32 */

/* ============================================================================
 * Unified Accelerator Initialization, Dispatch & Cleanup
 * ============================================================================ */
static void upml_accel_init_once(void) {
    if (g_upml_accel_inited) return;
    upml_accel_lock();
    if (!g_upml_accel_inited) {
        upml_set_default_cpu_name();
        const char *th_env = getenv("UP_ML_GPU_THRESHOLD");
        if (th_env != NULL && th_env[0] != '\0') {
            long long parsed = strtoll(th_env, NULL, 10);
            if (parsed >= 1) g_upml_gpu_threshold = (int64_t)parsed;
        }
#if defined(__APPLE__)
        upml_init_apple_accel();
#elif defined(__linux__) || defined(_WIN32)
        upml_init_cuda_accel();
#endif
        g_upml_accel_inited = 1;
    }
    upml_accel_unlock();
}

static void upml_accel_shutdown(void) {
#if defined(__linux__) || defined(_WIN32)
    if (g_upml_cuda_avail) {
        upml_accel_lock();
        if (g_cuda_da && g_cuda_free) { g_cuda_free(g_cuda_da); g_cuda_da = NULL; g_cuda_da_bytes = 0; }
        if (g_cuda_db && g_cuda_free) { g_cuda_free(g_cuda_db); g_cuda_db = NULL; g_cuda_db_bytes = 0; }
        if (g_cuda_dc && g_cuda_free) { g_cuda_free(g_cuda_dc); g_cuda_dc = NULL; g_cuda_dc_bytes = 0; }
        if (g_cublas_handle && g_cublas_destroy) {
            g_cublas_destroy(g_cublas_handle);
            g_cublas_handle = NULL;
        }
        g_upml_cuda_avail = 0;
        upml_accel_unlock();
    }
#endif
}

/* Dispatch FP32 GEMM to active hardware accelerator (Apple Accelerate AMX or NVIDIA cuBLAS).
 * Returns 1 if handled by hardware accelerator, 0 to fall back to CPU SIMD. */
static inline int upml_accel_try_sgemm(int32_t m, int32_t n, int32_t k,
                                       int32_t transA, int32_t transB,
                                       float alpha, float beta,
                                       const float *A, const float *B, float *C) {
    upml_accel_init_once();
    int64_t work = (int64_t)m * (int64_t)n * (int64_t)k;
#if defined(__APPLE__)
    if (g_upml_blas_avail && work >= 4096) {
        return upml_apple_sgemm(m, n, k, transA, transB, alpha, beta, A, B, C);
    }
#elif defined(__linux__) || defined(_WIN32)
    if (g_upml_cuda_avail && work >= g_upml_gpu_threshold) {
        return upml_cuda_sgemm(m, n, k, transA, transB, alpha, beta, A, B, C);
    }
#else
    (void)m; (void)n; (void)k; (void)transA; (void)transB;
    (void)alpha; (void)beta; (void)A; (void)B; (void)C; (void)work;
#endif
    return 0;
}

/* Dispatch FP64 GEMM to active hardware accelerator (Apple Accelerate AMX or NVIDIA cuBLAS).
 * Returns 1 if handled by hardware accelerator, 0 to fall back to CPU SIMD. */
static inline int upml_accel_try_dgemm(int32_t m, int32_t n, int32_t k,
                                       int32_t transA, int32_t transB,
                                       double alpha, double beta,
                                       const double *A, const double *B, double *C) {
    upml_accel_init_once();
    int64_t work = (int64_t)m * (int64_t)n * (int64_t)k;
#if defined(__APPLE__)
    if (g_upml_blas_avail && work >= 4096) {
        return upml_apple_dgemm(m, n, k, transA, transB, alpha, beta, A, B, C);
    }
#elif defined(__linux__) || defined(_WIN32)
    if (g_upml_cuda_avail && work >= g_upml_gpu_threshold) {
        if (g_upml_cuda_fp64) {
            return upml_cuda_dgemm(m, n, k, transA, transB, alpha, beta, A, B, C);
        }
        /* Fast FP32 TensorCore/cuBLAS path matching CPU SIMD FP32 GEMM precision (~1e-6) */
        size_t na = (size_t)m * (size_t)k;
        size_t nb = (size_t)k * (size_t)n;
        size_t nc = (size_t)m * (size_t)n;
        float *fa = upml_ensure_buf(&g_tls_a, &g_tls_a_cap, na);
        float *fb = upml_ensure_buf(&g_tls_b, &g_tls_b_cap, nb);
        float *fc = upml_ensure_buf(&g_tls_c, &g_tls_c_cap, nc);
        if (!fa || !fb || !fc) return 0;
        upml_cvt_f64_to_f32_rowmajor(A, fa, (int64_t)na);
        upml_cvt_f64_to_f32_rowmajor(B, fb, (int64_t)nb);
        if (beta != 0.0) upml_cvt_f64_to_f32_rowmajor(C, fc, (int64_t)nc);
        if (!upml_cuda_sgemm(m, n, k, transA, transB, (float)alpha, (float)beta, fa, fb, fc)) {
            return 0;
        }
        int64_t i = 0;
        int64_t nci = (int64_t)nc;
#if defined(__AVX512F__)
        for (; i + 8 <= nci; i += 8) {
            _mm512_storeu_pd(C + i, _mm512_cvtps_pd(_mm256_loadu_ps(fc + i)));
        }
#elif defined(__AVX2__)
        for (; i + 4 <= nci; i += 4) {
            _mm256_storeu_pd(C + i, _mm256_cvtps_pd(_mm_loadu_ps(fc + i)));
        }
#endif
        for (; i < nci; ++i) C[i] = (double)fc[i];
        return 1;
    }
#else
    (void)m; (void)n; (void)k; (void)transA; (void)transB;
    (void)alpha; (void)beta; (void)A; (void)B; (void)C; (void)work;
#endif
    return 0;
}

#endif /* UP_ML_ACCEL_H */
