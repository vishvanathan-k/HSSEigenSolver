#include "gpu_blas.hpp"

// avoid recursive macro redirect for cpu fallbacks in this
#if defined(USE_CUBLAS) || defined(USE_HIPBLAS)
#ifdef cblas_dgemm
#undef cblas_dgemm
#endif
#ifdef cblas_dgemv
#undef cblas_dgemv
#endif
#endif

#if defined(USE_CUBLAS) || defined(USE_HIPBLAS)
#include <stdexcept>
#include <cstdlib>
#include <vector>
#include <cstdint>
#include <cstdio>
#ifndef USE_HIPBLAS
#include <cublasXt.h>
#endif
#include <climits>

#ifdef USE_HIPBLAS
#define cudaSuccess hipSuccess
#define cudaError_t hipError_t
#define cudaGetErrorString hipGetErrorString
#define cudaStream_t hipStream_t
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamDestroy hipStreamDestroy
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemsetAsync hipMemsetAsync
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaGetDevice hipGetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaMemGetInfo hipMemGetInfo
#define cudaHostRegister hipHostRegister
#define cudaHostRegisterPortable hipHostRegisterPortable
#define cudaHostUnregister hipHostUnregister

#define cublasHandle_t hipblasHandle_t
#define cublasCreate hipblasCreate
#define cublasDestroy hipblasDestroy
#define cublasSetStream hipblasSetStream
#define cublasStatus_t hipblasStatus_t
#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define CUBLAS_STATUS_NOT_INITIALIZED HIPBLAS_STATUS_NOT_INITIALIZED
#define CUBLAS_STATUS_ALLOC_FAILED HIPBLAS_STATUS_ALLOC_FAILED
#define CUBLAS_STATUS_INVALID_VALUE HIPBLAS_STATUS_INVALID_VALUE
#define CUBLAS_STATUS_ARCH_MISMATCH HIPBLAS_STATUS_ARCH_MISMATCH
#define CUBLAS_STATUS_MAPPING_ERROR HIPBLAS_STATUS_MAPPING_ERROR
#define CUBLAS_STATUS_EXECUTION_FAILED HIPBLAS_STATUS_EXECUTION_FAILED
#define CUBLAS_STATUS_INTERNAL_ERROR HIPBLAS_STATUS_INTERNAL_ERROR

#define cublasOperation_t hipblasOperation_t
#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUBLAS_OP_T HIPBLAS_OP_T
#define cublasDgemm hipblasDgemm
#define cublasDgemv hipblasDgemv
#endif

namespace lin {

static inline const char* cuda_errstr(cudaError_t e) {
    return cudaGetErrorString(e);
}

static inline const char* cublas_errstr(cublasStatus_t s) {
    switch (s) {
        case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
        case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
        case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
        case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
        case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
        case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
        case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
        default: return "CUBLAS_STATUS_UNKNOWN";
    }
}

// lightweight stats (printed on exit if HSS_GPU_DEBUG=1)
struct GpuStats {
    size_t calls = 0;
    size_t used_gpu = 0;
    size_t fb_order = 0;
    size_t fb_small = 0;
    size_t fb_alloc = 0;
    size_t fb_copy = 0;
    size_t fb_cublas = 0;
    bool debug = (std::getenv("HSS_GPU_DEBUG") && std::atoi(std::getenv("HSS_GPU_DEBUG")) != 0);
    ~GpuStats(){
        if (!debug) return;
        std::fprintf(stderr,
            "[GPU BLAS] calls=%zu gpu=%zu fb_small=%zu fb_order=%zu fb_alloc=%zu fb_copy=%zu fb_cublas=%zu\n",
            calls, used_gpu, fb_small, fb_order, fb_alloc, fb_copy, fb_cublas);
    }
};
static GpuStats g_stats;

// thread-local ctx with a stream, handle, and simple reusable buffers
struct GpuBlasContext {
    cublasHandle_t handle = nullptr;
    cudaStream_t stream = nullptr;
    double* dA = nullptr; size_t capA = 0; // elements (staging when cache disabled)
    double* dB = nullptr; size_t capB = 0; // elements
    double* dC = nullptr; size_t capC = 0; // elements
    ~GpuBlasContext(){
        if (dA) cudaFree(dA);
        if (dB) cudaFree(dB);
        if (dC) cudaFree(dC);
        if (handle) cublasDestroy(handle);
        if (stream) cudaStreamDestroy(stream);
    }
};

// make sure stream and handle exist for this thread
static inline bool ensure_ctx(GpuBlasContext& ctx){
    if (!ctx.stream){
        if (cudaSuccess != cudaStreamCreateWithFlags(&ctx.stream, cudaStreamNonBlocking)) return false;
    }
    if (!ctx.handle){
        cublasStatus_t cs = cublasCreate(&ctx.handle);
        if (cs != CUBLAS_STATUS_SUCCESS) return false;
        (void)cublasSetStream(ctx.handle, ctx.stream);
    }
    return true;
}

// grow/realloc a device buffer to at least need_elems (1.5x growth policy)
static inline bool ensure_capacity(double** ptr, size_t& cap_elems, size_t need_elems){
    if (need_elems <= cap_elems) return true;
    // grow by 1.5x to reduce realloc churn
    size_t new_cap = need_elems + need_elems/2;
    // conservative memory check
    size_t free_b=0, total_b=0;
    cudaMemGetInfo(&free_b, &total_b);
    size_t req_bytes = new_cap * sizeof(double);
    if (req_bytes > free_b && *ptr == nullptr) {
        // Try exact fit if growth doesn't fit
        req_bytes = need_elems * sizeof(double);
        if (req_bytes > free_b) return false;
    }
    if (*ptr) cudaFree(*ptr);
    if (cudaSuccess != cudaMalloc((void**)ptr, new_cap * sizeof(double))){
        // try exact fit as fallback
        if (cudaSuccess != cudaMalloc((void**)ptr, need_elems * sizeof(double))) return false;
        cap_elems = need_elems;
        return true;
    }
    cap_elems = new_cap;
    return true;
}

static inline size_t mb_to_bytes(size_t mb){ return mb * 1024ULL * 1024ULL; }
static inline size_t parse_mb_env(const char* name, size_t def_mb){
    if (const char* s = std::getenv(name)){
        long v = std::strtol(s, nullptr, 10);
        if (v > 0) return static_cast<size_t>(v);
    }
    return def_mb;
}

// try to page-lock a host buffer to enable faster/async transfers.
// returns true on success; false otherwise (ignored).
static inline bool maybe_register_host(const void* p, size_t bytes){
    // Heuristic: only register if the region is reasonably large
    size_t thresh = mb_to_bytes(parse_mb_env("HSS_GPU_PIN_THRESH_MB", 8));
    if (bytes < thresh) return false;
    cudaError_t st = cudaHostRegister(const_cast<void*>(p), bytes, cudaHostRegisterPortable);
    if (st == cudaSuccess) return true;
    return false;
}

static inline void maybe_unregister_host(const void* p){
    cudaHostUnregister(const_cast<void*>(p));
}

// lru cache for device copies of host matrices (a, b) keyed by host ptr.
// default off (enable with HSS_GPU_CACHE=1).
struct DevCopyEntry {
    const void* host_ptr = nullptr;
    double* dev_ptr = nullptr;
    size_t bytes = 0;
    int rows = 0;
    int cols = 0;
    int ld_host = 0; // host leading dim
    size_t dpitch_elems = 0; // device pitch in elements
    uint64_t stamp = 0;
};

struct DevCache {
    std::vector<DevCopyEntry> entries;
    size_t budget_bytes = mb_to_bytes( parse_mb_env("HSS_GPU_CACHE_MB", 512) );
    uint64_t tick = 1;
    bool enabled = (std::getenv("HSS_GPU_CACHE") && std::atoi(std::getenv("HSS_GPU_CACHE")) != 0);
    ~DevCache() {
        for(auto& e : entries) cudaFree(e.dev_ptr);
    }

    DevCopyEntry* find(const void* h, int rows, int cols, int ld_host, size_t dpitch_elems){
        if (!enabled) return nullptr;
        DevCopyEntry* best=nullptr;
        for (auto& e : entries){
            if (e.host_ptr == h && e.rows == rows && e.cols == cols && e.ld_host == ld_host && e.dpitch_elems == dpitch_elems){
                e.stamp = tick++;
                best = &e; break;
            }
        }
        return best;
    }

    void evict_if_needed(size_t need_bytes){
        if (!enabled) return;
        // soft overbudget factor to avoid thrashing
        while (current_bytes() + need_bytes > budget_bytes && !entries.empty()){
            // evict LRU
            size_t idx = 0; uint64_t min_stamp = entries[0].stamp;
            for (size_t i=1;i<entries.size();++i){ if (entries[i].stamp < min_stamp){ min_stamp = entries[i].stamp; idx = i; } }
            cudaFree(entries[idx].dev_ptr);
            entries.erase(entries.begin()+idx);
        }
    }

    size_t current_bytes() const {
        size_t b=0; for (auto& e : entries) b += e.bytes; return b;
    }

    DevCopyEntry* insert(const void* h, double* d, size_t bytes, int rows, int cols, int ld_host, size_t dpitch_elems){
        if (!enabled) return nullptr;
        DevCopyEntry e; e.host_ptr=h; e.dev_ptr=d; e.bytes=bytes; e.rows=rows; e.cols=cols; e.ld_host=ld_host; e.dpitch_elems=dpitch_elems; e.stamp=tick++;
        entries.push_back(e);
        return &entries.back();
    }
};

#define MAX_GPUS 32
struct ThreadBlasCtx {
    GpuBlasContext* contexts[MAX_GPUS] = {nullptr};
    DevCache* caches[MAX_GPUS] = {nullptr};
    ~ThreadBlasCtx() {
        for(int i=0; i<MAX_GPUS; ++i) {
            if(contexts[i]) delete contexts[i];
            if(caches[i]) delete caches[i];
        }
    }
};
static thread_local ThreadBlasCtx g_blas_ctx;

static inline int get_device_id() {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0) dev = 0;
    if (dev >= MAX_GPUS) dev = MAX_GPUS - 1;
    return dev;
}

#ifndef USE_HIPBLAS
static cublasXtHandle_t g_xt_handle = nullptr;
static bool g_xt_initialized = false;
static bool ensure_xt() {
    if (g_xt_initialized) return (g_xt_handle != nullptr);
    if (cublasXtCreate(&g_xt_handle) != CUBLAS_STATUS_SUCCESS) {
        g_xt_handle = nullptr;
        g_xt_initialized = true;
        return false;
    }
    int num_devices = 0;
    if (cudaGetDeviceCount(&num_devices) != cudaSuccess || num_devices < 1) {
        cublasXtDestroy(g_xt_handle);
        g_xt_handle = nullptr;
        g_xt_initialized = true;
        return false;
    }
    std::vector<int> devices(num_devices);
    for(int i=0; i<num_devices; ++i) devices[i] = i;
    if (cublasXtDeviceSelect(g_xt_handle, num_devices, devices.data()) != CUBLAS_STATUS_SUCCESS) {
        cublasXtDestroy(g_xt_handle);
        g_xt_handle = nullptr;
        g_xt_initialized = true;
        return false;
    }
    // Block size defaults are usually fine, can tune with cublasXtSetBlockDim
    g_xt_initialized = true;
    return true;
}
#endif


// gpu-backed dgemm with cpu fallback and row-major handling
void cblas_dgemm_gpu(CBLAS_ORDER order,
                     CBLAS_TRANSPOSE transA,
                     CBLAS_TRANSPOSE transB,
                     int M, int N, int K,
                     double alpha,
                     const double* A, int lda,
                     const double* B, int ldb,
                     double beta,
                     double* C, int ldc) {
    g_stats.calls++;
    // quick exit for degenerate sizes
    if (M == 0 || N == 0 || K == 0) return;

    // only row-major is supported here, others go to cpu
    if (order != CblasRowMajor) {
        g_stats.fb_order++;
        cblas_dgemm(order, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }

#ifndef USE_HIPBLAS
    int xt_thresh = INT_MAX;
    if (const char* s = std::getenv("HSS_GPU_XT_THRESHOLD")) { xt_thresh = std::atoi(s); }
    if (M >= xt_thresh && N >= xt_thresh && K >= xt_thresh && ensure_xt()) {
         // Use cublasXt for large matrices
         // Logic similar to cublas: swap for Col-Major
         // C = A * B (RowMajor) => C^T = B^T * A^T (ColMajor)
         // compute C^T (N x M) = B^T (N x K) * A^T (K x M)
         
         cublasOperation_t opA_cm = (transB == CblasNoTrans) ? CUBLAS_OP_N : CUBLAS_OP_T;
         cublasOperation_t opB_cm = (transA == CblasNoTrans) ? CUBLAS_OP_N : CUBLAS_OP_T;
         
         const int m_cm = N;
         const int n_cm = M;
         const int k_cm = K;
         const int lda_cm = ldb;
         const int ldb_cm = lda;
         const int ldc_cm = ldc;
         
         cublasStatus_t cs = cublasXtDgemm(g_xt_handle, opA_cm, opB_cm,
                                           m_cm, n_cm, k_cm,
                                           &alpha,
                                           B, lda_cm,
                                           A, ldb_cm,
                                           &beta,
                                           C, ldc_cm);
         if (cs == CUBLAS_STATUS_SUCCESS) {
             g_stats.used_gpu++;
             return;
         }
    }
#endif

    int dev = get_device_id();
    if (!g_blas_ctx.contexts[dev]) g_blas_ctx.contexts[dev] = new GpuBlasContext();
    if (!g_blas_ctx.caches[dev]) g_blas_ctx.caches[dev] = new DevCache();
    
    GpuBlasContext& ctx = *g_blas_ctx.contexts[dev];
    DevCache& cache = *g_blas_ctx.caches[dev];

    if (!ensure_ctx(ctx)) {
        // CPU fallback
        cblas_dgemm(order, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }

    // sizes (elements) in row-major memory
    size_t sizeA = static_cast<size_t>(M) * static_cast<size_t>(K);
    size_t sizeB = static_cast<size_t>(K) * static_cast<size_t>(N);
    size_t sizeC = static_cast<size_t>(M) * static_cast<size_t>(N);
    if (!ensure_capacity(&ctx.dA, ctx.capA, sizeA) ||
        !ensure_capacity(&ctx.dB, ctx.capB, sizeB) ||
        !ensure_capacity(&ctx.dC, ctx.capC, sizeC)) {
        g_stats.fb_alloc++;
        // CPU fallback on allocation failure
        cblas_dgemm(order, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    // heuristic: route small problems to cpu to avoid overhead
    int min_dim = (M < K) ? M : K;
    int env_min = 0;
    // print of min dim used for cutoff
    // std::fprintf(stderr, "min_dim=%d (M=%d, K=%d)\n", min_dim, M, K);
    if (const char* s = std::getenv("HSS_GPU_MIN_DIM")) { env_min = std::atoi(s); }
    bool force = (std::getenv("HSS_GPU_FORCE") && std::atoi(std::getenv("HSS_GPU_FORCE")) != 0);
    bool prefer_cpu = (std::getenv("HSS_GPU_PREFER_CPU") && std::atoi(std::getenv("HSS_GPU_PREFER_CPU")) != 0);
    // Default: prefer GPU (cutoff = 1)
    int cutoff = force ? 1 : (prefer_cpu ? ((env_min > 0) ? env_min : 1024) : 1);
    if (min_dim < cutoff) {
        g_stats.fb_small++;
        cblas_dgemm(order, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }

    // optionally page-lock host arrays for faster async copies
    size_t bytesA = static_cast<size_t>(lda) * static_cast<size_t>(M) * sizeof(double);
    size_t bytesB = static_cast<size_t>(ldb) * static_cast<size_t>(K) * sizeof(double);
    size_t bytesC = static_cast<size_t>(ldc) * static_cast<size_t>(M) * sizeof(double);
    bool regA=false, regB=false, regC=false;
    regA = maybe_register_host(A, bytesA);
    regB = maybe_register_host(B, bytesB);
    if (beta != 0.0) regC = maybe_register_host(C, bytesC);

    // figure out device pointers for a and b (reuse from cache if available)
    double* dA_ptr = ctx.dA;
    double* dB_ptr = ctx.dB;
    // Row-major pitches equal host leading dimensions
    size_t pitchA_e = static_cast<size_t>(lda);
    size_t pitchB_e = static_cast<size_t>(ldb);
    DevCopyEntry* eA = cache.find(A, M, K, lda, pitchA_e);
    DevCopyEntry* eB = cache.find(B, K, N, ldb, pitchB_e);

    cudaError_t ce;
    if (eA) {
        dA_ptr = eA->dev_ptr;
    } else {
        // allocate a dedicated dev buffer for cached a or use staging buffer
        // 2d size of a in memory depends on trans flag
        int A_rows_mem = (transA == CblasNoTrans) ? M : K;
        int A_cols_mem = (transA == CblasNoTrans) ? K : M;
        size_t needA_bytes = pitchA_e * sizeof(double) * static_cast<size_t>(A_rows_mem);
        if (cache.enabled){ cache.evict_if_needed(needA_bytes); }
        if (cache.enabled){ if (cudaSuccess != cudaMalloc((void**)&dA_ptr, needA_bytes)) dA_ptr = ctx.dA; }
        if (dA_ptr == ctx.dA) { ensure_capacity(&ctx.dA, ctx.capA, static_cast<size_t>(M)*static_cast<size_t>(K)); dA_ptr = ctx.dA; }
        ce = cudaMemcpy2DAsync(
                dA_ptr, /*dpitch*/ pitchA_e * sizeof(double),
                A,      /*spitch*/ static_cast<size_t>(lda) * sizeof(double),
                /*width*/ static_cast<size_t>(A_cols_mem) * sizeof(double),
                /*height*/ static_cast<size_t>(A_rows_mem),
                cudaMemcpyHostToDevice, ctx.stream);
        if (ce != cudaSuccess) {
            g_stats.fb_copy++;
            if (g_stats.debug) std::fprintf(stderr, "[GPU BLAS] H2D A failed: %s. CPU fallback.\n", cuda_errstr(ce));
            if (dA_ptr != ctx.dA && dA_ptr) cudaFree(dA_ptr);
            if (regA) maybe_unregister_host(A); if (regB) maybe_unregister_host(B); if (regC) maybe_unregister_host(C);
            cblas_dgemm(order, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
            return;
        }
        if (cache.enabled && dA_ptr != ctx.dA){ cache.insert(A, dA_ptr, needA_bytes, M, K, lda, pitchA_e); }
    }
    if (ce != cudaSuccess) {
        g_stats.fb_copy++;
        if (g_stats.debug) std::fprintf(stderr, "[GPU BLAS] H2D A failed: %s. CPU fallback.\n", cuda_errstr(ce));
        cblas_dgemm(order, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    if (eB) {
        dB_ptr = eB->dev_ptr;
    } else {
        int B_rows_mem = (transB == CblasNoTrans) ? K : N;
        int B_cols_mem = (transB == CblasNoTrans) ? N : K;
        size_t needB_bytes = pitchB_e * sizeof(double) * static_cast<size_t>(B_rows_mem);
        if (cache.enabled){ cache.evict_if_needed(needB_bytes); }
        if (cache.enabled){ if (cudaSuccess != cudaMalloc((void**)&dB_ptr, needB_bytes)) dB_ptr = ctx.dB; }
        if (dB_ptr == ctx.dB) { ensure_capacity(&ctx.dB, ctx.capB, static_cast<size_t>(K)*static_cast<size_t>(N)); dB_ptr = ctx.dB; }
        ce = cudaMemcpy2DAsync(
                dB_ptr, /*dpitch*/ pitchB_e * sizeof(double),
                B,      /*spitch*/ static_cast<size_t>(ldb) * sizeof(double),
                /*width*/ static_cast<size_t>(B_cols_mem) * sizeof(double),
                /*height*/ static_cast<size_t>(B_rows_mem),
                cudaMemcpyHostToDevice, ctx.stream);
        if (ce != cudaSuccess) {
            g_stats.fb_copy++;
            if (g_stats.debug) std::fprintf(stderr, "[GPU BLAS] H2D B failed: %s. CPU fallback.\n", cuda_errstr(ce));
            if (dB_ptr != ctx.dB && dB_ptr) cudaFree(dB_ptr);
            if (regA) maybe_unregister_host(A); if (regB) maybe_unregister_host(B); if (regC) maybe_unregister_host(C);
            cblas_dgemm(order, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
            return;
        }
        if (cache.enabled && dB_ptr != ctx.dB){ cache.insert(B, dB_ptr, needB_bytes, K, N, ldb, pitchB_e); }
    }
    if (ce != cudaSuccess) {
        g_stats.fb_copy++;
        if (g_stats.debug) std::fprintf(stderr, "[GPU BLAS] H2D B failed: %s. CPU fallback.\n", cuda_errstr(ce));
        cblas_dgemm(order, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    if (beta != 0.0) {
        ce = cudaMemcpy2DAsync(
                ctx.dC, /*dpitch*/ static_cast<size_t>(ldc) * sizeof(double),
                C,      /*spitch*/ static_cast<size_t>(ldc) * sizeof(double),
                /*width*/ static_cast<size_t>(N) * sizeof(double),
                /*height*/ static_cast<size_t>(M),
                cudaMemcpyHostToDevice, ctx.stream);
        if (ce != cudaSuccess) {
            g_stats.fb_copy++;
            if (g_stats.debug) std::fprintf(stderr, "[GPU BLAS] H2D C failed: %s. CPU fallback.\n", cuda_errstr(ce));
            cblas_dgemm(order, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
            return;
        }
    } 
    // else {
    //     cudaMemsetAsync(ctx.dC, 0, sizeC * sizeof(double), ctx.stream);
    // }

    // map ops for col-major gemm while keeping row-major semantics
    // c_row(mxn) = op(a_row) * op(b_row) → c_col(nxm) = op(b_row)^t * op(a_row)^t
    cublasOperation_t opA_cm = (transB == CblasNoTrans) ? CUBLAS_OP_N : CUBLAS_OP_T; // applies to B_cm
    cublasOperation_t opB_cm = (transA == CblasNoTrans) ? CUBLAS_OP_N : CUBLAS_OP_T; // applies to A_cm

    const int m_cm = N;
    const int n_cm = M;
    const int k_cm = K;
    // leading dimensions equal host row strides to preserve reinterpretation
    const int lda_cm = ldb; // for first operand: B_cm rows stride
    const int ldb_cm = lda; // for second operand: A_cm rows stride
    const int ldc_cm = ldc; // for C_cm rows stride

    cublasStatus_t cs = cublasDgemm(ctx.handle, opA_cm, opB_cm,
                                    m_cm, n_cm, k_cm,
                                    &alpha,
                                    dB_ptr, lda_cm,
                                    dA_ptr, ldb_cm,
                                    &beta,
                                    ctx.dC, ldc_cm);
    if (cs != CUBLAS_STATUS_SUCCESS) {
        g_stats.fb_cublas++;
        if (g_stats.debug) std::fprintf(stderr, "[GPU BLAS] cublasDgemm failed: %s. Falling back to CPU.\n", cublas_errstr(cs));
        // Fall back to CPU result
        cblas_dgemm(order, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }

    // copy result back (row-major layout; device held c^t)
    ce = cudaMemcpy2DAsync(
            C,      /*dpitch*/ static_cast<size_t>(ldc) * sizeof(double),
            ctx.dC, /*spitch*/ static_cast<size_t>(ldc) * sizeof(double),
            /*width*/ static_cast<size_t>(N) * sizeof(double),
            /*height*/ static_cast<size_t>(M),
            cudaMemcpyDeviceToHost, ctx.stream);
    if (ce != cudaSuccess) {
        g_stats.fb_copy++;
        if (g_stats.debug) std::fprintf(stderr, "[GPU BLAS] D2H C failed: %s. CPU fallback.\n", cuda_errstr(ce));
        cblas_dgemm(order, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
        return;
    }
    cudaStreamSynchronize(ctx.stream);
    g_stats.used_gpu++;
    if (regA) maybe_unregister_host(A);
    if (regB) maybe_unregister_host(B);
    if (regC) maybe_unregister_host(C);
}

// gpu-backed dgemv with cpu fallback and row-major handling
void cblas_dgemv_gpu(CBLAS_ORDER order, CBLAS_TRANSPOSE trans,
                     int M, int N, double alpha,
                     const double* A, int lda,
                     const double* X, int incX,
                     double beta, double* Y, int incY) {
    g_stats.calls++;
    if (M == 0 || N == 0) return;

    // only row-major with unit strides is supported here
    if (order != CblasRowMajor || incX != 1 || incY != 1) {
        g_stats.fb_order++;
        cblas_dgemv(order, trans, M, N, alpha, A, lda, X, incX, beta, Y, incY);
        return;
    }

    // gemv is bandwidth-bound, so the default cutoff is high; override with HSS_GPU_GEMV_MIN_DIM.
    int min_dim = (M < N) ? M : N;
    int env_min = 0;
    if (const char* s = std::getenv("HSS_GPU_GEMV_MIN_DIM")) { env_min = std::atoi(s); }
    bool force = (std::getenv("HSS_GPU_FORCE") && std::atoi(std::getenv("HSS_GPU_FORCE")) != 0);
    int cutoff = force ? 1 : ((env_min > 0) ? env_min : 8192);
    if (min_dim < cutoff) {
        g_stats.fb_small++;
        cblas_dgemv(order, trans, M, N, alpha, A, lda, X, incX, beta, Y, incY);
        return;
    }

    int dev = get_device_id();
    if (!g_blas_ctx.contexts[dev]) g_blas_ctx.contexts[dev] = new GpuBlasContext();
    GpuBlasContext& ctx = *g_blas_ctx.contexts[dev];

    if (!ensure_ctx(ctx)) {
        cblas_dgemv(order, trans, M, N, alpha, A, lda, X, incX, beta, Y, incY);
        return;
    }

    const bool noT = (trans == CblasNoTrans);
    size_t sizeA = static_cast<size_t>(M) * static_cast<size_t>(N);
    size_t lenX  = noT ? N : M;
    size_t lenY  = noT ? M : N;
    if (!ensure_capacity(&ctx.dA, ctx.capA, sizeA) ||
        !ensure_capacity(&ctx.dB, ctx.capB, lenX) ||
        !ensure_capacity(&ctx.dC, ctx.capC, lenY)) {
        g_stats.fb_alloc++;
        cblas_dgemv(order, trans, M, N, alpha, A, lda, X, incX, beta, Y, incY);
        return;
    }

    size_t bytesA = static_cast<size_t>(lda) * static_cast<size_t>(M) * sizeof(double);
    bool regA = maybe_register_host(A, bytesA);

    cudaError_t ce = cudaMemcpy2DAsync(
            ctx.dA, static_cast<size_t>(lda) * sizeof(double),
            A,      static_cast<size_t>(lda) * sizeof(double),
            static_cast<size_t>(N) * sizeof(double), static_cast<size_t>(M),
            cudaMemcpyHostToDevice, ctx.stream);
    if (ce == cudaSuccess)
        ce = cudaMemcpyAsync(ctx.dB, X, lenX * sizeof(double), cudaMemcpyHostToDevice, ctx.stream);
    if (ce == cudaSuccess && beta != 0.0)
        ce = cudaMemcpyAsync(ctx.dC, Y, lenY * sizeof(double), cudaMemcpyHostToDevice, ctx.stream);
    if (ce != cudaSuccess) {
        g_stats.fb_copy++;
        if (g_stats.debug) std::fprintf(stderr, "[GPU BLAS] gemv H2D failed: %s. CPU fallback.\n", cuda_errstr(ce));
        cudaStreamSynchronize(ctx.stream);
        if (regA) maybe_unregister_host(A);
        cblas_dgemv(order, trans, M, N, alpha, A, lda, X, incX, beta, Y, incY);
        return;
    }

    // row-major MxN == col-major NxM, so the op flips
    cublasOperation_t op = noT ? CUBLAS_OP_T : CUBLAS_OP_N;
    cublasStatus_t cs = cublasDgemv(ctx.handle, op, N, M, &alpha,
                                    ctx.dA, lda, ctx.dB, 1, &beta, ctx.dC, 1);
    if (cs != CUBLAS_STATUS_SUCCESS) {
        g_stats.fb_cublas++;
        if (g_stats.debug) std::fprintf(stderr, "[GPU BLAS] cublasDgemv failed: %s. Falling back to CPU.\n", cublas_errstr(cs));
        cudaStreamSynchronize(ctx.stream);
        if (regA) maybe_unregister_host(A);
        cblas_dgemv(order, trans, M, N, alpha, A, lda, X, incX, beta, Y, incY);
        return;
    }

    ce = cudaMemcpyAsync(Y, ctx.dC, lenY * sizeof(double), cudaMemcpyDeviceToHost, ctx.stream);
    if (ce != cudaSuccess) {
        g_stats.fb_copy++;
        cudaStreamSynchronize(ctx.stream);
        if (regA) maybe_unregister_host(A);
        cblas_dgemv(order, trans, M, N, alpha, A, lda, X, incX, beta, Y, incY);
        return;
    }
    cudaStreamSynchronize(ctx.stream);
    g_stats.used_gpu++;
    if (regA) maybe_unregister_host(A);
}

} // namespace lin

#endif // USE_CUBLAS || USE_HIPBLAS
