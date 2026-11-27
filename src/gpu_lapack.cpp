#include <vector>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <lapacke.h>

#if defined(USE_CUSOLVER) || defined(USE_HIPSOLVER)
#ifdef USE_CUSOLVER
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cublas_v2.h>
#else
#include <hip/hip_runtime.h>
#include <hipsolver.h>
#include <hipblas.h>

#define cudaSuccess hipSuccess
#define cudaError_t hipError_t
#define cudaGetErrorString hipGetErrorString
#define cudaStream_t hipStream_t
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamDestroy hipStreamDestroy
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaGetDevice hipGetDevice
#define cudaSetDevice hipSetDevice
#define cudaGetDeviceCount hipGetDeviceCount

#define cusolverDnHandle_t hipsolverHandle_t
#define cusolverDnCreate hipsolverCreate
#define cusolverDnDestroy hipsolverDestroy
#define cusolverDnSetStream hipsolverSetStream
#define cusolverStatus_t hipsolverStatus_t
#define CUSOLVER_STATUS_SUCCESS HIPSOLVER_STATUS_SUCCESS
#define CUSOLVER_STATUS_NOT_INITIALIZED HIPSOLVER_STATUS_NOT_INITIALIZED
#define CUSOLVER_STATUS_ALLOC_FAILED HIPSOLVER_STATUS_ALLOC_FAILED
#define CUSOLVER_STATUS_INVALID_VALUE HIPSOLVER_STATUS_INVALID_VALUE
#define CUSOLVER_STATUS_ARCH_MISMATCH HIPSOLVER_STATUS_ARCH_MISMATCH
#define CUSOLVER_STATUS_MAPPING_ERROR HIPSOLVER_STATUS_MAPPING_ERROR
#define CUSOLVER_STATUS_EXECUTION_FAILED HIPSOLVER_STATUS_EXECUTION_FAILED
#define CUSOLVER_STATUS_INTERNAL_ERROR HIPSOLVER_STATUS_INTERNAL_ERROR
#define CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED HIPSOLVER_STATUS_NOT_SUPPORTED

#define cusolverEigMode_t hipsolverEigMode_t
#define CUSOLVER_EIG_MODE_VECTOR HIPSOLVER_EIG_MODE_VECTOR
#define CUSOLVER_EIG_MODE_NOVECTOR HIPSOLVER_EIG_MODE_NOVECTOR
#define cublasFillMode_t hipblasFillMode_t
#define CUBLAS_FILL_MODE_UPPER HIPBLAS_FILL_MODE_UPPER
#define CUBLAS_FILL_MODE_LOWER HIPBLAS_FILL_MODE_LOWER

#define cusolverDnDsyevd_bufferSize hipsolverDnDsyevd_bufferSize
#define cusolverDnDsyevd hipsolverDnDsyevd
#define cusolverDnDgesvd_bufferSize hipsolverDnDgesvd_bufferSize
#define cusolverDnDgesvd hipsolverDnDgesvd

#endif

namespace {
    static inline const char* cuda_err(cudaError_t e){ return cudaGetErrorString(e); }
    static inline const char* cusolver_err(cusolverStatus_t s){
        switch(s){
            case CUSOLVER_STATUS_SUCCESS: return "CUSOLVER_STATUS_SUCCESS";
            case CUSOLVER_STATUS_NOT_INITIALIZED: return "CUSOLVER_STATUS_NOT_INITIALIZED";
            case CUSOLVER_STATUS_ALLOC_FAILED: return "CUSOLVER_STATUS_ALLOC_FAILED";
            case CUSOLVER_STATUS_INVALID_VALUE: return "CUSOLVER_STATUS_INVALID_VALUE";
            case CUSOLVER_STATUS_ARCH_MISMATCH: return "CUSOLVER_STATUS_ARCH_MISMATCH";
            case CUSOLVER_STATUS_MAPPING_ERROR: return "CUSOLVER_STATUS_MAPPING_ERROR";
            case CUSOLVER_STATUS_EXECUTION_FAILED: return "CUSOLVER_STATUS_EXECUTION_FAILED";
            case CUSOLVER_STATUS_INTERNAL_ERROR: return "CUSOLVER_STATUS_INTERNAL_ERROR";
            case CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED: return "CUSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED";
            default: return "CUSOLVER_STATUS_UNKNOWN";
        }
    }

    // thread-local cusolver handle + stream per device
    #define MAX_GPUS 32
    struct ThreadCusolverCtx {
        cusolverDnHandle_t handles[MAX_GPUS] = {nullptr};
        cudaStream_t streams[MAX_GPUS] = {nullptr};
    };
    thread_local ThreadCusolverCtx g_ctx;

    // Helper to get current device ID
    static inline int get_device_id() {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            dev = 0;
        }
        if (dev < 0) dev = 0;
        if (dev >= MAX_GPUS) dev = MAX_GPUS - 1;
        return dev;
    }

    // Ensure this host thread has a valid CUDA/HIP device context bound.
    static inline bool ensure_thread_device_context(int* dev_out = nullptr) {
        int dev = 0;
        cudaError_t ge = cudaGetDevice(&dev);
        if (ge != cudaSuccess) {
            int count = 0;
            cudaError_t gce = cudaGetDeviceCount(&count);
            if (gce != cudaSuccess || count <= 0) {
                std::fprintf(stderr, "[GPU LAPACK] cudaGetDeviceCount failed: %s\n", cuda_err(gce));
                return false;
            }
            dev = 0;
        }

        if (dev < 0) dev = 0;
        if (dev >= MAX_GPUS) dev = MAX_GPUS - 1;

        cudaError_t se = cudaSetDevice(dev);
        if (se != cudaSuccess) {
            std::fprintf(stderr, "[GPU LAPACK] cudaSetDevice(%d) failed: %s\n", dev, cuda_err(se));
            return false;
        }

        if (dev_out) *dev_out = dev;
        return true;
    }

    static inline bool ensure_stream(int dev){
        if (g_ctx.streams[dev]) return true;
        cudaError_t ce = cudaStreamCreateWithFlags(&g_ctx.streams[dev], cudaStreamNonBlocking);
        if (ce != cudaSuccess) {
            std::fprintf(stderr, "[GPU LAPACK] cudaStreamCreateWithFlags failed for dev %d: %s\n", dev, cuda_err(ce));
        }
        return (ce == cudaSuccess);
    }

    static inline bool ensure_cusolver(){
        int dev = 0;
        if (!ensure_thread_device_context(&dev)) return false;
        if (!g_ctx.handles[dev]){
            cusolverStatus_t st = cusolverDnCreate(&g_ctx.handles[dev]);
            if (st != CUSOLVER_STATUS_SUCCESS){
                std::fprintf(stderr, "[GPU LAPACK] cusolverDnCreate failed for dev %d: %s\n", dev, cusolver_err(st));
                g_ctx.handles[dev] = nullptr;
                return false;
            }
        }
        if (!g_ctx.streams[dev] && !ensure_stream(dev)) return false;
        // attach stream to cusolver
        (void)cusolverDnSetStream(g_ctx.handles[dev], g_ctx.streams[dev]);
        return true;
    }

    static inline cusolverDnHandle_t current_handle() {
        return g_ctx.handles[get_device_id()];
    }

    static inline cudaStream_t current_stream() {
        return g_ctx.streams[get_device_id()];
    }


    static inline int env_int(const char* name, int def){
        if (const char* s = std::getenv(name)){
            int v = std::atoi(s);
            if (v != 0) return v;
        }
        return def;
    }

    // caches to avoid per-call allocations 
    struct DsyevdCache {
        int N = 0;
        double* dA = nullptr;
        double* dW = nullptr;
        double* dWork = nullptr;
        int lwork = 0;
        int* dInfo = nullptr;
        size_t capA = 0, capW = 0, capWork = 0;
    };
    struct DgesvdCache {
        int M = 0, N = 0;
        char jobu = 'N', jobvt = 'N';
        double* dA = nullptr; size_t capA = 0;
        double* dS = nullptr; size_t capS = 0;
        double* dU = nullptr; size_t capU = 0;
        double* dVT = nullptr; size_t capVT = 0;
        double* dWork = nullptr; size_t capWork = 0;
        int lwork = 0;
        int* dInfo = nullptr;
    };
    thread_local DsyevdCache g_dsyevd;
    thread_local DgesvdCache g_dgesvd;

    static inline bool ensure_dev(double** p, size_t* cap, size_t need){
        if (*cap >= need && *p) return true;
        if (*p) cudaFree(*p);
        if (cudaSuccess != cudaMalloc((void**)p, need * sizeof(double))) return false;
        *cap = need; return true;
    }
    static inline bool ensure_dev_i(int** p){
        if (*p) return true;
        return (cudaSuccess == cudaMalloc((void**)p, sizeof(int)));
    }

    // lightweight stats (printed on exit if HSS_GPU_DEBUG=1)
    struct GpuLapackStats {
        size_t calls = 0;
        size_t used_gpu = 0;
        size_t fb_order = 0;
        size_t fb_small = 0;
        size_t fb_alloc = 0;
        size_t fb_copy  = 0;
        size_t fb_cusolver = 0;
        bool debug = (std::getenv("HSS_GPU_DEBUG") && std::atoi(std::getenv("HSS_GPU_DEBUG")) != 0);
        int min_cutoff = 0;   // configured cutoff (env)
        int force = 0;        // configured force flag (env)
        GpuLapackStats():
            min_cutoff(env_int("HSS_GPU_LAPACK_MIN_N", 0)),
            force(env_int("HSS_GPU_LAPACK_FORCE", 0)) {}
        ~GpuLapackStats(){
            if (!debug) return;
            std::fprintf(stderr,
                "[GPU LAPACK] calls=%zu gpu=%zu fb_small=%zu fb_order=%zu fb_alloc=%zu fb_copy=%zu fb_cusolver=%zu minN=%d force=%d\n",
                calls, used_gpu, fb_small, fb_order, fb_alloc, fb_copy, fb_cusolver, min_cutoff, force);
        }
    };
    static GpuLapackStats g_lstats;
}

namespace lin {

// cpu fallbacks that mask vector requests when output pointers are null
static inline lapack_int dsyevr_cpu_safe(
    int matrix_layout,
    char jobz,
    char range,
    char uplo,
    lapack_int n,
    double* a,
    lapack_int lda,
    lapack_int* m,
    double* w,
    double* z,
    lapack_int ldz,
    lapack_int* isuppz)
{
    char jobz_eff = (jobz == 'V' && z == nullptr) ? 'N' : jobz; // if no z, don't ask for vectors
    return LAPACKE_dsyevr(matrix_layout, jobz_eff, range, uplo, n, a, lda,
                          0.0, 0.0, 0, 0, 0.0, m, w, z, ldz, isuppz);
}

static inline lapack_int dgesvd_cpu_safe(
    int matrix_layout,
    char jobu,
    char jobvt,
    lapack_int m,
    lapack_int n,
    double* a,
    lapack_int lda,
    double* s,
    double* u,
    lapack_int ldu,
    double* vt,
    lapack_int ldvt,
    double* superb)
{
    char jobu_eff  = (jobu  != 'N' && u  == nullptr) ? 'N' : jobu;  // if no u, don't ask
    char jobvt_eff = (jobvt != 'N' && vt == nullptr) ? 'N' : jobvt; // if no vt, don't ask
    return LAPACKE_dgesvd(matrix_layout, jobu_eff, jobvt_eff, m, n, a, lda, s, u, ldu, vt, ldvt, superb);
}

lapack_int LAPACKE_dsyevr_gpu(
    int matrix_layout,
    char jobz,
    char range,
    char uplo,
    lapack_int n,
    double* a,
    lapack_int lda,
    double /*vl*/,
    double /*vu*/,
    lapack_int /*il*/,
    lapack_int /*iu*/,
    double /*abstol*/,
    lapack_int* m,
    double* w,
    double* z,
    lapack_int ldz,
    lapack_int* isuppz)
{
    ::g_lstats.calls++;
    // support only row_major + range='A'; fallback otherwise
    if (matrix_layout != LAPACK_ROW_MAJOR || range != 'A'){
        ::g_lstats.fb_order++;
        return dsyevr_cpu_safe(matrix_layout, jobz, range, uplo, n, a, lda, m, w, z, ldz, isuppz);
    }
    // optional size cutoff unless forced
    {
        int force = env_int("HSS_GPU_LAPACK_FORCE", 0);
        int minN = env_int("HSS_GPU_LAPACK_MIN_N", 0);
        // print of min dim used for cutoff
        int min_dim = static_cast<int>(n);
        // std::fprintf(stderr, "[GPU LAPACK] dsyevd min_dim=%d (N=%d)\n", min_dim, (int)n);
        if (!force && minN > 0 && n < minN){
            ::g_lstats.fb_small++;
            return dsyevr_cpu_safe(matrix_layout, jobz, range, uplo, n, a, lda, m, w, z, ldz, isuppz);
        }
    }
    if (!ensure_cusolver()){
        ::g_lstats.fb_alloc++;
        return dsyevr_cpu_safe(matrix_layout, jobz, range, uplo, n, a, lda, m, w, z, ldz, isuppz);
    }

    const int N = static_cast<int>(n);
    // rowmajor -> colmajor host copy of a
    std::vector<double> A_col(N* N);
    for (int i = 0; i < N; ++i){
        for (int j = 0; j < N; ++j){
            A_col[j * N + i] = a[i * lda + j];
        }
    }

    double *dA=nullptr, *dW=nullptr, *dWork=nullptr; int *dInfo=nullptr; int lwork=0; 
    auto cleanup = [&](){ if (dA) cudaFree(dA); if (dW) cudaFree(dW); if (dWork) cudaFree(dWork); if (dInfo) cudaFree(dInfo); };
    cudaError_t ce;
    ce = cudaMalloc((void**)&dA, sizeof(double)*N*N);
    if (ce != cudaSuccess) { ::g_lstats.fb_copy++; cleanup(); return dsyevr_cpu_safe(matrix_layout, jobz, range, uplo, n, a, lda, m, w, z, ldz, isuppz); }
    ce = cudaMalloc((void**)&dW, sizeof(double)*N);
    if (ce != cudaSuccess) { cleanup(); return LAPACKE_dsyevr(matrix_layout, jobz, range, uplo, n, a, lda, 0.0, 0.0, 0, 0, 0.0, m, w, z, ldz, isuppz); }
    ce = cudaMalloc((void**)&dInfo, sizeof(int));
    if (ce != cudaSuccess) { cleanup(); return LAPACKE_dsyevr(matrix_layout, jobz, range, uplo, n, a, lda, 0.0, 0.0, 0, 0, 0.0, m, w, z, ldz, isuppz); }

    ce = cudaMemcpyAsync(dA, A_col.data(), sizeof(double)*N*N, cudaMemcpyHostToDevice, current_stream());
    if (ce != cudaSuccess) { cleanup(); return LAPACKE_dsyevr(matrix_layout, jobz, range, uplo, n, a, lda, 0.0, 0.0, 0, 0, 0.0, m, w, z, ldz, isuppz); }

    cusolverEigMode_t mode = (jobz == 'V') ? CUSOLVER_EIG_MODE_VECTOR : CUSOLVER_EIG_MODE_NOVECTOR;
    cublasFillMode_t fill = (uplo == 'U') ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER;

    // query workspace size for dsyevd
    {
        cusolverStatus_t st = cusolverDnDsyevd_bufferSize(current_handle(), mode, fill, N, dA, N, dW, &lwork);
        if (st != CUSOLVER_STATUS_SUCCESS) {
            std::fprintf(stderr, "[GPU LAPACK] Dsyevd_bufferSize failed: %s\n", cusolver_err(st));
            ::g_lstats.fb_cusolver++;
            cleanup();
            return dsyevr_cpu_safe(matrix_layout, jobz, range, uplo, n, a, lda, m, w, z, ldz, isuppz);
        }
    }
    ce = cudaMalloc((void**)&dWork, sizeof(double)*lwork);
    if (ce != cudaSuccess) { ::g_lstats.fb_alloc++; cleanup(); return dsyevr_cpu_safe(matrix_layout, jobz, range, uplo, n, a, lda, m, w, z, ldz, isuppz); }

    // run the solver
    {
        cusolverStatus_t st = cusolverDnDsyevd(current_handle(), mode, fill, N, dA, N, dW, dWork, lwork, dInfo);
        if (st != CUSOLVER_STATUS_SUCCESS){
            std::fprintf(stderr, "[GPU LAPACK] Dsyevd failed: %s\n", cusolver_err(st));
            ::g_lstats.fb_cusolver++;
            cleanup();
            return dsyevr_cpu_safe(matrix_layout, jobz, range, uplo, n, a, lda, m, w, z, ldz, isuppz);
        }
    }

    // copy back results
    std::vector<double> Z_col(N*N);
    ce = cudaMemcpyAsync(Z_col.data(), dA, sizeof(double)*N*N, cudaMemcpyDeviceToHost, current_stream());
    if (ce != cudaSuccess) { ::g_lstats.fb_copy++; cleanup(); return dsyevr_cpu_safe(matrix_layout, jobz, range, uplo, n, a, lda, m, w, z, ldz, isuppz); }
    ce = cudaMemcpyAsync(w, dW, sizeof(double)*N, cudaMemcpyDeviceToHost, current_stream());
    if (ce != cudaSuccess) { ::g_lstats.fb_copy++; cleanup(); return dsyevr_cpu_safe(matrix_layout, jobz, range, uplo, n, a, lda, m, w, z, ldz, isuppz); }
    cudaStreamSynchronize(current_stream());

    // fill z (rowmajor) from col-major z_col
    if (jobz == 'V' && z){
        for (int i = 0; i < N; ++i){
            for (int j = 0; j < N; ++j){
                z[i * ldz + j] = Z_col[j * N + i];
            }
        }
    }
    if (m) *m = N;
    if (isuppz){ std::memset(isuppz, 0, sizeof(lapack_int)*2*N); }

    ::g_lstats.used_gpu++;
    cleanup();
    return 0;
}


lapack_int LAPACKE_dgesvd_gpu(
    int matrix_layout,
    char jobu,
    char jobvt,
    lapack_int m,
    lapack_int n,
    double* a,
    lapack_int lda,
    double* s,
    double* u,
    lapack_int ldu,
    double* vt,
    lapack_int ldvt,
    double* superb)
{
    ::g_lstats.calls++;
    if (matrix_layout != LAPACK_ROW_MAJOR){
        ::g_lstats.fb_order++;
        return dgesvd_cpu_safe(matrix_layout, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, superb);
    }
    if (jobu == 'N' && jobvt == 'N') {
        ::g_lstats.fb_small++;
        return dgesvd_cpu_safe(matrix_layout, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, superb);
    }
    // optional size cutoff unless forced (use min(m,n))
    {
        int force = env_int("HSS_GPU_LAPACK_FORCE", 0);
        int minN = env_int("HSS_GPU_LAPACK_MIN_N", 0);
        lapack_int k = (m < n) ? m : n;
        // print of min dim used for cutoff
        int min_dim = (m < n) ? (int)m : (int)n;
        // std::fprintf(stderr, "[GPU LAPACK] dgesvd min_dim=%d (M=%d, N=%d)\n", min_dim, (int)m, (int)n);
        if (!force && minN > 0 && k < minN){
            ::g_lstats.fb_small++;
            return dgesvd_cpu_safe(matrix_layout, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, superb);
        }
    }
    if (!ensure_cusolver()){
        ::g_lstats.fb_alloc++;
        return dgesvd_cpu_safe(matrix_layout, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, superb);
    }

    const int M = static_cast<int>(m);
    const int N = static_cast<int>(n);
    // rowmajor -> colmajor host copy of a (m x n)
    std::vector<double> A_col(M * N);
    for (int i = 0; i < M; ++i){
        for (int j = 0; j < N; ++j){
            A_col[j * M + i] = a[i * lda + j];
        }
    }

    double *dA=nullptr, *dS=nullptr, *dU=nullptr, *dVT=nullptr, *dWork=nullptr; int *dInfo=nullptr; int lwork=0;
    auto cleanup = [&](){ if (dA) cudaFree(dA); if (dS) cudaFree(dS); if (dU) cudaFree(dU); if (dVT) cudaFree(dVT); if (dWork) cudaFree(dWork); if (dInfo) cudaFree(dInfo); };
    cudaError_t ce;
    ce = cudaMalloc((void**)&dA, sizeof(double)*M*N);
    if (ce != cudaSuccess) { ::g_lstats.fb_copy++; cleanup(); return dgesvd_cpu_safe(matrix_layout, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, superb); }
    ce = cudaMalloc((void**)&dS, sizeof(double)*((M<N)?M:N));
    if (ce != cudaSuccess) { cleanup(); return dgesvd_cpu_safe(matrix_layout, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, superb); }
    if (jobu != 'N'){
        int Un = (jobu == 'A') ? M : ((jobu == 'S') ? ((M<N)?M:N) : 0);
        if (Un>0){ if (cudaSuccess != cudaMalloc((void**)&dU, sizeof(double)*M*Un)) { cleanup(); return dgesvd_cpu_safe(matrix_layout, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, superb); } }
    }
    if (jobvt != 'N'){
        int rows = (jobvt == 'A') ? N : ((jobvt == 'S') ? ((M<N)?M:N) : 0);
        int cols = N;
        if (rows>0){ if (cudaSuccess != cudaMalloc((void**)&dVT, sizeof(double)*rows*cols)) { cleanup(); return dgesvd_cpu_safe(matrix_layout, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, superb); } }
    }
    ce = cudaMalloc((void**)&dInfo, sizeof(int));
    if (ce != cudaSuccess) { cleanup(); return dgesvd_cpu_safe(matrix_layout, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, superb); }

    ce = cudaMemcpyAsync(dA, A_col.data(), sizeof(double)*M*N, cudaMemcpyHostToDevice, current_stream());
    if (ce != cudaSuccess) { cleanup(); return dgesvd_cpu_safe(matrix_layout, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, superb); }

    {
        cusolverStatus_t st = cusolverDnDgesvd_bufferSize(current_handle(), M, N, &lwork);
        if (st != CUSOLVER_STATUS_SUCCESS){
            std::fprintf(stderr, "[GPU LAPACK] Dgesvd_bufferSize failed: %s\n", cusolver_err(st));
            ::g_lstats.fb_cusolver++;
            cleanup();
            return dgesvd_cpu_safe(matrix_layout, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, superb);
        }
    }
    ce = cudaMalloc((void**)&dWork, sizeof(double)*lwork);
    if (ce != cudaSuccess) { cleanup(); return dgesvd_cpu_safe(matrix_layout, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, superb); }

    // execute svd
    {
        int vt_rows = (jobvt == 'A') ? N : ((jobvt == 'S') ? ((M<N)?M:N) : 1);
        cusolverStatus_t st = cusolverDnDgesvd(
            current_handle(),
            jobu,
            jobvt,
            M,
            N,
            dA,
            M,
            dS,
            dU,
            M,
            dVT,
            vt_rows,
            dWork,
            lwork,
            /*rwork*/ nullptr,
            dInfo);
        if (st != CUSOLVER_STATUS_SUCCESS){
            std::fprintf(stderr, "[GPU LAPACK] Dgesvd failed: %s\n", cusolver_err(st));
            ::g_lstats.fb_cusolver++;
            cleanup();
            return dgesvd_cpu_safe(matrix_layout, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, superb);
        }
    }

    // copy back singular values
    ce = cudaMemcpyAsync(s, dS, sizeof(double)*((M<N)?M:N), cudaMemcpyDeviceToHost, current_stream());
    if (ce != cudaSuccess) { ::g_lstats.fb_copy++; cleanup(); return dgesvd_cpu_safe(matrix_layout, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, superb); }

    // copy back u, vt if requested and convert to rowmajor
    if (jobu != 'N' && u){
        int Un = (jobu == 'A') ? M : ((jobu == 'S') ? ((M<N)?M:N) : 0);
        if (Un>0) {
            std::vector<double> U_col(M * Un);
            if (dU){
                ce = cudaMemcpyAsync(U_col.data(), dU, sizeof(double)*M*Un, cudaMemcpyDeviceToHost, current_stream());
                if (ce != cudaSuccess) { ::g_lstats.fb_copy++; cleanup(); return dgesvd_cpu_safe(matrix_layout, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, superb); }
                for (int i = 0; i < M; ++i){
                    for (int j = 0; j < Un; ++j){
                        u[i * ldu + j] = U_col[j * M + i];
                    }
                }
            }
        }
    }
    if (jobvt != 'N' && vt){
        int rows = (jobvt == 'A') ? N : ((jobvt == 'S') ? ((M<N)?M:N) : 0);
        int cols = N;
        if (rows>0) {
            std::vector<double> VT_col(rows * cols);
            if (dVT){
                ce = cudaMemcpyAsync(VT_col.data(), dVT, sizeof(double)*rows*cols, cudaMemcpyDeviceToHost, current_stream());
                if (ce != cudaSuccess) { ::g_lstats.fb_copy++; cleanup(); return dgesvd_cpu_safe(matrix_layout, jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, superb); }
                for (int i = 0; i < rows; ++i){
                    for (int j = 0; j < cols; ++j){
                        vt[i * ldvt + j] = VT_col[j * rows + i];
                    }
                }
            }
        }
    }

    cudaStreamSynchronize(current_stream());
    ::g_lstats.used_gpu++;
    cleanup();
    return 0;
}

} // namespace lin

#endif // USE_CUSOLVER || USE_HIPSOLVER
