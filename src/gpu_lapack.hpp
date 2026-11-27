#pragma once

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
#endif

namespace lin {

// dsyevr wrapper: supports matrix_layout = ROW_MAJOR, range='A'
// Ignores abstol, Isuppz content (filled with zeros); sets *m = n
lapack_int LAPACKE_dsyevr_gpu(
    int matrix_layout,
    char jobz,
    char range,
    char uplo,
    lapack_int n,
    double* a,
    lapack_int lda,
    double vl,
    double vu,
    lapack_int il,
    lapack_int iu,
    double abstol,
    lapack_int* m,
    double* w,
    double* z,
    lapack_int ldz,
    lapack_int* isuppz);

// dgesvd wrapper: supports matrix_layout = ROW_MAJOR, rwork/superb ignored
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
    double* superb);

} // namespace lin

// Macro-redirects to gpu wrappers when building with CUDA
#define LAPACKE_dsyevr lin::LAPACKE_dsyevr_gpu
#define LAPACKE_dgesvd lin::LAPACKE_dgesvd_gpu

#endif // USE_CUSOLVER || USE_HIPSOLVER
