// adapter to route cblas_dgemm to cuBLAS when enabled.
#pragma once

#include <cblas.h>

#if defined(USE_CUBLAS) || defined(USE_HIPBLAS)
#ifdef USE_CUBLAS
#include <cuda_runtime.h>
#include <cublas_v2.h>
#else
#include <hip/hip_runtime.h>
#include <hipblas.h>
#endif
#include <cstdio>

namespace lin {

// cblas_dgemm with CBLAS row-major semantics.
void cblas_dgemm_gpu(CBLAS_ORDER order,
                     CBLAS_TRANSPOSE transA,
                     CBLAS_TRANSPOSE transB,
                     int M, int N, int K,
                     double alpha,
                     const double* A, int lda,
                     const double* B, int ldb,
                     double beta,
                     double* C, int ldc);

// cblas_dgemm with CBLAS row-major semantics.
void cblas_dgemv_gpu(CBLAS_ORDER order,
                     CBLAS_TRANSPOSE trans,
                     int M, int N, double alpha,
                     const double* A, int lda,
                     const double* B, int ldb,
                     double beta,
                     double* C, int ldc);
} // namespace lin

// route existing calls to our GPU wrapper
#define cblas_dgemm lin::cblas_dgemm_gpu

// route existing calls to our GPU wrapper
#define cblas_dgemv lin::cblas_dgemv_gpu

#endif // USE_CUBLAS || USE_HIPBLAS

