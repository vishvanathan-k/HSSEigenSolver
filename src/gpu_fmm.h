#pragma once
struct GpuCtx;   // opaque
struct GpuCtxF;  // opaque FP32 context

bool gpuAvailable();

// returns NULL on failure (caller falls back to CPU)
GpuCtx* gpuInit(const double* X, int nx, const double* Y, int ny, const double* q,
                const int* org, const double* gap, int orgN, int outN);

void nearOrd_gpu(GpuCtx* c, int fun, int xL, int xi, int yL, int nj, bool isSelf);
void nearX_gpu(GpuCtx* c, int fun, bool split, int xL, int xi, int yL, int nj, bool isSelf);

void gpuFinish(GpuCtx* c, double* result);   // adds near-field into result, frees ctx

GpuCtxF* gpuInitF(const float* X, int nx, const float* Y, int ny, const float* q,
                 const int* org, const float* gap, int orgN, int outN);
void nearOrd_gpu_f(GpuCtxF* c, int fun, int xL, int xi, int yL, int nj, bool isSelf);
void nearX_gpu_f(GpuCtxF* c, int fun, bool split, int xL, int xi, int yL, int nj, bool isSelf);
void gpuFinishF(GpuCtxF* c, double* result);