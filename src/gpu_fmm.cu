#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include "gpu_fmm.h"

struct GpuCtx {
    double *X, *Y, *q, *gap, *near;
    int *org;
    const double *h_X, *h_Y, *h_q, *h_gap;
    const int *h_org;
    int nx, outN;
    cudaStream_t s;
};

struct GpuCtxF {
    float *X, *Y, *q, *gap, *near;
    int *org;
    int nx, outN;
    cudaStream_t s;
};

bool gpuAvailable() {
    int n = 0; 
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

static void freeCtx(GpuCtx* c) {
    cudaFree(c->X); cudaFree(c->Y); cudaFree(c->q);
    cudaFree(c->gap); cudaFree(c->org); cudaFree(c->near);
    if (c->s) cudaStreamDestroy(c->s);
    delete c;
}

static void freeCtxF(GpuCtxF* c) {
    cudaFree(c->X); cudaFree(c->Y); cudaFree(c->q);
    cudaFree(c->gap); cudaFree(c->org); cudaFree(c->near);
    if (c->s) cudaStreamDestroy(c->s);
    delete c;
}

__global__ void nearOrdK(int fun, int xL, int xi, int yL, int nj, bool isSelf, const double* X, const int* org, const double* gap, const double* q, double* near) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= xi) return;
    double px = X[xL+i], s = 0;
    for (int j = 0; j < nj; ++j) {
        double den = (px - X[org[yL+j]]) - gap[yL+j];
        if (fun == 3) {
            double lg = log(fabs(den));
            if (isSelf && isinf(lg)) lg = 0;
            s += lg * q[yL+j];
        } else if (den != 0.0)
            s += (fun == 1) ? q[yL+j]/den : q[yL+j]/(den*den);
    }
    near[xL+i] += s;
}

__global__ void nearXK(int fun, bool split, int xL, int xi, int yL, int nj, bool isSelf, const double* Y, const int* org, const double* gap, const double* q, double* near, int nx) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= xi) return;
    double yi = Y[org[xL+i]], ti = gap[xL+i], l = 0, u = 0;
    for (int j = 0; j < nj; ++j) {
        double den = (yi - Y[yL+j]) + ti, v;
        if (fun == 1)      v = q[yL+j]/den;
        else if (fun == 2) v = q[yL+j]/(den*den);
        else {
            double lg = log(fabs(den));
            if (isSelf && isinf(lg)) lg = 0;
            v = lg * q[yL+j];
        }
        if (split && den < 0) u += v; else l += v;
    }
    near[xL+i] += l;
    if (split) near[nx+xL+i] += u;
}

__global__ void nearOrdK_tiled(int fun, int xL, int xi, int yL, int nj, bool isSelf, const double* X, const int* org, const double* gap, const double* q, double* near) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    double px = (i < xi) ? X[xL+i] : 0.0;
    double s = 0.0;
    
    __shared__ double sq[64];
    __shared__ double sgap[64];
    __shared__ double sx[64]; 
    
    for (int t = 0; t < nj; t += 64) {
        int j = t + threadIdx.x;
        
        if (j < nj) {
            int idx = yL + j;
            sq[threadIdx.x] = q[idx];
            sgap[threadIdx.x] = gap[idx];
            sx[threadIdx.x] = X[org[idx]];
        }
        __syncthreads();
        
        if (i < xi) {
            int tile_limit = (t + 64 < nj) ? 64 : (nj - t);
            
            if (fun == 1) {
                for (int k = 0; k < tile_limit; ++k) {
                    double den = (px - sx[k]) - sgap[k];
                    if (den != 0.0) s += sq[k] / den;
                }
            } else if (fun == 2) {
                for (int k = 0; k < tile_limit; ++k) {
                    double den = (px - sx[k]) - sgap[k];
                    if (den != 0.0) s += sq[k] / (den * den);
                }
            } else if (fun == 3) {
                for (int k = 0; k < tile_limit; ++k) {
                    double den = (px - sx[k]) - sgap[k];
                    double lg = log(fabs(den));
                    if (isSelf && isinf(lg)) lg = 0.0;
                    s += lg * sq[k];
                }
            }
        }
        __syncthreads();
    }
    
    if (i < xi) near[xL+i] += s;
}

__global__ void nearXK_tiled(int fun, bool split, int xL, int xi, int yL, int nj, bool isSelf, const double* Y, const int* org, const double* gap, const double* q, double* near, int nx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    double yi = 0.0, ti = 0.0;
    if (i < xi) {
        yi = Y[org[xL+i]];
        ti = gap[xL+i];
    }

    double l = 0.0, u = 0.0;
    
    __shared__ double sy[64];
    __shared__ double sq[64];
    
    for (int t = 0; t < nj; t += 64) {
        int j = t + threadIdx.x;
        
        if (j < nj) {
            int idx = yL + j;
            sy[threadIdx.x] = Y[idx];
            sq[threadIdx.x] = q[idx];
        }
        __syncthreads();
        
        if (i < xi) {
            int tile_limit = (t + 64 < nj) ? 64 : (nj - t);
            
            if (split) {
                if (fun == 1) {
                    for (int k = 0; k < tile_limit; ++k) {
                        double den = (yi - sy[k]) + ti;
                        double v = sq[k] / den;
                        if (den < 0.0) u += v; else l += v;
                    }
                } else if (fun == 2) {
                    for (int k = 0; k < tile_limit; ++k) {
                        double den = (yi - sy[k]) + ti;
                        double v = sq[k] / (den * den);
                        if (den < 0.0) u += v; else l += v;
                    }
                } else if (fun == 3) {
                    for (int k = 0; k < tile_limit; ++k) {
                        double den = (yi - sy[k]) + ti;
                        double lg = log(fabs(den));
                        if (isSelf && isinf(lg)) lg = 0.0;
                        double v = lg * sq[k];
                        if (den < 0.0) u += v; else l += v;
                    }
                }
            } else { // !split
                if (fun == 1) {
                    for (int k = 0; k < tile_limit; ++k) {
                        double den = (yi - sy[k]) + ti;
                        l += sq[k] / den;
                    }
                } else if (fun == 2) {
                    for (int k = 0; k < tile_limit; ++k) {
                        double den = (yi - sy[k]) + ti;
                        l += sq[k] / (den * den);
                    }
                } else if (fun == 3) {
                    for (int k = 0; k < tile_limit; ++k) {
                        double den = (yi - sy[k]) + ti;
                        double lg = log(fabs(den));
                        if (isSelf && isinf(lg)) lg = 0.0;
                        l += lg * sq[k];
                    }
                }
            }
        }
        __syncthreads(); 
    }
    
    if (i < xi) {
        near[xL+i] += l;
        if (split) near[nx+xL+i] += u;
    }
}

__global__ void nearOrdK_tiled_f(int fun, int xL, int xi, int yL, int nj, bool isSelf, const float* X, const int* org, const float* gap, const float* q, float* near) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float px = (i < xi) ? X[xL+i] : 0.0f;
    float s = 0.0f;
    __shared__ float sq[64], sgap[64], sx[64];
    for (int t = 0; t < nj; t += 64) {
        int j = t + threadIdx.x;
        if (j < nj) {
            int idx = yL + j;
            sq[threadIdx.x] = q[idx];
            sgap[threadIdx.x] = gap[idx];
            sx[threadIdx.x] = X[org[idx]];
        }
        __syncthreads();
        if (i < xi) {
            int limit = (t + 64 < nj) ? 64 : (nj - t);
            for (int k = 0; k < limit; ++k) {
                float den = (px - sx[k]) - sgap[k];
                if (fun == 1) {
                    if (den != 0.0f) s += sq[k] / den;
                } else if (fun == 2) {
                    if (den != 0.0f) s += sq[k] / (den * den);
                } else {
                    float lg = logf(fabsf(den));
                    if (isSelf && isinf(lg)) lg = 0.0f;
                    s += lg * sq[k];
                }
            }
        }
        __syncthreads();
    }
    if (i < xi) near[xL+i] += s;
}

__global__ void nearXK_tiled_f(int fun, bool split, int xL, int xi, int yL, int nj, bool isSelf, const float* Y, const int* org, const float* gap, const float* q, float* near, int nx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float yi = 0.0f, ti = 0.0f;
    if (i < xi) {
        yi = Y[org[xL+i]];
        ti = gap[xL+i];
    }
    float l = 0.0f, u = 0.0f;
    __shared__ float sy[64], sq[64];
    for (int t = 0; t < nj; t += 64) {
        int j = t + threadIdx.x;
        if (j < nj) {
            int idx = yL + j;
            sy[threadIdx.x] = Y[idx];
            sq[threadIdx.x] = q[idx];
        }
        __syncthreads();
        if (i < xi) {
            int limit = (t + 64 < nj) ? 64 : (nj - t);
            for (int k = 0; k < limit; ++k) {
                float den = (yi - sy[k]) + ti;
                float v;
                if (fun == 1) v = sq[k] / den;
                else if (fun == 2) v = sq[k] / (den * den);
                else {
                    float lg = logf(fabsf(den));
                    if (isSelf && isinf(lg)) lg = 0.0f;
                    v = lg * sq[k];
                }
                if (split && den < 0.0f) u += v; else l += v;
            }
        }
        __syncthreads();
    }
    if (i < xi) {
        near[xL+i] += l;
        if (split) near[nx+xL+i] += u;
    }
}

GpuCtx* gpuInit(const double* X, int nx, const double* Y, int ny, const double* q, const int* org, const double* gap, int orgN, int outN) {
    GpuCtx* c = new GpuCtx();
    c->X = c->Y = c->q = c->gap = c->near = NULL; c->org = NULL; c->s = 0;
    c->nx = nx; c->outN = outN;
    
    bool ok = cudaStreamCreate(&c->s) == cudaSuccess
        && cudaMalloc(&c->X, nx*8) == cudaSuccess
        && cudaMalloc(&c->Y, ny*8) == cudaSuccess
        && cudaMalloc(&c->q, ny*8) == cudaSuccess
        && cudaMalloc(&c->gap, orgN*8) == cudaSuccess
        && cudaMalloc(&c->org, orgN*4) == cudaSuccess
        && cudaMalloc(&c->near, outN*8) == cudaSuccess;
    if (!ok) { freeCtx(c); return NULL; }
    
    // Store host pointers for cleanup
    c->h_X = X; c->h_Y = Y; c->h_q = q; c->h_gap = gap; c->h_org = org;

    // Pin the standard C++ arrays in place
    cudaHostRegister((void*)X, nx * sizeof(double), cudaHostRegisterDefault);
    cudaHostRegister((void*)Y, ny * sizeof(double), cudaHostRegisterDefault);
    cudaHostRegister((void*)q, ny * sizeof(double), cudaHostRegisterDefault);
    cudaHostRegister((void*)gap, orgN * sizeof(double), cudaHostRegisterDefault);
    cudaHostRegister((void*)org, orgN * sizeof(int), cudaHostRegisterDefault);

    cudaMemcpyAsync(c->X, X, nx*sizeof(double), cudaMemcpyHostToDevice, c->s);
    cudaMemcpyAsync(c->Y, Y, ny*sizeof(double), cudaMemcpyHostToDevice, c->s);
    cudaMemcpyAsync(c->q, q, ny*sizeof(double), cudaMemcpyHostToDevice, c->s);
    cudaMemcpyAsync(c->gap, gap, orgN*sizeof(double), cudaMemcpyHostToDevice, c->s);
    cudaMemcpyAsync(c->org, org, orgN*sizeof(int), cudaMemcpyHostToDevice, c->s);
    cudaMemsetAsync(c->near, 0, outN*sizeof(double), c->s);
    cudaStreamSynchronize(c->s);   // host inputs must stay valid until here
    return c;
}

void nearOrd_gpu(GpuCtx* c, int fun, int xL, int xi, int yL, int nj, bool isSelf) {
    nearOrdK_tiled<<<(xi+63)/64, 64, 0, c->s>>>(fun, xL, xi, yL, nj, isSelf,c->X, c->org, c->gap, c->q, c->near);
}

void nearX_gpu(GpuCtx* c, int fun, bool split, int xL, int xi, int yL, int nj, bool isSelf) {
    nearXK_tiled<<<(xi+63)/64, 64, 0, c->s>>>(fun, split, xL, xi, yL, nj, isSelf, c->Y, c->org, c->gap, c->q, c->near, c->nx);
}

void gpuFinish(GpuCtx* c, double* result) {
    if (c->h_X) cudaHostUnregister((void*)c->h_X);
    if (c->h_Y) cudaHostUnregister((void*)c->h_Y);
    if (c->h_q) cudaHostUnregister((void*)c->h_q);
    if (c->h_gap) cudaHostUnregister((void*)c->h_gap);
    if (c->h_org) cudaHostUnregister((void*)c->h_org);
    double* h = NULL;
    cudaMallocHost((void**)&h, c->outN * sizeof(double));
    cudaMemcpyAsync(h, c->near, c->outN*8, cudaMemcpyDeviceToHost, c->s);
    cudaStreamSynchronize(c->s);
    for (int i = 0; i < c->outN; ++i) result[i] += h[i];
    cudaFreeHost(h);
    freeCtx(c);
}

GpuCtxF* gpuInitF(const float* X, int nx, const float* Y, int ny, const float* q, const int* org, const float* gap, int orgN, int outN) {
    GpuCtxF* c = new GpuCtxF();
    c->X = c->Y = c->q = c->gap = c->near = NULL; c->org = NULL; c->s = 0;
    c->nx = nx; c->outN = outN;
    bool ok = cudaStreamCreate(&c->s) == cudaSuccess
        && cudaMalloc(&c->X, nx*sizeof(float)) == cudaSuccess
        && cudaMalloc(&c->Y, ny*sizeof(float)) == cudaSuccess
        && cudaMalloc(&c->q, ny*sizeof(float)) == cudaSuccess
        && cudaMalloc(&c->gap, orgN*sizeof(float)) == cudaSuccess
        && cudaMalloc(&c->org, orgN*sizeof(int)) == cudaSuccess
        && cudaMalloc(&c->near, outN*sizeof(float)) == cudaSuccess;
    if (!ok) { freeCtxF(c); return NULL; }
    cudaMemcpyAsync(c->X, X, nx*sizeof(float), cudaMemcpyHostToDevice, c->s);
    cudaMemcpyAsync(c->Y, Y, ny*sizeof(float), cudaMemcpyHostToDevice, c->s);
    cudaMemcpyAsync(c->q, q, ny*sizeof(float), cudaMemcpyHostToDevice, c->s);
    cudaMemcpyAsync(c->gap, gap, orgN*sizeof(float), cudaMemcpyHostToDevice, c->s);
    cudaMemcpyAsync(c->org, org, orgN*sizeof(int), cudaMemcpyHostToDevice, c->s);
    cudaMemsetAsync(c->near, 0, outN*sizeof(float), c->s);
    cudaStreamSynchronize(c->s);
    return c;
}

void nearOrd_gpu_f(GpuCtxF* c, int fun, int xL, int xi, int yL, int nj, bool isSelf) {
    nearOrdK_tiled_f<<<(xi+63)/64, 64, 0, c->s>>>(fun, xL, xi, yL, nj, isSelf, c->X, c->org, c->gap, c->q, c->near);
}

void nearX_gpu_f(GpuCtxF* c, int fun, bool split, int xL, int xi, int yL, int nj, bool isSelf) {
    nearXK_tiled_f<<<(xi+63)/64, 64, 0, c->s>>>(fun, split, xL, xi, yL, nj, isSelf, c->Y, c->org, c->gap, c->q, c->near, c->nx);
}

void gpuFinishF(GpuCtxF* c, double* result) {
    std::vector<float> h(c->outN);
    cudaMemcpyAsync(h.data(), c->near, c->outN*sizeof(float), cudaMemcpyDeviceToHost, c->s);
    cudaStreamSynchronize(c->s);
    for (int i = 0; i < c->outN; ++i) result[i] += static_cast<double>(h[i]);
    freeCtxF(c);
}