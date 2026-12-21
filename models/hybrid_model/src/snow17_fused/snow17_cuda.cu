// CUDA wrappers (see snow17_core.h): "pre" stage with one thread per (sample, step),
// recurrence with one thread per sample.
#include <cuda_runtime.h>
#include "snow17_core.h"

template <typename R>
__global__ void k_pre_forward(const R* x, const R* lat, const R* p_atm, double dt, int flags,
                              int B, int T, R* d) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)B * T) return;
    int b = (int)(i / T);
    s17_pre_forward<R>(x + i * S17_NX, lat[b], p_atm[b], dt, flags, d + i * S17_ND);
}

template <typename R>
__global__ void k_rec_forward(const R* d, double dt, int flags, int B, int T, R* swe,
                              R* outflow, R* states) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    s17_rec_forward_sample<R>(d + (long)b * T * S17_ND, dt, flags, T, swe + (long)b * T,
                              outflow + (long)b * T, states + (long)b * T * S17_NS);
}

template <typename R>
__global__ void k_rec_backward(const R* d, const R* states, double dt, int flags, int B, int T,
                               const R* g_swe, const R* g_out, const R* g_states, R* gd) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    s17_rec_backward_sample<R>(
        d + (long)b * T * S17_ND, states + (long)b * T * S17_NS, dt, flags, T,
        g_swe ? g_swe + (long)b * T : (const R*)0, g_out ? g_out + (long)b * T : (const R*)0,
        g_states ? g_states + (long)b * T * S17_NS : (const R*)0, gd + (long)b * T * S17_ND);
}

template <typename R>
__global__ void k_pre_backward(const R* x, const R* lat, const R* p_atm, double dt, int flags,
                               int B, int T, const R* gd, R* gx, R* gp) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)B * T) return;
    int b = (int)(i / T);
    gp[i] = s17_pre_backward<R>(x + i * S17_NX, lat[b], p_atm[b], dt, flags, gd + i * S17_ND,
                                gx + i * S17_NX);
}

static const int BLOCK_REC = 32;
static const int BLOCK_PRE = 128;

#define DEFINE_API(SUFFIX, R)                                                                \
    extern "C" int snow17_forward_cuda_##SUFFIX(                                             \
        int device, void* stream, const R* x, const R* lat, const R* p_atm, double dt,       \
        int flags, int B, int T, R* d, R* swe, R* outflow, R* states) {                      \
        cudaError_t e = cudaSetDevice(device);                                               \
        if (e != cudaSuccess) return (int)e;                                                 \
        cudaStream_t s = (cudaStream_t)stream;                                               \
        long n = (long)B * T;                                                                \
        k_pre_forward<R><<<(unsigned)((n + BLOCK_PRE - 1) / BLOCK_PRE), BLOCK_PRE, 0, s>>>(  \
            x, lat, p_atm, dt, flags, B, T, d);                                              \
        k_rec_forward<R><<<(B + BLOCK_REC - 1) / BLOCK_REC, BLOCK_REC, 0, s>>>(              \
            d, dt, flags, B, T, swe, outflow, states);                                       \
        return (int)cudaGetLastError();                                                      \
    }                                                                                        \
    extern "C" int snow17_backward_cuda_##SUFFIX(                                            \
        int device, void* stream, const R* x, const R* lat, const R* p_atm, double dt,       \
        int flags, int B, int T, const R* d, const R* states, const R* g_swe,                \
        const R* g_out, const R* g_states, R* gd, R* gx, R* gp) {                            \
        cudaError_t e = cudaSetDevice(device);                                               \
        if (e != cudaSuccess) return (int)e;                                                 \
        cudaStream_t s = (cudaStream_t)stream;                                               \
        long n = (long)B * T;                                                                \
        k_rec_backward<R><<<(B + BLOCK_REC - 1) / BLOCK_REC, BLOCK_REC, 0, s>>>(             \
            d, states, dt, flags, B, T, g_swe, g_out, g_states, gd);                         \
        k_pre_backward<R><<<(unsigned)((n + BLOCK_PRE - 1) / BLOCK_PRE), BLOCK_PRE, 0, s>>>( \
            x, lat, p_atm, dt, flags, B, T, gd, gx, gp);                                     \
        return (int)cudaGetLastError();                                                      \
    }

DEFINE_API(f64, double)
DEFINE_API(f32, float)
