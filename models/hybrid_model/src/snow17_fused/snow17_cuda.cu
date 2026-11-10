// CUDA wrappers: one thread per sample runs the whole time loop (see snow17_core.h).
#include <cuda_runtime.h>
#include "snow17_core.h"

template <typename R>
__global__ void k_forward(const R* x, const R* lat, const R* elev, double dt, int flags, int B,
                          int T, R* swe, R* outflow, R* states) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    s17_forward_sample<R>(x + (long)b * T * S17_NX, lat[b], elev[b], dt, flags, T,
                          swe + (long)b * T, outflow + (long)b * T,
                          states + (long)b * T * S17_NS);
}

template <typename R>
__global__ void k_backward(const R* x, const R* states, const R* lat, const R* elev, double dt,
                           int flags, int B, int T, const R* g_swe, const R* g_out,
                           const R* g_states, R* gx, R* g_elev) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    g_elev[b] = s17_backward_sample<R>(
        x + (long)b * T * S17_NX, states + (long)b * T * S17_NS, lat[b], elev[b], dt, flags, T,
        g_swe ? g_swe + (long)b * T : (const R*)0, g_out ? g_out + (long)b * T : (const R*)0,
        g_states ? g_states + (long)b * T * S17_NS : (const R*)0,
        gx + (long)b * T * S17_NX);
}

static const int BLOCK = 64;

#define DEFINE_API(SUFFIX, R)                                                                \
    extern "C" int snow17_forward_cuda_##SUFFIX(                                             \
        int device, void* stream, const R* x, const R* lat, const R* elev, double dt,        \
        int flags, int B, int T, R* swe, R* outflow, R* states) {                            \
        cudaError_t e = cudaSetDevice(device);                                               \
        if (e != cudaSuccess) return (int)e;                                                 \
        k_forward<R><<<(B + BLOCK - 1) / BLOCK, BLOCK, 0, (cudaStream_t)stream>>>(           \
            x, lat, elev, dt, flags, B, T, swe, outflow, states);                         \
        return (int)cudaGetLastError();                                                      \
    }                                                                                        \
    extern "C" int snow17_backward_cuda_##SUFFIX(                                            \
        int device, void* stream, const R* x, const R* states, const R* lat, const R* elev,  \
        double dt, int flags, int B, int T, const R* g_swe, const R* g_out,                  \
        const R* g_states, R* gx, R* g_elev) {                                               \
        cudaError_t e = cudaSetDevice(device);                                               \
        if (e != cudaSuccess) return (int)e;                                                 \
        k_backward<R><<<(B + BLOCK - 1) / BLOCK, BLOCK, 0, (cudaStream_t)stream>>>(          \
            x, states, lat, elev, dt, flags, B, T, g_swe, g_out, g_states, gx, g_elev);   \
        return (int)cudaGetLastError();                                                      \
    }

DEFINE_API(f64, double)
DEFINE_API(f32, float)
