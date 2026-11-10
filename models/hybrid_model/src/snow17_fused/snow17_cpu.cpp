// CPU wrappers: OpenMP over samples (see snow17_core.h).
#include "snow17_core.h"

#define DEFINE_API(SUFFIX, R)                                                                \
    extern "C" int snow17_forward_cpu_##SUFFIX(                                              \
        const R* x, const R* lat, const R* elev, double dt, int flags, int B, int T,         \
        R* swe, R* outflow, R* states) {                                                     \
        _Pragma("omp parallel for schedule(static) if (B >= 8)")                             \
        for (int b = 0; b < B; ++b)                                                          \
            s17_forward_sample<R>(x + (long)b * T * S17_NX, lat[b], elev[b], dt, flags,   \
                                  T, swe + (long)b * T, outflow + (long)b * T,               \
                                  states + (long)b * T * S17_NS);                            \
        return 0;                                                                            \
    }                                                                                        \
    extern "C" int snow17_backward_cpu_##SUFFIX(                                             \
        const R* x, const R* states, const R* lat, const R* elev, double dt, int flags,      \
        int B, int T, const R* g_swe, const R* g_out, const R* g_states, R* gx,              \
        R* g_elev) {                                                                         \
        _Pragma("omp parallel for schedule(static) if (B >= 8)")                             \
        for (int b = 0; b < B; ++b)                                                          \
            g_elev[b] = s17_backward_sample<R>(                                              \
                x + (long)b * T * S17_NX, states + (long)b * T * S17_NS, lat[b], elev[b],    \
                dt, flags, T, g_swe ? g_swe + (long)b * T : (const R*)0,                  \
                g_out ? g_out + (long)b * T : (const R*)0,                                   \
                g_states ? g_states + (long)b * T * S17_NS : (const R*)0,                    \
                gx + (long)b * T * S17_NX);                                                  \
        return 0;                                                                            \
    }

DEFINE_API(f64, double)
DEFINE_API(f32, float)
