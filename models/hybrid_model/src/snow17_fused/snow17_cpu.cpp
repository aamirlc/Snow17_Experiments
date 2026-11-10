// CPU wrappers: OpenMP over samples (see snow17_core.h).
#include "snow17_core.h"

#define DEFINE_API(SUFFIX, R)                                                                \
    extern "C" int snow17_forward_cpu_##SUFFIX(                                              \
        const R* x, const R* lat, const R* p_atm, double dt, int flags, int B, int T, R* d,  \
        R* swe, R* outflow, R* states) {                                                     \
        _Pragma("omp parallel for schedule(static) if (B >= 8)")                             \
        for (int b = 0; b < B; ++b) {                                                        \
            const long o = (long)b * T;                                                      \
            for (int t = 0; t < T; ++t)                                                      \
                s17_pre_forward<R>(x + (o + t) * S17_NX, lat[b], p_atm[b], dt, flags,        \
                                   d + (o + t) * S17_ND);                                    \
            s17_rec_forward_sample<R>(d + o * S17_ND, dt, flags, T, swe + o, outflow + o,    \
                                      states + o * S17_NS);                                  \
        }                                                                                    \
        return 0;                                                                            \
    }                                                                                        \
    extern "C" int snow17_backward_cpu_##SUFFIX(                                             \
        const R* x, const R* lat, const R* p_atm, double dt, int flags, int B, int T,        \
        const R* d, const R* states, const R* g_swe, const R* g_out, const R* g_states,      \
        R* gd, R* gx, R* gp) {                                                               \
        _Pragma("omp parallel for schedule(static) if (B >= 8)")                             \
        for (int b = 0; b < B; ++b) {                                                        \
            const long o = (long)b * T;                                                      \
            s17_rec_backward_sample<R>(                                                      \
                d + o * S17_ND, states + o * S17_NS, dt, flags, T,                           \
                g_swe ? g_swe + o : (const R*)0, g_out ? g_out + o : (const R*)0,            \
                g_states ? g_states + o * S17_NS : (const R*)0, gd + o * S17_ND);            \
            for (int t = 0; t < T; ++t)                                                      \
                gp[o + t] = s17_pre_backward<R>(x + (o + t) * S17_NX, lat[b], p_atm[b], dt,  \
                                                flags, gd + (o + t) * S17_ND,                \
                                                gx + (o + t) * S17_NX);                      \
        }                                                                                    \
        return 0;                                                                            \
    }

DEFINE_API(f64, double)
DEFINE_API(f32, float)
