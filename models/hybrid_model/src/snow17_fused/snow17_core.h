// Fused SNOW-17 time loop: forward recurrence and hand-written reverse-mode adjoint.
//
// This is a line-by-line transcription of SNOW17Diff.forward (../diff_snow17.py, the
// PyTorch reference). The arithmetic is written in the same order as the reference so
// that results agree to rounding error, and the adjoint follows PyTorch's sub-gradient
// conventions at the kinks:
//   clamp(x, min=a) / clamp(x, max=a) : gradient 1 at x == a (mask x >= a / x <= a)
//   clamp(x, a, b)                    : gradient 1 on the closed interval [a, b]
//   minimum(a, b)                     : gradient split 0.5 / 0.5 when a == b
//   where(c, a, b)                    : gradient to the selected branch only
// Compiled for CUDA (snow17_cuda.cu, one thread per sample) and for the CPU
// (snow17_cpu.cpp, OpenMP over samples). Do not compile with FMA contraction or
// fast-math: branch decisions (melt >= w_i, deficit == 0, ...) must match the reference.
#ifndef SNOW17_CORE_H
#define SNOW17_CORE_H

#include <math.h>

#ifdef __CUDACC__
#define S17_FN __host__ __device__ inline
#else
#define S17_FN inline
#endif

// channels of the packed per-step input x[b, t, :]
enum {
    X_TIME = 0, X_PREC, X_TAIR, X_SCF, X_UADJ, X_MBASE, X_MFMAX, X_MFMIN, X_TIPM, X_NMF,
    X_PLWHC, X_PXTEMP1, X_PXTEMP2, S17_NX
};
// state vector
enum { S_ATI = 0, S_WQ, S_WI, S_DEF, S17_NS };
// flags
enum { S17_RIPE_STANDALONE = 1, S17_RAIN_SNOW_LINEAR = 2 };

template <typename R>
struct S17Step {
    // inputs
    R jday, precip, ta, scf, uadj, mbase, mfmax, mfmin, tipm, nmf, plwhc, px1, px2;
    R ati, wq, wi, def;  // pre-step state
    // intermediates
    R tipm_dt, sv, av, mf, fs, fr, slope, avg, pn, wi1, rain, tsn, train, ati1, ati2;
    R q, esat, arg1, arg2, inner3, arg3, m_ros, m_nr, melt0, wi2, melt, qw, wqx;
    R d1, d2, d3, ex_new, wq_new, wi_new, def_new;
    bool av_is_north, c1, is_ros, c2, mo, ripe, nyr, refreeze, has;
    // outputs
    R excess, swe, ati_o, wq_o, wi_o, def_o;
};

template <typename R>
S17_FN R s17_p_atm(R elev) {
    // 33.86 * (29.9 - (0.335 * elevation / 100) + (0.00022 * ((elevation / 100) ** 2.4)))
    return (R)33.86 * (((R)29.9 - (((R)0.335 * elev) / (R)100)) +
                       ((R)0.00022 * (R)pow(elev / (R)100, (R)2.4)));
}

template <typename R>
S17_FN R s17_dp_atm_delev(R elev) {
    return (R)33.86 * (-(R)0.335 / (R)100 +
                       (R)0.00022 * (R)2.4 * (R)pow(elev / (R)100, (R)1.4) / (R)100);
}

template <typename R>
S17_FN void s17_forward_step(const R* x, const R* state, R lat, R p_atm, double dt, int flags,
                             S17Step<R>& s) {
    const R zero = (R)0, one = (R)1;
    const R dt6 = (R)(dt / 6.0);
    s.jday = x[X_TIME]; s.precip = x[X_PREC]; s.ta = x[X_TAIR]; s.scf = x[X_SCF];
    s.uadj = x[X_UADJ]; s.mbase = x[X_MBASE]; s.mfmax = x[X_MFMAX]; s.mfmin = x[X_MFMIN];
    s.tipm = x[X_TIPM]; s.nmf = x[X_NMF]; s.plwhc = x[X_PLWHC]; s.px1 = x[X_PXTEMP1];
    s.px2 = x[X_PXTEMP2];
    s.ati = state[S_ATI]; s.wq = state[S_WQ]; s.wi = state[S_WI]; s.def = state[S_DEF];

    s.tipm_dt = one - (R)pow(one - s.tipm, dt6);

    // ---- melt_function ----
    const R jday = s.jday;
    const R n_mar21 = jday - (R)80;
    s.sv = ((R)0.5 * (R)sin(((n_mar21 * (R)2) * (R)M_PI) / (R)365)) + (R)0.5;
    R av_north;
    if (jday <= (R)77 || jday >= (R)267) {
        av_north = zero;
    } else if (jday >= (R)117 && jday <= (R)227) {
        av_north = one;
    } else if (jday <= (R)116) {
        R v = (jday - (R)78) / (R)38;
        av_north = v < zero ? zero : (v > one ? one : v);
    } else {
        R v = (jday - (R)228) / (R)38;
        av_north = one - (v < zero ? zero : (v > one ? one : v));
    }
    s.av_is_north = !(lat < (R)54);
    s.av = s.av_is_north ? av_north : one;
    s.mf = dt6 * (((s.sv * s.av) * (s.mfmax - s.mfmin)) + s.mfmin);

    // ---- rain / snow partition ----
    if (flags & S17_RAIN_SNOW_LINEAR) {
        R v = (s.px2 - s.ta) / (s.px2 - s.px1);
        s.fs = v < zero ? zero : (v > one ? one : v);
        s.slope = zero; s.avg = zero;
    } else {
        s.slope = (R)10 / ((s.px2 - s.px1) + (R)10e-3);
        s.avg = (R)0.5 * (s.px1 + s.px2);
        R u = (-s.slope) * (s.ta - s.avg);
        s.fs = one / (one + (R)exp(-u));
    }
    s.fr = one - s.fs;

    // ---- accumulation ----
    s.pn = (s.precip * s.fs) * s.scf;
    s.wi1 = s.wi + s.pn;
    s.rain = s.precip * s.fr;
    s.tsn = s.ta > zero ? zero : s.ta;
    const R dhs = (-(s.tsn * s.pn)) / (R)160;
    s.train = s.ta < zero ? zero : s.ta;

    // ---- antecedent temperature index ----
    s.c1 = s.pn > (R)(1.5 * dt);
    s.ati1 = s.c1 ? s.tsn : s.ati + s.tipm_dt * (s.ta - s.ati);
    s.ati2 = s.ati1 > zero ? zero : s.ati1;

    // ---- heat exchange when no surface melt ----
    s.q = s.mf / s.mfmax;
    const R dht = ((s.nmf * dt6) * s.q) * (s.ati2 - s.tsn);

    // ---- rain-on-snow melt ----
    s.esat = (R)(2.7489 * 1e8) * (R)exp((R)-4278.63 / (s.ta + (R)242.792));
    const R stefan_dt = (R)((6.12 * 1e-10) * dt);
    s.arg1 = stefan_dt * ((R)pow(s.ta + (R)273, (R)4) - (R)5554571841.0);
    s.arg2 = ((R)0.0125 * s.rain) * s.train;
    s.inner3 = (((R)0.9 * s.esat) - (R)6.11) + (((R)0.00057 * p_atm) * s.ta);
    s.arg3 = (((R)8.5 * s.uadj) * dt6) * s.inner3;
    s.is_ros = s.rain > (R)(0.25 * dt);
    const R r1 = s.arg1 < zero ? zero : s.arg1;
    const R r2 = s.arg2 < zero ? zero : s.arg2;
    const R r3 = s.arg3 < zero ? zero : s.arg3;
    s.m_ros = s.is_ros ? (r1 + r2) + r3 : zero;

    // ---- non-rain melt ----
    s.c2 = (!s.is_ros) && (s.ta > s.mbase);
    s.m_nr = s.c2 ? (s.mf * (s.ta - s.mbase)) + (((R)0.0125 * s.rain) * s.train) : zero;

    // ---- melt, limited by the ice available ----
    const R msum = s.m_ros + s.m_nr;
    s.melt0 = msum < zero ? zero : msum;
    s.mo = s.melt0 >= s.wi1;
    s.wi2 = s.mo ? zero : s.wi1 - s.melt0;
    s.melt = s.mo ? s.wi1 + s.wq : s.melt0;

    s.qw = s.melt + s.rain;
    s.wqx = s.plwhc * s.wi2;
    s.d1 = (s.def + dhs) + dht;
    s.d2 = s.d1 < zero ? zero : s.d1;
    const R lim = (R)0.33 * s.wi2;
    s.d3 = s.d2 < lim ? s.d2 : lim;

    // ---- ripeness ----
    const R capacity = (s.d3 * (one + s.plwhc)) + s.wqx;
    const R water = (flags & S17_RIPE_STANDALONE) ? s.qw : s.qw + s.wq;
    s.ripe = water > capacity;
    s.nyr = (!s.ripe) && (s.qw >= s.d3);
    s.refreeze = s.ripe || s.nyr;

    s.ex_new = s.ripe ? ((s.qw + s.wq) - s.wqx) - (s.d3 * (one + s.plwhc)) : zero;
    s.wq_new = s.ripe ? s.wqx : (s.nyr ? (s.wq + s.qw) - s.d3 : s.wq);
    s.wi_new = s.refreeze ? s.wi2 + s.d3 : s.wi2 + s.qw;
    s.def_new = s.refreeze ? zero : s.d3 - s.qw;

    // ---- no ice left: states reset ----
    s.has = s.wi2 > zero;
    s.excess = s.has ? s.ex_new : s.qw;
    s.wq_o = s.has ? s.wq_new : zero;
    s.wi_o = s.has ? s.wi_new : zero;
    s.def_o = s.has ? s.def_new : zero;
    s.swe = s.has ? s.wi_o + s.wq_o : zero;
    s.ati_o = (s.def_o == zero) ? zero : s.ati2;
}

// Reverse-mode adjoint of one step.
//   g_swe, g_out : dL/d(swe_t), dL/d(outflow_t)
//   a[4]         : in: dL/d(post-step state); out: dL/d(pre-step state)
//   gx[13]       : out: dL/d(x_t)  (overwritten)
//   g_patm       : accumulated dL/d(p_atm)
template <typename R>
S17_FN void s17_backward_step(const S17Step<R>& s, R p_atm, double dt, int flags,
                              R g_swe, R g_out, R* a, R* gx, R& g_patm) {
    const R zero = (R)0, one = (R)1, half = (R)0.5;
    const R dt6 = (R)(dt / 6.0);

    // ati_o = (def_o == 0) ? 0 : ati2
    R b_ati2 = (s.def_o == zero) ? zero : a[S_ATI];
    // swe / state selection on `has`
    const R b_wip = a[S_WI] + (s.has ? g_swe : zero);
    const R b_wqp = a[S_WQ] + (s.has ? g_swe : zero);
    const R b_exnew = s.has ? g_out : zero;
    R b_qw = s.has ? zero : g_out;
    const R b_wqnew = s.has ? b_wqp : zero;
    const R b_winew = s.has ? b_wip : zero;
    const R b_defnew = s.has ? a[S_DEF] : zero;

    R b_d3 = zero, b_wi2 = zero, b_wq = zero, b_wqx = zero, b_plwhc = zero;
    // def_new = refreeze ? 0 : d3 - qw
    if (!s.refreeze) { b_d3 += b_defnew; b_qw -= b_defnew; }
    // wi_new = refreeze ? wi2 + d3 : wi2 + qw
    b_wi2 += b_winew;
    if (s.refreeze) b_d3 += b_winew; else b_qw += b_winew;
    // wq_new = ripe ? wqx : (nyr ? wq + qw - d3 : wq)
    if (s.ripe) {
        b_wqx += b_wqnew;
    } else if (s.nyr) {
        b_wq += b_wqnew; b_qw += b_wqnew; b_d3 -= b_wqnew;
    } else {
        b_wq += b_wqnew;
    }
    // ex_new = ripe ? qw + wq - wqx - d3 * (1 + plwhc) : 0
    if (s.ripe) {
        b_qw += b_exnew; b_wq += b_exnew; b_wqx -= b_exnew;
        b_d3 -= b_exnew * (one + s.plwhc);
        b_plwhc -= b_exnew * s.d3;
    }
    // d3 = minimum(d2, 0.33 * wi2)
    const R lim = (R)0.33 * s.wi2;
    R b_d2;
    if (s.d2 < lim) {
        b_d2 = b_d3;
    } else if (s.d2 > lim) {
        b_d2 = zero; b_wi2 += (R)0.33 * b_d3;
    } else {
        b_d2 = half * b_d3; b_wi2 += (R)0.33 * (half * b_d3);
    }
    // d2 = clamp(d1, min=0);  d1 = def + dhs + dht
    const R b_d1 = (s.d1 >= zero) ? b_d2 : zero;
    const R b_def = b_d1, b_dhs = b_d1, b_dht = b_d1;
    // wqx = plwhc * wi2
    b_plwhc += b_wqx * s.wi2;
    b_wi2 += b_wqx * s.plwhc;
    // qw = melt + rain
    const R b_melt = b_qw;
    R b_rain = b_qw;
    // melt = mo ? wi1 + wq : melt0 ;  wi2 = mo ? 0 : wi1 - melt0
    R b_wi1 = zero, b_melt0 = zero;
    if (s.mo) {
        b_wi1 += b_melt; b_wq += b_melt;
    } else {
        b_melt0 += b_melt; b_wi1 += b_wi2; b_melt0 -= b_wi2;
    }
    // melt0 = clamp(m_ros + m_nr, min=0)
    const R b_msum = ((s.m_ros + s.m_nr) >= zero) ? b_melt0 : zero;
    R b_mf = zero, b_ta = zero, b_mbase = zero, b_train = zero, b_uadj = zero, b_esat = zero;
    // m_nr = c2 ? mf * (ta - mbase) + 0.0125 * rain * train : 0
    if (s.c2) {
        b_mf += b_msum * (s.ta - s.mbase);
        b_ta += b_msum * s.mf;
        b_mbase -= b_msum * s.mf;
        b_rain += b_msum * ((R)0.0125 * s.train);
        b_train += b_msum * ((R)0.0125 * s.rain);
    }
    // m_ros = is_ros ? r1 + r2 + r3 : 0
    if (s.is_ros) {
        if (s.arg1 >= zero) {
            const R tk = s.ta + (R)273;
            b_ta += b_msum * ((R)((6.12 * 1e-10) * dt) * ((R)4 * (tk * tk * tk)));
        }
        if (s.arg2 >= zero) {
            b_rain += b_msum * ((R)0.0125 * s.train);
            b_train += b_msum * ((R)0.0125 * s.rain);
        }
        if (s.arg3 >= zero) {
            b_uadj += b_msum * (((R)8.5 * dt6) * s.inner3);
            const R b_inner = b_msum * (((R)8.5 * s.uadj) * dt6);
            b_esat += (R)0.9 * b_inner;
            g_patm += ((R)0.00057 * s.ta) * b_inner;
            b_ta += ((R)0.00057 * p_atm) * b_inner;
        }
    }
    // esat = 2.7489e8 * exp(-4278.63 / (ta + 242.792))
    {
        const R den = s.ta + (R)242.792;
        b_ta += b_esat * (s.esat * ((R)4278.63 / (den * den)));
    }
    // dht = nmf * (dt/6) * (mf / mfmax) * (ati2 - tsn)
    const R diff = s.ati2 - s.tsn;
    const R b_nmf = b_dht * ((dt6 * s.q) * diff);
    const R b_q = b_dht * ((s.nmf * dt6) * diff);
    b_mf += b_q / s.mfmax;
    R b_mfmax = -b_q * s.mf / (s.mfmax * s.mfmax);
    const R b_diff = b_dht * ((s.nmf * dt6) * s.q);
    b_ati2 += b_diff;
    R b_tsn = -b_diff;
    // ati2 = clamp(ati1, max=0)
    const R b_ati1 = (s.ati1 <= zero) ? b_ati2 : zero;
    // ati1 = c1 ? tsn : ati + tipm_dt * (ta - ati)
    R b_ati = zero, b_tipmdt = zero;
    if (s.c1) {
        b_tsn += b_ati1;
    } else {
        b_ati = b_ati1 * (one - s.tipm_dt);
        b_tipmdt = b_ati1 * (s.ta - s.ati);
        b_ta += b_ati1 * s.tipm_dt;
    }
    // train = clamp(ta, min=0)
    if (s.ta >= zero) b_ta += b_train;
    // dhs = -(tsn * pn) / 160
    b_tsn += -b_dhs * s.pn / (R)160;
    R b_pn = -b_dhs * s.tsn / (R)160;
    // tsn = clamp(ta, max=0)
    if (s.ta <= zero) b_ta += b_tsn;
    // rain = precip * fr ; fr = 1 - fs
    R b_precip = b_rain * s.fr;
    R b_fs = -(b_rain * s.precip);
    // wi1 = wi + pn
    const R b_wi = b_wi1;
    b_pn += b_wi1;
    // pn = precip * fs * scf
    b_precip += b_pn * (s.fs * s.scf);
    b_fs += b_pn * (s.precip * s.scf);
    const R b_scf = b_pn * (s.precip * s.fs);
    // snow fraction
    R b_px1 = zero, b_px2 = zero;
    if (flags & S17_RAIN_SNOW_LINEAR) {
        const R den = s.px2 - s.px1;
        const R v = (s.px2 - s.ta) / den;
        if (v >= zero && v <= one) {
            const R b_num = b_fs / den;
            const R b_den = -b_fs * (s.px2 - s.ta) / (den * den);
            b_px2 = b_num + b_den;
            b_px1 = -b_den;
            b_ta -= b_num;
        }
    } else {
        const R b_u = b_fs * ((one - s.fs) * s.fs);
        const R b_slope = -(b_u * (s.ta - s.avg));
        b_ta += b_u * (-s.slope);
        const R b_avg = b_u * s.slope;
        const R den = (s.px2 - s.px1) + (R)10e-3;
        const R b_den = -b_slope * (R)10 / (den * den);
        b_px2 = b_den + half * b_avg;
        b_px1 = -b_den + half * b_avg;
    }
    // mf = (dt/6) * (sv * av * (mfmax - mfmin) + mfmin)
    const R b_in = b_mf * dt6;
    const R svav = s.sv * s.av;
    b_mfmax += b_in * svav;
    const R b_mfmin = b_in - b_in * svav;
    const R b_sv = b_in * (s.mfmax - s.mfmin) * s.av;
    const R b_av = b_in * (s.mfmax - s.mfmin) * s.sv;
    // sv = 0.5 * sin((jday - 80) * 2 * pi / 365) + 0.5
    const R ang = (((s.jday - (R)80) * (R)2) * (R)M_PI) / (R)365;
    R b_jday = b_sv * half * (R)cos(ang) * ((R)2 * (R)M_PI / (R)365);
    if (s.av_is_north) {
        const R jd = s.jday;
        if (!(jd <= (R)77 || jd >= (R)267) && !(jd >= (R)117 && jd <= (R)227)) {
            if (jd <= (R)116) {
                const R v = (jd - (R)78) / (R)38;
                if (v >= zero && v <= one) b_jday += b_av / (R)38;
            } else {
                const R v = (jd - (R)228) / (R)38;
                if (v >= zero && v <= one) b_jday -= b_av / (R)38;
            }
        }
    }
    // tipm_dt = 1 - (1 - tipm) ** (dt/6)
    const R b_tipm = b_tipmdt * (dt6 * (R)pow(one - s.tipm, dt6 - one));

    gx[X_TIME] = b_jday; gx[X_PREC] = b_precip; gx[X_TAIR] = b_ta; gx[X_SCF] = b_scf;
    gx[X_UADJ] = b_uadj; gx[X_MBASE] = b_mbase; gx[X_MFMAX] = b_mfmax; gx[X_MFMIN] = b_mfmin;
    gx[X_TIPM] = b_tipm; gx[X_NMF] = b_nmf; gx[X_PLWHC] = b_plwhc; gx[X_PXTEMP1] = b_px1;
    gx[X_PXTEMP2] = b_px2;
    a[S_ATI] = b_ati; a[S_WQ] = b_wq; a[S_WI] = b_wi; a[S_DEF] = b_def;
}

// Whole sequence for one sample. x: (T, 13); swe/outflow: (T,); states: (T, 4) post-step.
template <typename R>
S17_FN void s17_forward_sample(const R* x, R lat, R elev, double dt, int flags, int T,
                               R* swe, R* outflow, R* states) {
    const R p_atm = s17_p_atm(elev);
    R st[S17_NS] = {(R)0, (R)0, (R)0, (R)0};
    S17Step<R> s;
    for (int t = 0; t < T; ++t) {
        s17_forward_step(x + (long)t * S17_NX, st, lat, p_atm, dt, flags, s);
        st[S_ATI] = s.ati_o; st[S_WQ] = s.wq_o; st[S_WI] = s.wi_o; st[S_DEF] = s.def_o;
        swe[t] = s.swe;
        outflow[t] = s.excess;
        R* so = states + (long)t * S17_NS;
        so[S_ATI] = s.ati_o; so[S_WQ] = s.wq_o; so[S_WI] = s.wi_o; so[S_DEF] = s.def_o;
    }
}

// Reverse sweep for one sample. g_states may be NULL. gx: (T, 13) out; returns dL/d(elev).
template <typename R>
S17_FN R s17_backward_sample(const R* x, const R* states, R lat, R elev, double dt, int flags,
                             int T, const R* g_swe, const R* g_out, const R* g_states,
                             R* gx) {
    const R p_atm = s17_p_atm(elev);
    R a[S17_NS] = {(R)0, (R)0, (R)0, (R)0};
    R g_patm = (R)0;
    const R zeros[S17_NS] = {(R)0, (R)0, (R)0, (R)0};
    S17Step<R> s;
    for (int t = T - 1; t >= 0; --t) {
        const R* st_in = (t > 0) ? states + (long)(t - 1) * S17_NS : zeros;
        s17_forward_step(x + (long)t * S17_NX, st_in, lat, p_atm, dt, flags, s);
        if (g_states) {
            const R* gs = g_states + (long)t * S17_NS;
            a[S_ATI] += gs[S_ATI]; a[S_WQ] += gs[S_WQ]; a[S_WI] += gs[S_WI]; a[S_DEF] += gs[S_DEF];
        }
        s17_backward_step(s, p_atm, dt, flags, g_swe ? g_swe[t] : (R)0,
                          g_out ? g_out[t] : (R)0, a, gx + (long)t * S17_NX, g_patm);
    }
    return g_patm * s17_dp_atm_delev(elev);
}

#endif  // SNOW17_CORE_H
