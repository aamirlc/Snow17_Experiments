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
//
// One time step is split in two stages:
//   "pre" : everything that does not depend on the snowpack state (melt factor, rain/snow
//           partition, potential melt, ...; all the exp/pow/sin calls). Independent for
//           every (sample, step) -> computed in parallel over batch x time. Its results
//           are stored in d[b, t, 0:9].
//   "rec" : the state recurrence (ATI, liquid water, ice, heat deficit), sequential in
//           time, cheap arithmetic only -> one thread per sample.
// The reverse sweep runs rec backward in time (one thread per sample, recomputing each
// step from the stored pre-step state), which yields dL/d(d[b, t, :]); the adjoint of
// "pre" is then again parallel over batch x time.
//
// Compiled for CUDA (snow17_cuda.cu) and for the CPU (snow17_cpu.cpp, OpenMP). Do not
// compile with FMA contraction or fast-math: branch decisions (melt >= w_i,
// deficit == 0, ...) must match the reference.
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
// state-independent per-step quantities d[b, t, :]
enum { D_PN = 0, D_RAIN, D_TSN, D_TA, D_TIPMDT, D_KQ, D_MELT0, D_PLWHC, D_DHS, S17_ND };
// state vector
enum { S_ATI = 0, S_WQ, S_WI, S_DEF, S17_NS };
// flags
enum { S17_RIPE_STANDALONE = 1, S17_RAIN_SNOW_LINEAR = 2 };

// ------------------------------------------------------------------------------------
// Stage "pre"
// ------------------------------------------------------------------------------------
template <typename R>
struct S17Pre {
    R jday, precip, ta, scf, uadj, mbase, mfmax, mfmin, tipm, nmf, plwhc, px1, px2;
    R tipm_dt, sv, av, mf, fs, fr, slope, avg, pn, rain, tsn, train, dhs, q, kq;
    R esat, arg1, arg2, inner3, arg3, m_ros, m_nr, melt0;
    bool av_is_north, is_ros, c2;
};

template <typename R>
S17_FN void s17_pre(const R* x, R lat, R p_atm, double dt, int flags, S17Pre<R>& s) {
    const R zero = (R)0, one = (R)1;
    const R dt6 = (R)(dt / 6.0);
    s.jday = x[X_TIME]; s.precip = x[X_PREC]; s.ta = x[X_TAIR]; s.scf = x[X_SCF];
    s.uadj = x[X_UADJ]; s.mbase = x[X_MBASE]; s.mfmax = x[X_MFMAX]; s.mfmin = x[X_MFMIN];
    s.tipm = x[X_TIPM]; s.nmf = x[X_NMF]; s.plwhc = x[X_PLWHC]; s.px1 = x[X_PXTEMP1];
    s.px2 = x[X_PXTEMP2];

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
    s.rain = s.precip * s.fr;
    s.tsn = s.ta > zero ? zero : s.ta;
    s.dhs = (-(s.tsn * s.pn)) / (R)160;
    s.train = s.ta < zero ? zero : s.ta;

    // ---- coefficient of the heat exchange: delta_hd_t = kq * (ati - t_snow_new) ----
    s.q = s.mf / s.mfmax;
    s.kq = (s.nmf * dt6) * s.q;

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

    const R msum = s.m_ros + s.m_nr;
    s.melt0 = msum < zero ? zero : msum;
}

template <typename R>
S17_FN void s17_pre_forward(const R* x, R lat, R p_atm, double dt, int flags, R* d) {
    S17Pre<R> s;
    s17_pre(x, lat, p_atm, dt, flags, s);
    d[D_PN] = s.pn; d[D_RAIN] = s.rain; d[D_TSN] = s.tsn; d[D_TA] = s.ta;
    d[D_TIPMDT] = s.tipm_dt; d[D_KQ] = s.kq; d[D_MELT0] = s.melt0; d[D_PLWHC] = s.plwhc;
    d[D_DHS] = s.dhs;
}

// gd[9] = dL/d(d) -> gx[13] = dL/d(x); returns dL/d(p_atm) of this step.
template <typename R>
S17_FN R s17_pre_backward(const R* x, R lat, R p_atm, double dt, int flags, const R* gd,
                          R* gx) {
    const R zero = (R)0, one = (R)1, half = (R)0.5;
    const R dt6 = (R)(dt / 6.0);
    S17Pre<R> s;
    s17_pre(x, lat, p_atm, dt, flags, s);
    R g_patm = zero;

    R b_rain = gd[D_RAIN], b_ta = gd[D_TA], b_tsn = gd[D_TSN];
    R b_mf = zero, b_mbase = zero, b_train = zero, b_uadj = zero, b_esat = zero;
    // melt0 = clamp(m_ros + m_nr, min=0)
    const R b_msum = ((s.m_ros + s.m_nr) >= zero) ? gd[D_MELT0] : zero;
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
    // kq = (nmf * dt6) * q ;  q = mf / mfmax
    const R b_nmf = gd[D_KQ] * (dt6 * s.q);
    const R b_q = gd[D_KQ] * (s.nmf * dt6);
    b_mf += b_q / s.mfmax;
    R b_mfmax = -b_q * s.mf / (s.mfmax * s.mfmax);
    // train = clamp(ta, min=0)
    if (s.ta >= zero) b_ta += b_train;
    // dhs = -(tsn * pn) / 160
    b_tsn += -gd[D_DHS] * s.pn / (R)160;
    const R b_pn = gd[D_PN] + (-gd[D_DHS] * s.tsn / (R)160);
    // tsn = clamp(ta, max=0)
    if (s.ta <= zero) b_ta += b_tsn;
    // rain = precip * fr ; fr = 1 - fs
    R b_precip = b_rain * s.fr;
    R b_fs = -(b_rain * s.precip);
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
    const R b_tipm = gd[D_TIPMDT] * (dt6 * (R)pow(one - s.tipm, dt6 - one));

    gx[X_TIME] = b_jday; gx[X_PREC] = b_precip; gx[X_TAIR] = b_ta; gx[X_SCF] = b_scf;
    gx[X_UADJ] = b_uadj; gx[X_MBASE] = b_mbase; gx[X_MFMAX] = b_mfmax; gx[X_MFMIN] = b_mfmin;
    gx[X_TIPM] = b_tipm; gx[X_NMF] = b_nmf; gx[X_PLWHC] = gd[D_PLWHC]; gx[X_PXTEMP1] = b_px1;
    gx[X_PXTEMP2] = b_px2;
    return g_patm;
}

// ------------------------------------------------------------------------------------
// Stage "rec"
// ------------------------------------------------------------------------------------
template <typename R>
struct S17Rec {
    R pn, rain, tsn, ta, tipm_dt, kq, melt0, plwhc, dhs;  // from d
    R ati, wq, wi, def;                                    // pre-step state
    R wi1, ati1, ati2, wi2, melt, qw, wqx, d1, d2, d3;
    bool c1, mo, ripe, nyr, refreeze, has;
    R excess, swe, ati_o, wq_o, wi_o, def_o;               // outputs
};

template <typename R>
S17_FN void s17_rec(const R* d, const R* state, double dt, int flags, S17Rec<R>& s) {
    const R zero = (R)0, one = (R)1;
    s.pn = d[D_PN]; s.rain = d[D_RAIN]; s.tsn = d[D_TSN]; s.ta = d[D_TA];
    s.tipm_dt = d[D_TIPMDT]; s.kq = d[D_KQ]; s.melt0 = d[D_MELT0]; s.plwhc = d[D_PLWHC];
    s.dhs = d[D_DHS];
    s.ati = state[S_ATI]; s.wq = state[S_WQ]; s.wi = state[S_WI]; s.def = state[S_DEF];

    // snow accumulation
    s.wi1 = s.wi + s.pn;
    // antecedent temperature index
    s.c1 = s.pn > (R)(1.5 * dt);
    s.ati1 = s.c1 ? s.tsn : s.ati + s.tipm_dt * (s.ta - s.ati);
    s.ati2 = s.ati1 > zero ? zero : s.ati1;
    // heat exchange when no surface melt
    const R dht = s.kq * (s.ati2 - s.tsn);
    // melt, limited by the ice available
    s.mo = s.melt0 >= s.wi1;
    s.wi2 = s.mo ? zero : s.wi1 - s.melt0;
    s.melt = s.mo ? s.wi1 + s.wq : s.melt0;

    s.qw = s.melt + s.rain;
    s.wqx = s.plwhc * s.wi2;
    s.d1 = (s.def + s.dhs) + dht;
    s.d2 = s.d1 < zero ? zero : s.d1;
    const R lim = (R)0.33 * s.wi2;
    s.d3 = s.d2 < lim ? s.d2 : lim;

    // ripeness
    const R capacity = (s.d3 * (one + s.plwhc)) + s.wqx;
    const R water = (flags & S17_RIPE_STANDALONE) ? s.qw : s.qw + s.wq;
    s.ripe = water > capacity;
    s.nyr = (!s.ripe) && (s.qw >= s.d3);
    s.refreeze = s.ripe || s.nyr;

    const R ex_new = s.ripe ? ((s.qw + s.wq) - s.wqx) - (s.d3 * (one + s.plwhc)) : zero;
    const R wq_new = s.ripe ? s.wqx : (s.nyr ? (s.wq + s.qw) - s.d3 : s.wq);
    const R wi_new = s.refreeze ? s.wi2 + s.d3 : s.wi2 + s.qw;
    const R def_new = s.refreeze ? zero : s.d3 - s.qw;

    // no ice left: states reset
    s.has = s.wi2 > zero;
    s.excess = s.has ? ex_new : s.qw;
    s.wq_o = s.has ? wq_new : zero;
    s.wi_o = s.has ? wi_new : zero;
    s.def_o = s.has ? def_new : zero;
    s.swe = s.has ? s.wi_o + s.wq_o : zero;
    s.ati_o = (s.def_o == zero) ? zero : s.ati2;
}

// Adjoint of one recurrence step.
//   g_swe, g_out : dL/d(swe_t), dL/d(outflow_t)
//   a[4]         : in: dL/d(post-step state); out: dL/d(pre-step state)
//   gd[9]        : out: dL/d(d_t)
template <typename R>
S17_FN void s17_rec_backward(const S17Rec<R>& s, R g_swe, R g_out, R* a, R* gd) {
    const R zero = (R)0, one = (R)1, half = (R)0.5;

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
    // wqx = plwhc * wi2
    b_plwhc += b_wqx * s.wi2;
    b_wi2 += b_wqx * s.plwhc;
    // qw = melt + rain
    const R b_melt = b_qw;
    // melt = mo ? wi1 + wq : melt0 ;  wi2 = mo ? 0 : wi1 - melt0
    R b_wi1 = zero, b_melt0 = zero;
    if (s.mo) {
        b_wi1 += b_melt; b_wq += b_melt;
    } else {
        b_melt0 += b_melt; b_wi1 += b_wi2; b_melt0 -= b_wi2;
    }
    // dht = kq * (ati2 - tsn)
    const R b_diff = b_d1 * s.kq;
    b_ati2 += b_diff;
    R b_tsn = -b_diff;
    // ati2 = clamp(ati1, max=0)
    const R b_ati1 = (s.ati1 <= zero) ? b_ati2 : zero;
    // ati1 = c1 ? tsn : ati + tipm_dt * (ta - ati)
    R b_ati = zero, b_tipmdt = zero, b_ta = zero;
    if (s.c1) {
        b_tsn += b_ati1;
    } else {
        b_ati = b_ati1 * (one - s.tipm_dt);
        b_tipmdt = b_ati1 * (s.ta - s.ati);
        b_ta = b_ati1 * s.tipm_dt;
    }

    gd[D_PN] = b_wi1; gd[D_RAIN] = b_qw; gd[D_TSN] = b_tsn; gd[D_TA] = b_ta;
    gd[D_TIPMDT] = b_tipmdt; gd[D_KQ] = b_d1 * (s.ati2 - s.tsn); gd[D_MELT0] = b_melt0;
    gd[D_PLWHC] = b_plwhc; gd[D_DHS] = b_d1;
    a[S_ATI] = b_ati; a[S_WQ] = b_wq; a[S_WI] = b_wi1; a[S_DEF] = b_d1;
}

// Recurrence over the whole sequence of one sample.
// d: (T, 9); swe/outflow: (T,); states: (T, 4) post-step states.
template <typename R>
S17_FN void s17_rec_forward_sample(const R* d, double dt, int flags, int T, R* swe,
                                   R* outflow, R* states) {
    R st[S17_NS] = {(R)0, (R)0, (R)0, (R)0};
    S17Rec<R> s;
    for (int t = 0; t < T; ++t) {
        s17_rec(d + (long)t * S17_ND, st, dt, flags, s);
        st[S_ATI] = s.ati_o; st[S_WQ] = s.wq_o; st[S_WI] = s.wi_o; st[S_DEF] = s.def_o;
        swe[t] = s.swe;
        outflow[t] = s.excess;
        R* so = states + (long)t * S17_NS;
        so[S_ATI] = s.ati_o; so[S_WQ] = s.wq_o; so[S_WI] = s.wi_o; so[S_DEF] = s.def_o;
    }
}

// Reverse sweep of the recurrence for one sample. g_swe / g_out / g_states may be NULL.
// gd: (T, 9) out.
template <typename R>
S17_FN void s17_rec_backward_sample(const R* d, const R* states, double dt, int flags, int T,
                                    const R* g_swe, const R* g_out, const R* g_states,
                                    R* gd) {
    R a[S17_NS] = {(R)0, (R)0, (R)0, (R)0};
    const R zeros[S17_NS] = {(R)0, (R)0, (R)0, (R)0};
    S17Rec<R> s;
    for (int t = T - 1; t >= 0; --t) {
        const R* st_in = (t > 0) ? states + (long)(t - 1) * S17_NS : zeros;
        s17_rec(d + (long)t * S17_ND, st_in, dt, flags, s);
        if (g_states) {
            const R* gs = g_states + (long)t * S17_NS;
            a[S_ATI] += gs[S_ATI]; a[S_WQ] += gs[S_WQ]; a[S_WI] += gs[S_WI]; a[S_DEF] += gs[S_DEF];
        }
        s17_rec_backward(s, g_swe ? g_swe[t] : (R)0, g_out ? g_out[t] : (R)0, a,
                         gd + (long)t * S17_ND);
    }
}

#endif  // SNOW17_CORE_H
