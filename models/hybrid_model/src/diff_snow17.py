import math

import torch


class SNOW17Diff(torch.nn.Module):
    """A differentiable, batched version of the SNOW-17 model.

    Adapted from Joe Hamman's implementation of SNOW-17 (the same code base as
    ``models/standalone_snow_model/src/snow17.py``). The accumulation / ablation
    logic follows the standalone implementation step by step; the intentional
    differences are:

    * rain/snow partition: by default a smooth sigmoid between ``pxtemp1`` and
      ``pxtemp2`` (differentiable) instead of the piecewise-linear ramp
      (``rain_snow="linear"`` reproduces the standalone ramp exactly);
    * ripeness test: by default ``(qw + w_q) > deficit * (1 + plwhc) + w_qx``
      as in Anderson (2006) / Hamman's original code. The standalone code in
      this repo was modified to test ``qw > ...`` only;
      ``ripe_condition="standalone"`` reproduces that variant;
    * when the ice portion of the pack is gone (``w_i <= 0``) the liquid water
      and heat deficit states are reset to zero. The standalone code keeps the
      stale ``w_q`` (it has already been released as outflow), which re-appears
      in SWE when snow accumulates again.

    NMF and MBASE are ordinary inputs; the training scripts pass the fixed
    values nmf=0.15, mbase=0.0 (the same values the calibration uses).

    Shapes
    ------
    ``time`` (day of year), ``prec`` and ``tair`` have shape ``(..., seq)``,
    e.g. ``(batch, seq)`` or ``(seq,)``. Every SNOW-17 parameter may be a Python
    float or a tensor broadcastable to ``prec.shape`` (e.g. ``(batch, seq)``
    for time-varying LSTM-predicted parameters). ``lat`` and ``elevation`` may
    be a float or a ``(batch,)`` tensor (one value per sample).

    Backends
    --------
    ``backend="torch"`` (default) is the reference implementation: a Python loop
    over time steps built from PyTorch operations, differentiated by autograd.
    ``backend="fused"`` (alias ``"cuda"``) runs the same recurrence in one
    compiled call per batch (CUDA kernel with one thread per sample, or OpenMP on
    the CPU) with a hand-written reverse-mode gradient (``snow17_fused/``). It
    implements the same equations and sub-gradient conventions and is tested
    against the reference (``tests/test_snow17_fused.py``), but it is opt-in:
    it needs a compiler on first use (``nvcc`` / ``g++``), supports first-order
    gradients only, and agrees with the reference to rounding error rather than
    bit for bit.

    ``dtype`` is the precision of the SNOW-17 computation (default float64, as in
    all published runs).
    """

    RIPE_CONDITIONS = ("anderson", "standalone")
    RAIN_SNOW = ("sigmoid", "linear")
    BACKENDS = ("torch", "fused", "cuda")

    def __init__(self, ripe_condition="anderson", rain_snow="sigmoid", backend="torch",
                 dtype=torch.float64):
        super(SNOW17Diff, self).__init__()
        if ripe_condition not in self.RIPE_CONDITIONS:
            raise ValueError(f"ripe_condition must be one of {self.RIPE_CONDITIONS}")
        if rain_snow not in self.RAIN_SNOW:
            raise ValueError(f"rain_snow must be one of {self.RAIN_SNOW}")
        if backend not in self.BACKENDS:
            raise ValueError(f"backend must be one of {self.BACKENDS}")
        if dtype not in (torch.float64, torch.float32):
            raise ValueError("dtype must be torch.float64 or torch.float32")
        self.ripe_condition = ripe_condition
        self.rain_snow = rain_snow
        self.backend = "fused" if backend == "cuda" else backend
        self.dtype = dtype

    def forward(self, time, prec, tair, lat, elevation, dt, scf,
                uadj, mbase, mfmax, mfmin, tipm, nmf,
                plwhc, pxtemp1, pxtemp2, return_outflow=False, return_states=False):
        """Run SNOW-17 over the last (time) dimension.

        Returns SWE (mm) with shape ``prec.shape`` (``self.dtype``, float64 by
        default); if ``return_outflow`` is True returns ``(swe, outflow)``. With
        ``return_states`` a dict of the model states after every step
        (``ati``, ``w_q``, ``w_i``, ``deficit``; each of shape ``prec.shape``) is
        appended to the returned tuple.
        """
        dtype = self.dtype
        prec = torch.as_tensor(prec)
        device = prec.device
        prec = prec.to(dtype)
        tair = torch.as_tensor(tair, device=device).to(dtype)
        time = torch.as_tensor(time, device=device).to(dtype)
        assert prec.shape == tair.shape, "prec and tair must have the same shape"
        assert time.shape[-1] == prec.shape[-1], "time must have the same length as prec"
        time = torch.broadcast_to(time, prec.shape)

        shape = prec.shape
        batch_shape = shape[:-1]
        nsteps = shape[-1]

        def per_step(p):
            return torch.broadcast_to(torch.as_tensor(p, device=device).to(dtype), shape)

        def per_sample(p):
            # float / 0-d -> scalar; (batch,) -> one value per sample
            p = torch.as_tensor(p, device=device).to(dtype)
            if p.dim() > 0 and p.shape != batch_shape:
                raise ValueError(
                    f"lat/elevation must be a float or have shape {tuple(batch_shape)}, got {tuple(p.shape)}")
            return p

        scf, uadj, mbase = per_step(scf), per_step(uadj), per_step(mbase)
        mfmax, mfmin, tipm = per_step(mfmax), per_step(mfmin), per_step(tipm)
        nmf, plwhc = per_step(nmf), per_step(plwhc)
        pxtemp1, pxtemp2 = per_step(pxtemp1), per_step(pxtemp2)
        lat, elevation = per_sample(lat), per_sample(elevation)

        if self.backend == "fused":
            from .snow17_fused import (FLAG_RAIN_SNOW_LINEAR, FLAG_RIPE_STANDALONE, STATE_NAMES,
                                       snow17_fused)
            n = 1
            for k in batch_shape:
                n *= k
            x = torch.stack([time, prec, tair, scf, uadj, mbase, mfmax, mfmin, tipm, nmf,
                             plwhc, pxtemp1, pxtemp2], dim=-1).reshape(n, nsteps, 13)
            flags = ((FLAG_RIPE_STANDALONE if self.ripe_condition == "standalone" else 0) |
                     (FLAG_RAIN_SNOW_LINEAR if self.rain_snow == "linear" else 0))
            # same expression as the reference loop below (autograd handles d p_atm / d elevation)
            p_atm = 33.86 * (29.9 - (0.335 * elevation / 100) +
                             (0.00022 * ((elevation / 100) ** 2.4)))
            swe, outflow, st = snow17_fused(
                x, torch.broadcast_to(lat, batch_shape).reshape(n),
                torch.broadcast_to(p_atm, batch_shape).reshape(n), dt, flags)
            out = [swe.reshape(shape)]
            if return_outflow:
                out.append(outflow.reshape(shape))
            if return_states:
                out.append({name: st[..., j].reshape(shape) for j, name in enumerate(STATE_NAMES)})
            return out[0] if len(out) == 1 else tuple(out)

        zeros = torch.zeros(batch_shape, dtype=dtype, device=device)
        # Antecedent temperature index, deg C
        ati = zeros
        # Liquid water held by the snowpack, mm
        w_q = zeros
        # Accumulated water equivalent of the ice portion of the snowpack, mm
        w_i = zeros
        # Heat deficit (NEGHS, negative heat storage), mm
        deficit = zeros

        # Constants
        stefan = 6.12 * (10 ** -10)
        # atmospheric pressure (mb), elevation in m (formula uses hundreds of m)
        p_atm = 33.86 * (29.9 - (0.335 * elevation / 100) +
                         (0.00022 * ((elevation / 100) ** 2.4)))
        tipm_dt = 1.0 - (1.0 - tipm) ** (dt / 6.0)

        swe_steps, outflow_steps = [], []
        state_steps = {"ati": [], "w_q": [], "w_i": [], "deficit": []} if return_states else None

        for i in range(nsteps):
            mfmax_i = mfmax[..., i]
            plwhc_i = plwhc[..., i]
            t_air_mean = tair[..., i]
            precip = prec[..., i]

            mf = self.melt_function(time[..., i], dt, lat, mfmax_i, mfmin[..., i], dtype=dtype)

            # Rain / snow partition
            fracsnow = self.snow_fraction(t_air_mean, pxtemp1[..., i], pxtemp2[..., i])
            fracrain = 1.0 - fracsnow

            # Snow accumulation
            pn = precip * fracsnow * scf[..., i]
            w_i = w_i + pn
            rain = precip * fracrain

            # Temperature and heat deficit from new snow
            t_snow_new = torch.clamp(t_air_mean, max=0.0)
            delta_hd_snow = - (t_snow_new * pn) / (80.0 / 0.5)
            t_rain = torch.clamp(t_air_mean, min=0.0)

            # Antecedent temperature index
            ati = torch.where(pn > (1.5 * dt), t_snow_new,
                              ati + tipm_dt[..., i] * (t_air_mean - ati))
            ati = torch.clamp(ati, max=0.0)

            # Heat exchange when no surface melt
            delta_hd_t = nmf[..., i] * (dt / 6.0) * (mf / mfmax_i) * (ati - t_snow_new)

            # Rain-on-snow melt
            e_sat = 2.7489 * (10 ** 8) * torch.exp(-4278.63 / (t_air_mean + 242.792))
            m_ros1 = torch.clamp(stefan * dt * (((t_air_mean + 273) ** 4) - (273 ** 4)), min=0.0)
            m_ros2 = torch.clamp(0.0125 * rain * t_rain, min=0.0)
            m_ros3 = torch.clamp(
                8.5 * uadj[..., i] * (dt / 6.0) *
                (((0.9 * e_sat) - 6.11) + (0.00057 * p_atm * t_air_mean)),
                min=0.0)
            is_ros = rain > (0.25 * dt)
            m_ros = torch.where(is_ros, m_ros1 + m_ros2 + m_ros3, zeros)

            # Non-rain melt
            mbase_i = mbase[..., i]
            m_nr = torch.where((~is_ros) & (t_air_mean > mbase_i),
                               (mf * (t_air_mean - mbase_i)) + (0.0125 * rain * t_rain),
                               zeros)

            # Melt, limited by the ice available (standalone: if melt < w_i ... else ...)
            melt = torch.clamp(m_ros + m_nr, min=0.0)
            melts_out = melt >= w_i
            w_i_after_melt = torch.where(melts_out, zeros, w_i - melt)
            melt = torch.where(melts_out, w_i + w_q, melt)
            w_i = w_i_after_melt

            # Liquid water available at the snow surface (mm)
            qw = melt + rain
            # Liquid water capacity (mm)
            w_qx = plwhc_i * w_i
            # Heat deficit, limited to [0, 0.33 * w_i]
            deficit = deficit + delta_hd_snow + delta_hd_t
            deficit = torch.minimum(torch.clamp(deficit, min=0.0), 0.33 * w_i)

            # Ripeness of the snow cover
            capacity = (deficit * (1 + plwhc_i)) + w_qx
            water = qw + w_q if self.ripe_condition == "anderson" else qw
            ripe = water > capacity
            not_yet_ripe = (~ripe) & (qw >= deficit)
            refreeze = ripe | not_yet_ripe  # heat deficit fully satisfied

            # ripe:          e = qw + w_q - w_qx - deficit(1+plwhc); w_q = w_qx;
            #                w_i += deficit; deficit = 0
            # not yet ripe:  e = 0; w_q += qw - deficit; w_i += deficit; deficit = 0
            # not ripe:      e = 0; w_q unchanged;  w_i += qw (refreezes); deficit -= qw
            excess_new = torch.where(ripe, qw + w_q - w_qx - (deficit * (1 + plwhc_i)), zeros)
            w_q_new = torch.where(ripe, w_qx, torch.where(not_yet_ripe, w_q + qw - deficit, w_q))
            w_i_new = torch.where(refreeze, w_i + deficit, w_i + qw)
            deficit_new = torch.where(refreeze, zeros, deficit - qw)

            # No ice left: all liquid water leaves the pack; states reset
            has_snow = w_i > 0.0
            excess = torch.where(has_snow, excess_new, qw)
            w_q = torch.where(has_snow, w_q_new, zeros)
            w_i = torch.where(has_snow, w_i_new, zeros)
            deficit = torch.where(has_snow, deficit_new, zeros)
            swe = torch.where(has_snow, w_i + w_q, zeros)

            # Reset ATI if the heat deficit is zero
            ati = torch.where(deficit == 0, zeros, ati)

            swe_steps.append(swe)
            outflow_steps.append(excess)
            if return_states:
                state_steps["ati"].append(ati)
                state_steps["w_q"].append(w_q)
                state_steps["w_i"].append(w_i)
                state_steps["deficit"].append(deficit)

        out = [torch.stack(swe_steps, dim=-1)]
        if return_outflow:
            out.append(torch.stack(outflow_steps, dim=-1))
        if return_states:
            out.append({k: torch.stack(v, dim=-1) for k, v in state_steps.items()})
        return out[0] if len(out) == 1 else tuple(out)

    def snow_fraction(self, t_air, pxtemp1, pxtemp2):
        """Fraction of precipitation falling as snow."""
        if self.rain_snow == "linear":
            # identical to the standalone ramp (1 at <= pxtemp1, 0 at >= pxtemp2)
            return torch.clamp((pxtemp2 - t_air) / (pxtemp2 - pxtemp1), 0.0, 1.0)
        slope = 10.0 / ((pxtemp2 - pxtemp1) + 10e-3)
        average = 0.5 * (pxtemp1 + pxtemp2)
        return torch.sigmoid(-slope * (t_air - average))

    @staticmethod
    def melt_function(t, dt, lat, mfmax, mfmin, dtype=torch.float64):
        """
        Seasonal variation calcs - indexed for Non-Rain melt.

        Parameters
        ----------
        t : tensor
            Day of year for the current timestep, shape ``(...)``.
        dt : float
            Timestep in hours.
        lat : float or tensor
            Latitude (deg N); scalar or one value per sample (broadcastable to t).
        mfmax, mfmin : tensor
            Maximum / minimum melt factor during non-rain periods (mm/deg C 6 hr).

        Returns
        ----------
        meltf : tensor
            Melt factor for the current timestep.
        """
        jday = torch.as_tensor(t).to(dtype)
        n_mar21 = jday - 80
        days = 365
        # seasonal variation
        sv = (0.5 * torch.sin((n_mar21 * 2 * math.pi) / days)) + 0.5

        # Latitude parameter: av = 1 south of 54 N. North of 54 N:
        #   0 from Sep 24 to Mar 18 (jday >= 267 or <= 77), 1 from Apr 27 to Aug 15
        #   (117..227), linear 0->1 over 78..116 and 1->0 over 228..266.
        ramp_up = torch.clamp((jday - 78) / (116 - 78), 0.0, 1.0)
        ramp_down = 1.0 - torch.clamp((jday - 228) / (266 - 228), 0.0, 1.0)
        av_north = torch.where(
            (jday <= 77) | (jday >= 267), torch.zeros_like(jday),
            torch.where((jday >= 117) & (jday <= 227), torch.ones_like(jday),
                        torch.where(jday <= 116, ramp_up, ramp_down)))
        lat = torch.as_tensor(lat, device=jday.device).to(dtype)
        av = torch.where(lat < 54, torch.ones_like(av_north), av_north)

        return (dt / 6) * ((sv * av * (mfmax - mfmin)) + mfmin)
