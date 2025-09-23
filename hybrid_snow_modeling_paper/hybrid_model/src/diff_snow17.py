import torch


class SNOW17Diff(torch.nn.Module):
    """A differentiable version of the SNOW-17 model.
    Adapted from Joe Hamman's implementation of the SNOW-17 model."""

    def __init__(self):
        super(SNOW17Diff, self).__init__()

    def forward(self, time, prec, tair, lat, elevation, dt, scf,
       uadj, mbase, mfmax, mfmin, tipm, nmf,
       plwhc, pxtemp1, pxtemp2):
        """Forward pass of the SNOW-17 model.""" 

        device = torch.device('cuda:7' if torch.cuda.is_available() else 'cpu')

        assert prec.shape == tair.shape   
        # Initialization
        # Antecedent temperature index. deg C
        ati = torch.tensor(0.0, dtype=torch.float64, requires_grad=True).to(device)
        # Liquid water capacity, mm
        w_qx = torch.tensor(0.0, dtype=torch.float64, requires_grad=True).to(device)
        # Liquid water held by the snowpack, mm
        w_q = torch.tensor(0.0, dtype=torch.float64, requires_grad=True).to(device)
        # acccumulated water of the ice portion of the snowpack, mm
        w_i = torch.tensor(0.0, dtype=torch.float64, requires_grad=True).to(device) 
        # Head deficit, also known as NEGHS, Negative Heat Storage, mm
        deficit = torch.tensor(0.0, dtype=torch.float64, requires_grad=True).to(device)
        # number of time steps
        nsteps = len(time)
        model_swe = torch.zeros(nsteps, dtype=torch.float64).to(device)

        # Constants
        stefan = 6.12 * (10 ** -10)
        p_atm = 33.86 * (29.9 - (0.335 * elevation / 100) +
                     (0.00022 * ((elevation / 100) ** 2.4)))
        
        for i in range(nsteps):

            # since the params have a shape of (batch, sequence, 1) we need to assign values for each day
            
            scfx = scf[i]
            uadjx = uadj[i]
            mfmaxx = mfmax[i]
            mfminx = mfmin[i]
            tipmx = tipm[i]
            nmfx = nmf
            plwhcx = plwhc[i]
            pxtemp1x = pxtemp1[i]
            pxtemp2x = pxtemp2[i]
            #print(uadj.shape, mfmax.shape)

            tipm_dt = 1.0 - (1.0 - tipmx) ** (dt / 6.0) # take this out of the loop once the testings are done
            
            mf = self.melt_function(time[i], dt, lat, mfmaxx, mfminx)
            t_air_mean = tair[i].to(device) #
            precip = prec[i].to(device) #
            slope = 10.0 / ((pxtemp2x - pxtemp1x) + 10e-3)
            average = 0.5 * (pxtemp1x + pxtemp2x)
            sigmoid_input = -slope * (t_air_mean - average)

            fracsnow = torch.sigmoid(sigmoid_input)
            fracrain = 1.0 - fracsnow
            pn = precip * fracsnow * scfx
            w_i = w_i + pn
            excess = torch.tensor(0.0, dtype=torch.float64).to(device) #
            rain = precip * fracrain
            t_snow_new = torch.min(t_air_mean.clone().detach().float(), torch.tensor(0.0, dtype=torch.float64)).to(device) #
            delta_hd_snow = - (t_snow_new * pn) / (80.0 / 0.5)
            t_rain = torch.where(t_air_mean < 0.0, torch.tensor(0.0, dtype=torch.float64).to(device), t_air_mean)
            ati = torch.where(pn > (1.5 * dt), t_snow_new, ati + tipm_dt * (t_air_mean - ati))
            ati = torch.min(ati, torch.tensor(0.0, dtype=torch.float64)).to(device) #

            delta_hd_t = nmfx * (dt / 6) * (mf / mfmaxx) * (ati - t_snow_new)
            e_sat = 2.7489 * (10 ** 8) * torch.exp((-4278.63 / (t_air_mean + 242.792)))
            m_ros1 = torch.clamp(stefan * dt * (((t_air_mean + 273) ** 4) - (273 ** 4)), min=0.0)
            m_ros2 = torch.clamp(0.0125 * rain * t_rain, min=0.0)
            m_ros3 = torch.clamp(
                8.5 * uadjx * (dt / 6.0) * (((0.9 * e_sat) - 6.11) + (0.00057 * p_atm * t_air_mean)),
                min=0.0)
            m_ros = (m_ros1 + m_ros2 + m_ros3) * (rain > 0.25 * dt)

            m_nr = ((mf * (t_air_mean - mbase)) + (0.0125 * rain * t_rain)) * torch.where((rain <= (0.25 * dt)) & (t_air_mean > mbase), torch.tensor(1.0).to(device), torch.tensor(0.0).to(device))


            melt = m_ros + m_nr
            melt = torch.clamp(melt, min=0.0)
            melt = torch.where(melt > w_i, w_i + w_q, melt)
            ### bug is in the three lines above this comment
            # remove this afterwards -- works fine until this point but the mean square error is kinda dodgy # FIXME maybe??

            # all the discrepancies after this point are due to the discrepancy in the melt variable (the exact reason is still under investigation)

            w_i = (w_i - melt) * (melt < w_i)
            qw = melt + rain
            w_qx = plwhcx * w_i
            deficit = deficit + delta_hd_t + delta_hd_snow
            deficit = torch.clamp(deficit, min=torch.tensor(0.0, dtype=torch.float64).to(device), max=0.33 * w_i).to(device) #

            # Calculate conditions
            condition_ripe = (qw + w_q) > ((deficit * (1 + plwhcx)) + w_qx)
            condition_not_yet_ripe = (qw >= deficit) & ((qw + w_q) <= ((deficit * (1 + plwhcx)) + w_qx))
            condition_not_ripe = ~(condition_ripe | condition_not_yet_ripe)

            # Compute values for the "ripe" condition
            excess_ripe = qw + w_q - w_qx - (deficit * (1 + plwhcx))
            w_q_ripe = w_qx
            w_i_ripe = w_i + deficit
            deficit_ripe = torch.tensor(0.0, dtype=torch.float64).to(device) #

            # Compute values for the "not yet ripe" condition
            excess_not_yet_ripe = torch.tensor(0.0, dtype=torch.float64).to(device) #
            w_q_not_yet_ripe = w_q + qw - deficit
            w_i_not_yet_ripe = w_i + deficit
            deficit_not_yet_ripe = torch.tensor(0.0, dtype=torch.float64).to(device) #

            # Compute values for the "not ripe" condition
            excess_not_ripe = torch.tensor(0.0, dtype=torch.float64).to(device) #
            w_q_not_ripe = w_q + qw
            w_i_not_ripe = w_i + qw
            deficit_not_ripe = deficit - qw

            # Handle ripeness updates
            excess = torch.where(
                condition_ripe,
                excess_ripe,
                torch.where(condition_not_yet_ripe, excess_not_yet_ripe, excess_not_ripe)
            )

            w_q = torch.where(
                condition_ripe,
                w_q_ripe,
                torch.where(condition_not_yet_ripe, w_q_not_yet_ripe, w_q_not_ripe)
            )

            w_i = torch.where(
                condition_ripe,
                w_i_ripe,
                torch.where(condition_not_yet_ripe, w_i_not_yet_ripe, w_i_not_ripe)
            )

            deficit = torch.where(
                condition_ripe,
                deficit_ripe,
                torch.where(condition_not_yet_ripe, deficit_not_yet_ripe, deficit_not_ripe)
            )

            # Default updates if w_i <= 0
            excess_if_negative = qw
            swe_if_negative = torch.tensor(0.0, dtype=torch.float64).to(device) #

            # Apply w_i > 0 check to update final variables
            if_w_i_positive = w_i > 0.0
            excess = torch.where(if_w_i_positive, excess, excess_if_negative)
            swe = torch.where(if_w_i_positive, w_i + w_q, swe_if_negative)

            # Reset ATI if deficit is zero
            ati = torch.where(deficit == 0, ati * torch.tensor(0.0, dtype=torch.float64), ati).to(device) #

            # Store outputs
            model_swe = torch.cat((model_swe[:i], swe.unsqueeze(0), model_swe[i+1:]))

        return model_swe
    
    def melt_function(self, t, dt, lat, mfmax, mfmin):
        """
        Seasonal variation calcs - indexed for Non-Rain melt
        Parameters
        ----------
        t : datetime object
            Datetime ojbect for current timestep.
        dt : float
            Timestep in hours.
        lat : float
            Latitude of simulation point or grid cell.
        mfmax : float
            Maximum melt factor during non-rain periods (mm/deg C 6 hr) - in
            western facing slope assumed to occur on June 21. Default value of 1.05
            is from the American River Basin fromShamir & Georgakakos 2007.
        mfmin : float
            Minimum melt factor during non-rain periods (mm/deg C 6 hr) - in
            western facing slope assumed to occur on December 21. Default value of
            0.60 is from the American River Basin from Shamir & Georgakakos 2007.
        Returns
        ----------
        meltf : float
            Melt function for current timestep.
        """
        jday = t
        n_mar21 = jday - 80
        days = 365
        # seasonal variation
        sv = (0.5 * torch.sin((n_mar21 * 2 * torch.pi) / days)) + 0.5

        # av = torch.where(lat < torch.tensor(54), torch.tensor(1.0), torch.where(
        #     (jday <= 77) | (jday >= 267), torch.tensor(0.0), torch.where(
        #         (jday >= 117) & (jday <= 227), torch.tensor(1.0), torch.where(
        #             (jday >= 78) & (jday <= 116), torch.tensor((jday - 78) / (116 - 78)), torch.where(
        #                 (jday >= 228) & (jday <= 266), torch.tensor(1 - (jday - 228) / (266 - 228)), torch.tensor(0.0)
        #             )
        #         )
        #     )
        # ))
        # Corrected torch.where() logic without unnecessary tensor wrapping
        # Initialize av with zeros on the same device as jday
        # Initialize av as a tensor with zero
        
        # Melt factor calculation

        if lat < 54:
            av = 1.0
        else:
            if jday <= 77 or jday >= 267:
                av = 0.0 #from September 24 to March 18,
            elif jday >= 117 and jday <= 227:
                av = 1.0 #from April 27 to August 15
            if jday >= 78 and jday <= 116:
                #av varies linearly between 0.0 and 1.0 from 3/19-4/26
                av = (jday - 78) / (116 - 78)
                av = torch.clamp(av, 0, 1)
            elif jday >= 228 and jday <= 266:
                #av varies linearly between 1.0 and 0.0 from 8/16-9/23
                av = (jday - 228) / (266 - 228)
                av = 1 - torch.clamp(av, 0, 1)

        meltf = (dt / 6) * ((sv * av * (mfmax - mfmin)) + mfmin)
    

        return meltf.to(t.device)