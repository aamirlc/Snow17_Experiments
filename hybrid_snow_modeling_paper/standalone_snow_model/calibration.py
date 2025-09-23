""" Calibrating SNOW17 for SNOTEL sites """

import argparse
import spotpy
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib import pyplot as plt
from spotpy.parameter import Uniform
from spotpy.objectivefunctions import rmse
from src.snow17 import snow17  
from src.utils import nse 


# TODO Gapfill all ds -- done sort of 
# TODO remove all the unnecessary parameters from src/snow17.py
# TODO gitignore manage
# TODO Plot the change in RMSE vs iterations -- not needed 
# TODO keep the calibration.py inside the src and write a simple script to run the calibration script or
# TODO keep the calibration class in a separate file inside src, and do the instantiation of the object outside in a separate script


class SpotSetup(object):

    """Calibration setup class"""

    #TODO Try to find better bounds

    scf = Uniform(low=0.7, high=1.6)
    mfmax = Uniform(low=0.6, high=2.5)
    mfmin = Uniform(low=0.05, high=0.59)
    uadj = Uniform(low=0.05, high=0.20) # Anderson 2006
    #nmf = Uniform(low=0.05, high=0.30) # set to 0.15 NOAA guide plus anderson 
    tipm = Uniform(low=0.1, high=1.0) # Anderson 2006 # set to 0.1 for now, minor params
    plwhc = Uniform(low=0, high=0.4) # Anderson 2006
    # pxtemp = Uniform(low=0, high=2) this thing is not needed
    #mbase = 0.0 set constant # this was done afterwards (for the hybrid models only) - need to fix that
    pxtemp1 = Uniform(low=-3, high=0)
    pxtemp2 = Uniform(low=0, high=3)
    
    def __init__(self, zarr_path, latitude, elevation, obj_func=None, split_ratio=0.6):
        
        self.obj_func = obj_func
        self.latitude = latitude
        self.elevation = elevation
        self.split_ratio = split_ratio

        # Load data

        climatefile = xr.open_zarr(zarr_path).to_dataframe()
        climatefile = climatefile.dropna().reset_index()

        # Data stores

        self.pr, self.tair, self.date, self.true_obs = [], [], [], []
        
        for _, row in climatefile.iterrows():
            self.date.append(row['datetime'].to_pydatetime())
            self.pr.append(row['PRCPSA'] * 1000)
            self.tair.append(row['TAVG'])
            self.true_obs.append(row['WTEQ'] * 1000)

        data_length = len(self.date)
        split_index = int(data_length * self.split_ratio)
        test_index = int(data_length * (self.split_ratio + (1 - self.split_ratio) / 2))

        self.train_date = self.date[:split_index]
        self.train_pr = self.pr[:split_index]
        self.train_tair = self.tair[:split_index]
        self.train_true_obs = self.true_obs[:split_index]

        self.val_date = self.date[split_index:test_index]
        self.val_pr = self.pr[split_index:test_index]
        self.val_tair = self.tair[split_index:test_index]
        self.val_true_obs = self.true_obs[split_index:test_index]

        self.test_date = self.date[test_index:]
        self.test_pr = self.pr[test_index:]
        self.test_tair = self.tair[test_index:]
        self.test_true_obs = self.true_obs[test_index:]

        # self.cal_date = self.date[:split_index]
        # self.cal_pr = self.pr[:split_index]
        # self.cal_tair = self.tair[:split_index]
        # self.cal_true_obs = self.true_obs[:split_index]

        # self.val_date = self.date[split_index:]
        # self.val_pr = self.pr[split_index:]
        # self.val_tair = self.tair[split_index:]
        # self.val_true_obs = self.true_obs[split_index:]


    def simulation(self, x, validation=False):
        
        """Snow 17 simulation run"""

        if validation:
            date, pr, tair = self.test_date, self.test_pr, self.test_tair
        else:
            date, pr, tair = self.cal_date, self.cal_pr, self.cal_tair

        # scf, uadj, mfmax, mfmin, nmf, tipm, plwhc, pxtemp1, pxtemp2 = x

        scf, uadj, mfmax, mfmin, tipm, plwhc, pxtemp1, pxtemp2 = x
        swe, out = snow17(date, pr, tair, lat=self.latitude, elevation=self.elevation, dt=
                          24, uadj=uadj,
                          scf=scf, mbase=0, mfmax=mfmax, mfmin=mfmin, tipm=tipm, nmf=0.15,
                          plwhc=plwhc, pxtemp1=pxtemp1, pxtemp2=pxtemp2)

        return swe

    def evaluation(self, validation=False):

        """ Observations """

        return self.test_true_obs if validation else self.cal_true_obs

    def objectivefunction(self, simulation, evaluation, params=None):

        """ Calculate objective """

        if not self.obj_func:
            like = rmse(evaluation, simulation)
        else:
            like = self.obj_func(evaluation, simulation)
        return like

def plot_results(sim_cal, obs_cal, sim_val, obs_val, cal_date, val_date, zarr_path):
    
    """Create calibration and validation plots."""

    plt.figure(figsize=(10, 6))
    # Plot Calibration Results
    plt.plot(cal_date, obs_cal, 'r.', markersize=3, label='Observed')
    plt.plot(cal_date, sim_cal, color='black', linestyle='solid', label='Simulated')
    # Plot Validation Results # TODO validation plot in a different color works but make it nicer
    #plt.plot(val_date, obs_val, 'g.', markersize=3, label='Observed (Test)')
    #plt.plot(val_date, sim_val, label='Simulated (Test)', color='orange', linestyle='solid')
    # Title and labels
    plt.title('Calibration Results - Beaver Reservoir Oregon') #FIXME use a csv to get the names automatically
    plt.xlabel('Date')
    plt.ylabel('SWE (mm)')
    plt.legend(loc='upper right')
    plt.grid(True)
    plt.savefig(f'plots/{str(zarr_path)[5:-5]}.png') #FIXME fixme???

def main(zarr_path, reps, split_ratio, savefig=False):

    """Calibration run"""

    locations = pd.read_csv('snotel_locations.csv')
    location_row = locations[locations['paths'] == zarr_path[5:-5]]
    latitude = location_row['latitude'].values[0]
    elevation = location_row['elevation'].values[0]

    setup = SpotSetup(zarr_path, latitude, elevation, spotpy.objectivefunctions.rmse, split_ratio=split_ratio)
    sampler = spotpy.algorithms.sceua(setup, dbname=f'model_runs/SCEUA_{zarr_path[5:-5]}', dbformat='csv', save_sim=False)     #TODO fix database name                               

    rep = reps

    sampler.sample(rep, ngs=7, kstop=5, peps=0.1, pcento=0.01)
    results = spotpy.analyser.load_csv_results(f'model_runs/SCEUA_{zarr_path[5:-5]}')

    # optimum parameters

    opt_param = spotpy.analyser.get_best_parameterset(results, maximize=False)
    np.savetxt(f'opt_params/{str(zarr_path)[5:-5]}.csv', opt_param, delimiter=",") 

    opt_pars = np.genfromtxt(f'opt_params/{str(zarr_path)[5:-5]}.csv', delimiter=',') 

    # test and calculate the nse

    sim_cal = setup.simulation(opt_pars)
    obs_cal = setup.evaluation(validation=False)

    sim_test = setup.simulation(opt_pars, validation=True) 
    obs_test = setup.evaluation(validation=True)

    metric = nse(obs_test, sim_test)
    cal_metric = nse(obs_cal, sim_cal)

    print(f'\nCalibration NSE: {cal_metric:.4f}\nValidation NSE: {metric:.4f}')

    if savefig:
        plot_results(sim_cal, obs_cal, sim_test, obs_test, setup.cal_date, setup.test_date, zarr_path)
    else: 
        pass

if __name__ == "__main__": #FIXME savefig argument
    parser = argparse.ArgumentParser(description='Run simulations.')
    parser.add_argument('zarr_path', type=str, help='Path to the Zarr file.')
    parser.add_argument('--reps', type=int, default=5000, help='Number of repetitions of the calibration algorithm.')
    parser.add_argument('--split_ratio', type=float, default=0.8, help='Train test split ratio (default=0.8).')
    parser.add_argument('--savefig', type=bool, default=False, help='Save plots.')
    

    args = parser.parse_args()
    main(args.zarr_path, args.reps, args.split_ratio, args.savefig)


