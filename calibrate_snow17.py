import os
import spotpy
import numpy as np
import pandas as pd

from src.snow17 import snow17

from matplotlib import pyplot as plt
from spotpy.parameter import Uniform
from spotpy.objectivefunctions import rmse


class spot_setup(object):
    
    scf = Uniform(low=0.1, high=2)
    mfmax = Uniform(low=0.1, high=1.5)
    mfmin = Uniform(low=0.01, high=1.0)
    #uadj = 0.04 set constant
    nmf = Uniform(low=0.1, high=0.5)
    tipm = Uniform(low=0.01, high=1.0) # Anderson 2006
    pxtemp = Uniform(low=0, high=2)
    #mbase = 1.0 set constant
    plwhc = Uniform(low=0.01, high=0.4) # Anderson 2006
    pxtemp1 = Uniform(low=-2, high=1)
    pxtemp2 = Uniform(low=1, high=2)
    
    def __init__(self, zarr_path, obj_func=None):
        self.obj_func = obj_func
        self.pr, self.tair = [], []
        self.date, self.trueObs = [], []

        # Load the zarr data

        #climatefile = xr.open_zarr(zarr_path).to_dataframe()
        
        climatefile = open("331_OR.csv", "r")
        headerline =  climatefile.readline()[:-1]

        self.delimiter = ","
        self.header = headerline.split(self.delimiter)
        for line in climatefile:
            values = line.strip().split(self.delimiter)
            self.date.append(pd.to_datetime(str(values[0])).to_pydatetime())
            self.pr.append(float(str(values[1])))
            self.tair.append(float(str(values[2])))
            self.trueObs.append(float(str(values[-1])))
        climatefile.close()

        total_size = len(self.trueObs)
        split_index = int(total_size * 0.8)  # 80% for calibration
        
        self.calibration_data = {
            'date': self.date[:split_index],
            'pr': self.pr[:split_index],
            'tair': self.tair[:split_index],
            'trueObs': self.trueObs[:split_index],
        }
        
        self.validation_data = {
            'date': self.date[split_index:],
            'pr': self.pr[split_index:],
            'tair': self.tair[split_index:],
            'trueObs': self.trueObs[split_index:],
        }

    def simulation(self, x):
        scf, mfmax, mfmin, nmf, tipm, pxtemp, plwhc, pxtemp1, pxtemp2 = x
        swe, out = snow17(self.calibration_data['date'], self.calibration_data['pr'], self.calibration_data['tair'], lat=45, elevation=1560, dt=
                          24, scf=scf, rvs=1,
                          uadj=0.04, mbase=1, mfmax=mfmax, mfmin=mfmin, tipm=tipm, nmf=nmf,
                          plwhc=plwhc, pxtemp=pxtemp, pxtemp1=pxtemp1, pxtemp2=pxtemp2)

        return swe[366*2:]

    def evaluation(self):
        return self.calibration_data['trueObs'][366*2:]

    def objectivefunction(self, simulation, evaluation, params=None):
        if not self.obj_func:
            like = rmse(evaluation, simulation)
        else:
            like = self.obj_func(evaluation, simulation)
        return like


# +
spot_setup = spot_setup(spotpy.objectivefunctions.rmse)
sampler=spotpy.algorithms.sceua(spot_setup, dbname='SCEUA', dbformat='csv')

rep = 5000
sampler.sample(rep, ngs=7, kstop=3, peps=0.1, pcento=0.1)
results = spotpy.analyser.load_csv_results('SECUA')
# -

results = spotpy.analyser.load_csv_results('SCEUA')

bestindex, bestobjf = spotpy.analyser.get_minlikeindex(results)

best_model_run = results[bestindex]

fields=[word for word in best_model_run.dtype.names if word.startswith('sim')]
best_simulation = list(best_model_run[fields])

fig= plt.figure(figsize=(16,9))
ax = plt.subplot(1,1,1)
ax.plot(best_simulation,color='black',linestyle='solid', label='Best objf.='+str(bestobjf))
ax.plot(spot_setup.evaluation(),'r.',markersize=3, label='Observation data')

results = spotpy.analyser.load_csv_results('SCEUA')

spotpy.analyser.get_best_parameterset(results, maximize=False)

# +
bestindex, bestobjf = spotpy.analyser.get_minlikeindex(results)
best_model_run = results[bestindex]

fields=[word for word in best_model_run.dtype.names if word.startswith('sim')]
best_simulation = list(best_model_run[fields])
# -

fig= plt.figure(figsize=(16,9))
ax = plt.subplot(1,1,1)
ax.plot(best_simulation,color='black',linestyle='solid', label='Simulation')
ax.plot(spot_setup.evaluation(),'r.',markersize=3, label='Observation')
plt.xlabel('Number of Observation Points')
plt.ylabel ('SWE (m)')
plt.legend(loc='upper right')
#fig.savefig('SCEUA_best_modelrun.png',dpi=300)


