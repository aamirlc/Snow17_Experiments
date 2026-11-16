""" Snow modeling utilities """

import numpy as np

def nse(observations, simulation):

    """Calulate NSE"""

    observations = np.asarray(observations, dtype=float)
    simulation = np.asarray(simulation, dtype=float)
    numerator = np.sum((observations - simulation) ** 2)
    # NSE is defined relative to the mean of the OBSERVATIONS (Nash & Sutcliffe 1970)
    denominator = np.sum((observations - np.mean(observations)) ** 2)

    return 1 - numerator/denominator


def kge(observations, simulation):

    """Kling-Gupta efficiency (Gupta et al. 2009)"""

    obs = np.asarray(observations, dtype=float)
    sim = np.asarray(simulation, dtype=float)
    r = np.corrcoef(obs, sim)[0, 1]
    alpha = np.std(sim) / np.std(obs)
    beta = np.mean(sim) / np.mean(obs)
    return 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)


def rmse(observations, simulation):

    """Root mean square error"""

    d = np.asarray(observations, dtype=float) - np.asarray(simulation, dtype=float)
    return float(np.sqrt(np.mean(d ** 2)))


def bias(observations, simulation):

    """Mean bias, simulation minus observation"""

    return float(np.mean(np.asarray(simulation, dtype=float) - np.asarray(observations, dtype=float)))
