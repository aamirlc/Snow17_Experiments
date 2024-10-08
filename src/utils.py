""" Snow modeling utilities """

import numpy as np

def nse(observations, simulation):

    """Calulate the NSE metric"""

    numerator = np.sum((observations - simulation) ** 2)
    denominator = np.sum((observations - np.mean(simulation)) ** 2)

    return 1 - numerator/denominator
