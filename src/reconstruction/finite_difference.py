import numpy as np
from src.reconstruction.filtering import moving_average, savitzky_golay

def finite_difference(position, dt):
    delta_position = np.diff(position)
    velocity = delta_position / dt
    return velocity