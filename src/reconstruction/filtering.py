import numpy as np
from scipy.signal import savgol_filter

def moving_average(data, window_size):
    kernel = np.ones(window_size) / window_size
    filtered_data = np.convolve(data, kernel, mode="valid")
    return filtered_data

def savitzky_golay(data, window_size, polyorder):
    filtered_data = savgol_filter(data, window_size, polyorder)
    return filtered_data