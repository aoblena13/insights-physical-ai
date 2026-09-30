import numpy as np


class Quantizer:
    def __init__(self, step):
        self.step = step

    def quantize(self, value):
        return np.round(value / self.step) * self.step