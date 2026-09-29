SUPPORTED_SAMPLE_RATES = (100, 50, 25, 10, 5)

def sample_period(sample_rate_hz):
    if sample_rate_hz not in SUPPORTED_SAMPLE_RATES:
        raise ValueError("Unsupported sample rate")

    return 1.0 / sample_rate_hz

class SensorSampler:
    def __init__(self, sample_rate_hz):
        self.sample_rate_hz = sample_rate_hz
        self.period = sample_period(sample_rate_hz)
        self.next_sample_time = self.period

    def should_sample(self, current_time):
        if current_time >= self.next_sample_time:
            self.next_sample_time += self.period
            return True

        return False