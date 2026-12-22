import math


class SplitMix64:
    """Dataset-only stream matching the C++ deterministic generator, including Box-Muller."""

    def __init__(self, seed: int):
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**64:
            raise ValueError("seed must be a uint64 integer")
        self.state = seed

    def uniform(self):
        mask = 2**64 - 1
        self.state = (self.state + 0x9E3779B97F4A7C15) & mask
        value = self.state
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
        value ^= value >> 31
        return (value >> 11) / 2**53

    def gaussian(self):
        first = max(self.uniform(), 1e-12)
        second = self.uniform()
        return math.sqrt(-2 * math.log(first)) * math.cos(2 * math.pi * second)
