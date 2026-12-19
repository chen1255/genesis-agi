"""Online binary predictors. Each observation arrives after a prediction."""
from collections import deque


class Frequency:
    def __init__(self, window=None):
        if window is not None and (type(window) is not int or window < 1):
            raise ValueError("window must be a positive integer or None")
        self.window = window
        self.recent = deque()
        self.ones = self.count = 0

    def predict(self):
        # Fixed tie rule for all methods, including the empty state.
        return int(2 * self.ones > self.count)

    def observe(self, bit):
        if bit not in (0, 1):
            raise ValueError("expected binary observation")
        if self.window is not None:
            if self.count == self.window:
                self.ones -= self.recent.popleft()
                self.count -= 1
            self.recent.append(bit)
        self.count += 1
        self.ones += bit


class Constant:
    def predict(self):
        return 0

    def observe(self, bit):
        pass
