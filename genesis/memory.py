"""Bounded histories with online expert selection, using only past errors."""
from genesis.protocol import DECAY, LOSS_DECAY, WINDOWS


def check_bit(bit):
    if type(bit) is not int or bit not in (0, 1):
        raise ValueError("expected an integer bit")


class Discounted:
    def __init__(self):
        self.balance = 0.0

    def predict(self):
        return int(self.balance > 0)

    def observe(self, bit):
        check_bit(bit)
        self.balance = DECAY * self.balance + (2 * bit - 1)


class AdaptiveMemory:
    def __init__(self, fixed=None):
        if fixed is not None and fixed not in WINDOWS:
            raise ValueError("unknown fixed window")
        self.fixed = fixed
        self.history = []
        self.loss = [0.0] * len(WINDOWS)

    def active(self):
        if self.fixed is not None:
            return self.fixed
        return -min(zip(self.loss, (-w for w in WINDOWS)))[1]

    def vote(self, window):
        tail = self.history[-window:]
        return int(sum(tail) * 2 > len(tail))

    def predict(self):
        return self.vote(self.active())

    def observe(self, bit):
        check_bit(bit)
        for i, window in enumerate(WINDOWS):
            error = int(self.vote(window) != bit)
            self.loss[i] = LOSS_DECAY * self.loss[i] + error
        self.history.append(bit)
        if len(self.history) > max(WINDOWS):
            self.history.pop(0)
