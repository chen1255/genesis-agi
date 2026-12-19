"""E002 frozen parameters. Never pass seed, time or scenario to predictors."""
DEV = range(100, 150)
TEST = range(1000, 1200)
SCENARIOS = ("stable", "abrupt", "gradual", "return")
LENGTH = 600
FIRST = (160, 240)
SECOND = (380, 460)
RAMP = 80
EARLY = 40
MAJORITY = 0.65
WINDOWS = (5, 21, 51)
DECAY = 0.95
LOSS_DECAY = 0.94
