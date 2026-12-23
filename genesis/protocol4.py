"""E004 frozen protocol parameters. Never pass seed, task boundary, or scenario to non-oracle models."""
import math

# Strictly disjoint seed partitions across the entire project:
# E001: 0..99 | E002: DEV 100..149, TEST 1000..1199
# E003: DEV 2000..2049, TEST 3000..3199 | Sandbox: 9000..9049
SANDBOX = range(9000, 9050)
DEV = range(4000, 4050)
TEST = range(5000, 5200)

# Context and stream geometry
DIM = 12
BETA = 2.8
SRC_LEN = 160
TGT_LEN = 120
EARLY = 40
SCENARIOS = ("related", "unrelated", "inverted", "revisit")

# Exact feature-exposure-balanced canonical templates (D=12):
# - Exposure of every coordinate j=0..11 across S1..S4 is identically 4/4 (640/640 steps).
# - Column sum S1+S2+S3+S4 is identically (+2, ..., +2) on all 12 coordinates.
# - revisit (S1) has exact dot(S1, mean) = 0 (zero feature-mean bonus) and dot(S1, S2/S3/S4) = -4.
# - related is unseen with cos(mean) = +1.0 and dots(S1..S4) = [0, +8, +8, +8].
# - unrelated is unseen with exact dots(S1..S4) = [0, 0, 0, 0] and dot(mean) = 0.
# - inverted is unseen with cos(mean) = -1.0, dots(S1..S4) = [0, -8, -8, -8], and exact zero overlap with S1.
SRC_TEMPLATES = (
    (1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1),  # S1 (revisited in revisit)
    (-1, -1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),      # S2
    (1, 1, -1, -1, 1, 1, 1, 1, 1, 1, 1, 1),      # S3
    (1, 1, 1, 1, -1, -1, 1, 1, 1, 1, 1, 1),      # S4
)
TGT_TEMPLATES = {
    "related": (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    "unrelated": (1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1),
    "inverted": (-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1),
    "revisit": (1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1),
}

# Fixed quantization, clipping, and binary state budget
STATE_BYTES = 256
W_CLIP = 4.0
Q_SCALE = 1024
LOGIT_CLIP = 20.0

# Pinned nocontext baseline decay (matches E002/E003 Discounted)
NOCONTEXT_DECAY = 0.95

# Fixed structural constants for GatedMemory
GATED_LR_FAST = 0.10
GATED_LR_SLOW = 0.015
GATED_DECAY_SLOW = 1.0
GATED_MAX_SKILLS = 4
GATED_LLR_HIT = math.log(0.78 / 0.50)
GATED_LLR_MISS = math.log(0.22 / 0.50)
GATED_LLR_HEADROOM = 0.8
GATED_TAU_EP = 5
GATED_WARMUP_FAST = 25
GATED_WARMUP_EP = 60
GATED_SKILL_NORM = 2.0
GATED_DEDUP_COS = 0.72
GATED_MIN_NORM = 0.25
GATED_MIN_SAVE_NORM = 0.40

# Frozen DEV hyperparameter grids (comparable search budgets)
SCRATCH_LR_GRID = (0.04, 0.08, 0.12, 0.16)
NAIVE_LR_GRID = (0.04, 0.08, 0.12, 0.16)
NAIVE_DECAY_GRID = (0.94, 0.96, 0.98, 0.995, 1.0)
GATED_DECAY_GRID = (0.94, 0.96, 0.98)
GATED_LGATE_GRID = (2.0, 2.4, 2.8)
GATED_TAU_GRID = (3, 4)
