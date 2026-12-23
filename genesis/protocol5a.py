"""E005a frozen protocol parameters (partial-feedback contextual bandit).
Never pass seed, task boundary, scenario, or unchosen-arm rewards to non-oracle models.
"""
import math

# Strictly disjoint seed partitions across the entire project:
# E001: 0..99 | E002: DEV 100..149, TEST 1000..1199
# E003: DEV 2000..2049, TEST 3000..3199 | E004: DEV 4000..4049, TEST 5000..5199
# Sandbox: 9000..9049 | E005a: DEV 6000..6049, TEST 7000..7199
SANDBOX = range(9000, 9050)
DEV = range(6000, 6050)
TEST = range(7000, 7200)

# Contextual bandit geometry: 4 arms x 6 binary features (regular simplex!)
K_ARMS = 4
DIM = 6
BETA = 2.4
SRC_LEN = 200
TGT_LEN = 120
EARLY = 40
SCENARIOS = ("related", "unrelated", "inverted", "revisit")

# Regular simplex base vectors in R^6: ||B_a||^2 = 6, dot(B_a, B_b) = -2 for all a != b.
# Guarantees identical Bayes Oracle ceiling (~87.60%) and exact 50.00% random/nocontext floor across all tasks.
ARM_BASE = (
    (1, 1, 1, 1, 1, 1),
    (1, 1, -1, -1, -1, -1),
    (-1, -1, 1, 1, -1, -1),
    (-1, -1, -1, -1, 1, 1),
)

# Balanced 4-source task masks:
# - Every (arm, feature) entry has exact 4/4 exposure across S1..S4 and uniform column sum +2.
# - revisit (S1) has exact dot(W_rev, W_mean) = 0 (zero feature-mean bonus) and dot(W_rev, S2/S3/S4) = -8.
# - related is unseen with cos(W_rel, W_mean) = +1.0 and dots(S1..S4) = [0, +16, +16, +16].
# - inverted is unseen with cos(W_inv, W_mean) = -1.0, dots(S1..S4) = [0, -16, -16, -16], and exact 0 dot with S1.
# - unrelated uses an exact simplex-preserving permutation+sign map with dots(S1..S4) = [0, 0, 0, 0].
SRC_MASKS = (
    (1, 1, 1, -1, -1, -1),  # S1 (revisited in revisit)
    (-1, 1, 1, 1, 1, 1),    # S2
    (1, -1, 1, 1, 1, 1),    # S3
    (1, 1, -1, 1, 1, 1),    # S4
)
UNREL_PERM = (2, 3, 0, 1, 4, 5)
UNREL_SIGNS = (-1, -1, -1, -1, -1, 1)

# Fixed quantization, clipping, and binary state budget
STATE_BYTES = 512
W_CLIP = 4.0
Q_SCALE = 1024
LOGIT_CLIP = 20.0

# Pinned nocontext baseline (Garivier-Moulines Discounted UCB ignoring context)
NOCONTEXT_DECAY = 0.95
NOCONTEXT_UCB = 0.50

# Fixed structural constants for GatedBandit
GATED_LR_FAST = 0.32
GATED_UCB = 0.15
GATED_LR_SLOW = 0.05
GATED_DECAY_SLOW = 1.0
GATED_MAX_SKILLS = 4
GATED_LLR_HIT = math.log(0.80 / 0.50)
GATED_LLR_MISS = math.log(0.20 / 0.50)
GATED_LLR_HEADROOM = 0.8
GATED_MULT_C = 0.6
GATED_TAU_EP = 6
GATED_WARMUP_FAST = 25
GATED_WARMUP_EP = 80
GATED_SKILL_NORM = 4.0
GATED_DEDUP_COS = 0.72
GATED_MIN_NORM = 0.50
GATED_MIN_SAVE_NORM = 0.80

# Frozen DEV hyperparameter grids (minimizing 4-scenario early-40 expected cumulative regret)
SCRATCH_LR_GRID = (0.15, 0.25, 0.35, 0.50)
SCRATCH_UCB_GRID = (0.15, 0.30, 0.50)
NAIVE_LR_GRID = (0.15, 0.25, 0.35)
NAIVE_DECAY_GRID = (0.94, 0.96, 0.98, 0.995, 1.0)
NAIVE_UCB_GRID = (0.15, 0.30)
GATED_DECAY_GRID = (0.95, 0.97, 0.985)
GATED_LGATE_GRID = (1.6, 2.0, 2.4)
GATED_TAU_GRID = (3, 4)
