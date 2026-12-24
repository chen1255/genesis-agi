"""E005b frozen protocol parameters (action-conditioned dynamic world model & online planning).
Never pass seed, regime boundary, scenario, or true transition probabilities to non-oracle models.
"""
import math

# Strictly disjoint seed partitions across the entire project:
# E001: 0..99 | E002: DEV 100..149, TEST 1000..1199
# E003: DEV 2000..2049, TEST 3000..3199 | E004: DEV 4000..4049, TEST 5000..5199
# E005a: DEV 6000..6049, TEST 7000..7199 | E005b: DEV 8000..8049, TEST 8100..8299
# Sandbox (exploratory only): 9000..9049
SANDBOX = range(9000, 9050)
DEV = range(8000, 8050)
TEST = range(8100, 8300)

# 3x6 toroidal grid (18 states, 3 exact checkerboard-mod-3 zones of 6 cells each, zero wall ambiguity)
ROWS = 3
COLS = 6
N_STATES = ROWS * COLS
N_ZONES = 3
N_ACTIONS = 4
N_MOVES = 5  # 0=stay, 1=N(-1,0), 2=S(+1,0), 3=E(0,+1), 4=W(0,-1)
DELTAS = ((0, 0), (-1, 0), (1, 0), (0, 1), (0, -1))
ZONE_OF = tuple((r + c) % N_ZONES for r in range(ROWS) for c in range(COLS))
NEXT_STATE = tuple(
    tuple(((r + dr) % ROWS) * COLS + ((c + dc) % COLS) for dr, dc in DELTAS)
    for r in range(ROWS)
    for c in range(COLS)
)

# Canonical map layout before per-seed toroidal shift:
# Start=(0,0), Goal=(1,3) [dist 4], 4 hazards guarding N/S/W of goal + corridor
CANON_START = (0, 0)
CANON_GOAL = (1, 3)
CANON_HAZARDS = ((0, 3), (2, 3), (1, 2), (0, 5))

# Canonical direction bijections over cardinal moves {1:N, 2:S, 3:E, 4:W}
PERM_ID = (1, 2, 3, 4)
PERM_INV = (2, 1, 4, 3)
PERM_R90 = (3, 4, 2, 1)
PERM_R270 = (4, 3, 1, 2)

# Symmetric 3-zone 4-source physics schedule:
# - Every (zone, action) slot (12/12) has exact consensus count:
#     related=2/4 (unique strict argmax), revisit=1/4 (zero consensus argmax bonus),
#     unrelated=1/4, inverted=0/4 (zero shortcut from any source regime).
# - Agreements (of 12) with S1..S4:
#     related=[0,8,8,8], unrelated=[0,4,4,4], inverted=[0,0,0,0], revisit=[12,0,0,0].
SRC_CANON = (
    (PERM_R90, PERM_R90, PERM_R90),     # S1 (revisited in revisit)
    (PERM_R270, PERM_ID, PERM_ID),      # S2
    (PERM_ID, PERM_R270, PERM_ID),      # S3
    (PERM_ID, PERM_ID, PERM_R270),      # S4
)
TGT_CANON = {
    "related": (PERM_ID, PERM_ID, PERM_ID),
    "unrelated": (PERM_R270, PERM_R270, PERM_R270),
    "inverted": (PERM_INV, PERM_INV, PERM_INV),
    "revisit": (PERM_R90, PERM_R90, PERM_R90),
}
SCENARIOS = ("related", "unrelated", "inverted", "revisit")

# Stochastic transition dynamics, horizon, rewards, and unseen probe evaluation
P_MAIN = 0.80
P_SLIP = 0.05  # 0.80 + 4*0.05 = 1.00; exact Oracle 1-step entropy = 0.77766 nats everywhere
SRC_LEN = 120  # 4 * 120 = 480 source transitions
TGT_LEN = 120
EARLY = 40
ROLLOUT_H = 5
N_PROBE = 20
GAMMA = 0.90
H_PLAN = 6
STEP_COST = -0.02
GOAL_REW = 1.0
HAZ_REW = -1.0

# Fixed quantization, clipping, and binary state budget
STATE_BYTES = 640
Q_CNT = 64
MAX_CNT = 65535 / Q_CNT
Q_VAL_CLIP = 16.0
Q_VAL_SCALE = 1024
SIMPLEX_SCALE = 255
ALPHA_SMOOTH = 0.20

# Fixed structural constants for GatedWorld
GATED_LR_SLOW = 0.05
GATED_P_NULL = 0.35
GATED_MULT_C = 0.80
GATED_LLR_HEADROOM = 3.0
GATED_LLR_MARGIN = 1.5
GATED_KAPPA = 8.0
GATED_SLOW_KAPPA_MULT = 0.65
GATED_MAX_SKILLS = 4
GATED_TAU_FAST = 4
GATED_TAU_GLOBAL = 6
GATED_TAU_EP = 8
GATED_WARMUP_ZONE = 6
GATED_WARMUP_EP = 55
GATED_DEDUP_TV = 0.22

# Frozen DEV hyperparameter grids (maximizing 4-scenario early-40 interactive task return)
MF_LR_GRID = (0.25, 0.40)
MF_CEXP_GRID = (0.20, 0.40)
SCRATCH_CEXP_GRID = (0.15, 0.25, 0.35)
DECAY_GRID = (0.90, 0.93, 0.95, 0.97)
DECAY_CEXP_GRID = (0.20, 0.35)
GATED_DECAY_GRID = (0.99, 0.995)
GATED_LGATE_GRID = (2.2, 2.6)
GATED_CEXP_GRID = (0.20, 0.35)
