"""Frozen E021 protocol: 8 KB 4-Domain Surplus-Only Conviction-Triggered Conditional Honeypot
& De-Biased Tier-3 Heterogeneous Human Team L2D.

Committed strictly BEFORE any E021 model, experiment, or test code exists.
Synthesizes E020's dual empirical discoveries on the exact same 81,600-step 4-domain 3-tier
team benchmark (`M = 3`: rotating cheap specialists H0/H1 `c=0.15, B=10%` each + expensive
scarce Senior Chief generalist H2 `c=0.55, B=5%, eta=2%`; total `B=25%`, `D=10`, `5x` critical
risk, `<= 8,192 B` binary state cap `b"GL"` v1, exact worst-case rialto `8,090 B`):

  1. Surplus-Only Token Guard (`tokens[m] >= TOKEN_TARGET[m] + 1.0`):
     - Guarantees `tokens_after[m] >= TOKEN_TARGET[m]`, creating mathematically ZERO upward
       pressure on PI shadow price `lam_dual[m]` and preserving the full target reserve
       (`4 / 4 / 2` tokens) for immediate 5x-critical escalations.
     - Automatically unlocks instant surplus rescue whenever a desk is falsely convicted or
       locked out (since its idle bucket naturally fills to `TOKEN_CAP[m] = 2 * TOKEN_TARGET[m]`).
  2. Symmetric Conviction-Triggered / Low-Evidence Gate (`+0 B`, zero desk-index hardcoding):
     - `needs_hp(m) = ((eta_bar[m] > 0.14) and (min_k eb_eta[m][k] > 0.14)) or (h_bar[m] < 1.50)`
     - Healthy specialists (`min_k ~ 0.04`) and healthy Chief (`eta_bar ~ 0.06`) pay 0% honeypot
       tax, while any suspected-convicted desk receives fast `HP_PERIOD = 120` routine spot-checks
       from strictly idle surplus tokens until calibrated.
"""

from __future__ import annotations

from genesis import protocol20 as p20
from genesis.protocol10 import MultiClassDatasetSpec

# --- Reuse exact E019/E020 4 real-world streams (81,600 held-out TEST steps) & 3-Tier environment ---
DATASETS: tuple[MultiClassDatasetSpec, ...] = p20.DATASETS
DATASET_MAP: dict[str, MultiClassDatasetSpec] = p20.DATASET_MAP
DATASET_NAMES: tuple[str, ...] = p20.DATASET_NAMES
DATASET_IDS: dict[str, int] = p20.DATASET_IDS
SPLIT_IDS: dict[str, int] = p20.SPLIT_IDS

M_HUMANS: int = p20.M_HUMANS
DEFER_H0: int = p20.DEFER_H0
DEFER_H1: int = p20.DEFER_H1
DEFER_H2: int = p20.DEFER_H2
defer_action = p20.defer_action
defer_expert_index = p20.defer_expert_index

COST_REVIEW_BY_HUMAN: tuple[float, float, float] = p20.COST_REVIEW_BY_HUMAN
COST_ROUTINE: float = p20.COST_ROUTINE
COST_CRITICAL: float = p20.COST_CRITICAL
critical_classes = p20.critical_classes
class_miss_weights = p20.class_miss_weights

SHIFT_PERIOD: int = p20.SHIFT_PERIOD
ETA_SPEC: float = p20.ETA_SPEC
ETA_WEAK: float = p20.ETA_WEAK
ETA_CHIEF: float = p20.ETA_CHIEF
true_tier3_eta_matrix = p20.true_tier3_eta_matrix
sample_tier3_label = p20.sample_tier3_label  # Identical 0xE19 channel for 100% controlled E019/E020/E021 comparison!

BUDGET_PER_HUMAN: tuple[float, float, float] = p20.BUDGET_PER_HUMAN
TOKEN_INIT: tuple[float, float, float] = p20.TOKEN_INIT
TOKEN_CAP: tuple[float, float, float] = p20.TOKEN_CAP
TOKEN_TARGET: tuple[float, float, float] = p20.TOKEN_TARGET
HUMAN_DELAY: int = p20.HUMAN_DELAY
PERIODIC_MOD: int = p20.PERIODIC_MOD
PERIODIC_SLOTS: tuple[int, ...] = p20.PERIODIC_SLOTS
PERIODIC_RR_CYCLE: tuple[int, ...] = p20.PERIODIC_RR_CYCLE
max_allowed_per_human_rate = p20.max_allowed_per_human_rate

# --- E021 De-Biased BMA Monitor Constants ---
MON_ETA_INIT: float = p20.MON_ETA_INIT
MON_ETA_MIN: float = p20.MON_ETA_MIN
MON_ETA_MAX: float = p20.MON_ETA_MAX

MON_GAMMA: float = p20.MON_GAMMA
MON_H_PRIOR: float = p20.MON_H_PRIOR
MON_H_STEP_CAP: float = p20.MON_H_STEP_CAP
MON_H_MAX: float = p20.MON_H_MAX
MON_STEP_CLIP: float = p20.MON_STEP_CLIP
MON_IDLE_H_DECAY: float = p20.MON_IDLE_H_DECAY

MON_H_BAR_GAMMA: float = p20.MON_H_BAR_GAMMA
MON_H_BAR_MAX: float = p20.MON_H_BAR_MAX
MON_H_BAR_PRIOR: float = p20.MON_H_BAR_PRIOR
MON_STEP_CLIP_BAR: float = p20.MON_STEP_CLIP_BAR
MON_IDLE_BAR_DECAY: float = p20.MON_IDLE_BAR_DECAY
MON_G_GEN_INIT: float = p20.MON_G_GEN_INIT
MON_ALPHA_GEN: float = p20.MON_ALPHA_GEN
MON_KAPPA_0: float = p20.MON_KAPPA_0
MON_KAPPA_0_E019: float = p20.MON_KAPPA_0_E019
MON_H_BAR_SHRINK: float = p20.MON_H_BAR_SHRINK

MON_AUD_WPOW: float = p20.MON_AUD_WPOW
MON_AUD_PFULL: float = p20.MON_AUD_PFULL
MON_LCB_C: float = p20.MON_LCB_C
MON_LCB_C_E019: float = p20.MON_LCB_C_E019
MON_LCB_C_FLAT_E018: float = p20.MON_LCB_C_FLAT_E018
MON_EM_SHRINK: float = p20.MON_EM_SHRINK
MON_EPS_AUDIT: float = p20.MON_EPS_AUDIT
MON_BETA_AUD_CAP: float = p20.MON_BETA_AUD_CAP
MON_MIN_AUT: int = p20.MON_MIN_AUT
MON_MIN_ACC: float = p20.MON_MIN_ACC
MON_ACC_EMA_FLOOR: float = p20.MON_ACC_EMA_FLOOR
SKETCH_CLEAN_POST_MIN: float = p20.SKETCH_CLEAN_POST_MIN

# --- E021 Surplus-Only Conviction-Triggered Conditional Honeypot Constants (+0 B over E020) ---
HP_PERIOD: int = 120            # Faster conditional rescue cooldown (healthy desks pay 0% regardless!)
HP_PERIOD_E020: int = p20.HP_PERIOD  # 200 preserved verbatim for fair e020_uncond_hp_tier3 benchmark
HP_INIT_CD: int = p20.HP_INIT_CD
HP_TAU_FIRE: float = p20.HP_TAU_FIRE    # 0.78 minimum AI confidence for routine spot-check
HP_TAU_RESET: float = p20.HP_TAU_RESET  # 0.60 organic confident review resets desk m's watchdog
HP_TOK_RESERVE: float = 1.0     # Surplus guard: tokens[m] >= TOKEN_TARGET[m] + 1.0 (zero PI upward shock!)
HP_TOK_FRAC_E020: float = p20.HP_TOK_FRAC  # 0.50 preserved verbatim for fair e020_uncond_hp_tier3 benchmark
HP_TAU_SUSP: float = 0.14       # Suspected conviction threshold (eta_bar > 0.14 AND min_k eb_eta > 0.14)
HP_H_UNC_MIN: float = 1.50      # Low generalist evidence threshold (h_bar < 1.50)

# Legacy E017 scalar-monitor constants preserved verbatim
SCALAR_GAMMA: float = p20.SCALAR_GAMMA
SCALAR_H_PRIOR: float = p20.SCALAR_H_PRIOR
SCALAR_STEP_CLIP: float = p20.SCALAR_STEP_CLIP
SCALAR_EPS_AUDIT: float = p20.SCALAR_EPS_AUDIT

# --- PI Queue Controllers, Temp Scaler, and 8 KB Binary State Codec (`b"GL"` v1) ---
DUAL_MIN: float = p20.DUAL_MIN
DUAL_MAX_RISK: float = p20.DUAL_MAX_RISK
PI_KP_RATIO: float = p20.PI_KP_RATIO

TEMP_GAMMA: float = p20.TEMP_GAMMA
TEMP_LR: float = p20.TEMP_LR
TEMP_LAM: float = p20.TEMP_LAM
TEMP_L2_RATE: float = p20.TEMP_L2_RATE
TEMP_THETA_CLIP: float = p20.TEMP_THETA_CLIP
TEMP_INV_1MP_CLIP: float = p20.TEMP_INV_1MP_CLIP

ENT_KEY_MIN_FLOOR: int = p20.ENT_KEY_MIN_FLOOR
ent_key_min = p20.ent_key_min

STATE_CAP_BYTES: int = 8192
STATE_MAGIC: bytes = b"GL"
STATE_VERSION: int = 1

WEIGHT_CLIP: float = p20.WEIGHT_CLIP
WEIGHT_QUANT_SCALE: float = p20.WEIGHT_QUANT_SCALE
LOGIT_QUANT_SCALE: float = p20.LOGIT_QUANT_SCALE
NEWTON_L2_RATE: float = p20.NEWTON_L2_RATE
QUAD_CLIP: float = p20.QUAD_CLIP
PROB_EPS: float = p20.PROB_EPS
DIM_REF: float = p20.DIM_REF

RFF_NUM_PAIRS: int = p20.RFF_NUM_PAIRS
RFF_SCALE: float = p20.RFF_SCALE
ENTITY_BUCKETS: int = p20.ENTITY_BUCKETS
ENTITY_GAMMA: float = p20.ENTITY_GAMMA
ENTITY_PRIOR_M: float = p20.ENTITY_PRIOR_M

MB_LR_LIN_FAST: float = p20.MB_LR_LIN_FAST
MB_GAMMA_LIN_FAST: float = p20.MB_GAMMA_LIN_FAST
MB_LAM0_LIN_FAST: float = p20.MB_LAM0_LIN_FAST
MB_LR_LIN_SLOW: float = p20.MB_LR_LIN_SLOW
MB_GAMMA_LIN_SLOW: float = p20.MB_GAMMA_LIN_SLOW
MB_LAM0_LIN_SLOW: float = p20.MB_LAM0_LIN_SLOW
MB_GAMMA_CF: float = p20.MB_GAMMA_CF
MB_GAMMA_CS: float = p20.MB_GAMMA_CS
MB_LR_CS_RATIO: float = p20.MB_LR_CS_RATIO
MB_LR_ENT: float = p20.MB_LR_ENT
MB_GAMMA_ENT: float = p20.MB_GAMMA_ENT
MB_LAM0_ENT: float = p20.MB_LAM0_ENT
MB_ALPHA_SHARE: float = p20.MB_ALPHA_SHARE
NL_L2D_GAMMA: float = p20.NL_L2D_GAMMA

# --- Identical Symmetric 12-Config DEV Selection Grids (100% controlled comparison with E019/E020) ---
LIN_LR_GRID: tuple[float, ...] = p20.LIN_LR_GRID
LIN_GAMMA_GRID: tuple[float, ...] = p20.LIN_GAMMA_GRID
LIN_ETA_GRID: tuple[float, ...] = p20.LIN_ETA_GRID

GATED_LIN_LR_GRID: tuple[float, ...] = p20.GATED_LIN_LR_GRID
GATED_LIN_GAMMA_FAST_GRID: tuple[float, ...] = p20.GATED_LIN_GAMMA_FAST_GRID
GATED_LIN_ETA_GRID: tuple[float, ...] = p20.GATED_LIN_ETA_GRID

NL_LR_GRID: tuple[float, ...] = p20.NL_LR_GRID
NL_LAM0_GRID: tuple[float, ...] = p20.NL_LAM0_GRID
NL_ETA_GRID: tuple[float, ...] = p20.NL_ETA_GRID

MODREP_LR_NL_GRID: tuple[float, ...] = p20.MODREP_LR_NL_GRID
MODREP_LAM0_NL_GRID: tuple[float, ...] = p20.MODREP_LAM0_NL_GRID
MODREP_ETA_GRID: tuple[float, ...] = p20.MODREP_ETA_GRID

# --- Pre-Registered 22-Model Evaluation Suite (21 causal + 1 non-causal oracle upper bound) ---
MODEL_NAMES: tuple[str, ...] = (
    "never_abstain_argmax",
    "periodic_25_rr",
    "lin_tier3_chp_pi",
    "gated_lin_tier3_chp",
    "nl_tier3_chp_shared",
    "nl_tier3_chp_per_stream",
    "gated_off",
    "e016_naive_tier3",
    "e017_scalar_tier3",
    "e018_flat_tier3",
    "e019_bma_tier3",
    "e020_uncond_hp_tier3",
    "gated_no_honeypot",
    "gated_static_comp",
    "gated_no_chief",
    "gated_defer_only",
    "gated_denoise_only",
    "gated_fixed_chow",
    "gated_nocont",
    "gated_noent",
    "gated_tier3_chp_pi",
    "oracle_tier3_router",
)

# --- Pre-Registered Statistical Thresholds (Paired Block dCost = cand - ref; NEGATIVE favors candidate) ---
CI_Z: float = 1.96
C1_LIN_MAX_STREAM_REGRESSION: float = 0.015
C1_NL_MAX_STREAM_REGRESSION: float = 0.010
C3_MAX_CHIEF_ETA_HAT: float = 0.15
C3_MIN_CHIEF_UTIL_PCT: float = 2.5
C3_MIN_COMP_SEPARATION: float = 0.15
C3_MIN_GEN_SPEC_GAP: float = 0.15
C3_MIN_SPEC_ROUTING_GAIN_PP: float = 5.0
