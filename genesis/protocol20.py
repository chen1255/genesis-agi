"""Frozen E020 protocol: 8 KB 4-Domain Honeypot Spot-Check & Confidence-Gated De-Biased
Self-Auditing for 3-Tier Heterogeneous Human Teams.

Committed strictly BEFORE any E020 model, experiment, or test code exists.
Directly resolves E019's "Active-Escalation Selection-Bias Conviction Paradox" on the exact
same 81,600-step 4-domain 3-tier heterogeneous human team benchmark (`M = 3`: rotating cheap
specialists H0/H1 `c=0.15, B=10%` each + expensive scarce Senior Chief generalist H2 `c=0.55,
B=5%, eta=2%`; total `B=25%`, `D=10`, `5x` critical risk, `<= 8,192 B` binary state cap `b"GK"` v1):

  1. Decoupling Decision Utility from Audit Information (Zero Clean Labels, +3 B Total):
     - Decision utility peaks when AI is UNCERTAIN (hard critical tail escalations);
     - Audit information peaks when AI is CERTAIN (routine high-confidence samples).
     E019 coupled both, causing hard tail failures escalated to `3.67x`-cost Chief `H2` to
     falsely convict `H2` (`h2_eta = 0.33`, `rialto = 0.55`), lock `H2` out (`0.4%` on `rialto`),
     and trigger an EM self-blinding feedback loop.
  2. Three Composable First-Principles Remedies (8,090 B <= 8,192 B worst-case `rialto`):
     (a) Causal Post-Delay Auditor `p_cur`: evaluate the audit distribution at feedback arrival
         step `t` (after 10 steps of causal adaptation, strictly BEFORE using `y_tilde_old` or
         observing `y_true(t)`) — zero extra state bytes, zero extra compute.
     (b) Smooth Excess-Confidence Audit Weighting:
           `w_aud(p) = clip((max(p) - 1/C) / (p_full - 1/C), 0, 1) ** 1.5`  (`p_full = 0.80`)
         silences clueless tail escalations without starving H0/H1 on noisy streams (`insects`),
         applying identically to agreement/disagreement and tempering BMA log-likelihood ratios.
     (c) Symmetric Self-Resetting Audit-Watchdog Honeypot (`uint8 hp_cd[0..2]`, `+3 B` total):
         Any review of desk `m` with `p_cal[a_star] >= HP_TAU_RESET (0.60)` resets
         `hp_cd[m] = HP_PERIOD (200)`. Only when a desk receives ZERO confident audits for
         200 steps (e.g. expensive scarce `H2` seeing only tail escalations, or any falsely
         locked-out desk) and KKT chooses autonomous routine action (`cw[a_star] <= 1.5`,
         `p_cal[a_star] >= HP_TAU_FIRE (0.78)`, surplus tokens `>= 0.50 * target_m`) does the
         watchdog fire ONE unbiased routine spot-check paid honestly from desk `m`'s hard
         token bucket `B_m` and full review fee `c_m`.
"""

from __future__ import annotations

from genesis import protocol19 as p19
from genesis.protocol10 import MultiClassDatasetSpec

# --- Reuse exact E019 4 real-world streams (81,600 held-out TEST steps) & 3-Tier environment ---
DATASETS: tuple[MultiClassDatasetSpec, ...] = p19.DATASETS
DATASET_MAP: dict[str, MultiClassDatasetSpec] = p19.DATASET_MAP
DATASET_NAMES: tuple[str, ...] = p19.DATASET_NAMES
DATASET_IDS: dict[str, int] = p19.DATASET_IDS
SPLIT_IDS: dict[str, int] = p19.SPLIT_IDS

M_HUMANS: int = p19.M_HUMANS
DEFER_H0: int = p19.DEFER_H0
DEFER_H1: int = p19.DEFER_H1
DEFER_H2: int = p19.DEFER_H2
defer_action = p19.defer_action
defer_expert_index = p19.defer_expert_index

COST_REVIEW_BY_HUMAN: tuple[float, float, float] = p19.COST_REVIEW_BY_HUMAN
COST_ROUTINE: float = p19.COST_ROUTINE
COST_CRITICAL: float = p19.COST_CRITICAL
critical_classes = p19.critical_classes
class_miss_weights = p19.class_miss_weights

SHIFT_PERIOD: int = p19.SHIFT_PERIOD
ETA_SPEC: float = p19.ETA_SPEC
ETA_WEAK: float = p19.ETA_WEAK
ETA_CHIEF: float = p19.ETA_CHIEF
true_tier3_eta_matrix = p19.true_tier3_eta_matrix
sample_tier3_label = p19.sample_tier3_label  # Identical 0xE19 channel for 100% apples-to-apples E019 vs E020!

BUDGET_PER_HUMAN: tuple[float, float, float] = p19.BUDGET_PER_HUMAN
TOKEN_INIT: tuple[float, float, float] = p19.TOKEN_INIT
TOKEN_CAP: tuple[float, float, float] = p19.TOKEN_CAP
TOKEN_TARGET: tuple[float, float, float] = p19.TOKEN_TARGET
HUMAN_DELAY: int = p19.HUMAN_DELAY
PERIODIC_MOD: int = p19.PERIODIC_MOD
PERIODIC_SLOTS: tuple[int, ...] = p19.PERIODIC_SLOTS
PERIODIC_RR_CYCLE: tuple[int, ...] = p19.PERIODIC_RR_CYCLE
max_allowed_per_human_rate = p19.max_allowed_per_human_rate

# --- E020 De-Biased Confidence-Gated BMA Monitor & Watchdog Honeypot Constants ---
MON_ETA_INIT: float = p19.MON_ETA_INIT
MON_ETA_MIN: float = p19.MON_ETA_MIN
MON_ETA_MAX: float = p19.MON_ETA_MAX

MON_GAMMA: float = p19.MON_GAMMA
MON_H_PRIOR: float = p19.MON_H_PRIOR
MON_H_STEP_CAP: float = p19.MON_H_STEP_CAP
MON_H_MAX: float = p19.MON_H_MAX
MON_STEP_CLIP: float = p19.MON_STEP_CLIP
MON_IDLE_H_DECAY: float = p19.MON_IDLE_H_DECAY

MON_H_BAR_GAMMA: float = p19.MON_H_BAR_GAMMA
MON_H_BAR_MAX: float = p19.MON_H_BAR_MAX
MON_H_BAR_PRIOR: float = p19.MON_H_BAR_PRIOR
MON_STEP_CLIP_BAR: float = p19.MON_STEP_CLIP_BAR
MON_IDLE_BAR_DECAY: float = 0.999
MON_G_GEN_INIT: float = p19.MON_G_GEN_INIT
MON_ALPHA_GEN: float = p19.MON_ALPHA_GEN
MON_KAPPA_0: float = 2.00
MON_KAPPA_0_E019: float = p19.MON_KAPPA_0  # 1.50 preserved verbatim for fair e019_bma_tier3 benchmark
MON_H_BAR_SHRINK: float = p19.MON_H_BAR_SHRINK

# Confidence-gated self-audit weighting & routing LCB
MON_AUD_WPOW: float = 1.50
MON_AUD_PFULL: float = 0.80
MON_LCB_C: float = 0.10
MON_LCB_C_E019: float = p19.MON_LCB_C           # 0.16 preserved verbatim for fair e019_bma_tier3
MON_LCB_C_FLAT_E018: float = p19.MON_LCB_C_FLAT_E018  # 0.18 preserved verbatim for fair e018_flat_tier3
MON_EM_SHRINK: float = p19.MON_EM_SHRINK
MON_EPS_AUDIT: float = p19.MON_EPS_AUDIT
MON_BETA_AUD_CAP: float = p19.MON_BETA_AUD_CAP
MON_MIN_AUT: int = p19.MON_MIN_AUT
MON_MIN_ACC: float = p19.MON_MIN_ACC
MON_ACC_EMA_FLOOR: float = p19.MON_ACC_EMA_FLOOR
SKETCH_CLEAN_POST_MIN: float = p19.SKETCH_CLEAN_POST_MIN

# Symmetric Self-Resetting Audit-Watchdog Honeypot (+3 B: uint8 hp_cd[0..2])
HP_PERIOD: int = 200          # Max steps without a confident audit before firing 1 routine spot-check
HP_INIT_CD: int = 50          # Initial warm-up countdown after monitor qualifies
HP_TAU_FIRE: float = 0.78     # Minimum AI confidence p_cal[a_star] required to fire a routine honeypot
HP_TAU_RESET: float = 0.60    # Any organic review with p_cal[a_star] >= 0.60 resets desk m's watchdog
HP_TOK_FRAC: float = 0.50     # Surplus-token guard: tokens[m] >= max(1.0, 0.50 * TOKEN_TARGET[m])

# E017 scalar-monitor constants preserved verbatim
SCALAR_GAMMA: float = p19.SCALAR_GAMMA
SCALAR_H_PRIOR: float = p19.SCALAR_H_PRIOR
SCALAR_STEP_CLIP: float = p19.SCALAR_STEP_CLIP
SCALAR_EPS_AUDIT: float = p19.SCALAR_EPS_AUDIT

# --- PI Queue Controllers, Temp Scaler, and 8 KB Binary State Codec (`b"GK"` v1) ---
DUAL_MIN: float = p19.DUAL_MIN
DUAL_MAX_RISK: float = p19.DUAL_MAX_RISK
PI_KP_RATIO: float = p19.PI_KP_RATIO

TEMP_GAMMA: float = p19.TEMP_GAMMA
TEMP_LR: float = p19.TEMP_LR
TEMP_LAM: float = p19.TEMP_LAM
TEMP_L2_RATE: float = p19.TEMP_L2_RATE
TEMP_THETA_CLIP: float = p19.TEMP_THETA_CLIP
TEMP_INV_1MP_CLIP: float = p19.TEMP_INV_1MP_CLIP

ENT_KEY_MIN_FLOOR: int = p19.ENT_KEY_MIN_FLOOR
ent_key_min = p19.ent_key_min

STATE_CAP_BYTES: int = 8192
STATE_MAGIC: bytes = b"GK"
STATE_VERSION: int = 1

WEIGHT_CLIP: float = p19.WEIGHT_CLIP
WEIGHT_QUANT_SCALE: float = p19.WEIGHT_QUANT_SCALE
LOGIT_QUANT_SCALE: float = p19.LOGIT_QUANT_SCALE
NEWTON_L2_RATE: float = p19.NEWTON_L2_RATE
QUAD_CLIP: float = p19.QUAD_CLIP
PROB_EPS: float = p19.PROB_EPS
DIM_REF: float = p19.DIM_REF

RFF_NUM_PAIRS: int = p19.RFF_NUM_PAIRS
RFF_SCALE: float = p19.RFF_SCALE
ENTITY_BUCKETS: int = p19.ENTITY_BUCKETS
ENTITY_GAMMA: float = p19.ENTITY_GAMMA
ENTITY_PRIOR_M: float = p19.ENTITY_PRIOR_M

MB_LR_LIN_FAST: float = p19.MB_LR_LIN_FAST
MB_GAMMA_LIN_FAST: float = p19.MB_GAMMA_LIN_FAST
MB_LAM0_LIN_FAST: float = p19.MB_LAM0_LIN_FAST
MB_LR_LIN_SLOW: float = p19.MB_LR_LIN_SLOW
MB_GAMMA_LIN_SLOW: float = p19.MB_GAMMA_LIN_SLOW
MB_LAM0_LIN_SLOW: float = p19.MB_LAM0_LIN_SLOW
MB_GAMMA_CF: float = p19.MB_GAMMA_CF
MB_GAMMA_CS: float = p19.MB_GAMMA_CS
MB_LR_CS_RATIO: float = p19.MB_LR_CS_RATIO
MB_LR_ENT: float = p19.MB_LR_ENT
MB_GAMMA_ENT: float = p19.MB_GAMMA_ENT
MB_LAM0_ENT: float = p19.MB_LAM0_ENT
MB_ALPHA_SHARE: float = p19.MB_ALPHA_SHARE
NL_L2D_GAMMA: float = p19.NL_L2D_GAMMA

# --- Identical Symmetric 12-Config DEV Selection Grids (100% controlled comparison with E019) ---
LIN_LR_GRID: tuple[float, ...] = p19.LIN_LR_GRID
LIN_GAMMA_GRID: tuple[float, ...] = p19.LIN_GAMMA_GRID
LIN_ETA_GRID: tuple[float, ...] = p19.LIN_ETA_GRID

GATED_LIN_LR_GRID: tuple[float, ...] = p19.GATED_LIN_LR_GRID
GATED_LIN_GAMMA_FAST_GRID: tuple[float, ...] = p19.GATED_LIN_GAMMA_FAST_GRID
GATED_LIN_ETA_GRID: tuple[float, ...] = p19.GATED_LIN_ETA_GRID

NL_LR_GRID: tuple[float, ...] = p19.NL_LR_GRID
NL_LAM0_GRID: tuple[float, ...] = p19.NL_LAM0_GRID
NL_ETA_GRID: tuple[float, ...] = p19.NL_ETA_GRID

MODREP_LR_NL_GRID: tuple[float, ...] = p19.MODREP_LR_NL_GRID
MODREP_LAM0_NL_GRID: tuple[float, ...] = p19.MODREP_LAM0_NL_GRID
MODREP_ETA_GRID: tuple[float, ...] = p19.MODREP_ETA_GRID

# --- Pre-Registered 21-Model Evaluation Suite (20 causal + 1 non-causal oracle upper bound) ---
MODEL_NAMES: tuple[str, ...] = (
    "never_abstain_argmax",
    "periodic_25_rr",
    "lin_tier3_hp_pi",
    "gated_lin_tier3_hp",
    "nl_tier3_hp_shared",
    "nl_tier3_hp_per_stream",
    "gated_off",
    "e016_naive_tier3",
    "e017_scalar_tier3",
    "e018_flat_tier3",
    "e019_bma_tier3",
    "gated_no_honeypot",
    "gated_static_comp",
    "gated_no_chief",
    "gated_defer_only",
    "gated_denoise_only",
    "gated_fixed_chow",
    "gated_nocont",
    "gated_noent",
    "gated_tier3_hp_pi",
    "oracle_tier3_router",
)

# --- Pre-Registered Statistical Thresholds (Paired Block dCost = cand - ref; NEGATIVE favors candidate) ---
CI_Z: float = 1.96
C1_LIN_MAX_STREAM_REGRESSION: float = 0.015
C1_NL_MAX_STREAM_REGRESSION: float = 0.010
C3_MAX_CHIEF_ETA_HAT: float = 0.15         # De-biased Chief H2 error estimate <= 0.15 (curing E019's 0.33 / 0.55)
C3_MIN_CHIEF_UTIL_PCT: float = 2.5         # Chief H2 utilization >= 2.5% (curing E019's 1.5% / 0.4% lockout)
C3_MIN_COMP_SEPARATION: float = 0.15       # Macro-4 late-shift eta_hat(weak) - eta_hat(spec) >= 0.15
C3_MIN_GEN_SPEC_GAP: float = 0.15          # Macro-4 BMA generalist posterior g_gen(H2) - mean(g_gen(H0/H1)) >= 0.15
C3_MIN_SPEC_ROUTING_GAIN_PP: float = 5.0   # Macro-4 Tier-1 H0/H1 right-specialist accuracy gain vs E017 scalar >= +5.0 pp
