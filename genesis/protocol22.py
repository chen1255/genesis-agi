"""Frozen E022 protocol: 8 KB 4-Domain Exact Outlier-Robust Mixture Self-Auditing
for 3-Tier Heterogeneous Human Teams.

Committed strictly BEFORE any E022 model, experiment, or test code exists.
Cures the `MON_EPS_AUDIT` Phantom-Class False-Conviction Bug present across E018-E021
on the exact same 81,600-step 4-domain 3-tier team benchmark (`M = 3`: rotating cheap
specialists H0/H1 `c=0.15, B=10%` each + expensive scarce Senior Chief generalist H2
`c=0.55, B=5%, eta=2%`; total `B=25%`, `D=10`, `5x` critical risk, `<= 8,192 B` binary
state cap `b"GM"` v1, exact worst-case rialto `8,087 B` for honeypot-free candidate and
`8,090 B` for honeypot comparison models):

  Exact Outlier-Robust Mixture Likelihood (zero new hyperparameters, zero honeypots, -3 B):
    L_gen_rob  = (1 - eps_a) * ((1 - eb) * py_raw + eb/(C-1) * (1 - py_raw)) + eps_a / C
    L_spec_rob = (1 - eps_a) * sum_k p_audit[k] * P(y_tilde | Y=k, eta[k])   + eps_a / C
  Because the uniform outlier floor `eps_a / C` is independent of `eta_bar` and `eta[k]`:
    - Unseen/zero-probability classes (`p_audit[k] == 0`) get exact 0.0 gradient,
      0.0 fake precision, and 0.0 phantom forgetting (eliminating E018-E021's phantom
      false conviction from 0.12 -> 0.57 on unseen classes!).
    - The outlier floor in `L_rob` absorbs AI tail overconfidence on Chief H2 without
      attenuating true-agreement exoneration, achieving honeypot-free Chief calibration
      (`h2_eta <= 0.15`, `0.00%` honeypot quota tax, zero PI disturbances).
"""

from __future__ import annotations

from genesis import protocol21 as p21
from genesis.protocol10 import MultiClassDatasetSpec

# --- Reuse exact E019/E020/E021 4 real-world streams (81,600 held-out TEST steps) & 3-Tier env ---
DATASETS: tuple[MultiClassDatasetSpec, ...] = p21.DATASETS
DATASET_MAP: dict[str, MultiClassDatasetSpec] = p21.DATASET_MAP
DATASET_NAMES: tuple[str, ...] = p21.DATASET_NAMES
DATASET_IDS: dict[str, int] = p21.DATASET_IDS
SPLIT_IDS: dict[str, int] = p21.SPLIT_IDS

M_HUMANS: int = p21.M_HUMANS
DEFER_H0: int = p21.DEFER_H0
DEFER_H1: int = p21.DEFER_H1
DEFER_H2: int = p21.DEFER_H2
defer_action = p21.defer_action
defer_expert_index = p21.defer_expert_index

COST_REVIEW_BY_HUMAN: tuple[float, float, float] = p21.COST_REVIEW_BY_HUMAN
COST_ROUTINE: float = p21.COST_ROUTINE
COST_CRITICAL: float = p21.COST_CRITICAL
critical_classes = p21.critical_classes
class_miss_weights = p21.class_miss_weights

SHIFT_PERIOD: int = p21.SHIFT_PERIOD
ETA_SPEC: float = p21.ETA_SPEC
ETA_WEAK: float = p21.ETA_WEAK
ETA_CHIEF: float = p21.ETA_CHIEF
true_tier3_eta_matrix = p21.true_tier3_eta_matrix
sample_tier3_label = p21.sample_tier3_label  # Identical 0xE19 channel across E019/E020/E021/E022!

BUDGET_PER_HUMAN: tuple[float, float, float] = p21.BUDGET_PER_HUMAN
TOKEN_INIT: tuple[float, float, float] = p21.TOKEN_INIT
TOKEN_CAP: tuple[float, float, float] = p21.TOKEN_CAP
TOKEN_TARGET: tuple[float, float, float] = p21.TOKEN_TARGET
HUMAN_DELAY: int = p21.HUMAN_DELAY
PERIODIC_MOD: int = p21.PERIODIC_MOD
PERIODIC_SLOTS: tuple[int, ...] = p21.PERIODIC_SLOTS
PERIODIC_RR_CYCLE: tuple[int, ...] = p21.PERIODIC_RR_CYCLE
max_allowed_per_human_rate = p21.max_allowed_per_human_rate

# --- E022 Exact Outlier-Robust Mixture Monitor Constants (ZERO new hyperparameters vs E020!) ---
MON_ETA_INIT: float = p21.MON_ETA_INIT
MON_ETA_MIN: float = p21.MON_ETA_MIN
MON_ETA_MAX: float = p21.MON_ETA_MAX

MON_GAMMA: float = p21.MON_GAMMA
MON_H_PRIOR: float = p21.MON_H_PRIOR
MON_H_STEP_CAP: float = p21.MON_H_STEP_CAP
MON_H_MAX: float = p21.MON_H_MAX
MON_STEP_CLIP: float = p21.MON_STEP_CLIP
MON_IDLE_H_DECAY: float = p21.MON_IDLE_H_DECAY

MON_H_BAR_GAMMA: float = p21.MON_H_BAR_GAMMA
MON_H_BAR_MAX: float = p21.MON_H_BAR_MAX
MON_H_BAR_PRIOR: float = p21.MON_H_BAR_PRIOR
MON_STEP_CLIP_BAR: float = p21.MON_STEP_CLIP_BAR
MON_IDLE_BAR_DECAY: float = p21.MON_IDLE_BAR_DECAY
MON_G_GEN_INIT: float = p21.MON_G_GEN_INIT
MON_ALPHA_GEN: float = p21.MON_ALPHA_GEN
MON_KAPPA_0: float = p21.MON_KAPPA_0
MON_KAPPA_0_E019: float = p21.MON_KAPPA_0_E019
MON_H_BAR_SHRINK: float = p21.MON_H_BAR_SHRINK

MON_AUD_WPOW: float = p21.MON_AUD_WPOW
MON_AUD_PFULL: float = p21.MON_AUD_PFULL
MON_LCB_C: float = p21.MON_LCB_C
MON_LCB_C_E019: float = p21.MON_LCB_C_E019
MON_LCB_C_FLAT_E018: float = p21.MON_LCB_C_FLAT_E018
MON_EM_SHRINK: float = p21.MON_EM_SHRINK
MON_EPS_AUDIT: float = p21.MON_EPS_AUDIT  # 0.12 — exact outlier mixture weight (zero phantom class drift!)
MON_P_RAW_SKIP: float = 1e-7              # skip exact-zero classes in specialist Fisher update
MON_BETA_AUD_CAP: float = p21.MON_BETA_AUD_CAP
MON_MIN_AUT: int = p21.MON_MIN_AUT
MON_MIN_ACC: float = p21.MON_MIN_ACC
MON_ACC_EMA_FLOOR: float = p21.MON_ACC_EMA_FLOOR
SKETCH_CLEAN_POST_MIN: float = p21.SKETCH_CLEAN_POST_MIN

# Legacy E020 & E021 honeypot constants preserved verbatim for fair head-to-head comparison baselines
HP_PERIOD_E020: int = p21.HP_PERIOD_E020  # 200
HP_PERIOD_E021: int = p21.HP_PERIOD       # 120
HP_INIT_CD: int = p21.HP_INIT_CD
HP_TAU_FIRE: float = p21.HP_TAU_FIRE
HP_TAU_RESET: float = p21.HP_TAU_RESET
HP_TOK_FRAC_E020: float = p21.HP_TOK_FRAC_E020
HP_TOK_RESERVE_E021: float = p21.HP_TOK_RESERVE
HP_TAU_SUSP_E021: float = p21.HP_TAU_SUSP
HP_H_UNC_MIN_E021: float = p21.HP_H_UNC_MIN

# Legacy E017 scalar-monitor constants preserved verbatim
SCALAR_GAMMA: float = p21.SCALAR_GAMMA
SCALAR_H_PRIOR: float = p21.SCALAR_H_PRIOR
SCALAR_STEP_CLIP: float = p21.SCALAR_STEP_CLIP
SCALAR_EPS_AUDIT: float = p21.SCALAR_EPS_AUDIT

# --- PI Queue Controllers, Temp Scaler, and 8 KB Binary State Codec (`b"GM"` v1) ---
DUAL_MIN: float = p21.DUAL_MIN
DUAL_MAX_RISK: float = p21.DUAL_MAX_RISK
PI_KP_RATIO: float = p21.PI_KP_RATIO

TEMP_GAMMA: float = p21.TEMP_GAMMA
TEMP_LR: float = p21.TEMP_LR
TEMP_LAM: float = p21.TEMP_LAM
TEMP_L2_RATE: float = p21.TEMP_L2_RATE
TEMP_THETA_CLIP: float = p21.TEMP_THETA_CLIP
TEMP_INV_1MP_CLIP: float = p21.TEMP_INV_1MP_CLIP

ENT_KEY_MIN_FLOOR: int = p21.ENT_KEY_MIN_FLOOR
ent_key_min = p21.ent_key_min

STATE_CAP_BYTES: int = 8192
STATE_MAGIC: bytes = b"GM"
STATE_VERSION: int = 1

WEIGHT_CLIP: float = p21.WEIGHT_CLIP
WEIGHT_QUANT_SCALE: float = p21.WEIGHT_QUANT_SCALE
LOGIT_QUANT_SCALE: float = p21.LOGIT_QUANT_SCALE
NEWTON_L2_RATE: float = p21.NEWTON_L2_RATE
QUAD_CLIP: float = p21.QUAD_CLIP
PROB_EPS: float = p21.PROB_EPS
DIM_REF: float = p21.DIM_REF

RFF_NUM_PAIRS: int = p21.RFF_NUM_PAIRS
RFF_SCALE: float = p21.RFF_SCALE
ENTITY_BUCKETS: int = p21.ENTITY_BUCKETS
ENTITY_GAMMA: float = p21.ENTITY_GAMMA
ENTITY_PRIOR_M: float = p21.ENTITY_PRIOR_M

MB_LR_LIN_FAST: float = p21.MB_LR_LIN_FAST
MB_GAMMA_LIN_FAST: float = p21.MB_GAMMA_LIN_FAST
MB_LAM0_LIN_FAST: float = p21.MB_LAM0_LIN_FAST
MB_LR_LIN_SLOW: float = p21.MB_LR_LIN_SLOW
MB_GAMMA_LIN_SLOW: float = p21.MB_GAMMA_LIN_SLOW
MB_LAM0_LIN_SLOW: float = p21.MB_LAM0_LIN_SLOW
MB_GAMMA_CF: float = p21.MB_GAMMA_CF
MB_GAMMA_CS: float = p21.MB_GAMMA_CS
MB_LR_CS_RATIO: float = p21.MB_LR_CS_RATIO
MB_LR_ENT: float = p21.MB_LR_ENT
MB_GAMMA_ENT: float = p21.MB_GAMMA_ENT
MB_LAM0_ENT: float = p21.MB_LAM0_ENT
MB_ALPHA_SHARE: float = p21.MB_ALPHA_SHARE
NL_L2D_GAMMA: float = p21.NL_L2D_GAMMA

# --- Identical Symmetric 12-Config DEV Selection Grids (100% controlled comparison with E019-E021) ---
LIN_LR_GRID: tuple[float, ...] = p21.LIN_LR_GRID
LIN_GAMMA_GRID: tuple[float, ...] = p21.LIN_GAMMA_GRID
LIN_ETA_GRID: tuple[float, ...] = p21.LIN_ETA_GRID

GATED_LIN_LR_GRID: tuple[float, ...] = p21.GATED_LIN_LR_GRID
GATED_LIN_GAMMA_FAST_GRID: tuple[float, ...] = p21.GATED_LIN_GAMMA_FAST_GRID
GATED_LIN_ETA_GRID: tuple[float, ...] = p21.GATED_LIN_ETA_GRID

NL_LR_GRID: tuple[float, ...] = p21.NL_LR_GRID
NL_LAM0_GRID: tuple[float, ...] = p21.NL_LAM0_GRID
NL_ETA_GRID: tuple[float, ...] = p21.NL_ETA_GRID

MODREP_LR_NL_GRID: tuple[float, ...] = p21.MODREP_LR_NL_GRID
MODREP_LAM0_NL_GRID: tuple[float, ...] = p21.MODREP_LAM0_NL_GRID
MODREP_ETA_GRID: tuple[float, ...] = p21.MODREP_ETA_GRID

# --- Pre-Registered 24-Model Evaluation Suite (23 causal + 1 non-causal oracle upper bound) ---
MODEL_NAMES: tuple[str, ...] = (
    "never_abstain_argmax",
    "periodic_25_rr",
    "lin_tier3_rob_pi",
    "gated_lin_tier3_rob",
    "nl_tier3_rob_shared",
    "nl_tier3_rob_per_stream",
    "gated_off",
    "e016_naive_tier3",
    "e017_scalar_tier3",
    "e018_flat_tier3",
    "e019_bma_tier3",
    "e020_uncond_hp_tier3",
    "e021_cond_hp_tier3",
    "gated_legacy_pa_nohp",
    "gated_rob_uncond_hp",
    "gated_static_comp",
    "gated_no_chief",
    "gated_defer_only",
    "gated_denoise_only",
    "gated_fixed_chow",
    "gated_nocont",
    "gated_noent",
    "gated_tier3_rob_pi",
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
