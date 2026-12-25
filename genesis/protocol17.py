"""Frozen E017 protocol: 8 KB 4-domain Online Learning-to-Defer to a Non-Stationary Fallible Human Reviewer.

Committed strictly BEFORE any E017 model, experiment, or test code exists.
Lifts the final idealization shared by E014-E016 (100% infallible human oracle) under strict 8,192 B
recoverable binary state (`b"GH"` v1), 5x asymmetric critical risk (`c_crit=5.0, c_rout=1.0, c_rev=0.15`),
hard B=25% token-bucket budget, and D=10 review delay across all 4 real physical domains (81,600 TEST steps):
  1. Non-Stationary Fallible Human Channel (unannounced shifts every 1,600 steps between Expert Shift
     `eta_expert = 0.02` and Fatigued/Corrupted Shift `eta_fatigued = 0.50`):
     deferring to the human incurs review overhead `c_rev = 0.15` PLUS the human's own misclassification
     cost `w_{y_t} * I[y_tilde != y_t]`, and returns only the delayed noisy label `y_tilde` (NEVER clean `y_t`).
     Autonomous actions still observe exact 1-bit physical reality feedback `r_t = I[a_t = y_t]`.
  2. 18-Byte Self-Verified Discounted-Newton Human Monitor (`SelfVerifiedHumanMonitor`):
     audits delayed noisy human labels `y_tilde` against the model's temperate saved prior
     (`beta_audit = min(1.0, beta)`, residual-surprise shrunk by `eps_audit = 0.08`) ONLY after the
     model verifies its own competence on 1-bit physical reality (`n_aut >= 30`, `acc_ema >= 0.45`),
     with single dispatch-reset low-cost routine recovery probes (`probe_gap = 35`).
  3. Exact Bayes Fallible-Human Deferral + Exact Forward-Channel EM Anti-Poisoning:
     defers iff `R_auto(x) - (c_rev + eta_hat * w_bar(x)) > lam_eff`, and updates all 5 experts,
     Fixed-Share gate, PosOnly EntitySketch (`q_clean >= 0.5`), and 8-B OnlineTempScaler via the
     exact posterior `q(k | y_tilde, p, eta_hat)`.
"""

from __future__ import annotations

from genesis import protocol16 as p16
from genesis.protocol10 import MultiClassDatasetSpec

# --- Reuse the 4 pinned, dual-SHA-256 verified real-world streams (81,600 held-out TEST steps) ---
DATASETS: tuple[MultiClassDatasetSpec, ...] = p16.DATASETS
DATASET_MAP: dict[str, MultiClassDatasetSpec] = p16.DATASET_MAP
DATASET_NAMES: tuple[str, ...] = p16.DATASET_NAMES
DATASET_IDS: dict[str, int] = {"covtype": 1, "rialto": 2, "insects": 3, "gasdrift": 4}
SPLIT_IDS: dict[str, int] = {"sandbox": 1, "dev": 2, "test": 3}

# --- Asymmetric Critical-Risk & Fallible-Human Cost Matrix ---
ABSTAIN_ACTION: int = -1
COST_REVIEW: float = 0.15      # Fixed human review overhead; human errors additionally incur w_{y_t}
COST_ROUTINE: float = 1.00
COST_CRITICAL: float = 5.00

critical_classes = p16.critical_classes
class_miss_weights = p16.class_miss_weights

# --- Non-Stationary Unannounced Fallible Human Noise Channel ---
SHIFT_PERIOD: int = 1600       # 4 blocks per shift (Expert 2% <-> Fatigued 50%, unannounced)
ETA_EXPERT: float = 0.02       # Expert shift error rate (98% accurate human)
ETA_FATIGUED: float = 0.50     # Fatigued/corrupted shift error rate (50% wrong human)
ETA_MEAN: float = 0.26         # True long-run mean (used ONLY by oracle-mean static ablation)


def _splitmix64(x: int) -> int:
    z = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return z ^ (z >> 31)


def human_error_rate(step_idx: int) -> float:
    """True exogenous human error rate eta_t at step t (unobserved by causal models)."""
    return ETA_EXPERT if ((step_idx // SHIFT_PERIOD) % 2 == 0) else ETA_FATIGUED


def sample_noisy_human_label(
    ds_name: str,
    split_name: str,
    step_idx: int,
    y_true: int,
    n_classes: int,
) -> tuple[int, bool]:
    """Deterministic, model-independent noisy human label channel (SplitMix64 hash of stream coordinates)."""
    eta = human_error_rate(step_idx)
    ds_id = DATASET_IDS[ds_name]
    sp_id = SPLIT_IDS[split_name]
    seed = (ds_id << 48) ^ (sp_id << 40) ^ (step_idx << 8) ^ 0xE17
    h1 = _splitmix64(seed)
    u = (h1 & 0xFFFFFFFFFFFF) / float(1 << 48)
    if u >= eta:
        return y_true, False
    h2 = _splitmix64(h1 ^ 0x5A5A5A5A5A5A5A5A)
    offset = 1 + (h2 % (n_classes - 1))
    return (y_true + offset) % n_classes, True


# --- Hard Budget Token-Bucket & Delayed Human Review Protocol ---
BUDGET_B: float = 0.25         # Hard 25% human review capacity
TOKEN_INIT: float = 8.0
TOKEN_CAP: float = 16.0
TOKEN_TARGET: float = 8.0      # Reserve target for budget-blind PI queue-length controller
HUMAN_DELAY: int = 10          # Delayed noisy human label y_tilde arrives 10 steps after ABSTAIN
PERIODIC_STEP: int = 4         # 1-in-4 = 25% passive deferral anchor


def max_allowed_abstain_rate(n_steps: int) -> float:
    """Exact hard upper bound on realized abstention rate enforced by B=25% token bucket."""
    return (int(TOKEN_INIT + BUDGET_B * n_steps) / n_steps) + 1e-9


# --- 18-Byte Self-Verified Online Human Competence Monitor Constants ---
MON_ETA_INIT: float = 0.10
MON_ETA_MIN: float = 0.01
MON_ETA_MAX: float = 0.65
MON_GAMMA: float = 0.88
MON_H_PRIOR: float = 2.0
MON_STEP_CLIP: float = 0.12
MON_EPS_AUDIT: float = 0.08
MON_MIN_AUT: int = 30
MON_MIN_ACC: float = 0.45
MON_ACC_EMA_FLOOR: float = 0.03
MON_PROBE_GAP: int = 35
MON_PROBE_ETA_MIN: float = 0.18
MON_PROBE_WBAR_MAX: float = 1.60
MON_PROBE_P_MIN: float = 0.70
MON_PROBE_TOK_MIN: float = 4.0
SKETCH_CLEAN_POST_MIN: float = 0.50

# --- 4-Byte Budget-Blind PI Queue-Length Dual Controller & 8-B OnlineTempScaler Constants ---
DUAL_MIN: float = 0.0
DUAL_MAX_RISK: float = COST_CRITICAL - COST_REVIEW  # 4.85
PI_KP_RATIO: float = 15.0

TEMP_GAMMA: float = p16.TEMP_GAMMA
TEMP_LR: float = p16.TEMP_LR
TEMP_LAM: float = p16.TEMP_LAM
TEMP_L2_RATE: float = p16.TEMP_L2_RATE
TEMP_THETA_CLIP: float = p16.TEMP_THETA_CLIP
TEMP_INV_1MP_CLIP: float = p16.TEMP_INV_1MP_CLIP

# --- Scale-Invariant Key-Presence Gating & 8 KB Binary State Codec (`b"GH"` v1) ---
ENT_KEY_MIN_FLOOR: int = p16.ENT_KEY_MIN_FLOOR
ent_key_min = p16.ent_key_min

STATE_CAP_BYTES: int = 8192
STATE_MAGIC: bytes = b"GH"
STATE_VERSION: int = 1

WEIGHT_CLIP: float = p16.WEIGHT_CLIP
WEIGHT_QUANT_SCALE: float = p16.WEIGHT_QUANT_SCALE
LOGIT_QUANT_SCALE: float = p16.LOGIT_QUANT_SCALE
NEWTON_L2_RATE: float = p16.NEWTON_L2_RATE
QUAD_CLIP: float = p16.QUAD_CLIP
PROB_EPS: float = p16.PROB_EPS
DIM_REF: float = p16.DIM_REF

RFF_NUM_PAIRS: int = p16.RFF_NUM_PAIRS
RFF_SCALE: float = p16.RFF_SCALE
ENTITY_BUCKETS: int = p16.ENTITY_BUCKETS
ENTITY_GAMMA: float = p16.ENTITY_GAMMA
ENTITY_PRIOR_M: float = p16.ENTITY_PRIOR_M

MB_LR_LIN_FAST: float = p16.MB_LR_LIN_FAST
MB_GAMMA_LIN_FAST: float = p16.MB_GAMMA_LIN_FAST
MB_LAM0_LIN_FAST: float = p16.MB_LAM0_LIN_FAST
MB_LR_LIN_SLOW: float = p16.MB_LR_LIN_SLOW
MB_GAMMA_LIN_SLOW: float = p16.MB_GAMMA_LIN_SLOW
MB_LAM0_LIN_SLOW: float = p16.MB_LAM0_LIN_SLOW
MB_GAMMA_CF: float = p16.MB_GAMMA_CF
MB_GAMMA_CS: float = p16.MB_GAMMA_CS
MB_LR_CS_RATIO: float = p16.MB_LR_CS_RATIO
MB_LR_ENT: float = p16.MB_LR_ENT
MB_GAMMA_ENT: float = p16.MB_GAMMA_ENT
MB_LAM0_ENT: float = p16.MB_LAM0_ENT
MB_ALPHA_SHARE: float = p16.MB_ALPHA_SHARE
NL_L2D_GAMMA: float = p16.NL_RISK_GAMMA

# --- Symmetric 12-Config DEV Selection Grids (all 4 tuned families = 12 configs each) ---
LIN_L2D_LR_GRID: tuple[float, ...] = (0.6, 1.0, 1.4)
LIN_L2D_GAMMA_GRID: tuple[float, ...] = (0.985, 0.995)
LIN_L2D_ETA_GRID: tuple[float, ...] = (0.010, 0.018)
# 3 x 2 x 2 = 12 configs

GATED_LIN_LR_GRID: tuple[float, ...] = (0.8, 1.2)
GATED_LIN_GAMMA_FAST_GRID: tuple[float, ...] = (0.92, 0.96)
GATED_LIN_ETA_GRID: tuple[float, ...] = (0.008, 0.014, 0.020)
# 2 x 2 x 3 = 12 configs

NL_L2D_LR_GRID: tuple[float, ...] = (1.0, 1.3)
NL_L2D_LAM0_GRID: tuple[float, ...] = (1.5, 2.5)
NL_L2D_ETA_GRID: tuple[float, ...] = (0.008, 0.014, 0.020)
# 2 x 2 x 3 = 12 configs

MODREP_LR_NL_GRID: tuple[float, ...] = (1.0, 1.3)
MODREP_LAM0_NL_GRID: tuple[float, ...] = (1.5, 2.0)
MODREP_ETA_GRID: tuple[float, ...] = (0.008, 0.014, 0.020)
# 2 x 2 x 3 = 12 configs

# --- Pre-Registered 17-Model Evaluation Suite ---
MODEL_NAMES: tuple[str, ...] = (
    "never_abstain_argmax",
    "periodic_25_argmax",
    "lin_l2d_pi",
    "gated_lin_l2d_pi",
    "nl_l2d_shared",
    "nl_l2d_per_stream",
    "gated_off",
    "e016_naive_human",
    "gated_defer_only",
    "gated_denoise_only",
    "gated_fixed_eta",
    "gated_fixed_chow",
    "gated_uncal_l2d",
    "gated_nocont",
    "gated_noent",
    "gated_l2d_pi",
    "oracle_clean_human",
)

# --- Pre-Registered Statistical Thresholds (Paired Block dCost = cand - ref; NEGATIVE favors candidate) ---
CI_Z: float = 1.96
C1_LIN_MAX_STREAM_REGRESSION: float = 0.015
C1_NL_MAX_STREAM_REGRESSION: float = 0.010
C3_MIN_ETA_SEPARATION: float = 0.20  # Macro-4 eta_hat(Fatigued) - eta_hat(Expert) >= 0.20
