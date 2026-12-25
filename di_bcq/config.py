"""Schema and hyperparameters.

Defaults for settings that have no fixed value are listed in docs/SETTINGS.md.
"""
from dataclasses import dataclass, replace
from typing import Tuple

STATE_DIM = 50
N_ACTIONS = 10
LATENT_DIM = 20
BIN_MINUTES = 240  # four-hour grid

# Action ids are 0-9.
ACTIONS = ("Vancomycin", "Piperacillin-tazobactam", "Cefepime", "Meropenem", "Ceftriaxone",
           "Levofloxacin", "Metronidazole", "Azithromycin", "Ciprofloxacin", "Linezolid")
SPECTRUM = ("Broad", "Broad", "Broad", "Broad", "Moderate",
            "Moderate", "Narrow", "Narrow", "Moderate", "Narrow")
SPECTRUM_RANK = {"Narrow": 1, "Moderate": 2, "Broad": 3}
NARROW = tuple(i for i, s in enumerate(SPECTRUM) if s == "Narrow")
MODERATE = tuple(i for i, s in enumerate(SPECTRUM) if s == "Moderate")
BROAD = tuple(i for i, s in enumerate(SPECTRUM) if s == "Broad")

# Order used when several agents of the same spectrum start in one interval: lowest id wins.
TIE_ORDER = tuple(range(N_ACTIONS))

# Allergy class of each action; no cross-reactivity between classes.
ALLERGY_CLASS = ("glycopeptide", "penicillin", "cephalosporin", "carbapenem", "cephalosporin",
                 "fluoroquinolone", "nitroimidazole", "macrolide", "fluoroquinolone", "oxazolidinone")

# State features, in network input order.
FEATURES = (
    "age", "sex", "weight", "bmi", "heart_rate", "sbp", "dbp", "map", "resp_rate", "temperature",
    "spo2", "gcs", "wbc", "hemoglobin", "hematocrit", "platelet", "sodium", "potassium", "chloride",
    "bicarbonate", "bun", "creatinine", "glucose", "calcium", "magnesium", "phosphate", "bilirubin",
    "ast", "alt", "albumin", "lactate", "ph", "pao2", "paco2", "inr", "sofa", "urine_output",
    "mech_vent", "vasopressor", "rrt", "supp_oxygen", "fio2", "qtc", "allergy", "culture",
    "prev_abx", "prev_broad", "prev_class", "hours_since_admission", "decision_step",
)
assert len(FEATURES) == STATE_DIM
# Indicators are not standardized and are 0 when nothing is recorded.
INDICATORS = ("sex", "mech_vent", "vasopressor", "rrt", "supp_oxygen", "allergy", "culture",
              "prev_abx", "prev_broad")

# Safety-proxy rules.
CREATININE_LIMIT = 2.0   # mg/dL: meropenem, cefepime
BILIRUBIN_LIMIT = 3.0    # mg/dL: ceftriaxone, metronidazole
QTC_LIMIT = 500.0        # ms: fluoroquinolones
RENAL_ACTIONS = (2, 3)
HEPATIC_ACTIONS = (4, 6)
QT_ACTIONS = (5, 8)
SAFETY_RULES = ("renal", "hepatic", "qt", "allergy")   # order of the rule axis in Transitions.rule_flags


@dataclass(frozen=True)
class RewardSpec:
    """Composite reward with a selectable stewardship term."""
    formulation: str = "continuous"      # continuous | threshold | blind
    w_outcome: float = 1.0
    w_safety: float = 0.8
    w_steward: float = 0.5
    center: float = 5.5                  # severity center c
    eta: float = 1.0                     # severity smoothness
    cutoff: float = 6.0                  # SOFA cut-off of the threshold formulation
    blind_means: Tuple[float, float] = None  # (narrow, broad-or-moderate)
    scale: float = 1.0                   # multiplies rewards for training, FQE and WDR


@dataclass(frozen=True)
class TrainConfig:
    # Policy training
    gamma: float = 0.99
    q_lr: float = 3e-4
    behavior_lr: float = 1e-3
    perturb_lr: float = 1e-3
    tau: float = 0.005
    lam: float = 0.75
    phi: float = 0.1
    beta: float = 0.5
    support_eps: float = 0.05
    kappa: float = 0.5
    n_candidates: int = 10
    batch_size: int = 256
    iterations: int = 100_000
    grad_clip: float = 1.0
    dropout: float = 0.1
    support_samples: int = 25            # M for targets and action selection
    support_samples_perturb: int = 10    # M for the perturbation update
    # Architecture
    q_hidden: Tuple[int, ...] = (256, 256, 128)
    encoder_hidden: Tuple[int, ...] = (128, 64)
    decoder_hidden: Tuple[int, ...] = (64, 128)
    perturb_hidden: Tuple[int, ...] = (128, 64)
    # Model selection on the validation partition
    checkpoint_every: int = 1_000
    patience: int = 10
    min_iterations: int = 20_000         # no early stop while targets still propagate
    # FQE
    fqe_lr: float = 3e-4
    fqe_updates: int = 100_000
    fqe_batch_size: int = 256
    fqe_checkpoint_every: int = 1_000
    fqe_patience: int = 10
    fqe_min_updates: int = 10_000
    # WDR
    soft_eps: float = 0.01
    ratio_clip: float = 20.0
    bootstrap: int = 5_000
    # SHAP
    shap_background: int = 50
    shap_samples: int = 2_048
    shap_states: int = 200
    seeds: Tuple[int, ...] = (0, 1, 2, 3, 4)

    def debug(self):
        """Very small budget for checking that the pipeline runs end to end. Not for reporting."""
        return replace(self, iterations=60, checkpoint_every=20, min_iterations=20, batch_size=64,
                       fqe_updates=60, fqe_checkpoint_every=20, fqe_min_updates=20, bootstrap=200,
                       shap_samples=256, shap_states=4, seeds=(0, 1))


@dataclass(frozen=True)
class BaselineConfig:
    """Baseline settings; sources are given where they exist."""
    cql_alpha: float = 1.0
    bcq_ratio: float = 0.3               # relative threshold, Fujimoto et al. (2019) discrete BCQ
    uber_members: int = 5                # UBER-CQL values: Liu et al. (IJCAI 2026)
    uber_beta: float = 0.5
    uber_quantile: float = 0.8
    uber_alpha: float = 0.1
    uber_nll_weight: float = 0.1
    uber_omega: Tuple[float, float] = (0.1, 0.9)
    safecql_weight: float = 1.0          # see docs/SETTINGS.md
    safecql_margin: float = 1.0
    crr_beta: float = 1.0
    crr_clip: float = 20.0
    iql_expectile: float = 0.7
    iql_beta: float = 3.0
    iql_clip: float = 100.0


@dataclass(frozen=True)
class CohortConfig:
    min_steps: int = 3                   # consecutive four-hour intervals
    min_sofa: int = 2                    # Sepsis-3 organ dysfunction in the first 24 h
    min_sofa_components: int = 3         # of 6 SOFA components that must be observed for a SOFA value to count
    max_episodes: int = None             # optional random subsample of episodes
    split: Tuple[float, float, float] = (0.70, 0.15, 0.15)
    split_seed: int = 0                  # one fixed split for every method and seed
    sofa_cut: float = 6.0                # stratification group boundary
