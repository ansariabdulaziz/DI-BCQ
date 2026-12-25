# Modules

| Module | Content |
| --- | --- |
| `config.py` | Action space, feature list, safety thresholds, reward settings, training and evaluation settings, baseline settings |
| `data/mimic.py`, `data/eicu.py`, `data/files.py` | CSV loaders for MIMIC-IV and eICU-CRD, and the chunked CSV reader |
| `data/schema.py` | Common event-table layout, antibiotic and allergy mapping |
| `data/sofa.py` | SOFA from windowed component values, the same for both databases |
| `data/cohort.py` | Episodes, four-hour decisions, pre-action states, treatment history, SOFA at 4, 8 and 12 hours, cohort flow table |
| `data/prepare.py` | Patient-level split, imputation and standardization (fitted on training rows), safety flags, transition arrays |
| `rewards.py` | Outcome, safety and stewardship terms; continuous, threshold and severity-blind formulations; composite, outcome-only and terminal-only rewards |
| `models.py` | Behavior VAE, bounded perturbation network, Q-networks |
| `algorithms.py` | DI-BCQ and the comparison policies |
| `training.py` | Training loop with validation checkpoint selection |
| `ope.py` | Fitted Q evaluation, calibrated behavior model, weighted doubly robust terms |
| `stats.py` | Episode-level paired bootstrap |
| `metrics.py` | Violation, narrow-spectrum, action-match and episode-reward metrics; outcomes among policy-concordant episodes |
| `attribution.py` | Kernel SHAP, SHAP consistency, contrastive attribution |
| `experiments.py` | The list of runs, resumable execution, hyperparameter search |
| `report.py` | Tables and figures built from the saved runs |
| `audit.py` | Feature and safety-input coverage, cohort counts, hashed split manifest |
| `reproducibility.py` | Run manifest: versions, fingerprints, settings, commands |

Outputs of `report` (in `runs/tables`): `cohort_characteristics`, `action_distribution`,
`spectrum_distribution`, `main_comparison`, `alternative_rewards`, `wdr_comparison`, `concordant_outcomes`,
`reward_formulations`, `paired_differences`, `sofa_profile_by_formulation`, `sofa_5_to_6_change`,
`sofa_profile_figure`, `transfer_vs_combined`, `ablation`, `stewardship_center_and_smoothness`,
`outcome_weight_sensitivity`, `single_start`, `shap_consistency`, `feature_importance`, `contrastive_example`.

Additional outputs of `report` (in `runs/tables`): `feature_coverage`, `safety_coverage`, `safety_breakdown`, `baseline_sofa_distribution`, `feature_importance_top5` and `stewardship_sensitivity_figure`.
