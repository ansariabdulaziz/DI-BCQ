"""Builds every results table and figure from saved runs."""
import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import audit, metrics
from .config import ACTIONS, NARROW, MODERATE, BROAD
from .experiments import MAIN_METHODS, NON_LEARNED, PRIMARY, plan
from .stats import episode_counts, mean_difference, ratio, summarize, wdr_difference

DATASET = {"mimic": "MIMIC-IV", "eicu": "eICU"}
WDR_BASELINES = ("CQL", "BCQ-Steward-style", "IQL")


def _ms(values, digits):
    v = np.asarray(values, float)
    sd = v.std(ddof=1) if len(v) > 1 else float("nan")
    return f"{v.mean():.{digits}f} ± {sd:.{digits}f}"


class Report:
    def __init__(self, lab, prepared=None):
        self.lab, self.seeds, self.prepared = lab, lab.cfg.seeds, prepared
        self.dir = lab.out / "tables"
        self.dir.mkdir(exist_ok=True)
        self.written, self.missing = [], []
        self.eicu = lab.hub.get("transfer")["eicu", "test"]
        self.counts = {}

    @property
    def p_floor(self):
        return 2.0 / (self.lab.cfg.bootstrap + 1)

    def _p(self, p):
        return f"<{self.p_floor:.4f}" if p <= self.p_floor * 1.0000001 else f"{p:.4f}"

    def boot(self, tr):
        return self.counts.setdefault(tr.n_episodes, episode_counts(tr.n_episodes, self.lab.cfg.bootstrap))

    def results(self, run, dataset="eicu"):
        return [self.lab.load(run, s)[0]["results"][dataset] for s in self.seeds]

    def arrays(self, run, key):
        return [self.lab.load(run, s)[1][key] for s in self.seeds]

    def cells(self, run, columns, dataset="eicu"):
        r = self.results(run, dataset)
        return {title: _ms([x[key] for x in r], digits) for title, key, digits in columns}

    def write(self, name, rows, note=""):
        df = pd.DataFrame(rows)
        df.to_csv(self.dir / f"{name}.csv", index=False)
        banner = f"**Debug run with a reduced training budget. Do not report these values.**\n\n" if self.lab.debug else ""
        head = "| " + " | ".join(df.columns) + " |\n|" + " --- |" * df.shape[1] + "\n"
        body = "\n".join("| " + " | ".join(str(v) for v in row) + " |" for row in df.to_numpy())
        settings = (f"Reward scale {self.lab.scale:g}; seeds {list(self.seeds)}; "
                    f"bootstrap replicates {self.lab.cfg.bootstrap}; run fingerprint {self.lab.fingerprint}.")
        (self.dir / f"{name}.md").write_text(f"# {name}\n\n{banner}{settings}\n\n{note}\n\n{head}{body}\n", encoding="utf-8")
        self.written.append(name)

    def build(self, with_shap=True):
        jobs = [self.cohorts, self.feature_coverage, self.safety_breakdown, self.main_comparison, self.alternative_rewards, self.wdr_comparison, self.concordant_outcomes,
                self.reward_formulations, self.paired_differences, self.sofa_profile, self.transfer_vs_combined,
                self.ablation, self.sensitivity, self.single_start, self.baseline_sofa_figure, self.per_seed_results]
        if with_shap:
            jobs.append(self.shap)
        for job in jobs:
            try:
                job()
            except FileNotFoundError as e:
                self.missing.append(f"{job.__name__}: missing {e.filename}")
        return self.written, self.missing

    # ------------------------------------------------------------------------- cohorts

    def cohorts(self):
        """Cohort characteristics, action distribution and spectrum shares."""
        rows4, rows5, rows_s4 = {}, {a: {"Antibiotic": a} for a in ACTIONS}, []
        for d, c in self.lab.hub.cohorts.items():
            ep = c.drop_duplicates("stay_id")
            iqr = lambda x: "{:.0f} ({:.0f}-{:.0f})".format(*np.nanpercentile(x, [50, 25, 75]))
            rows4[DATASET[d]] = {
                "Episodes": len(ep), "Patients": ep.patient_id.nunique(), "Transitions": len(c),
                "Hospitals": ep.hospital_id.nunique(), "Median ICU stay, days": round(ep.los.median() / 1440, 1),
                "Age, median (IQR)": iqr(ep.age), "Male, %": round(100 * ep.sex.mean(), 1),
                "Hospital mortality, %": round(100 * ep.died.mean(), 1),
                "Baseline SOFA, median (IQR)": iqr(ep.baseline_sofa),
                "Multi-start intervals, %": round(100 * c.multi_start.mean(), 1),
                "Missingness before imputation, %": round(100 * c[list(metrics_features())].isna().mean().mean(), 1)}
            for a, name in enumerate(ACTIONS):
                rows5[name][f"{DATASET[d]} (%)"] = round(100 * (c.action == a).mean(), 1)
            for label, sub in (("All intervals", c), ("Single-start only", c[~c.multi_start])):
                rows_s4.append({"Dataset": DATASET[d], "Analysis set": label,
                                **{k: round(100 * sub.action.isin(v).mean(), 1)
                                   for k, v in (("Broad (%)", BROAD), ("Moderate (%)", MODERATE), ("Narrow (%)", NARROW))}})
        keys = next(iter(rows4.values()))
        self.write("cohort_characteristics", [{"Characteristic": k, **{d: r[k] for d, r in rows4.items()}} for k in keys])
        self.write("action_distribution", list(rows5.values()))
        self.write("spectrum_distribution", rows_s4)

    # ------------------------------------------------------------------------- results

    def main_comparison(self):
        cols = [("Safety-proxy violation (%)", "violation_pct", 2), ("Narrow-spectrum (%)", "narrow_pct", 1),
                ("Action match (%)", "match_pct", 1), ("Mean episode reward", "episode_reward", 2),
                ("FQE return", "fqe_composite", 3)]
        self.write("main_comparison", [{"Test set": DATASET[d], "Method": m, **self.cells(m, cols, d)}
                                   for d in ("mimic", "eicu") for m in NON_LEARNED + MAIN_METHODS],
                   "SHAP consistency is in shap_consistency.")

    def alternative_rewards(self):
        cols = [("Composite FQE", "fqe_composite", 3), ("Outcome-only FQE", "fqe_outcome", 3),
                ("Terminal-only FQE", "fqe_terminal", 3)]
        self.write("alternative_rewards", [{"Method": m, **self.cells(m, cols)} for m in MAIN_METHODS])

    def wdr_comparison(self):
        rows = []
        for d in ("mimic", "eicu"):
            tr = self.lab.hub.get("transfer")[d, "test"]
            ours = [self.lab.wdr_terms("DI-BCQ", s, d) for s in self.seeds]
            for b in WDR_BASELINES:
                r = wdr_difference(ours, [self.lab.wdr_terms(b, s, d) for s in self.seeds], self.boot(tr))
                rows.append({"Dataset": DATASET[d], "Baseline": b, "WDR difference": f"{r['difference']:.3f}",
                             "95% CI": f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]", "p": self._p(r["p"]),
                             "dz": f"{r['dz']:.2f}", "Episodes": r["episodes"], "Replicates": r["replicates"]})
        self.write("wdr_comparison", rows, f"Smallest attainable p-value with {self.lab.cfg.bootstrap} replicates: "
                                          f"{self.p_floor:.4f}. Smaller p-values are shown as an upper bound.")

    def concordant_outcomes(self):
        cols = [("Concordant episodes", "n_concordant", 1), ("dSOFA 4 h", "delta_4h", 2), ("dSOFA 8 h", "delta_8h", 2),
                ("dSOFA 12 h", "delta_12h", 2), ("Improved (%)", "improved_pct", 1),
                ("Deteriorated (%)", "deteriorated_pct", 1), ("Hospital mortality (%)", "mortality_pct", 1)]
        self.write("concordant_outcomes", [{"Method": m, **self.cells(m, cols)} for m in NON_LEARNED + MAIN_METHODS])

    CONFIGS = (("BCQ-Steward-style", "Threshold", "BCQ-Steward-style threshold"),
               ("BCQ-Steward-style", "Continuous", "BCQ-Steward-style"), ("DI-BCQ", "Severity-blind", "DI-BCQ blind"),
               ("DI-BCQ", "Threshold", "DI-BCQ threshold"), ("DI-BCQ", "Continuous", "DI-BCQ"))

    def reward_formulations(self):
        cols = [("Outcome-only FQE", "fqe_outcome", 3), ("Terminal-only FQE", "fqe_terminal", 3),
                ("Safety-proxy violation (%)", "violation_pct", 2), ("Narrow-spectrum (%)", "narrow_pct", 1)]
        self.write("reward_formulations",
                   [{"Architecture": a, "Stewardship": f, **self.cells(run, cols)} for a, f, run in self.CONFIGS])

    def paired_differences(self):
        pairs = (("Architecture, threshold", "DI-BCQ threshold", "BCQ-Steward-style threshold"),
                 ("Architecture, continuous", "DI-BCQ", "BCQ-Steward-style"),
                 ("BCQ-Steward-style: continuous - threshold", "BCQ-Steward-style", "BCQ-Steward-style threshold"),
                 ("DI-BCQ: continuous - threshold", "DI-BCQ", "DI-BCQ threshold"),
                 ("DI-BCQ: continuous - severity-blind", "DI-BCQ", "DI-BCQ blind"),
                 ("Both components", "DI-BCQ", "BCQ-Steward-style threshold"))
        tr, counts, rows = self.eicu, self.boot(self.eicu), []
        show = lambda r, k: f"{r['difference']:+.{k}f} [{r['ci_low']:.{k}f}, {r['ci_high']:.{k}f}]"
        for label, a, b in pairs:
            row = {"Comparison": label}
            for title, key in (("Outcome-only FQE", "eicu_v0_outcome"), ("Terminal-only FQE", "eicu_v0_terminal")):
                row[title] = show(mean_difference(np.mean(self.arrays(a, key), 0) - np.mean(self.arrays(b, key), 0), counts), 3)
            hits = [np.mean([metrics.violation_counts(tr, x)[0] for x in self.arrays(r, "eicu_actions")], 0) for r in (a, b)]
            n = metrics.violation_counts(tr, tr.action)[1]
            diff = 100.0 * (hits[0] - hits[1])
            row["Violation, pp"] = show(summarize(diff.sum() / n.sum(), ratio(diff, n, counts)), 2)
            rows.append(row)
        self.write("paired_differences", rows, "First configuration minus second, with percentile 95% intervals.")

    def _profile(self, run):
        per_seed = [metrics.narrow_counts(self.eicu, a) for a in self.arrays(run, "eicu_actions")]
        return np.mean([p[0] for p in per_seed], 0), per_seed[0][1]

    def sofa_profile(self):
        tr, counts, rows = self.eicu, self.boot(self.eicu), []
        profiles = {f"{a} / {f}": self._profile(run) for a, f, run in self.CONFIGS}
        masks = {label: metrics.stratum_mask(tr.baseline_sofa, lo, hi) for label, lo, hi in metrics.STRATA}
        for label, m in {**masks, "Overall": np.ones(tr.n_episodes, bool)}.items():
            n = next(iter(profiles.values()))[1]
            rows.append({"Baseline SOFA": label, "Episodes": int(m.sum()), "Decisions": int(n[m].sum()),
                         **{k: f"{100 * h[m].sum() / n[m].sum():.1f}" if m.any() else "-" for k, (h, n) in profiles.items()}})
        self.write("sofa_profile_by_formulation", rows)

        def drop(key):
            h, n = profiles[key]
            point = [100 * h[masks[s]].sum() / n[masks[s]].sum() for s in ("5", "6")]
            reps = [100 * ratio(h * masks[s], n * masks[s], counts) for s in ("5", "6")]
            return point[0] - point[1], reps[0] - reps[1]

        out = []
        if masks["5"].any() and masks["6"].any():
            for arch in ("BCQ-Steward-style", "DI-BCQ"):
                (pt, rt), (pc, rc) = drop(f"{arch} / Threshold"), drop(f"{arch} / Continuous")
                r = summarize(pt - pc, rt - rc)
                out.append({"Architecture": arch, "Drop 5 to 6, threshold (pp)": f"{pt:.1f}",
                            "Drop 5 to 6, continuous (pp)": f"{pc:.1f}", "Reduction (pp)": f"{r['difference']:.1f}",
                            "95% CI": f"[{r['ci_low']:.1f}, {r['ci_high']:.1f}]"})
            self.write("sofa_5_to_6_change", out)
        else:
            self.missing.append("sofa_5_to_6_change: no test episode with a baseline SOFA of 5 or 6")
        self._profile_figure(rows)

    def _profile_figure(self, rows):
        plt = _pyplot()
        if plt is None:
            return
        df = pd.DataFrame(rows[:-1])
        fig, ax = plt.subplots(figsize=(6, 3.6))
        for f, style, color in (("Threshold", "s--", "#D55E00"), ("Continuous", "o-", "#0072B2"),
                                ("Severity-blind", "^:", "#555555")):
            ax.plot(df["Baseline SOFA"], pd.to_numeric(df[f"DI-BCQ / {f}"], errors="coerce"), style, color=color,
                    label=f, mfc="white")
        ax.set(xlabel="Baseline SOFA score", ylabel="Narrow-spectrum rate (%)", ylim=(0, 100))
        ax.legend(frameon=False)
        self._save(fig, "sofa_profile_figure")

    def _importance_figure(self, names, values):
        plt = _pyplot()
        if plt is None:
            return
        fig, ax = plt.subplots(figsize=(6, 3.2))
        sd = values.std(axis=0, ddof=1) if len(values) > 1 else np.zeros(values.shape[1])
        ax.barh(range(len(names))[::-1], values.mean(axis=0), xerr=sd, color="#0072B2")
        ax.set_yticks(range(len(names))[::-1], names)
        ax.set(xlabel="Mean |SHAP| of the selected action")
        self._save(fig, "feature_importance_top5")

    def _sensitivity_figure(self):
        plt = _pyplot()
        if plt is None:
            return
        panels = ((("Severity center c", (3.5, 5.5, 7.5), ("c=3.5", "DI-BCQ", "c=7.5"))),
                  (("Severity smoothness eta", (0.5, 1.0, 2.0), ("eta=0.5", "DI-BCQ", "eta=2.0"))))
        fig, axes = plt.subplots(1, 2, figsize=(7, 3.2), sharey=True)
        for ax, (label, xs, runs) in zip(axes, panels):
            y = [np.mean([r["narrow_pct"] for r in self.results(run)]) for run in runs]
            e = [np.std([r["narrow_pct"] for r in self.results(run)], ddof=1) for run in runs]
            ax.errorbar(xs, y, yerr=e, fmt="o-", color="#0072B2", mfc="white", capsize=3)
            ax.set(xlabel=label, xticks=xs)
        axes[0].set_ylabel("Narrow-spectrum rate on eICU (%)")
        self._save(fig, "stewardship_sensitivity_figure")

    def _save(self, fig, name):
        if self.lab.debug:
            fig.text(0.5, 0.5, "DEBUG RUN", ha="center", va="center", fontsize=28, color="0.8", rotation=20)
        fig.tight_layout()
        fig.savefig(self.dir / f"{name}.pdf")
        fig.savefig(self.dir / f"{name}.png", dpi=200)
        self.written.append(name)

    def transfer_vs_combined(self):
        cols = [("Safety-proxy violation (%)", "violation_pct", 2), ("Narrow-spectrum (%)", "narrow_pct", 1),
                ("Action match (%)", "match_pct", 1), ("Mean episode reward", "episode_reward", 2),
                ("FQE return", "fqe_composite", 3), ("Support probability, mean", "support_mean", 2),
                ("Support probability, within-policy SD", "support_sd", 2),
                ("Support probability, 5th percentile", "support_p5", 2)]
        self.write("transfer_vs_combined", [{"Setting": k, **self.cells(r, cols)} for k, r in
                                         (("Direct transfer", "DI-BCQ"), ("Combined training", "DI-BCQ combined"))])

    def ablation(self):
        cols = [("Safety-proxy violation (%)", "violation_pct", 2), ("Narrow-spectrum (%)", "narrow_pct", 1),
                ("Mean episode reward", "episode_reward", 2), ("FQE return", "fqe_composite", 3)]
        runs = {r.name: r for group in plan().values() for r in group}
        names = [r.name for r in plan()["ablation"]]
        order = names[:2] + ["DI-BCQ blind"] + names[2:] + ["DI-BCQ"]
        label = lambda s: f"{s.formulation}, weights ({s.w_outcome:g}, {s.w_safety:g}, {s.w_steward:g})"
        rows = [{"Variant": n, "Training reward": label(runs[n].spec),
                 "Evaluation reward": label(runs[n].spec) if runs[n].score_own_reward else "primary composite",
                 **self.cells(n, cols)} for n in order]
        self.write("ablation", rows, "Every variant is scored with the primary composite reward, so differences "
                                     "reflect the learned policy and not a change of the scoring rule. The training "
                                     "reward is what each variant was trained on.")

    def sensitivity(self):
        cols = [("Safety-proxy violation (%)", "violation_pct", 2), ("Narrow-spectrum (%)", "narrow_pct", 1),
                ("Mean episode reward", "episode_reward", 2), ("Composite FQE", "fqe_composite", 3),
                ("Outcome-only FQE", "fqe_outcome", 3)]
        note = "Reward and composite FQE use each setting's own reward and are not comparable across rows."
        self.write("stewardship_center_and_smoothness",
                   [{"Setting": k, **self.cells(r, cols)} for k, r in
                    (("c=3.5", "c=3.5"), ("c=5.5 (primary)", "DI-BCQ"), ("c=7.5", "c=7.5"),
                     ("eta=0.5", "eta=0.5"), ("eta=1 (primary)", "DI-BCQ"), ("eta=2", "eta=2.0"))], note)
        self._sensitivity_figure()
        rows = []
        for s, primary in (("transfer", "DI-BCQ"), ("combined", "DI-BCQ combined")):
            for w1, run in ((0.6, f"w1=0.6 {s}"), (1.0, primary), (1.4, f"w1=1.4 {s}")):
                rows.append({"Training": s, "w1": w1, **self.cells(run, cols)})
        self.write("outcome_weight_sensitivity", rows, note)

    def single_start(self):
        cols = [("Safety-proxy violation (%)", "violation_pct", 2), ("Narrow-spectrum (%)", "narrow_pct", 1),
                ("Action match (%)", "match_pct", 1), ("Mean episode reward", "episode_reward", 2),
                ("FQE return", "fqe_composite", 3)]
        self.write("single_start", [{"Analysis set": k, **self.cells(r, cols)} for k, r in
                                            (("All intervals", "DI-BCQ"), ("Single-start only", "DI-BCQ single-start"))])

    # ------------------------------------------------------------------ availability and safety

    def feature_coverage(self):
        """Share of decisions with an observed value before imputation, and the safety-rule inputs."""
        cov = audit.coverage(self.lab.hub.cohorts, self.lab.hub.splits)
        wide = cov.pivot_table(index="feature", columns=["dataset", "partition"], values="observed_pct").round(1)
        wide.columns = [f"{DATASET.get(d, d)} {p}" for d, p in wide.columns]
        self.write("feature_coverage", wide.reset_index().rename(columns={"feature": "Feature"}).to_dict("records"),
                   "Percentage of decisions with a value observed before the decision. Indicator features are not listed.")
        self.write("safety_coverage", audit.safety_coverage(cov).to_dict("records"),
                   "Percentage of decisions whose safety-rule inputs were available before the decision. A rule "
                   "without its input can never flag, so a low value means the violation rate understates it.")

    def safety_breakdown(self):
        """Violations by rule, relative to the decisions where the rule could be evaluated."""
        from .config import SAFETY_RULES
        cols = []
        for rule in SAFETY_RULES:
            cols += [(f"{rule}: violations, % of evaluable", f"{rule}_viol_evaluable_pct", 2),
                     (f"{rule}: evaluable, % of decisions", f"{rule}_evaluable_pct", 1)]
        rows = []
        for d in ("mimic", "eicu"):
            tr = self.lab.hub.get("transfer")[d, "test"]
            seen = metrics.safety_breakdown(tr, tr.action)
            rows.append({"Test set": DATASET[d], "Method": "Recorded actions",
                         **{t: f"{seen[k]:.{n}f}" for t, k, n in cols}})
            for m in NON_LEARNED + MAIN_METHODS:
                rows.append({"Test set": DATASET[d], "Method": m, **self.cells(m, cols, d)})
        self.write("safety_breakdown", rows,
                   "A rule applies to a decision when the chosen action is subject to it (the allergy rule applies to "
                   "every action). It is evaluable when its input was available before the decision. Unknown inputs "
                   "are not counted as violations.")

    def baseline_sofa_figure(self):
        plt = _pyplot()
        if plt is None:
            return
        fig, ax = plt.subplots(figsize=(6, 3.6))
        top = int(max(c.baseline_sofa.max() for c in self.lab.hub.cohorts.values())) + 1
        for (d, c), color in zip(self.lab.hub.cohorts.items(), ("#0072B2", "#D55E00")):
            ep = c.drop_duplicates("stay_id")
            ax.hist(ep.baseline_sofa, bins=np.arange(0, top + 1) - 0.5, density=True, alpha=0.55, color=color,
                    label=f"{DATASET[d]} (n={len(ep)})")
        ax.set(xlabel="Baseline SOFA score", ylabel="Share of episodes")
        ax.legend(frameon=False)
        self._save(fig, "baseline_sofa_distribution")

    def per_seed_results(self):
        """Unrounded per-seed metrics and the validation learning curves of every finished run."""
        folder = self.lab.out / "reproducibility"
        folder.mkdir(exist_ok=True)
        scalar, curves = [], []
        for group in plan().values():
            for run in group:
                for seed in self.seeds:
                    f = self.lab.folder(run, seed)
                    if not (f / "metrics.json").exists():
                        continue
                    meta = json.loads((f / "metrics.json").read_text())
                    for d, r in meta["results"].items():
                        scalar.append({"run": run.name, "seed": seed, "dataset": d, **r})
                    if (f / "history.json").exists():
                        curves += [{"run": run.name, "seed": seed, **h} for h in json.loads((f / "history.json").read_text())]
        pd.DataFrame(scalar).drop_duplicates(["run", "seed", "dataset"]).to_csv(folder / "per_seed_metrics.csv", index=False)
        pd.DataFrame(curves).to_csv(folder / "validation_curves.csv", index=False)
        if self.prepared and (Path(self.prepared) / "audit").exists():
            for f in (Path(self.prepared) / "audit").iterdir():
                shutil.copy(f, folder / f.name)
        self.written += ["per_seed_metrics", "validation_curves"]

    def shap(self):
        """SHAP consistency, feature importance and one contrastive example."""
        from .config import FEATURES
        rows = []
        for d in ("mimic", "eicu"):
            for m in MAIN_METHODS:
                r = self.lab.attribution(m, d)
                rows.append({"Test set": DATASET[d], "Method": m, "SHAP consistency": f"{r['consistency']:.3f}"})
                if m == "DI-BCQ" and d == "eicu":
                    imp = r["importance"]
                    order = np.argsort(-imp.mean(0))
                    self.write("feature_importance", [{"Feature": FEATURES[i], "Mean |SHAP|": _ms(imp[:, i], 3)} for i in order])
                    self._importance_figure([FEATURES[i] for i in order[:5]], imp[:, order[:5]])
                    if r["example"]:
                        e = r["example"]
                        top = np.argsort(-e["delta_phi"])[:10]
                        self.write("contrastive_example", [{"Feature": FEATURES[i], "Attribution difference": f"{e['delta_phi'][i]:+.4f}"} for i in top],
                                   f"{ACTIONS[e['selected']]} over {ACTIONS[e['alternative']]}, Q difference {e['delta_q']:.3f}.")
        self.write("shap_consistency", rows)


def metrics_features():
    from .config import FEATURES, INDICATORS
    return [f for f in FEATURES if f not in INDICATORS]


def _pyplot():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        return None
