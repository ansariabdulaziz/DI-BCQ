"""Command line. Steps: extract, prepare, tune, run, report."""
import argparse
import json
import os
import secrets
import sys
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd

from .config import CohortConfig, TrainConfig
from .data.cohort import build_cohort
from .data.prepare import DataHub, split_patients
from .data.schema import FLAG_FEATURES, RawTables, VALUE_FEATURES
from .reproducibility import write_manifest

DATASETS = ("mimic", "eicu")


def extract(a):
    if a.dataset == "mimic":
        from .data.mimic import MimicConfig, load
        cfg = MimicConfig(a.root, ecg_root=a.ecg_root, note_root=a.note_root, allergy_time=a.allergy_time,
                          lab_time=a.lab_time)
    else:
        from .data.eicu import EicuConfig, load
        cfg = EicuConfig(a.root, qtc_file=a.qtc_file)
    raw = load(cfg).clean()
    raw.save(Path(a.data) / "raw" / a.dataset)
    share = raw.events.groupby("feature").stay_id.nunique() / len(raw.stays)
    print(f"{a.dataset}: {len(raw.stays)} stays, {len(raw.starts)} antibiotic starts. Stays with each feature:")
    for f in VALUE_FEATURES + FLAG_FEATURES + ("urine_output",):
        print(f"  {f:14s} {100 * share.get(f, 0):5.1f}%" + ("   <-- nothing extracted" if f not in share else ""))


def prepare(a):
    out = Path(a.data) / "prepared"
    out.mkdir(parents=True, exist_ok=True)
    from . import audit
    from .reproducibility import versions
    splits, flows, cohorts = {}, {}, {}
    for d in DATASETS:
        cfg = CohortConfig(max_episodes=getattr(a, f"max_{d}"), min_sofa_components=a.min_sofa_components)
        raw = RawTables.load(Path(a.data) / "raw" / d)
        cohort, flow = build_cohort(raw, cfg)
        cohort.to_pickle(out / f"{d}.pkl")
        flow.to_csv(out / f"{d}_flow.csv", index=False)
        splits[d], flows[d], cohorts[d] = split_patients(cohort, cfg), flow, cohort
        print(f"\n{d}: {len(cohort)} decisions in {cohort.stay_id.nunique()} episodes\n{flow.to_string(index=False)}")
    (out / "splits.json").write_text(json.dumps(splits))

    # Audit files: aggregate counts and coverage, plus a salted-hash split manifest. The salt and
    # splits.json identify patients and stay inside the authorized data environment.
    folder = out / "audit"
    folder.mkdir(exist_ok=True)
    salt_file = out / "split_salt.txt"
    if a.split_salt:
        salt_file.write_text(a.split_salt)
    elif not salt_file.exists():
        salt_file.write_text(secrets.token_hex(16))
    cov = audit.coverage(cohorts, splits)
    cov.to_csv(folder / "feature_coverage.csv", index=False)
    audit.safety_coverage(cov).to_csv(folder / "safety_coverage.csv", index=False)
    audit.split_manifest(splits, salt_file.read_text().strip()).to_csv(folder / "split_manifest.csv", index=False)
    (folder / "cohort_audit.json").write_text(json.dumps(audit.cohort_audit(cohorts, splits, flows), indent=1))
    (out / "meta.json").write_text(json.dumps({
        "prepared": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "command": [sys.executable, "-m", "di_bcq", *sys.argv[1:]],
        "mimic_release": a.mimic_version, "eicu_release": a.eicu_version, "split_seed": CohortConfig().split_seed,
        "min_sofa_components": a.min_sofa_components, "max_episodes": {d: getattr(a, f"max_{d}") for d in DATASETS},
        "environment": versions()}, indent=1))
    print("\nSafety-rule inputs available before the decision (% of decisions):")
    print(audit.safety_coverage(cov).to_string(index=False))


def _lab(a):
    from .experiments import Lab
    folder = Path(a.data) / "prepared"
    hub = DataHub({d: pd.read_pickle(folder / f"{d}.pkl") for d in DATASETS},
                  json.loads((folder / "splits.json").read_text()), a.allow_unobserved)
    cfg = TrainConfig()
    if a.debug:
        cfg = cfg.debug()
    if a.overrides:
        cfg = replace(cfg, **{k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(a.overrides).items()})
    return Lab(hub, a.out, cfg, device=a.device, debug=a.debug, reward_scale=a.reward_scale)


def run(a):
    from .experiments import plan
    todo = plan()
    names = list(todo) if "all" in a.experiments else a.experiments
    runs = [r for n in names for r in todo[n]]
    lab = _lab(a)
    learned = [r for r in runs if r.method not in ("Random", "Guideline")]
    fits = sum(3 * ("eicu" in r.datasets) + ("mimic" in r.datasets) for r in runs)
    n = len(lab.cfg.seeds)
    print(f"{len(runs)} configurations x {n} seeds: {len(learned) * n} policies to train, {fits * n} FQE fits.")
    if a.dry_run:
        for r in runs:
            print("  ", r.name)
        return
    write_manifest(lab, sys.argv[1:], Path(a.data) / "prepared")
    for r in runs:
        for s in lab.cfg.seeds:
            state = "already done" if lab.done(r, s) else "running"
            print(f"[{r.name}] seed {s}: {state}", flush=True)
            lab.execute(r, s)


def report(a):
    from .report import Report
    lab = _lab(a)
    write_manifest(lab, sys.argv[1:], Path(a.data) / "prepared")
    written, missing = Report(lab, Path(a.data) / "prepared").build(with_shap=not a.no_shap)
    print(f"Wrote {len(written)} items to {Path(a.out) / 'tables'}")
    for m in missing:
        print("  incomplete:", m)


def tune(a):
    from .experiments import tune as search
    for row in search(_lab(a)):
        print(row)


def main(argv=None):
    p = argparse.ArgumentParser(prog="di_bcq", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    def command(name, fn, help_):
        c = sub.add_parser(name, help=help_)
        c.set_defaults(fn=fn)
        c.add_argument("--data", default="data")
        return c

    c = command("extract", extract, "read the CSV files of one dataset into harmonized tables")
    c.add_argument("dataset", choices=DATASETS)
    c.add_argument("--root", required=True, help="folder with the downloaded CSV files (searched recursively)")
    c.add_argument("--ecg-root", help="MIMIC-IV-ECG folder with machine_measurements.csv(.gz)")
    c.add_argument("--note-root", help="MIMIC-IV-Note folder with discharge.csv(.gz)")
    c.add_argument("--qtc-file", help="eICU only: CSV with columns stay_id, time, value")
    c.add_argument("--allergy-time", choices=("note", "admission"), default="note",
                   help="MIMIC-IV: allergies from discharge notes are available at the note time (default) "
                        "or are treated as known from admission")
    c.add_argument("--lab-time", choices=("store", "chart"), default="store",
                   help="MIMIC-IV: laboratory results are available when stored (default) or when drawn")
    c = command("prepare", prepare, "build cohorts and the fixed patient-level split")
    c.add_argument("--max-mimic", type=int)
    c.add_argument("--max-eicu", type=int)
    c.add_argument("--min-sofa-components", type=int, default=3, help="SOFA components that must be observed")
    c.add_argument("--mimic-version", default="unspecified", help="recorded in the manifest, for example 2.2")
    c.add_argument("--eicu-version", default="unspecified", help="recorded in the manifest, for example 2.0")
    c.add_argument("--split-salt", help="salt for the hashed split manifest (random if omitted)")
    for name, fn, help_ in (("run", run, "train and evaluate"), ("report", report, "build tables and figures"),
                            ("tune", tune, "hyperparameter search on MIMIC-IV validation data")):
        c = command(name, fn, help_)
        c.add_argument("--out", default="runs")
        c.add_argument("--device", default="cpu")
        c.add_argument("--debug", action="store_true", help="very small training budget to check the pipeline; not for reporting")
        c.add_argument("--allow-unobserved", action="store_true")
        c.add_argument("--reward-scale", type=float, default=1.0)
        c.add_argument("--overrides", help="JSON with TrainConfig fields")
        if name == "run":
            c.add_argument("experiments", nargs="+",
                           choices=("all", "main", "formulation", "combined", "ablation", "sensitivity", "single_start"))
            c.add_argument("--dry-run", action="store_true")
        if name == "report":
            c.add_argument("--no-shap", action="store_true")
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
