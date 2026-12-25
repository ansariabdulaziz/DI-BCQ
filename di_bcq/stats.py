"""Episode-level paired bootstrap for policy comparisons and for the SOFA 5-to-6 change."""
import numpy as np


def episode_counts(n_episodes, replicates, seed=0):
    """Counts per episode in each replicate. Reuse one array so that comparisons stay paired."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_episodes, np.full(n_episodes, 1.0 / n_episodes), size=replicates).astype(float)


def summarize(point, replicates):
    """Percentile 95% interval and two-sided bootstrap p-value.

    The p-value is 2 * min(P(<= 0), P(>= 0)) with the +1 correction, so its smallest
    possible value with 5,000 replicates is about 0.0004.
    """
    reps = np.asarray(replicates)
    reps = reps[np.isfinite(reps)]
    b = len(reps)
    p = 2.0 * min((np.sum(reps <= 0) + 1) / (b + 1), (np.sum(reps >= 0) + 1) / (b + 1))
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return {"difference": float(point), "ci_low": float(lo), "ci_high": float(hi), "p": float(min(p, 1.0)),
            "replicates": b}


def mean_difference(per_episode, counts):
    """per_episode: paired differences, already averaged over seeds."""
    return summarize(per_episode.mean(), counts @ per_episode / counts.sum(axis=1))


def ratio(numerator, denominator, counts):
    """Bootstrap of a decision-level rate; whole episodes are resampled."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return (counts @ numerator) / (counts @ denominator)


def wdr_difference(a_terms, b_terms, counts):
    """a_terms and b_terms: one WDRTerms per seed. Averaged over seeds within each replicate."""
    diff = np.mean([a.contributions() - b.contributions() for a, b in zip(a_terms, b_terms)], axis=0)
    reps = np.mean([a.estimate(counts) - b.estimate(counts) for a, b in zip(a_terms, b_terms)], axis=0)
    out = summarize(diff.mean(), reps)
    sd = diff.std(ddof=1)
    out["dz"] = float(diff.mean() / sd) if sd > 0 else float("nan")
    out["episodes"] = len(diff)
    return out
