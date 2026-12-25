"""Kernel SHAP for learned action values, SHAP consistency and contrastive attribution."""
import numpy as np


def local_background(x, reference, k=50):
    """The k training states nearest to x in standardized space."""
    return reference[np.argsort(((reference - x) ** 2).sum(axis=1), kind="stable")[:k]]


def kernel_shap(f, x, background, samples=2048, seed=0):
    """Shapley values of f at x, for all outputs at once.

    f maps (n, d) to (n, outputs). Coalition sizes are drawn from the Shapley kernel, so the
    regression is unweighted, and additivity is imposed exactly. Returns (d, outputs).
    """
    rng = np.random.default_rng(seed)
    d = len(x)
    size = np.arange(1, d)
    p = 1.0 / (size * (d - size))
    k = rng.choice(size, size=samples // 2, p=p / p.sum())
    z = rng.random((len(k), d)).argsort(axis=1).argsort(axis=1) < k[:, None]
    z = np.concatenate([z, ~z])  # paired coalitions reduce variance
    base, full = f(background).mean(axis=0), f(x[None])[0]
    y = np.empty((len(z), len(base)))
    for lo in range(0, len(z), 256):
        part = z[lo:lo + 256]
        mixed = np.where(part[:, None, :], x[None, None, :], background[None, :, :])
        y[lo:lo + 256] = f(mixed.reshape(-1, d)).reshape(len(part), len(background), -1).mean(axis=1)
    z = z.astype(float)
    total = full - base
    lhs = z[:, :-1] - z[:, -1:]
    rhs = y - base - z[:, -1:] * total
    phi, *_ = np.linalg.lstsq(lhs, rhs, rcond=None)
    return np.vstack([phi, total - phi.sum(axis=0)])


def consistency(attributions):
    """Mean pairwise cosine similarity of absolute attributions. Shape (models, states, features)."""
    a = np.abs(attributions)
    a = a / np.maximum(np.linalg.norm(a, axis=2, keepdims=True), 1e-12)
    m = len(a)
    pairs = [(a[i] * a[j]).sum(axis=1) for i in range(m) for j in range(i + 1, m)]
    return float(np.mean(pairs)) if pairs else float("nan")


def contrast(phi, q, candidates, selected):
    """The selected action against the best supported alternative; None if there is none."""
    others = candidates.copy()
    others[selected] = False
    if not others.any():
        return None
    alt = int(np.where(others, q, -np.inf).argmax())
    return {"selected": int(selected), "alternative": alt, "delta_q": float(q[selected] - q[alt]),
            "delta_phi": phi[:, selected] - phi[:, alt]}
