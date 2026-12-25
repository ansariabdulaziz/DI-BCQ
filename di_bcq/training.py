"""Policy training with validation-based checkpoint selection."""
import copy

import numpy as np
import torch

from .algorithms import LEARNERS
from .rewards import reward


def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_tensors(tr, r, device):
    t = lambda x, dtype: torch.as_tensor(x, dtype=dtype, device=device)
    return {"state": t(tr.state, torch.float32), "next_state": t(tr.next_state, torch.float32),
            "action": t(tr.action, torch.long), "reward": t(r, torch.float32),
            "done": t(tr.done.astype(np.float32), torch.float32), "flags": t(tr.flags, torch.bool)}


@torch.no_grad()
def validation_proxies(policy, held_out):
    """Cheap diagnostics on the validation partition, logged next to the selection loss.

    They do not select the checkpoint (that is the validation loss); they let you check that the loss
    minimum does not coincide with a degenerate policy.
    """
    if not hasattr(policy, "act"):
        return {}
    state = held_out["state"]
    a = torch.cat([policy.act(state[i:i + 8192]) for i in range(0, len(state), 8192)])
    return {"val_match_pct": 100.0 * float((a == held_out["action"]).float().mean()),
            "val_violation_pct": 100.0 * float(held_out["flags"].float().gather(1, a.unsqueeze(1)).mean()),
            "val_distinct_actions": len(set(a.tolist()))}


def train_policy(method, train, val, spec, cfg, base, seed, device="cpu", **options):
    """Returns the policy at its best validation checkpoint, and the training history."""
    seed_everything(seed)
    policy = LEARNERS[method](cfg, base, **options).to(device)
    policy.prepare(train)
    data = to_tensors(train, reward(train, "composite", spec), device)
    held_out = to_tensors(val, reward(val, "composite", spec), device)
    rng = np.random.default_rng(seed)
    best, best_state, stale, history = float("inf"), None, 0, []
    policy.train()
    for it in range(1, cfg.iterations + 1):
        idx = torch.as_tensor(rng.integers(0, len(train), cfg.batch_size), dtype=torch.long, device=device)
        logs = policy.update({k: v[idx] for k, v in data.items()})
        if it % cfg.checkpoint_every == 0 or it == cfg.iterations:
            policy.eval()
            loss = policy.val_loss(held_out)
            proxies = validation_proxies(policy, held_out)
            policy.train()
            if not np.isfinite(loss):
                raise FloatingPointError(f"{method}: validation loss is {loss} at iteration {it}")
            history.append({"iteration": it, "val_loss": loss, **logs, **proxies})
            if it < cfg.min_iterations and it != cfg.iterations:
                continue
            if loss < best:
                best, stale = loss, 0
                best_state = copy.deepcopy(policy.state_dict())
            else:
                stale += 1
                if stale >= cfg.patience:
                    break
    policy.load_state_dict(best_state)
    policy.eval()
    return policy, history


def action_probs(policy, state, sofa, device="cpu"):
    """(N, 10) action probabilities; one-hot for the deterministic learned policies."""
    if hasattr(policy, "probs"):
        return policy.probs(state, sofa)
    out = np.zeros((len(state), 10))
    for lo in range(0, len(state), 8192):
        chunk = torch.as_tensor(state[lo:lo + 8192], dtype=torch.float32, device=device)
        a = policy.act(chunk).cpu().numpy()
        out[np.arange(lo, lo + len(a)), a] = 1.0
    return out
