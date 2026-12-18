"""Adversarial attacks on the input window and a training-set poisoning attack.

Conventions: the model sees NORMALIZED inputs. Perturbation budgets (epsilon)
are in normalized units unless noted. The "injection-only" attack enforces the
realistic constraints from the paper's threat model.
"""
import numpy as np
import torch


def _loss(pred, target):
    return ((pred - target) ** 2).mean()


def pgd_untargeted(model, X, Y, eps=0.1, alpha=0.02, steps=10):
    """White-box L_inf evasion: push the forecast AWAY from the truth (max error)."""
    X0 = X.clone()
    X = X.clone().detach().requires_grad_(True)
    for _ in range(steps):
        loss = _loss(model(X), Y)
        g, = torch.autograd.grad(loss, X)
        X = X.detach() + alpha * g.sign()
        X = torch.max(torch.min(X, X0 + eps), X0 - eps).requires_grad_(True)
    return X.detach()


def pgd_targeted_down(model, X, frac=0.5, eps=0.1, alpha=0.02, steps=10):
    """White-box targeted evasion that SUPPRESSES the forecast (minimize its mean).

    Lower forecast -> under-provisioning -> SLA violations. This is the harmful
    direction. `frac` is kept for API compatibility but the attack simply drives
    the summed forecast down within the L_inf budget.
    """
    X0 = X.clone()
    X = X.clone().detach().requires_grad_(True)
    for _ in range(steps):
        loss = model(X).mean()               # minimize the forecast
        g, = torch.autograd.grad(loss, X)
        X = X.detach() - alpha * g.sign()
        X = torch.max(torch.min(X, X0 + eps), X0 - eps).requires_grad_(True)
    return X.detach()


def pgd_targeted_up(model, X, mult=1.5, eps=0.1, alpha=0.02, steps=10):
    """White-box targeted evasion that INFLATES the forecast (maximize its mean).

    Higher forecast -> over-provisioning -> wasted capacity, not SLA breaches.
    """
    X0 = X.clone()
    X = X.clone().detach().requires_grad_(True)
    for _ in range(steps):
        loss = model(X).mean()               # maximize the forecast
        g, = torch.autograd.grad(loss, X)
        X = X.detach() + alpha * g.sign()
        X = torch.max(torch.min(X, X0 + eps), X0 - eps).requires_grad_(True)
    return X.detach()


def injection_only(model, X, mean, std, peak, cells, frac_peak=0.10,
                   alpha=0.02, steps=10):
    """Realistic attacker: ADD traffic only, at a few cells, bounded by % of peak.

    Raw-traffic space: delta >= 0, delta <= frac_peak*peak, only on `cells`.
    Adding traffic can only INFLATE the forecast, so the achievable harm is
    over-provisioning (wasted capacity), not SLA violations. This is the point:
    a cheap injection-only attacker cannot suppress a forecast.
    """
    mean_t = torch.tensor(mean); std_t = torch.tensor(std)
    X0_raw = X * std_t + mean_t
    cap = torch.tensor(frac_peak * peak, dtype=torch.float32)  # (N,)
    mask = torch.zeros(X.shape[-1]); mask[cells] = 1.0
    delta = torch.zeros_like(X0_raw).requires_grad_(True)
    for _ in range(steps):
        Xp = ((X0_raw + delta) - mean_t) / std_t
        loss = model(Xp).mean()                              # inflate the forecast
        g, = torch.autograd.grad(loss, delta)
        delta = delta.detach() + alpha * g.sign()           # ascend: add traffic that raises forecast
        delta = torch.clamp(delta, min=0.0)                 # add only
        delta = torch.min(delta, cap)                       # budget per cell
        delta = delta * mask                                # only chosen cells
        delta.requires_grad_(True)
    Xp = ((X0_raw + delta.detach()) - mean_t) / std_t
    return Xp.detach()


def pgd_batch(model, X, Y, eps=0.1, alpha=0.02, steps=7):
    """Untargeted PGD used *inside* adversarial training (max MSE within L_inf ball)."""
    X0 = X.clone()
    X = X.clone().detach().requires_grad_(True)
    for _ in range(steps):
        loss = _loss(model(X), Y)
        g, = torch.autograd.grad(loss, X)
        X = X.detach() + alpha * g.sign()
        X = torch.max(torch.min(X, X0 + eps), X0 - eps).requires_grad_(True)
    return X.detach()


def poison_targets(Ytrain, frac=0.1, scale=0.3, seed=0):
    """Data poisoning: scale DOWN a random fraction of training targets.

    Returns a poisoned copy; the model is then retrained on it.
    """
    rng = np.random.RandomState(seed)
    Yp = Ytrain.copy()
    S = Yp.shape[0]
    idx = rng.choice(S, int(frac * S), replace=False)
    Yp[idx] *= scale
    return Yp
