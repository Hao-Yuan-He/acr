"""Empirical diagnostics for Theorem 1, Theorem 2, Proposition 1, and TLM."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .retention import BatchRetentionOutput, raw_marginals

_TOL = 1e-12


def _normalize(rows: torch.Tensor, mass: torch.Tensor) -> torch.Tensor:
    denom = torch.where(mass > 0, mass, torch.ones_like(mass))
    return rows / denom[:, None, None]


def _inner(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).sum(dim=2).mean(dim=1)


@torch.no_grad()
def compute_tlm(label_masses: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """Compute per-example unnormalized True-Label Mass (TLM)."""
    correct = label_masses.gather(2, truth.unsqueeze(2)).squeeze(2)
    return correct.mean(dim=1)


@torch.no_grad()
def compute_theory_diagnostics(
    cand_labels: torch.Tensor,
    cand_weights: torch.Tensor,
    valid_mask: torch.Tensor,
    acr_output: BatchRetentionOutput,
    truth: torch.Tensor,
    class_num: int,
) -> dict[str, float]:
    """Verify Theorems 1 & 2 and Proposition 1 on a batch of candidate pools.

    Returns aggregate statistics matching Figure 3 of the paper:
    - ``non_prefix_rate``: fraction of examples where ACR breaks weight-rank monotonicity.
    - ``mse_acr_non_prefix``, ``mse_topk_non_prefix``, ``mse_full_non_prefix`` (Theorem 1).
    - ``phase_win_rate``, ``phase_agreement``, ``phase_max_residual`` (Theorem 2).
    - ``cross_sample_cov``: empirical Cov(M_R, pi_{R, z*}) (Proposition 1).
    - ``tlm``: mean unnormalized true-label mass.
    """
    keep = acr_output.selected_mask
    w = cand_weights.to(torch.float64).masked_fill(~valid_mask, 0.0)
    b, k, _ = cand_labels.shape

    size = keep.sum(dim=1)
    prefix_mask = (torch.arange(k, device=cand_labels.device)[None, :] < size[:, None]) & valid_mask
    non_prefix = (keep != prefix_mask).any(dim=1)

    y = F.one_hot(truth.long(), num_classes=class_num).to(torch.float64)

    acr_mass = (w * keep).sum(dim=1)
    acr_sum = raw_marginals(cand_labels, w * keep, class_num)
    a = _normalize(acr_sum, acr_mass)

    top_w = w * prefix_mask
    top = _normalize(raw_marginals(cand_labels, top_w, class_num), top_w.sum(dim=1))

    full_mass = w.sum(dim=1)
    full = _normalize(raw_marginals(cand_labels, w, class_num), full_mass)

    mse_acr = _inner(a - y, a - y)
    mse_top = _inner(top - y, top - y)
    mse_full = _inner(full - y, full - y)

    # Theorem 2 phase boundary against full pool
    discard_w = w * (~keep)
    discard_mass = discard_w.sum(dim=1)
    discard_sum = raw_marginals(cand_labels, discard_w, class_num)
    direction = _normalize(discard_sum, discard_mass) - a
    norm_sq = _inner(direction, direction)
    lam = discard_mass / torch.where(full_mass > 0, full_mass, torch.ones_like(full_mass))
    truth_in_r = (keep & (cand_labels == truth[:, None, :]).all(dim=2)).any(dim=1)
    d = (~truth_in_r).to(torch.float64)
    bias = y - a - d[:, None, None] * direction
    predicted = lam * ((lam - 2.0 * d) * norm_sq - 2.0 * _inner(bias, direction))
    observed = mse_full - mse_acr
    sign = lambda x: (x > _TOL).to(torch.int8) - (x < -_TOL).to(torch.int8)
    eligible = (discard_mass > 0) & (lam < 1.0) & (norm_sq > 1e-24)

    # Proposition 1 cross-sample covariance Cov(M_R, pi_{R, z*})
    pi_star = a.gather(2, truth.long().unsqueeze(2)).squeeze(2).mean(dim=1)
    cov = float(((acr_mass - acr_mass.mean()) * (pi_star - pi_star.mean())).mean().item())
    tlm = float(compute_tlm(acr_sum, truth.long()).mean().item())

    np_count = int(non_prefix.sum().item())
    el_count = int(eligible.sum().item())
    return {
        "tlm": tlm,
        "non_prefix_rate": float(non_prefix.double().mean().item()),
        "mse_acr_all": float(mse_acr.mean().item()),
        "mse_topk_all": float(mse_top.mean().item()),
        "mse_full_all": float(mse_full.mean().item()),
        "mse_acr_non_prefix": float(mse_acr[non_prefix].mean().item()) if np_count else float("nan"),
        "mse_topk_non_prefix": float(mse_top[non_prefix].mean().item()) if np_count else float("nan"),
        "mse_full_non_prefix": float(mse_full[non_prefix].mean().item()) if np_count else float("nan"),
        "phase_eligible_n": float(el_count),
        "phase_win_rate": float((observed[eligible] > _TOL).double().mean().item()) if el_count else float("nan"),
        "phase_agreement": float((sign(predicted[eligible]) == sign(observed[eligible])).double().mean().item()) if el_count else float("nan"),
        "phase_max_residual": float((predicted[eligible] - observed[eligible]).abs().max().item()) if el_count else 0.0,
        "cross_sample_cov": cov,
    }
