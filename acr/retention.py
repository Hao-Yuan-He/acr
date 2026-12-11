"""Core Abductive Candidate Retention (ACR) selection and supervision targets.

Provides:
- ``retain_candidates``: exact single-example NumPy reference (Algorithm 1).
- ``batch_retain_candidates_torch``: batched PyTorch implementation (CPU/GPU).
- ``batch_retain_candidates``: unified batched entry that uses the fused CUDA
  kernel by default on GPU when supported, falling back cleanly to PyTorch.
- ``select_supervision``: unified policy dispatcher for ACR, A3BL, ABL baselines
  (``abl_confidence``, ``abl_hamming``), and objective ablations
  (``acr_wo_mass``, ``acr_wo_uncertainty``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from .cuda_ext import (
    cuda_kernel_available,
    fused_a3bl_marginalize,
    fused_greedy_acr,
    supports_fused_shape,
)

Candidate = tuple[int, ...]


@dataclass(frozen=True)
class RetentionResult:
    candidates: list[Candidate]
    probs: np.ndarray
    stats: dict[str, float]


@dataclass(frozen=True)
class BatchRetentionOutput:
    selected_mask: torch.Tensor   # (B, K) bool
    label_masses: torch.Tensor    # (B, m, C) unnormalized retained marginals M_t * pi_t
    retained_mass: torch.Tensor   # (B,) M_t
    ambiguity: torch.Tensor       # (B,) U_theta(R)
    objective: torch.Tensor       # (B,) J_theta(R)
    retention_size: torch.Tensor  # (B,) int64


def weighted_ambiguity(
    candidates: Sequence[Candidate], probs: Sequence[float], class_num: int
) -> float:
    if not candidates:
        return 0.0
    weights = np.asarray(probs, dtype=float)
    mass = float(weights.sum())
    if mass <= 0.0:
        return 0.0
    slot_count = len(candidates[0])
    marginals = np.zeros((slot_count, class_num), dtype=float)
    for candidate, weight in zip(candidates, weights):
        for slot, label in enumerate(candidate):
            marginals[slot, int(label)] += float(weight)
    marginals /= mass
    return float(np.mean(1.0 - marginals.max(axis=1)))


def acr_objective(
    candidates: Sequence[Candidate],
    probs: Sequence[float],
    acr_lambda: float,
    class_num: int,
) -> float:
    mass = float(np.asarray(probs, dtype=float).sum()) if len(probs) else 0.0
    return float(weighted_ambiguity(candidates, probs, class_num) + float(acr_lambda) * (1.0 - mass))


def retain_candidates(
    candidates: Sequence[Candidate],
    candidate_probs: Sequence[float],
    *,
    topk: int = 32,
    acr_lambda: float = 1.0,
    class_num: int = 10,
) -> RetentionResult:
    """Algorithm 1: exact single-example greedy candidate retention (NumPy)."""
    if len(candidates) != len(candidate_probs):
        raise ValueError("candidates and candidate_probs must have equal length")
    if not candidates:
        empty = np.asarray([], dtype=float)
        return RetentionResult(
            [],
            empty,
            {
                "retention_size": 0.0,
                "retained_mass": 0.0,
                "ambiguity": 0.0,
                "objective": float(acr_lambda),
            },
        )

    ordered = sorted(
        zip(candidates, candidate_probs),
        key=lambda item: (-float(item[1]), tuple(int(x) for x in item[0])),
    )
    if topk != -1:
        ordered = ordered[: min(int(topk), len(ordered))]
    pool_candidates = [tuple(int(x) for x in c) for c, _ in ordered]
    pool_probs = np.asarray([float(p) for _, p in ordered], dtype=float)
    pool_arr = np.asarray(pool_candidates, dtype=np.int64)
    slot_count = pool_arr.shape[1]

    slot_indices = np.arange(slot_count, dtype=np.int64)
    label_masses = np.zeros((slot_count, class_num), dtype=float)
    selected = [0]
    mass = float(pool_probs[0])
    label_masses[slot_indices, pool_arr[0]] += mass
    row_max = label_masses.max(axis=1)
    lam = float(acr_lambda)
    current_amb = 0.0 if mass <= 0.0 else float(1.0 - row_max.mean() / mass)
    current_obj = float(current_amb + lam * (1.0 - mass))

    remaining = np.arange(1, len(pool_candidates), dtype=np.int64)
    while remaining.size > 0:
        cand_labels = pool_arr[remaining]
        cand_weights = pool_probs[remaining]
        updated = label_masses[slot_indices[None, :], cand_labels] + cand_weights[:, None]
        new_row_max = np.maximum(row_max[None, :], updated)
        new_mass = mass + cand_weights
        safe_mass = np.where(new_mass > 0.0, new_mass, 1.0)
        new_amb = np.where(new_mass > 0.0, 1.0 - new_row_max.mean(axis=1) / safe_mass, 0.0)
        trial_obj = new_amb + lam * (1.0 - new_mass)

        best_pos = int(np.argmin(trial_obj))
        best_obj = float(trial_obj[best_pos])
        if not (best_obj < current_obj):
            break

        best_idx = int(remaining[best_pos])
        selected.append(best_idx)
        w = float(pool_probs[best_idx])
        mass += w
        label_masses[slot_indices, pool_arr[best_idx]] += w
        row_max = np.maximum(row_max, label_masses[slot_indices, pool_arr[best_idx]])
        current_obj = best_obj
        remaining = np.delete(remaining, best_pos)

    sel_cands = [pool_candidates[i] for i in selected]
    sel_probs = pool_probs[selected]
    amb = weighted_ambiguity(sel_cands, sel_probs, class_num)
    stats = {
        "retention_size": float(len(sel_cands)),
        "retained_mass": float(sel_probs.sum()),
        "ambiguity": amb,
        "objective": float(amb + lam * (1.0 - float(sel_probs.sum()))),
    }
    return RetentionResult(sel_cands, sel_probs, stats)


@torch.no_grad()
def batch_retain_candidates_torch(
    cand_labels: torch.Tensor,
    cand_weights: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    class_num: int,
    acr_lambda: float = 1.0,
) -> BatchRetentionOutput:
    """Vectorized PyTorch greedy ACR (CPU/GPU fallback, exact parity with Algorithm 1)."""
    if cand_labels.ndim != 3:
        raise ValueError(f"Expected cand_labels of shape (B, K, m), got {tuple(cand_labels.shape)}")
    b, k, m = cand_labels.shape
    device = cand_labels.device
    dtype = cand_weights.dtype

    if valid_mask is None:
        valid_mask = torch.ones((b, k), dtype=torch.bool, device=device)
    else:
        valid_mask = valid_mask.to(device=device, dtype=torch.bool)

    cand_labels = cand_labels.to(dtype=torch.long)
    cand_weights = torch.where(valid_mask, cand_weights, torch.zeros_like(cand_weights))

    selected_mask = torch.zeros((b, k), dtype=torch.bool, device=device)
    label_masses = torch.zeros((b, m, class_num), dtype=dtype, device=device)
    mass = torch.zeros((b,), dtype=dtype, device=device)
    row_max = torch.zeros((b, m), dtype=dtype, device=device)
    lam = float(acr_lambda)
    cur_obj = torch.full((b,), lam, dtype=dtype, device=device)

    if k == 0 or b == 0:
        return BatchRetentionOutput(
            selected_mask=selected_mask,
            label_masses=label_masses,
            retained_mass=mass,
            ambiguity=torch.zeros((b,), dtype=dtype, device=device),
            objective=cur_obj,
            retention_size=torch.zeros((b,), dtype=torch.long, device=device),
        )

    has_first = valid_mask[:, 0]
    selected_mask[:, 0] = has_first
    w0 = torch.where(has_first, cand_weights[:, 0], torch.zeros_like(mass))
    mass = w0.clone()
    label_masses.scatter_add_(2, cand_labels[:, 0, :].unsqueeze(-1), w0.view(b, 1, 1).expand(b, m, 1))
    row_max = label_masses.max(dim=-1).values
    cur_obj = lam * (1.0 - mass)

    active = has_first & (valid_mask[:, 1:].any(dim=1) if k > 1 else torch.zeros_like(has_first))
    cand_labels_t = cand_labels.transpose(1, 2).contiguous()

    for _ in range(k - 1):
        if not bool(active.any()):
            break
        idx = torch.nonzero(active, as_tuple=False).squeeze(-1)
        lm_a = label_masses[idx]
        cl_t_a = cand_labels_t[idx]
        cw_a = cand_weights[idx]
        rm_a = row_max[idx]
        m_a = mass[idx]
        avail = valid_mask[idx] & (~selected_mask[idx])

        b_at_c = torch.gather(lm_a, dim=2, index=cl_t_a).transpose(1, 2)
        updated = b_at_c + cw_a.unsqueeze(-1)
        new_row_max = torch.maximum(rm_a.unsqueeze(1), updated)
        new_mass = m_a.unsqueeze(1) + cw_a

        safe_mass = torch.where(new_mass > 0.0, new_mass, torch.ones_like(new_mass))
        new_amb = torch.where(
            new_mass > 0.0,
            1.0 - new_row_max.mean(dim=-1) / safe_mass,
            torch.zeros_like(new_mass),
        )
        trial_obj = (new_amb + lam * (1.0 - new_mass)).masked_fill(~avail, float("inf"))

        best_obj, best_k = trial_obj.min(dim=1)
        improved = best_obj < cur_obj[idx]
        if not bool(improved.any()):
            active[idx] = False
            break

        not_imp = idx[~improved]
        if not_imp.numel() > 0:
            active[not_imp] = False

        imp_idx = idx[improved]
        imp_k = best_k[improved]
        selected_mask[imp_idx, imp_k] = True
        w_sel = cand_weights[imp_idx, imp_k]
        c_sel = cand_labels[imp_idx, imp_k]
        mass[imp_idx] = mass[imp_idx] + w_sel

        lm_imp = label_masses[imp_idx]
        lm_imp.scatter_add_(2, c_sel.unsqueeze(-1), w_sel.view(-1, 1, 1).expand(-1, m, 1))
        label_masses[imp_idx] = lm_imp
        row_max[imp_idx] = lm_imp.max(dim=-1).values
        cur_obj[imp_idx] = best_obj[improved]

        still_avail = (valid_mask[imp_idx] & (~selected_mask[imp_idx])).any(dim=1)
        done_imp = imp_idx[~still_avail]
        if done_imp.numel() > 0:
            active[done_imp] = False

    safe_final = torch.where(mass > 0.0, mass, torch.ones_like(mass))
    ambiguity = torch.where(mass > 0.0, 1.0 - row_max.mean(dim=-1) / safe_final, torch.zeros_like(mass))
    objective = ambiguity + lam * (1.0 - mass)
    retention_size = selected_mask.sum(dim=1, dtype=torch.long)

    return BatchRetentionOutput(
        selected_mask=selected_mask,
        label_masses=label_masses,
        retained_mass=mass,
        ambiguity=ambiguity,
        objective=objective,
        retention_size=retention_size,
    )


@torch.no_grad()
def batch_retain_candidates(
    cand_labels: torch.Tensor,
    cand_weights: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    class_num: int,
    acr_lambda: float = 1.0,
    ranked: bool = True,
    use_cuda_kernel: bool = True,
) -> BatchRetentionOutput:
    """Run batched greedy ACR, using the fused CUDA kernel by default on GPU."""
    b, k, _ = cand_labels.shape
    if valid_mask is None:
        valid_mask = torch.ones((b, k), dtype=torch.bool, device=cand_labels.device)

    if use_cuda_kernel and supports_fused_shape(cand_labels, class_num) and cuda_kernel_available(cand_labels.device):
        out = fused_greedy_acr(
            cand_labels,
            cand_weights,
            valid_mask,
            class_num=class_num,
            acr_lambda=acr_lambda,
            ranked=ranked,
            return_diagnostics=True,
        )
        safe_mass = torch.where(out.retained_mass > 0.0, out.retained_mass, torch.ones_like(out.retained_mass))
        amb = torch.where(
            out.retained_mass > 0.0,
            1.0 - out.label_masses.amax(dim=-1).mean(dim=-1) / safe_mass,
            torch.zeros_like(out.retained_mass),
        )
        return BatchRetentionOutput(
            selected_mask=out.selected_mask,
            label_masses=out.label_masses,
            retained_mass=out.retained_mass,
            ambiguity=amb,
            objective=out.objective,
            retention_size=out.retention_size,
        )

    return batch_retain_candidates_torch(
        cand_labels,
        cand_weights,
        valid_mask,
        class_num=class_num,
        acr_lambda=acr_lambda,
    )


@torch.no_grad()
def raw_marginals(labels: torch.Tensor, weights: torch.Tensor, class_num: int) -> torch.Tensor:
    b, _, m = labels.shape
    dest = weights.new_zeros((b, m, class_num))
    return dest.scatter_add_(2, labels.transpose(1, 2), weights[:, None, :].expand(-1, m, -1))


@torch.no_grad()
def select_supervision(
    cand_labels: torch.Tensor,
    cand_weights: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    method: str,
    class_num: int,
    acr_lambda: float = 1.0,
    use_cuda_kernel: bool = True,
) -> BatchRetentionOutput:
    """Compute retained soft targets for ACR, A3BL, ABL-confidence, and ablations.

    Supported ``method`` values:
    - ``acr``: Algorithm 1 greedy retention with ``acr_lambda``.
    - ``a3bl`` / ``acr_wo_uncertainty``: full-pool marginalization (all valid candidates).
    - ``acr_wo_mass``: singleton retention (highest-weight anchor, unnormalized).
    - ``abl_confidence``: single highest-weight candidate with hard one-hot target.
    """
    key = method.lower()
    if key == "acr":
        return batch_retain_candidates(
            cand_labels,
            cand_weights,
            valid_mask,
            class_num=class_num,
            acr_lambda=acr_lambda,
            ranked=True,
            use_cuda_kernel=use_cuda_kernel,
        )

    b, k, m = cand_labels.shape
    if key in ("a3bl", "acr_wo_uncertainty"):
        if use_cuda_kernel and supports_fused_shape(cand_labels, class_num) and cuda_kernel_available(cand_labels.device):
            out = fused_a3bl_marginalize(cand_labels, cand_weights, valid_mask, class_num)
            lm, mass, size = out.label_masses, out.retained_mass, out.retention_size
        else:
            kept_w = cand_weights.masked_fill(~valid_mask, 0.0)
            lm = raw_marginals(cand_labels, kept_w, class_num)
            mass = kept_w.sum(dim=1)
            size = valid_mask.sum(dim=1, dtype=torch.long)
        keep = valid_mask
    elif key == "acr_wo_mass":
        keep = torch.zeros_like(valid_mask)
        keep[:, 0] = valid_mask[:, 0]
        kept_w = cand_weights * keep
        lm = raw_marginals(cand_labels, kept_w, class_num)
        mass = kept_w.sum(dim=1)
        size = keep.sum(dim=1, dtype=torch.long)
    elif key == "abl_confidence":
        keep = torch.zeros_like(valid_mask)
        keep[:, 0] = valid_mask[:, 0]
        ones = keep.to(dtype=cand_weights.dtype)
        lm = raw_marginals(cand_labels, ones, class_num)
        mass = ones.sum(dim=1)
        size = keep.sum(dim=1, dtype=torch.long)
    else:
        raise ValueError(f"Unknown supervision method: {method}")

    safe_mass = torch.where(mass > 0.0, mass, torch.ones_like(mass))
    amb = torch.where(mass > 0.0, 1.0 - lm.amax(dim=-1).mean(dim=-1) / safe_mass, torch.zeros_like(mass))
    obj = amb + float(acr_lambda) * (1.0 - mass)
    return BatchRetentionOutput(
        selected_mask=keep,
        label_masses=lm,
        retained_mass=mass,
        ambiguity=amb,
        objective=obj,
        retention_size=size,
    )
