"""Abductive Candidate Retention (ACR)."""

from .cuda_ext import cuda_kernel_available, fused_a3bl_marginalize, fused_greedy_acr
from .retention import (
    BatchRetentionOutput,
    RetentionResult,
    acr_objective,
    batch_retain_candidates,
    batch_retain_candidates_torch,
    retain_candidates,
    select_supervision,
    weighted_ambiguity,
)

__all__ = [
    "BatchRetentionOutput",
    "RetentionResult",
    "acr_objective",
    "batch_retain_candidates",
    "batch_retain_candidates_torch",
    "cuda_kernel_available",
    "fused_a3bl_marginalize",
    "fused_greedy_acr",
    "retain_candidates",
    "select_supervision",
    "weighted_ambiguity",
]
