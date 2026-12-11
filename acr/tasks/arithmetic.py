"""Digit Addition (n=1..4) and Aggregated Mod Addition (19 learnable pairs)."""

from __future__ import annotations

import random
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets

from ..diagnostics import compute_theory_diagnostics, compute_tlm
from ..models import LeNet5, resolve_device, seed_everything
from ..retention import raw_marginals, select_supervision

# All 19 learnable modulus pairs (k1, k2) evaluated in the paper (MNIST & KMNIST = 38 tasks).
LEARNABLE_MOD_PAIRS: tuple[tuple[int, int], ...] = (
    (2, 5), (2, 7), (2, 9),
    (3, 4), (3, 5), (3, 7), (3, 8),
    (4, 5), (4, 7), (4, 9),
    (5, 6), (5, 7), (5, 8), (5, 9),
    (6, 7), (7, 8), (7, 9), (8, 9),
    (2, 3),
)


def _load_digit_split(
    dataset: str, root: Path, train: bool, normalize: bool, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    cls = datasets.MNIST if dataset == "MNIST" else datasets.KMNIST
    ds = cls(root=str(root), train=train, download=True)
    x = ds.data.to(device=device, dtype=torch.float32).div_(255.0)
    if normalize:
        x = x.sub_(0.1307).div_(0.3081)
    y = torch.as_tensor(ds.targets, device=device, dtype=torch.long)
    return x.unsqueeze(1), y


def _sequence_indices(
    base_len: int, seq_num: int, seq_len: int, seed: int, *, train: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate deterministic image index cycles and binary modulus selectors."""
    shuffle = random.Random(seed)
    if not train:
        discard = list(range(60000))
        shuffle.shuffle(discard)
    need = seq_num * seq_len
    base = list(range(base_len))
    random.Random(seed).shuffle(base)
    ids: list[int] = []
    while len(ids) < need:
        cycle = base.copy()
        shuffle.shuffle(cycle)
        ids.extend(cycle)
    op_rng = random.Random(seed)
    choices = [op_rng.randrange(2) for _ in range(seq_num)]
    return (
        torch.tensor(ids[:need], dtype=torch.long).reshape(seq_num, seq_len),
        torch.tensor(choices, dtype=torch.bool),
    )


def _mod_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    labs = np.zeros((100, 50, 2), dtype=np.int64)
    mask = np.zeros((100, 50), dtype=np.bool_)
    for k in range(2, 10):
        for r in range(k):
            vals = [(i, j) for i in range(10) for j in range(10) if (i + j) % k == r]
            labs[k * 10 + r, : len(vals)] = vals
            mask[k * 10 + r, : len(vals)] = True
    return torch.from_numpy(labs).to(device), torch.from_numpy(mask).to(device)


def _hard_hamming_targets(
    cand_labels: torch.Tensor,
    cand_weights: torch.Tensor,
    valid_mask: torch.Tensor,
    probs: torch.Tensor,
    class_num: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select the valid candidate with minimum Hamming distance to argmax(probs)."""
    pred = probs.argmax(dim=-1)  # (B, m)
    dist = (cand_labels != pred[:, None, :]).sum(dim=-1)  # (B, K)
    dist = dist.masked_fill(~valid_mask, cand_labels.shape[2] + 1)
    # Break ties by candidate weight (highest first) via lexicographic score
    score = dist.to(torch.float64) - 1e-6 * cand_weights.to(torch.float64)
    score = score.masked_fill(~valid_mask, float("inf"))
    best_idx = score.argmin(dim=1)  # (B,)
    keep = torch.zeros_like(valid_mask)
    keep.scatter_(1, best_idx[:, None], True)
    ones = keep.to(dtype=cand_weights.dtype)
    lm = raw_marginals(cand_labels, ones, class_num)
    return lm, torch.ones(len(best_idx), device=cand_labels.device, dtype=torch.long), torch.ones(len(best_idx), device=cand_labels.device, dtype=cand_weights.dtype)


def _mod_pool(
    logits: torch.Tensor,
    rows: torch.Tensor,
    tables: torch.Tensor,
    valid_tables: torch.Tensor,
    *,
    temp: float,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    probs = logits.softmax(dim=-1).reshape(-1, 2, 10).double()
    labs = tables[rows]
    valid = valid_tables[rows]
    scores = (probs[:, 0].gather(1, labs[:, :, 0]) + probs[:, 1].gather(1, labs[:, :, 1])) / temp
    weights = torch.softmax(scores.masked_fill(~valid, -torch.inf), dim=1)
    vals, order = torch.sort(weights, dim=1, descending=True, stable=True)
    k = min(int(topk), labs.shape[1])
    order = order[:, :k]
    return (
        labs.gather(1, order[:, :, None].expand(-1, -1, 2)).contiguous(),
        vals[:, :k].contiguous(),
        valid.gather(1, order).contiguous(),
        probs,
    )


def run_mod_addition(
    *,
    dataset: str = "MNIST",
    mod1: int = 3,
    mod2: int = 4,
    method: str = "acr",
    seed: int = 0,
    epochs: int = 40,
    warmup_epochs: int = 5,
    train_size: int = 30000,
    test_size: int = 10000,
    outer_batch_size: int = 2048,
    inner_batch_size: int = 128,
    topk: int = 32,
    temp: float = 0.2,
    acr_lambda: float = 1.0,
    lr: float = 3e-4,
    label_smoothing: float = 0.2,
    data_root: str | Path = "data",
    device: str = "auto",
    use_cuda_kernel: bool = True,
    record_diagnostics: bool = False,
) -> dict[str, Any]:
    """Run Aggregated Mod Addition (Table 2, Figs 2-5, Appendix C & D)."""
    seed_everything(seed)
    dev = resolve_device(device)
    root = Path(data_root)

    train_x, train_y = _load_digit_split(dataset, root, True, normalize=True, device=dev)
    test_x, test_y = _load_digit_split(dataset, root, False, normalize=True, device=dev)
    tables, valid_tables = _mod_tables(dev)

    tr_ids, tr_choice = _sequence_indices(len(train_x), train_size, 2, seed, train=True)
    te_ids, te_choice = _sequence_indices(len(test_x), test_size, 2, seed, train=False)
    tr_ids, tr_choice = tr_ids.to(dev), tr_choice.to(dev)
    te_ids, te_choice = te_ids.to(dev), te_choice.to(dev)

    tr_truth = train_y[tr_ids]  # (N, 2)
    tr_mod = torch.where(tr_choice, mod2, mod1)
    tr_rows = tr_mod * 10 + tr_truth.sum(dim=1).remainder(tr_mod)

    te_truth = test_y[te_ids]
    te_mod = torch.where(te_choice, mod2, mod1)

    model = LeNet5(num_classes=10).to(dev)
    optimizer = torch.optim.RMSprop(model.parameters(), lr=lr, alpha=0.9)
    rng = torch.Generator(device=dev).manual_seed(seed)

    native_single = method.lower() in ("abl_confidence", "abl_hamming")
    effective_warmup = 0 if native_single else warmup_epochs

    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        active_method = "a3bl" if epoch <= effective_warmup else method.lower()

        loss_sum = 0.0
        size_sum = 0.0
        mass_sum = 0.0
        tlm_sum = 0.0
        diag_acc: dict[str, list[float]] = {}

        for off in range(0, train_size, outer_batch_size):
            end = min(off + outer_batch_size, train_size)
            seg_ids = tr_ids[off:end].reshape(-1)
            seg_x = train_x[seg_ids]
            model.eval()
            with torch.no_grad():
                logits = model(seg_x)
                labs, weights, valid, probs = _mod_pool(
                    logits, tr_rows[off:end], tables, valid_tables, temp=temp, topk=topk
                )
                if active_method == "abl_hamming":
                    lm, r_size, r_mass = _hard_hamming_targets(labs, weights, valid, probs, 10)
                    sel_out = None
                else:
                    sel_out = select_supervision(
                        labs,
                        weights,
                        valid,
                        method=active_method,
                        class_num=10,
                        acr_lambda=acr_lambda,
                        use_cuda_kernel=use_cuda_kernel,
                    )
                    lm, r_size, r_mass = sel_out.label_masses, sel_out.retention_size, sel_out.retained_mass

                size_sum += float(r_size.sum().item())
                mass_sum += float(r_mass.sum().item())
                tlm_sum += float(compute_tlm(lm, tr_truth[off:end]).sum().item())

                if record_diagnostics and sel_out is not None and off == 0:
                    diag = compute_theory_diagnostics(labs, weights, valid, sel_out, tr_truth[off:end], 10)
                    for k_d, v_d in diag.items():
                        diag_acc.setdefault(k_d, []).append(v_d)

                perm = torch.randperm(len(seg_x), device=dev, generator=rng)
                batch_x = seg_x[perm]
                batch_y = lm.reshape(-1, 10).float()[perm]

            model.train()
            for inner in range(0, len(batch_x), inner_batch_size):
                bx = batch_x[inner : inner + inner_batch_size]
                by = batch_y[inner : inner + inner_batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(bx), by, label_smoothing=label_smoothing)
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach().item()) * len(bx)

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elapsed = time.perf_counter() - t0

        # Evaluate test accuracy per epoch for training trajectories
        model.eval()
        with torch.no_grad():
            preds = torch.cat([model(b).argmax(dim=1) for b in test_x.split(1024)])
            pred_pairs = preds[te_ids]
            char_acc = float((pred_pairs == te_truth).float().mean().item())
            task_acc = float(
                (pred_pairs.sum(dim=1).remainder(te_mod) == te_truth.sum(dim=1).remainder(te_mod))
                .float()
                .mean()
                .item()
            )

        row: dict[str, Any] = {
            "epoch": epoch,
            "policy": active_method,
            "loss": loss_sum / (2 * train_size),
            "retained_size": size_sum / train_size,
            "retained_mass": mass_sum / train_size,
            "tlm": tlm_sum / train_size,
            "test_char_acc": char_acc,
            "test_task_acc": task_acc,
            "epoch_s": elapsed,
        }
        if diag_acc:
            row["diagnostics"] = {k_d: float(np.nanmean(v_d)) for k_d, v_d in diag_acc.items()}
        history.append(row)

    final = history[-1]
    return {
        "task": "mod_addition",
        "config": {
            "dataset": dataset,
            "mod1": mod1,
            "mod2": mod2,
            "method": method,
            "seed": seed,
            "epochs": epochs,
            "warmup_epochs": effective_warmup,
            "topk": topk,
            "temp": temp,
            "acr_lambda": acr_lambda,
            "device": str(dev),
        },
        "metrics": {
            "test_char_acc": final["test_char_acc"],
            "test_task_acc": final["test_task_acc"],
            "final_tlm": final["tlm"],
            "avg_retained_size": float(np.mean([h["retained_size"] for h in history[effective_warmup:]])),
            "collapsed": final["test_char_acc"] < 0.5,
            "total_train_s": float(sum(h["epoch_s"] for h in history)),
        },
        "history": history,
    }


@lru_cache(maxsize=8)
def _number_table(n: int, device_str: str) -> tuple[torch.Tensor, torch.Tensor]:
    dev = torch.device(device_str)
    numbers = torch.arange(10**n, device=dev)
    digits = torch.stack([(numbers // (10**j)) % 10 for j in reversed(range(n))], dim=1)
    return numbers, digits


def _addition_sum(labels: torch.Tensor, n: int) -> torch.Tensor:
    place = torch.tensor([10**j for j in reversed(range(n))], device=labels.device)
    return ((labels[:, :n] + labels[:, n:]) * place).sum(dim=1)


def _addition_pool(
    probs: torch.Tensor,
    targets: torch.Tensor,
    n: int,
    *,
    temp: float,
    topk: int,
    more_revision: int,
    candidate_limit: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b = len(targets)
    numbers, digits = _number_table(n, str(probs.device))
    right = targets[:, None] - numbers
    valid = (right >= 0) & (right < len(numbers))
    right = right.clamp(0, len(numbers) - 1)

    predicted = probs.argmax(dim=2)
    probs64 = probs.to(torch.float64)
    distance = torch.zeros_like(right, dtype=torch.int32)
    scores = torch.zeros_like(right, dtype=torch.float64)
    for j in range(2 * n):
        col = digits[:, j % n]
        labels = col.expand(b, -1) if j < n else col[right]
        distance.add_(labels != predicted[:, j : j + 1])
        scores.add_(probs64[:, j].gather(1, labels))

    distance.masked_fill_(~valid, 2 * n + 1)
    eligible = valid & (distance <= distance.amin(dim=1, keepdim=True) + more_revision)
    if candidate_limit < len(numbers):
        boundary = distance.kthvalue(candidate_limit, dim=1, keepdim=True).values
        lower = distance < boundary
        tied = distance == boundary
        room = candidate_limit - lower.sum(dim=1, keepdim=True)
        eligible &= lower | (tied & (tied.cumsum(dim=1, dtype=torch.int32) <= room))

    weights = (scores / temp).masked_fill_(~eligible, -torch.inf).softmax(dim=1)
    k = min(int(topk), len(numbers))
    ordered = torch.argsort(weights, dim=1, descending=True, stable=True)[:, :k].contiguous()
    right_sel = right.gather(1, ordered)
    labs = torch.cat((digits[ordered], digits[right_sel]), dim=2).contiguous()
    return (
        labs,
        weights.gather(1, ordered).contiguous(),
        eligible.gather(1, ordered).contiguous(),
    )


def run_addition(
    *,
    dataset: str = "MNIST",
    digit_size: int = 2,
    method: str = "acr",
    seed: int = 0,
    epochs: int = 20,
    warmup_epochs: int = 5,
    train_size: int = 10000,
    test_size: int = 2000,
    outer_batch_size: int = 2048,
    inner_batch_size: int = 128,
    topk: int = 32,
    temp: float = 0.2,
    acr_lambda: float = 1.0,
    more_revision: int = 2,
    candidate_limit: int = 4096,
    lr: float = 1e-3,
    data_root: str | Path = "data",
    device: str = "auto",
    use_cuda_kernel: bool = True,
) -> dict[str, Any]:
    """Run multi-digit Addition (n in {1, 2, 3, 4}, Table 1)."""
    if digit_size not in (1, 2, 3, 4):
        raise ValueError("digit_size must be in {1, 2, 3, 4}")
    seed_everything(seed)
    dev = resolve_device(device)
    root = Path(data_root)

    train_x, train_y = _load_digit_split(dataset, root, True, normalize=False, device=dev)
    test_x, test_y = _load_digit_split(dataset, root, False, normalize=False, device=dev)

    m = 2 * digit_size
    tr_ids, _ = _sequence_indices(len(train_x), train_size, m, seed, train=True)
    te_ids, _ = _sequence_indices(len(test_x), test_size, m, seed, train=False)
    tr_ids, te_ids = tr_ids.to(dev), te_ids.to(dev)
    tr_targets = _addition_sum(train_y[tr_ids], digit_size)
    te_truth = test_y[te_ids]
    te_targets = _addition_sum(te_truth, digit_size)

    model = LeNet5(num_classes=10).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.99))
    rng = torch.Generator(device=dev).manual_seed(seed)

    native_single = method.lower() in ("abl_confidence", "abl_hamming")
    effective_warmup = 0 if native_single else warmup_epochs
    chunk = {1: 1024, 2: 1024, 3: 256, 4: 64}[digit_size]

    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        active_method = "a3bl" if epoch <= effective_warmup else method.lower()
        loss_sum = 0.0
        size_sum = 0.0
        mass_sum = 0.0

        for off in range(0, train_size, outer_batch_size):
            end = min(off + outer_batch_size, train_size)
            seg_ids = tr_ids[off:end]
            seg_x = train_x[seg_ids]  # (B, m, 1, 28, 28)
            seg_y = tr_targets[off:end]

            model.eval()
            targets_list = []
            with torch.no_grad():
                for cx, cy in zip(seg_x.split(chunk), seg_y.split(chunk)):
                    probs = model(cx.flatten(0, 1)).reshape(-1, m, 10).softmax(dim=2)
                    labs, weights, valid = _addition_pool(
                        probs,
                        cy,
                        digit_size,
                        temp=temp,
                        topk=topk,
                        more_revision=more_revision,
                        candidate_limit=candidate_limit,
                    )
                    if active_method == "abl_hamming":
                        lm, r_size, r_mass = _hard_hamming_targets(labs, weights, valid, probs, 10)
                    else:
                        out = select_supervision(
                            labs,
                            weights,
                            valid,
                            method=active_method,
                            class_num=10,
                            acr_lambda=acr_lambda,
                            use_cuda_kernel=use_cuda_kernel,
                        )
                        lm, r_size, r_mass = out.label_masses, out.retention_size, out.retained_mass
                    targets_list.append(lm.float())
                    size_sum += float(r_size.sum().item())
                    mass_sum += float(r_mass.sum().item())

                flat_x = seg_x.flatten(0, 1)
                flat_y = torch.cat(targets_list, dim=0).reshape(-1, 10)
                perm = torch.randperm(len(flat_x), device=dev, generator=rng)
                flat_x, flat_y = flat_x[perm], flat_y[perm]

            model.train()
            for inner in range(0, len(flat_x), inner_batch_size):
                bx = flat_x[inner : inner + inner_batch_size]
                by = flat_y[inner : inner + inner_batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(bx), by)
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach().item()) * len(bx)

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elapsed = time.perf_counter() - t0

        model.eval()
        with torch.no_grad():
            preds = torch.cat([model(b).argmax(dim=1) for b in test_x.split(1024)])[te_ids]
            char_acc = float((preds == te_truth).float().mean().item())
            task_acc = float((_addition_sum(preds, digit_size) == te_targets).float().mean().item())

        history.append(
            {
                "epoch": epoch,
                "policy": active_method,
                "loss": loss_sum / (train_size * m),
                "retained_size": size_sum / train_size,
                "retained_mass": mass_sum / train_size,
                "test_char_acc": char_acc,
                "test_task_acc": task_acc,
                "epoch_s": elapsed,
            }
        )

    final = history[-1]
    return {
        "task": "addition",
        "config": {
            "dataset": dataset,
            "digit_size": digit_size,
            "method": method,
            "seed": seed,
            "epochs": epochs,
            "warmup_epochs": effective_warmup,
            "topk": topk,
            "temp": temp,
            "acr_lambda": acr_lambda,
            "device": str(dev),
        },
        "metrics": {
            "test_char_acc": final["test_char_acc"],
            "test_task_acc": final["test_task_acc"],
            "avg_retained_size": float(np.mean([h["retained_size"] for h in history[effective_warmup:]])),
            "total_train_s": float(sum(h["epoch_s"] for h in history)),
        },
        "history": history,
    }
