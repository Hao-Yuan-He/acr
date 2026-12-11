"""Chess Attack benchmark (4 pieces, 6 piece types, Table 3 & Table 4)."""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets

from ..models import LeNet5, resolve_device, seed_everything
from ..retention import raw_marginals, select_supervision

BOARD_SIZE = 8
PIECE_NAMES = ("rook", "pawn", "bishop", "king", "knight", "queen")
NUM_CLASSES = 6
PIECE_COUNT = 4
_ASSIGN = np.asarray(list(itertools.product(range(NUM_CLASSES), repeat=PIECE_COUNT)), dtype=np.int64)
_BITS = 1 << np.arange(NUM_CLASSES, dtype=np.uint8)


def piece_attacks(piece: int, source: Sequence[int], target: Sequence[int]) -> bool:
    sr, sc = int(source[0]), int(source[1])
    tr, tc = int(target[0]), int(target[1])
    if (sr, sc) == (tr, tc):
        return False
    dr, dc = abs(tr - sr), abs(tc - sc)
    if piece == 0:  # rook
        return dr == 0 or dc == 0
    if piece == 1:  # pawn (diagonal step)
        return dr == 1 and dc == 1
    if piece == 2:  # bishop
        return dr == dc
    if piece == 3:  # king
        return max(dr, dc) == 1
    if piece == 4:  # knight
        return (dr, dc) in ((1, 2), (2, 1))
    if piece == 5:  # queen
        return dr == 0 or dc == 0 or dr == dc
    raise ValueError(f"Unknown piece label: {piece}")


def board_has_attack(labels: Iterable[int], positions: Iterable[Sequence[int]]) -> bool:
    labels = tuple(int(v) for v in labels)
    positions = tuple((int(p[0]), int(p[1])) for p in positions)
    return any(
        piece_attacks(labels[i], positions[i], positions[j])
        for i, j in itertools.permutations(range(len(labels)), 2)
    )


def _attack_codes(positions: np.ndarray) -> np.ndarray:
    r, c = positions[..., 0], positions[..., 1]
    dr = np.abs(r[:, :, None] - r[:, None, :])
    dc = np.abs(c[:, :, None] - c[:, None, :])
    distinct = (dr != 0) | (dc != 0)
    line = ((dr == 0) | (dc == 0)) & distinct
    diag = (dr == dc) & distinct
    rules = (
        line,
        (dr == 1) & (dc == 1),
        diag,
        np.maximum(dr, dc) == 1,
        ((dr == 1) & (dc == 2)) | ((dr == 2) & (dc == 1)),
        line | diag,
    )
    per_slot = np.stack([rule.any(axis=2) for rule in rules], axis=-1)
    return np.sum(per_slot.astype(np.uint8) * _BITS, axis=-1, dtype=np.uint8)


@dataclass
class _ChessSplit:
    images: torch.Tensor
    indices: torch.Tensor
    labels: torch.Tensor
    target: torch.Tensor
    table_ids: torch.Tensor


def _build_boards(size: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels_out = np.empty((size, PIECE_COUNT), dtype=np.int64)
    pos_out = np.empty((size, PIECE_COUNT, 2), dtype=np.int8)
    target_out = np.empty((size,), dtype=np.bool_)
    for i in range(size):
        want = bool(i % 2)
        for _ in range(10_000):
            labs = rng.integers(0, NUM_CLASSES, size=PIECE_COUNT)
            flat = rng.choice(BOARD_SIZE * BOARD_SIZE, size=PIECE_COUNT, replace=False)
            pos = np.stack([flat // BOARD_SIZE, flat % BOARD_SIZE], axis=1)
            if board_has_attack(labs, pos) == want:
                labels_out[i] = labs
                pos_out[i] = pos
                target_out[i] = want
                break
        else:
            raise RuntimeError("Failed to sample balanced chess board.")
    return labels_out, pos_out, target_out


def _prepare_splits(
    train_size: int,
    test_size: int,
    seed: int,
    *,
    data_root: Path,
    device: torch.device,
) -> tuple[_ChessSplit, _ChessSplit, torch.Tensor, torch.Tensor]:
    tr_labs, tr_pos, tr_tgt = _build_boards(train_size, seed)
    te_labs, te_pos, te_tgt = _build_boards(test_size, seed + 1)

    tr_keys = np.column_stack((_attack_codes(tr_pos), tr_tgt.astype(np.uint8)))
    te_keys = np.column_stack((_attack_codes(te_pos), te_tgt.astype(np.uint8)))
    patterns, inv = np.unique(np.concatenate([tr_keys, te_keys], axis=0), axis=0, return_inverse=True)
    tr_table_ids = inv[:train_size]
    te_table_ids = inv[train_size:]

    masks = np.empty((len(patterns), len(_ASSIGN)), dtype=np.bool_)
    for off in range(0, len(patterns), 128):
        chunk = patterns[off : off + 128]
        attacks = ((chunk[:, None, :PIECE_COUNT] & _BITS[_ASSIGN][None, :, :]) != 0).any(axis=2)
        masks[off : off + len(chunk)] = attacks == chunk[:, PIECE_COUNT : PIECE_COUNT + 1]

    def _source_images(is_train: bool, labs: np.ndarray, split_seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        ds = datasets.MNIST(root=str(data_root), train=is_train, download=True)
        imgs = ds.data.to(device=device, dtype=torch.float32).div_(255.0).unsqueeze(1)
        y_np = np.asarray(ds.targets, dtype=np.int64)
        buckets = [np.flatnonzero(y_np == z) for z in range(NUM_CLASSES)]
        rng = np.random.default_rng(split_seed)
        idx = np.fromiter(
            (buckets[z][int(rng.integers(0, len(buckets[z])))] for z in labs.ravel()),
            dtype=np.int64,
            count=labs.size,
        ).reshape(labs.shape)
        return imgs, torch.from_numpy(idx).to(device)

    tr_imgs, tr_idx = _source_images(True, tr_labs, seed)
    te_imgs, te_idx = _source_images(False, te_labs, seed + 1)

    tr_split = _ChessSplit(
        images=tr_imgs,
        indices=tr_idx,
        labels=torch.from_numpy(tr_labs).to(device),
        target=torch.from_numpy(tr_tgt).to(device),
        table_ids=torch.from_numpy(tr_table_ids).to(device=device, dtype=torch.long),
    )
    te_split = _ChessSplit(
        images=te_imgs,
        indices=te_idx,
        labels=torch.from_numpy(te_labs).to(device),
        target=torch.from_numpy(te_tgt).to(device),
        table_ids=torch.from_numpy(te_table_ids).to(device=device, dtype=torch.long),
    )
    valid_masks = torch.from_numpy(masks).to(device)
    codes_tensor = torch.from_numpy(patterns[:, :PIECE_COUNT].copy()).to(device)
    hits = (codes_tensor[:, :, None] & torch.as_tensor(_BITS, device=device)) != 0
    return tr_split, te_split, valid_masks, hits


def _chess_pool(
    probs: torch.Tensor,
    table_ids: torch.Tensor,
    valid_masks: torch.Tensor,
    assign: torch.Tensor,
    *,
    temp: float,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # probs: (B, 4, 6)
    p64 = probs.to(torch.float64)
    scores = sum(p64[:, j, assign[:, j]] for j in range(PIECE_COUNT)) / temp  # (B, 1296)
    valid = valid_masks[table_ids]
    weights = torch.softmax(scores.masked_fill(~valid, -torch.inf), dim=1)
    k = min(int(topk), assign.shape[0])
    vals, order = torch.sort(weights, dim=1, descending=True, stable=True)
    order = order[:, :k]
    labs = assign[order].contiguous()
    return labs, vals[:, :k].contiguous(), valid.gather(1, order).contiguous()


def run_chess(
    *,
    method: str = "acr",
    seed: int = 0,
    epochs: int = 20,
    warmup_epochs: int = 5,
    train_size: int = 60000,
    test_size: int = 10000,
    outer_batch_size: int = 2048,
    inner_batch_size: int = 128,
    topk: int = 32,
    temp: float = 0.2,
    acr_lambda: float = 1.0,
    lr: float = 1e-3,
    data_root: str | Path = "data",
    device: str = "auto",
    use_cuda_kernel: bool = True,
) -> dict[str, Any]:
    """Run Chess Attack benchmark (Table 3)."""
    seed_everything(seed)
    dev = resolve_device(device)
    tr_split, te_split, valid_masks, hits = _prepare_splits(
        train_size, test_size, seed, data_root=Path(data_root), device=dev
    )
    assign = torch.from_numpy(_ASSIGN).to(dev)
    model = LeNet5(num_classes=NUM_CLASSES).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.99))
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

        for off in range(0, train_size, outer_batch_size):
            end = min(off + outer_batch_size, train_size)
            idx = tr_split.indices[off:end].reshape(-1)
            x = tr_split.images[idx]
            model.eval()
            with torch.no_grad():
                probs = model(x).softmax(dim=-1).reshape(-1, PIECE_COUNT, NUM_CLASSES)
                labs, weights, valid = _chess_pool(
                    probs, tr_split.table_ids[off:end], valid_masks, assign, temp=temp, topk=topk
                )
                if active_method == "abl_hamming":
                    pred = probs.argmax(dim=-1)
                    dist = (labs != pred[:, None, :]).sum(dim=-1).to(torch.float64) - 1e-6 * weights
                    dist = dist.masked_fill(~valid, float("inf"))
                    best = dist.argmin(dim=1)
                    keep = torch.zeros_like(valid)
                    keep.scatter_(1, best[:, None], True)
                    ones = keep.to(dtype=weights.dtype)
                    lm = raw_marginals(labs, ones, NUM_CLASSES)
                    r_size = torch.ones(len(best), device=dev, dtype=torch.long)
                    r_mass = torch.ones(len(best), device=dev, dtype=weights.dtype)
                else:
                    out = select_supervision(
                        labs,
                        weights,
                        valid,
                        method=active_method,
                        class_num=NUM_CLASSES,
                        acr_lambda=acr_lambda,
                        use_cuda_kernel=use_cuda_kernel,
                    )
                    lm, r_size, r_mass = out.label_masses, out.retention_size, out.retained_mass
                size_sum += float(r_size.sum().item())
                mass_sum += float(r_mass.sum().item())

                perm = torch.randperm(len(x), device=dev, generator=rng)
                bx_all = x[perm]
                by_all = lm.reshape(-1, NUM_CLASSES).float()[perm]

            model.train()
            for inner in range(0, len(bx_all), inner_batch_size):
                bx = bx_all[inner : inner + inner_batch_size]
                by = by_all[inner : inner + inner_batch_size]
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(bx), by)
                loss.backward()
                optimizer.step()
                loss_sum += float(loss.detach().item()) * len(bx)

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elapsed = time.perf_counter() - t0
        history.append(
            {
                "epoch": epoch,
                "policy": active_method,
                "loss": loss_sum / (train_size * PIECE_COUNT),
                "retained_size": size_sum / train_size,
                "retained_mass": mass_sum / train_size,
                "epoch_s": elapsed,
            }
        )

    # Held-out evaluation
    model.eval()
    with torch.no_grad():
        all_preds = torch.cat([model(b).argmax(dim=1) for b in te_split.images.split(1024)])
        pred_boards = all_preds[te_split.indices]  # (N_test, 4)
        correct_piece = pred_boards == te_split.labels
        pred_attack = hits[te_split.table_ids].gather(2, pred_boards.unsqueeze(2)).squeeze(2).any(dim=1)
        correct_attack = pred_attack == te_split.target
        piece_acc = float(correct_piece.float().mean().item())
        attack_acc = float(correct_attack.float().mean().item())
        shortcut_rate = float((correct_attack & (~correct_piece.all(dim=1))).float().mean().item())

    return {
        "task": "chess_attack",
        "config": {
            "method": method,
            "seed": seed,
            "epochs": epochs,
            "warmup_epochs": effective_warmup,
            "train_size": train_size,
            "test_size": test_size,
            "topk": topk,
            "temp": temp,
            "acr_lambda": acr_lambda,
            "device": str(dev),
        },
        "metrics": {
            "attack_accuracy": attack_acc,
            "piece_accuracy": piece_acc,
            "shortcut_rate": shortcut_rate,
            "avg_retained_size": float(np.mean([h["retained_size"] for h in history[effective_warmup:]])),
            "total_train_s": float(sum(h["epoch_s"] for h in history)),
        },
        "history": history,
    }
