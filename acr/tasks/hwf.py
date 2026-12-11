"""Handwritten Formula Reasoning (HWF) benchmark (Table 3)."""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import transforms

from ..models import LeNet5, resolve_device, seed_everything
from ..retention import retain_candidates

SYMBOLS = tuple(str(i) for i in range(1, 10)) + ("+", "-", "times", "div")
NUM_CLASSES = len(SYMBOLS)


def formula_values(candidates: np.ndarray) -> np.ndarray:
    c = np.asarray(candidates)
    total = np.zeros(len(c), dtype=np.float64)
    term = c[:, 0].astype(np.float64) + 1.0
    for j in range(1, c.shape[1], 2):
        op, num = c[:, j], c[:, j + 1].astype(np.float64) + 1.0
        add_sub = (op == 9) | (op == 10)
        total[add_sub] += term[add_sub]
        term = np.where(
            op == 9,
            num,
            np.where(op == 10, -num, np.where(op == 11, term * num, term / num)),
        )
    return total + term


class FormulaCache:
    def __init__(self) -> None:
        self._tables: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._cache: dict[tuple[int, float], np.ndarray] = {}

    def candidates_for(self, length: int, value: float) -> np.ndarray:
        key = (int(length), float(value))
        if key not in self._cache:
            if length not in self._tables:
                domains = [range(9) if j % 2 == 0 else range(9, 13) for j in range(length)]
                cands = np.asarray(list(itertools.product(*domains)), dtype=np.uint8)
                vals = formula_values(cands)
                order = np.argsort(vals, kind="stable")
                self._tables[length] = (cands[order], vals[order])
            cs, vals = self._tables[length]
            lo = int(np.searchsorted(vals, value - 1e-3, side="left"))
            hi = int(np.searchsorted(vals, value + 1e-3, side="right"))
            pool = cs[lo:hi]
            if not len(pool):
                raise ValueError(f"No valid HWF formula for length={length}, value={value}")
            self._cache[key] = pool
        return self._cache[key]


class HWFDataset(Dataset):
    def __init__(self, root: str | Path, split: str, *, truth: bool = False) -> None:
        self.root = Path(root)
        rows = json.loads((self.root / f"expr_{split}.json").read_text(encoding="utf-8"))
        # Standard A3BL/NeSy filter: expressions of length > 3
        self.rows = [r for r in rows if len(r["img_paths"]) > 3]
        self.truth = truth
        self._cache: dict[str, torch.Tensor] = {}
        self._tfm = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (1.0,))])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        imgs = []
        for rel in row["img_paths"]:
            if rel not in self._cache:
                with Image.open(self.root / "Handwritten_Math_Symbols" / rel) as im:
                    self._cache[rel] = self._tfm(im.convert("L"))
            imgs.append(self._cache[rel])
        labels = tuple(SYMBOLS.index(p.split("/")[0]) for p in row["img_paths"]) if self.truth else None
        return torch.stack(imgs), float(row["res"]), labels


def _collate(batch):
    lengths = [len(x[0]) for x in batch]
    return torch.cat([x[0] for x in batch]), lengths, [x[1] for x in batch], [x[2] for x in batch]


def _hwf_supervision(
    model: torch.nn.Module,
    images: torch.Tensor,
    lengths: list[int],
    values: list[float],
    *,
    method: str,
    cache: FormulaCache,
    temp: float,
    topk: int,
    acr_lambda: float,
    device: torch.device,
) -> tuple[torch.Tensor, float, float]:
    model.eval()
    with torch.no_grad():
        probs = torch.cat([torch.softmax(model(x.to(device)), dim=-1).cpu() for x in images.split(1024)]).numpy()

    targets, sizes, masses = [], [], []
    offset = 0
    key = method.lower()
    for length, value in zip(lengths, values):
        pool = cache.candidates_for(length, value)
        p = np.asarray(probs[offset : offset + length], dtype=np.float64)
        scores = p[np.arange(length)[None, :], pool].sum(axis=1) / temp
        scores -= scores.max()
        weights = np.exp(scores)
        weights /= weights.sum()

        if key == "a3bl":
            tgt = np.stack([np.bincount(pool[:, j], weights=weights, minlength=NUM_CLASSES) for j in range(length)])
            sz, ms = float(len(pool)), 1.0
        elif key == "acr":
            res = retain_candidates(pool.tolist(), weights, topk=topk, acr_lambda=acr_lambda, class_num=NUM_CLASSES)
            sel = np.asarray(res.candidates, dtype=np.int64)
            tgt = np.stack([np.bincount(sel[:, j], weights=res.probs, minlength=NUM_CLASSES) for j in range(length)])
            sz, ms = res.stats["retention_size"], res.stats["retained_mass"]
        elif key == "abl_confidence":
            best = pool[int(np.argmax(weights))]
            tgt = np.eye(NUM_CLASSES, dtype=np.float64)[best]
            sz, ms = 1.0, 1.0
        elif key == "abl_hamming":
            pred = p.argmax(axis=1)
            dists = (pool != pred[None, :]).sum(axis=1)
            best_idx = int(np.lexsort((-weights, dists))[0])
            tgt = np.eye(NUM_CLASSES, dtype=np.float64)[pool[best_idx]]
            sz, ms = 1.0, 1.0
        else:
            raise ValueError(f"Unknown method for HWF: {method}")

        targets.append(tgt.astype(np.float32))
        sizes.append(sz)
        masses.append(ms)
        offset += length

    return (
        torch.as_tensor(np.concatenate(targets, axis=0), dtype=torch.float32, device=device),
        float(np.mean(sizes)),
        float(np.mean(masses)),
    )


@torch.no_grad()
def _evaluate_hwf(model: torch.nn.Module, data: HWFDataset, device: torch.device) -> dict[str, float]:
    model.eval()
    sym_ok = syms = form_ok = count = 0
    for images, lengths, values, labels in DataLoader(data, batch_size=128, shuffle=False, collate_fn=_collate):
        preds = torch.cat([model(x.to(device)).argmax(dim=-1).cpu() for x in images.split(1024)]).numpy()
        offset = 0
        for length, value, truth in zip(lengths, values, labels):
            pred = preds[offset : offset + length]
            ok_sym = int((pred == truth).sum())
            valid = bool(np.all(pred[::2] < 9) and np.all(pred[1::2] >= 9))
            ok_form = valid and abs(float(formula_values(pred[None, :])[0]) - value) <= 1e-3
            sym_ok += ok_sym
            syms += length
            form_ok += int(ok_form)
            count += 1
            offset += length
    return {
        "symbol_accuracy": sym_ok / max(syms, 1),
        "formula_accuracy": form_ok / max(count, 1),
    }


def run_hwf(
    *,
    data_dir: str | Path,
    method: str = "acr",
    seed: int = 0,
    epochs: int = 20,
    warmup_epochs: int = 5,
    outer_batch_size: int = 256,
    inner_batch_size: int = 128,
    topk: int = 32,
    temp: float = 0.2,
    acr_lambda: float = 1.0,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device: str = "auto",
) -> dict[str, Any]:
    """Run Handwritten Formula Reasoning (HWF) benchmark (Table 3)."""
    seed_everything(seed)
    dev = resolve_device(device)
    train_data = HWFDataset(data_dir, "train", truth=False)
    test_data = HWFDataset(data_dir, "test", truth=True)
    cache = FormulaCache()

    model = LeNet5(num_classes=NUM_CLASSES, image_size=(45, 45)).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.99), weight_decay=weight_decay)

    native_single = method.lower() in ("abl_confidence", "abl_hamming")
    effective_warmup = 0 if native_single else warmup_epochs

    history: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        active_method = "a3bl" if epoch <= effective_warmup else method.lower()
        losses, sizes, masses = [], [], []
        outer = DataLoader(train_data, batch_size=outer_batch_size, shuffle=False, collate_fn=_collate)
        for images, lengths, values, _ in outer:
            soft, sz, ms = _hwf_supervision(
                model,
                images,
                lengths,
                values,
                method=active_method,
                cache=cache,
                temp=temp,
                topk=topk,
                acr_lambda=acr_lambda,
                device=dev,
            )
            model.train()
            inner = DataLoader(TensorDataset(images.to(dev), soft), batch_size=inner_batch_size, shuffle=True)
            for bx, by in inner:
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(bx), by)
                loss.backward()
                optimizer.step()
                losses.append(float(loss.detach().item()))
            sizes.append(sz)
            masses.append(ms)

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        history.append(
            {
                "epoch": epoch,
                "policy": active_method,
                "loss": float(np.mean(losses)),
                "retained_size": float(np.mean(sizes)),
                "retained_mass": float(np.mean(masses)),
                "epoch_s": time.perf_counter() - t0,
            }
        )

    metrics = _evaluate_hwf(model, test_data, dev)
    metrics["avg_retained_size"] = float(np.mean([h["retained_size"] for h in history[effective_warmup:]]))
    metrics["total_train_s"] = float(sum(h["epoch_s"] for h in history))
    return {
        "task": "hwf",
        "config": {
            "method": method,
            "seed": seed,
            "epochs": epochs,
            "warmup_epochs": effective_warmup,
            "topk": topk,
            "temp": temp,
            "acr_lambda": acr_lambda,
            "device": str(dev),
        },
        "metrics": metrics,
        "history": history,
    }
