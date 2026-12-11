"""Judicial Sentencing benchmark (Table 3)."""

from __future__ import annotations

import csv
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from torch import nn

from ..models import resolve_device, seed_everything
from ..retention import retain_candidates

LABELS = (
    "no_damage",
    "attitude",
    "surrender",
    "again",
    "young",
    "forgive",
    "tool",
    "indoor",
    "theft",
)

_MATCH_PATTERNS = (
    ("no_damage", ("追回", "退还", "没有给被害人造成损失", "赔偿", "发还", "退缴", "退赔", "追还", "退赃", "返还", "未给被害人造成经济损失", "归还")),
    ("attitude", ("如实供述", "主动交代", "认罪", "悔罪", "坦白", "如实交待")),
    ("surrender", ("自首",)),
    ("again", ("因犯", "曾因犯罪", "累犯", "前科")),
    ("young", ("未成年", "未满十八周岁", "未满18周岁", "不满十八周岁", "不满18周岁")),
    ("forgive", ("谅解", "原谅")),
    ("tool", ("作案工具", "盗窃用的工具", "盗窃用工具")),
    ("indoor", ("入室", "入户", "家中", "卧室")),
    ("theft", ("扒窃", "扒取", "扒走", "上衣", "口袋", "衣兜")),
)


@dataclass(frozen=True)
class JudicialCase:
    ah: str
    text: str
    money: float
    attrs: np.ndarray
    months: float


def _json_records(path: Path) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            records = json.loads(line)
            records = records if isinstance(records, list) else [records]
            if records:
                grouped.setdefault(records[0]["ah"], []).extend(records)
    return grouped


def load_cases(data_dir: str | Path, json_name: str, csv_name: str) -> list[JudicialCase]:
    root = Path(data_dir)
    text_by_ah = _json_records(root / json_name)
    cases: list[JudicialCase] = []
    with (root / csv_name).open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            money = float(row["sum"])
            months = float(row["year_num"])
            if money < 0.1 or months == 0 or money >= 30000:
                continue
            records = text_by_ah.get(row["ah"], [])
            text = "".join(str(r.get("sentence", "")).replace(" ", "") for r in records)
            attrs = np.asarray([int(row[f"{label}_bool"]) for label in LABELS], dtype=np.int64)
            cases.append(JudicialCase(row["ah"], text, money, attrs, months))
    return cases


def weak_match(text: str) -> np.ndarray:
    text = str(text).replace(" ", "")
    result = np.zeros(len(LABELS), dtype=np.int64)
    for idx, (_, patterns) in enumerate(_MATCH_PATTERNS):
        for pat in patterns:
            pos = text.find(pat)
            if pos < 0:
                continue
            if idx == 0 and pos > 0 and text[pos - 1] == "未":
                continue
            if idx in (7, 8) and "多次盗窃、入户盗窃、携带凶器盗窃、扒窃的" in text:
                continue
            result[idx] = 1
            break
    return result


def _rule_valid(candidate: Sequence[int]) -> bool:
    return not (
        (candidate[7] == 1 and candidate[8] == 1)
        or (candidate[5] == 1 and candidate[0] == 0)
        or (candidate[2] == 1 and candidate[1] == 0)
    )


def generate_candidates(weak_labels: Sequence[int], max_changes: int = 2) -> list[tuple[int, ...]]:
    weak = tuple(int(v) for v in weak_labels)
    candidates: list[tuple[int, ...]] = []
    for k in range(max_changes + 1):
        for changed in itertools.combinations(range(len(LABELS)), k):
            cand = list(weak)
            for pos in changed:
                cand[pos] = 1 - cand[pos]
            ct = tuple(cand)
            if _rule_valid(ct):
                candidates.append(ct)
    return candidates


def _candidate_weights(probs: np.ndarray, candidates: Sequence[Sequence[int]], temp: float) -> np.ndarray:
    scores = np.asarray(
        [sum(float(probs[j, int(lbl)]) for j, lbl in enumerate(c)) / temp for c in candidates],
        dtype=np.float64,
    )
    scores -= scores.max()
    w = np.exp(scores)
    return w / w.sum()


def _aggregate(candidates: Sequence[Sequence[int]], weights: Sequence[float]) -> np.ndarray:
    arr = np.asarray(candidates, dtype=np.int64)
    w = np.asarray(weights, dtype=np.float64)
    total = float(w.sum())
    w = w / total if total > 0 else np.full_like(w, 1.0 / len(w))
    out = np.zeros((len(LABELS), 2), dtype=np.float64)
    for j in range(len(LABELS)):
        out[j, 0] = w[arr[:, j] == 0].sum()
        out[j, 1] = w[arr[:, j] == 1].sum()
    return out


def _choose_target(
    probs: np.ndarray,
    candidates: Sequence[tuple[int, ...]],
    *,
    method: str,
    topk: int,
    temp: float,
    acr_lambda: float,
) -> tuple[np.ndarray, float]:
    w = _candidate_weights(probs, candidates, temp)
    key = method.lower()
    if key == "acr":
        res = retain_candidates(candidates, w, topk=topk, acr_lambda=acr_lambda, class_num=2)
        return _aggregate(res.candidates, res.probs)[:, 1], res.stats["retention_size"]
    if key == "a3bl":
        order = np.argsort(-w, kind="stable")[: min(topk, len(w))]
        sel_c = [candidates[i] for i in order]
        return _aggregate(sel_c, w[order])[:, 1], float(len(sel_c))
    if key == "abl_confidence":
        best = int(np.argmax(w))
        return np.asarray(candidates[best], dtype=np.float64), 1.0
    if key == "abl_hamming":
        pred = (probs[:, 1] >= 0.5).astype(np.int64)
        dists = [int(np.sum(np.asarray(c) != pred)) for c in candidates]
        best = min(range(len(candidates)), key=lambda i: (dists[i], -float(w[i])))
        return np.asarray(candidates[best], dtype=np.float64), 1.0
    raise ValueError(f"Unknown method for Judicial Sentencing: {method}")


class _AttributeClassifier:
    def __init__(self, input_dim: int, *, seed: int, device: torch.device, lr: float) -> None:
        torch.manual_seed(seed)
        self.device = device
        self.module = nn.Linear(input_dim, len(LABELS)).to(device)
        self.optimizer = torch.optim.Adam(self.module.parameters(), lr=lr, weight_decay=1e-4)
        self.last_loss = 0.0

    def fit_soft(self, features: np.ndarray, targets: np.ndarray, epochs: int) -> float:
        x = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        y = torch.as_tensor(targets, dtype=torch.float32, device=self.device)
        self.module.train()
        for _ in range(max(int(epochs), 1)):
            self.optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(self.module(x), y)
            loss.backward()
            self.optimizer.step()
        self.last_loss = float(loss.detach().cpu())
        return self.last_loss

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        self.module.eval()
        with torch.no_grad():
            pos = torch.sigmoid(self.module(x)).cpu().numpy()
        return np.stack([1.0 - pos, pos], axis=-1)


def run_judicial(
    *,
    data_dir: str | Path,
    method: str = "acr",
    seed: int = 0,
    epochs: int = 5,
    supervised_epochs: int = 20,
    topk: int = 32,
    temp: float = 0.2,
    acr_lambda: float = 1.0,
    max_changes: int = 2,
    max_features: int = 4096,
    lr: float = 0.05,
    device: str = "auto",
) -> dict[str, Any]:
    """Run Judicial Sentencing benchmark (Table 3)."""
    seed_everything(seed)
    dev = resolve_device(device)

    labeled = load_cases(data_dir, "0_0.10.json", "0_0.10.csv")
    weak = load_cases(data_dir, "1_0.90.json", "1_0.90.csv")
    test = load_cases(data_dir, "10.json", "10.csv")

    vec = TfidfVectorizer(
        analyzer="char",
        ngram_range=(1, 4),
        min_df=1,
        max_features=max_features,
        sublinear_tf=True,
        dtype=np.float32,
    )
    train_x = vec.fit_transform([c.text for c in labeled + weak]).toarray()
    test_x = vec.transform([c.text for c in test]).toarray()

    model = _AttributeClassifier(train_x.shape[1], seed=seed, device=dev, lr=lr)
    model.fit_soft(train_x[: len(labeled)], np.asarray([c.attrs for c in labeled], dtype=np.float32), supervised_epochs)

    weak_cands = [generate_candidates(weak_match(c.text), max_changes) for c in weak]
    weak_x = train_x[len(labeled) :]
    for _ in range(epochs):
        probs = model.predict_proba(weak_x)
        targets = np.asarray(
            [
                _choose_target(p, cands, method=method, topk=topk, temp=temp, acr_lambda=acr_lambda)[0]
                for p, cands in zip(probs, weak_cands)
            ],
            dtype=np.float32,
        )
        model.fit_soft(weak_x, targets, 1)

    preds, sizes = [], []
    for case, p in zip(test, model.predict_proba(test_x)):
        cands = generate_candidates(weak_match(case.text), max_changes)
        tgt, sz = _choose_target(p, cands, method=method, topk=topk, temp=temp, acr_lambda=acr_lambda)
        preds.append((tgt >= 0.5).astype(np.int64))
        sizes.append(sz)
    truth = np.asarray([c.attrs for c in test], dtype=np.int64)
    predicted = np.asarray(preds, dtype=np.int64)

    return {
        "task": "judicial_sentencing",
        "config": {
            "method": method,
            "seed": seed,
            "epochs": epochs,
            "supervised_epochs": supervised_epochs,
            "topk": topk,
            "temp": temp,
            "acr_lambda": acr_lambda,
            "device": str(dev),
        },
        "metrics": {
            "macro_f1": float(f1_score(truth, predicted, average="macro", zero_division=0)),
            "micro_f1": float(f1_score(truth, predicted, average="micro", zero_division=0)),
            "avg_retained_size": float(np.mean(sizes)),
        },
    }
