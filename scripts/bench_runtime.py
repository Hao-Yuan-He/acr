#!/usr/bin/env python3
"""Paired GPU/CPU selection micro-benchmark (Table 4)."""

from __future__ import annotations

import argparse
import json
import time

import torch

from acr.cuda_ext import cuda_kernel_available
from acr.retention import select_supervision


def _time_selector(labels, weights, valid, method: str, class_num: int, repeats: int, warmup: int) -> float:
    dev = labels.device
    for _ in range(warmup):
        select_supervision(labels, weights, valid, method=method, class_num=class_num, use_cuda_kernel=True)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            select_supervision(labels, weights, valid, method=method, class_num=class_num, use_cuda_kernel=True)
        end.record()
        torch.cuda.synchronize(dev)
        return start.elapsed_time(end) / repeats
    t0 = time.perf_counter()
    for _ in range(repeats):
        select_supervision(labels, weights, valid, method=method, class_num=class_num, use_cuda_kernel=True)
    return (time.perf_counter() - t0) * 1000.0 / repeats


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark selection latency for ABL-confidence, A3BL, and ACR.")
    p.add_argument("--batch-size", type=int, default=30000, help="Number of examples (30000 = 1 mod-add epoch).")
    p.add_argument("--topk", type=int, default=32)
    p.add_argument("--slots", type=int, default=2, choices=[2, 3, 4, 6, 8])
    p.add_argument("--classes", type=int, default=10)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = p.parse_args()

    dev = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    gen = torch.Generator(device=dev).manual_seed(0)
    labels = torch.randint(0, args.classes, (args.batch_size, args.topk, args.slots), device=dev, generator=gen, dtype=torch.int64)
    logits = torch.randn((args.batch_size, args.topk), device=dev, generator=gen, dtype=torch.float64)
    weights = torch.softmax(logits, dim=1)
    weights, order = torch.sort(weights, dim=1, descending=True, stable=True)
    labels = labels.gather(1, order[:, :, None].expand(-1, -1, args.slots)).contiguous()
    valid = torch.ones((args.batch_size, args.topk), device=dev, dtype=torch.bool)

    out = {
        "device": str(dev),
        "cuda_kernel": cuda_kernel_available(dev) if dev.type == "cuda" else False,
        "batch_size": args.batch_size,
        "topk": args.topk,
        "slots": args.slots,
        "latency_ms": {},
    }
    for method in ("abl_confidence", "a3bl", "acr"):
        out["latency_ms"][method] = round(
            _time_selector(labels, weights, valid, method, args.classes, args.repeats, args.warmup), 4
        )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
