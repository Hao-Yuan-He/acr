#!/usr/bin/env python3
"""Run Chess Attack benchmark (Table 3)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from acr.tasks import run_chess


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run ACR Chess Attack benchmark.")
    p.add_argument("--method", default="acr", help="acr, a3bl, abl_confidence, abl_hamming")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--train-size", type=int, default=60000)
    p.add_argument("--test-size", type=int, default=10000)
    p.add_argument("--outer-batch-size", type=int, default=2048)
    p.add_argument("--inner-batch-size", type=int, default=128)
    p.add_argument("--topk", type=int, default=32)
    p.add_argument("--temp", type=float, default=0.2)
    p.add_argument("--acr-lambda", type=float, default=1.0)
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--no-cuda-kernel", action="store_true")
    p.add_argument("--output", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    result = run_chess(
        method=args.method,
        seed=args.seed,
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        train_size=args.train_size,
        test_size=args.test_size,
        outer_batch_size=args.outer_batch_size,
        inner_batch_size=args.inner_batch_size,
        topk=args.topk,
        temp=args.temp,
        acr_lambda=args.acr_lambda,
        data_root=args.data_root,
        device=args.device,
        use_cuda_kernel=not args.no_cuda_kernel,
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result["metrics"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
