#!/usr/bin/env python3
"""Run Digit Addition (Table 1) or Aggregated Mod Addition (Table 2, Figs 2-5)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from acr.tasks import run_addition, run_mod_addition


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run ACR arithmetic benchmarks.")
    p.add_argument("--task", choices=["addition", "mod_addition"], default="mod_addition")
    p.add_argument("--dataset", choices=["MNIST", "KMNIST"], default="MNIST")
    p.add_argument("--method", default="acr", help="acr, a3bl, abl_confidence, abl_hamming, acr_wo_mass, acr_wo_uncertainty")
    p.add_argument("--digit-size", type=int, default=2, help="Digit length n in {1,2,3,4} for addition.")
    p.add_argument("--mod1", type=int, default=3)
    p.add_argument("--mod2", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--train-size", type=int, default=None)
    p.add_argument("--test-size", type=int, default=None)
    p.add_argument("--outer-batch-size", type=int, default=2048)
    p.add_argument("--inner-batch-size", type=int, default=128)
    p.add_argument("--topk", type=int, default=32)
    p.add_argument("--temp", type=float, default=0.2)
    p.add_argument("--acr-lambda", type=float, default=1.0)
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--no-cuda-kernel", action="store_true", help="Disable fused CUDA kernel and use PyTorch fallback.")
    p.add_argument("--diagnostics", action="store_true", help="Record Theorem 1/2 and Proposition 1 diagnostics.")
    p.add_argument("--output", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.task == "addition":
        result = run_addition(
            dataset=args.dataset,
            digit_size=args.digit_size,
            method=args.method,
            seed=args.seed,
            epochs=args.epochs if args.epochs is not None else 20,
            warmup_epochs=args.warmup_epochs,
            train_size=args.train_size if args.train_size is not None else 10000,
            test_size=args.test_size if args.test_size is not None else 2000,
            outer_batch_size=args.outer_batch_size,
            inner_batch_size=args.inner_batch_size,
            topk=args.topk,
            temp=args.temp,
            acr_lambda=args.acr_lambda,
            data_root=args.data_root,
            device=args.device,
            use_cuda_kernel=not args.no_cuda_kernel,
        )
    else:
        result = run_mod_addition(
            dataset=args.dataset,
            mod1=args.mod1,
            mod2=args.mod2,
            method=args.method,
            seed=args.seed,
            epochs=args.epochs if args.epochs is not None else 40,
            warmup_epochs=args.warmup_epochs,
            train_size=args.train_size if args.train_size is not None else 30000,
            test_size=args.test_size if args.test_size is not None else 10000,
            outer_batch_size=args.outer_batch_size,
            inner_batch_size=args.inner_batch_size,
            topk=args.topk,
            temp=args.temp,
            acr_lambda=args.acr_lambda,
            data_root=args.data_root,
            device=args.device,
            use_cuda_kernel=not args.no_cuda_kernel,
            record_diagnostics=args.diagnostics,
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result["metrics"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
