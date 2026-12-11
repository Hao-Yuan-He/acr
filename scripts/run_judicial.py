#!/usr/bin/env python3
"""Run Judicial Sentencing benchmark (Table 3)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from acr.tasks import run_judicial


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run ACR Judicial Sentencing benchmark.")
    p.add_argument("--data-dir", type=Path, required=True, help="Directory with 0_0.10, 1_0.90, and 10 json/csv files.")
    p.add_argument("--method", default="acr", help="acr, a3bl, abl_confidence, abl_hamming")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--supervised-epochs", type=int, default=20)
    p.add_argument("--topk", type=int, default=32)
    p.add_argument("--temp", type=float, default=0.2)
    p.add_argument("--acr-lambda", type=float, default=1.0)
    p.add_argument("--max-changes", type=int, default=2)
    p.add_argument("--max-features", type=int, default=4096)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--output", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    result = run_judicial(
        data_dir=args.data_dir,
        method=args.method,
        seed=args.seed,
        epochs=args.epochs,
        supervised_epochs=args.supervised_epochs,
        topk=args.topk,
        temp=args.temp,
        acr_lambda=args.acr_lambda,
        max_changes=args.max_changes,
        max_features=args.max_features,
        lr=args.lr,
        device=args.device,
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result["metrics"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
