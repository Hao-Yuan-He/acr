# Candidate Retention for Abductive Learning (ACR)

[![arXiv](https://img.shields.io/badge/arXiv-2609.39561-b31b1b.svg)](https://arxiv.org/abs/2609.39561)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official code for **Candidate Retention for Abductive Learning** ([arXiv:2609.39561](https://arxiv.org/abs/2609.39561)).

In abductive learning (ABL), multiple logical explanations often satisfy the same symbolic target while disagreeing on the underlying concept labels. Keeping only the top explanation locks in early mistakes; keeping all explanations lets low-quality conflicting candidates dilute the gradient and can trigger training collapse.

**Abductive Candidate Retention (ACR)** takes a middle path derived from a coordinate-error decomposition. Starting from the highest-weight explanation, it greedily adds another candidate only when the recovered posterior mass outweighs the extra coordinate uncertainty. This lets ACR skip a heavy conflicting candidate while still keeping lighter consensus ones.

## Install

```bash
git clone https://github.com/Hao-Yuan-He/acr.git
cd acr
pip install -e .
```

If you run on an NVIDIA GPU with `nvcc` available, the warp-parallel fused CUDA kernel (`acr/csrc/fused_retention.cu`) compiles automatically on first use and caches to `~/.cache/acr_cuda`. On CPU or unsupported shapes, the library falls back to the vectorized PyTorch implementation automatically.

## Using ACR in Your Own Loop

If you only need the candidate retention step in an existing ABL or neuro-symbolic pipeline:

```python
import torch
from acr import batch_retain_candidates

# labels: (B, K, m) int64, weights: (B, K) float64/float32, valid: (B, K) bool
# Candidates should be sorted by descending posterior weight per example.
out = batch_retain_candidates(
    labels, weights, valid,
    class_num=10,
    acr_lambda=1.0,
)
soft_targets = out.label_masses  # (B, m, C), unnormalized retained marginals M_t * pi_t
```

## Reproducing Paper Experiments

All scripts use the paper defaults: $\lambda = 1.0$, $\tau = 0.2$, $K = 32$, and a 5-epoch $\mathrm{A}^3\mathrm{BL}$ warm-up (single-candidate ABL baselines run from scratch with `warmup_epochs = 0`).

### Digit Addition (Table 1)

MNIST and KMNIST download automatically into `data/`.

```bash
python scripts/run_arithmetic.py \
  --task addition --dataset KMNIST --digit-size 2 \
  --method acr --seed 0 --output results/add_kmnist_n2_s0.json
```

### Aggregated Mod Addition, Ablations & Sensitivity (Table 2, Figs. 2–5)

```bash
# Default ACR with Theorem 1/2 and Proposition 1 diagnostics
python scripts/run_arithmetic.py \
  --task mod_addition --dataset KMNIST --mod1 3 --mod2 4 \
  --method acr --seed 0 --diagnostics \
  --output results/modadd_kmnist_3_4_acr_s0.json
```

Switch methods with `--method`:
- Baselines & ACR: `acr`, `a3bl`, `abl_confidence`, `abl_hamming`
- Objective ablations: `acr_wo_mass`, `acr_wo_uncertainty`

Sensitivity sweeps use `--acr-lambda`, `--warmup-epochs`, `--temp`, and `--topk`.

### Chess Attack (Table 3)

```bash
python scripts/run_chess.py \
  --method acr --seed 0 --output results/chess_acr_s0.json
```

### Judicial Sentencing (Table 3)

Download the official Judicial Sentencing dataset (`0_0.10.json/.csv`, `1_0.90.json/.csv`, `10.json/.csv`) into `DATA_DIR`:

```bash
python scripts/run_judicial.py \
  --data-dir /path/to/judicial_data --method acr --seed 0 \
  --output results/judicial_acr_s0.json
```

### Handwritten Formula Reasoning (HWF, Table 3)

Download the official HWF dataset (`expr_train.json`, `expr_test.json`, and `Handwritten_Math_Symbols/`) into `DATA_DIR`:

```bash
python scripts/run_hwf.py \
  --data-dir /path/to/hwf_data --method acr --seed 0 \
  --output results/hwf_acr_s0.json
```

### Selection Latency Benchmark (Table 4)

```bash
python scripts/bench_runtime.py --batch-size 30000 --topk 32 --slots 2 --classes 10
```

## Citation

If you find this code or paper useful, please consider citing:

```bibtex
@article{he2026acr,
  title   = {Candidate Retention for Abductive Learning},
  author  = {Hao-Yuan He and Yu Liu and Ming Li},
  journal = {arXiv preprint arXiv:2609.39561},
  year    = {2026}
}
```

## License

MIT License. See [LICENSE](LICENSE) for details.
