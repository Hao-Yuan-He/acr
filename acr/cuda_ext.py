"""JIT-compiled CUDA kernels for fused greedy ACR selection and A3BL marginalization."""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

_CU_PATH = Path(__file__).resolve().parent / "csrc" / "fused_retention.cu"
_SUPPORTED_SLOTS = (2, 3, 4, 6, 8)


@dataclass(frozen=True)
class FusedKernelOutput:
    label_masses: torch.Tensor
    retained_mass: torch.Tensor
    retention_size: torch.Tensor
    selected_mask: torch.Tensor | None = None
    objective: torch.Tensor | None = None
    refined: torch.Tensor | None = None


def _find_nvcc() -> str | None:
    env_nvcc = os.environ.get("ACR_NVCC")
    if env_nvcc and Path(env_nvcc).is_file():
        return env_nvcc
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home:
        cand = Path(cuda_home) / "bin" / "nvcc"
        if cand.is_file():
            return str(cand)
    found = shutil.which("nvcc")
    if found:
        return found
    for prefix in ("/usr/local/cuda", "/usr/local/cuda-12.4", "/usr/local/cuda-12.1"):
        cand = Path(prefix) / "bin" / "nvcc"
        if cand.is_file():
            return str(cand)
    return None


def _arch_flag(device: torch.device) -> str:
    env_arch = os.environ.get("ACR_CUDA_ARCH")
    if env_arch:
        return f"-arch={env_arch}"
    major, minor = torch.cuda.get_device_capability(device)
    return f"-arch=sm_{major}{minor}"


def _cache_dir() -> Path:
    root = Path(os.environ.get("ACR_CACHE_DIR", Path.home() / ".cache" / "acr_cuda"))
    root.mkdir(parents=True, exist_ok=True)
    return root


@lru_cache(maxsize=8)
def _load_library(arch: str) -> ctypes.CDLL:
    nvcc = _find_nvcc()
    if nvcc is None:
        raise RuntimeError("nvcc not found; set CUDA_HOME or ACR_NVCC to compile the fused CUDA kernel.")
    src_bytes = _CU_PATH.read_bytes()
    digest = hashlib.sha256(src_bytes + arch.encode()).hexdigest()[:20]
    so_path = _cache_dir() / f"fused_retention_{arch.replace('-arch=', '')}_{digest}.so"
    if not so_path.exists():
        tmp_path = so_path.with_name(f".{so_path.name}.{os.getpid()}.tmp.so")
        cmd = [
            nvcc,
            "--shared",
            "-Xcompiler",
            "-fPIC",
            "-O3",
            "-std=c++17",
            arch,
            "--fmad=false",
            "--prec-div=true",
            str(_CU_PATH),
            "-o",
            str(tmp_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            tmp_path.unlink(missing_ok=True)
            raise RuntimeError(f"nvcc compilation failed:\n{res.stdout}\n{res.stderr}")
        tmp_path.replace(so_path)
    lib = ctypes.CDLL(str(so_path))
    ptr = ctypes.c_void_p
    lib.acr_launch.argtypes = [ctypes.c_int] * 5 + [ctypes.c_double, ctypes.c_int] + [ptr] * 10
    lib.acr_launch.restype = ctypes.c_int
    lib.a3bl_launch.argtypes = [ctypes.c_int] * 5 + [ptr] * 7
    lib.a3bl_launch.restype = ctypes.c_int
    return lib


def cuda_kernel_available(device: torch.device | None = None) -> bool:
    """Return True if CUDA is available and the fused kernel compiles/loads."""
    if not torch.cuda.is_available() or _find_nvcc() is None or not _CU_PATH.is_file():
        return False
    try:
        dev = torch.device("cuda") if device is None else device
        _load_library(_arch_flag(dev))
        return True
    except Exception:
        return False


def supports_fused_shape(labels: torch.Tensor, class_num: int) -> bool:
    if labels.ndim != 3 or not labels.is_cuda:
        return False
    _, k, m = labels.shape
    return 1 <= k <= 64 and m in _SUPPORTED_SLOTS and 1 <= class_num <= 16


def _validate_inputs(
    labels: torch.Tensor,
    weights: torch.Tensor,
    valid: torch.Tensor,
    class_num: int,
) -> tuple[int, int, int]:
    if labels.ndim != 3:
        raise ValueError(f"Expected labels of shape (B, K, m), got {tuple(labels.shape)}")
    b, k, m = labels.shape
    if not (1 <= k <= 64 and m in _SUPPORTED_SLOTS and 1 <= class_num <= 16):
        raise ValueError(f"Unsupported fused kernel shape: K={k}, m={m}, class_num={class_num}")
    if weights.shape != (b, k) or valid.shape != (b, k):
        raise ValueError("weights and valid must have shape (B, K)")
    if labels.dtype != torch.int64 or valid.dtype != torch.bool or weights.dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected int64 labels, bool valid mask, and float32/float64 weights")
    if not (labels.is_cuda and weights.is_cuda and valid.is_cuda and labels.device == weights.device == valid.device):
        raise ValueError("All inputs must reside on the same CUDA device")
    return b, k, m


@torch.no_grad()
def fused_greedy_acr(
    labels: torch.Tensor,
    weights: torch.Tensor,
    valid: torch.Tensor,
    class_num: int,
    acr_lambda: float = 1.0,
    *,
    ranked: bool = True,
    return_diagnostics: bool = True,
) -> FusedKernelOutput:
    """Launch the single-kernel warp-parallel greedy ACR selector on CUDA."""
    labels = labels.contiguous()
    weights = weights.contiguous()
    valid = valid.contiguous()
    b, k, m = _validate_inputs(labels, weights, valid, class_num)

    label_masses = weights.new_empty((b, m, class_num))
    retained_mass = weights.new_empty((b,))
    retention_size = labels.new_empty((b,))
    selected_mask = torch.empty_like(valid) if return_diagnostics else None
    objective = weights.new_empty((b,)) if return_diagnostics else None
    refined = valid.new_empty((b,)) if return_diagnostics else None

    lib = _load_library(_arch_flag(weights.device))
    stream = torch.cuda.current_stream(weights.device).cuda_stream
    rc = lib.acr_launch(
        weights.element_size() * 8,
        b,
        k,
        m,
        class_num,
        float(acr_lambda),
        int(ranked),
        labels.data_ptr(),
        weights.data_ptr(),
        valid.data_ptr(),
        selected_mask.data_ptr() if selected_mask is not None else 0,
        label_masses.data_ptr(),
        retained_mass.data_ptr(),
        objective.data_ptr() if objective is not None else 0,
        retention_size.data_ptr(),
        refined.data_ptr() if refined is not None else 0,
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"acr_launch failed with CUDA error code {rc}")
    return FusedKernelOutput(
        label_masses=label_masses,
        retained_mass=retained_mass,
        retention_size=retention_size,
        selected_mask=selected_mask,
        objective=objective,
        refined=refined,
    )


@torch.no_grad()
def fused_a3bl_marginalize(
    labels: torch.Tensor,
    weights: torch.Tensor,
    valid: torch.Tensor,
    class_num: int,
) -> FusedKernelOutput:
    """Launch the single-kernel warp-parallel A3BL marginalizer on CUDA."""
    labels = labels.contiguous()
    weights = weights.contiguous()
    valid = valid.contiguous()
    b, k, m = _validate_inputs(labels, weights, valid, class_num)

    label_masses = weights.new_empty((b, m, class_num))
    retained_mass = weights.new_empty((b,))
    retention_size = labels.new_empty((b,))

    lib = _load_library(_arch_flag(weights.device))
    stream = torch.cuda.current_stream(weights.device).cuda_stream
    rc = lib.a3bl_launch(
        weights.element_size() * 8,
        b,
        k,
        m,
        class_num,
        labels.data_ptr(),
        weights.data_ptr(),
        valid.data_ptr(),
        label_masses.data_ptr(),
        retained_mass.data_ptr(),
        retention_size.data_ptr(),
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"a3bl_launch failed with CUDA error code {rc}")
    return FusedKernelOutput(
        label_masses=label_masses,
        retained_mass=retained_mass,
        retention_size=retention_size,
    )
