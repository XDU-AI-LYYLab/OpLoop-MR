"""Cartesian undersampling masks, multi-coil MRI datasets, and collation helpers.

Aligned with Section IV-A of the OpLoop-MR manuscript across all three public
multi-coil k-space benchmarks:
  - fastMRI 15-coil knee (320x320, equispaced 4x/8x/12x with 8%/4%/2% ACS).
  - OCMR 15-38 variable-coil cardiac cine + 0.55 T OOD (160x160, frame-independent
    2D protocol split by scan ID, equispaced 4x/8x/12x + explicit ACS-line sweeps).
  - M4Raw 0.3 T 4-coil multi-mask brain (256x256, 195 acquired phase-encoding
    lines, 13 seen + 5 unseen masks, split by subject).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler

try:
    import h5py

    _HAS_H5PY = True
except ImportError:
    h5py = None  # type: ignore[assignment]
    _HAS_H5PY = False

try:
    from .physics import fft2c as _physics_fft2c
    from .physics import ifft2c as _physics_ifft2c
except ImportError:
    _physics_fft2c = None
    _physics_ifft2c = None


# ==============================================================================
# Centered Orthonormal 2D FFT and Cropping Utilities
# ==============================================================================
def _fft2c_torch(x: torch.Tensor) -> torch.Tensor:
    if _physics_fft2c is not None:
        return _physics_fft2c(x)
    if not torch.is_complex(x) and x.dtype in (torch.float16, torch.bfloat16):
        x = x.float()
    return torch.fft.fftshift(
        torch.fft.fft2(torch.fft.ifftshift(x, dim=(-2, -1)), norm="ortho"),
        dim=(-2, -1),
    )


def _ifft2c_torch(k: torch.Tensor) -> torch.Tensor:
    if _physics_ifft2c is not None:
        return _physics_ifft2c(k)
    if not torch.is_complex(k) and k.dtype in (torch.float16, torch.bfloat16):
        k = k.float()
    return torch.fft.fftshift(
        torch.fft.ifft2(torch.fft.ifftshift(k, dim=(-2, -1)), norm="ortho"),
        dim=(-2, -1),
    )


def fft2c_np(x: np.ndarray) -> np.ndarray:
    """Centered orthonormal 2D FFT on NumPy arrays ``(..., H, W) -> complex64``."""
    arr = np.asarray(x, dtype=np.complex64)
    shifted = np.fft.ifftshift(arr, axes=(-2, -1))
    out = np.fft.fftshift(np.fft.fft2(shifted, axes=(-2, -1), norm="ortho"), axes=(-2, -1))
    return out.astype(np.complex64, copy=False)


def ifft2c_np(k: np.ndarray) -> np.ndarray:
    """Centered orthonormal 2D IFFT on NumPy arrays ``(..., H, W) -> complex64``."""
    arr = np.asarray(k, dtype=np.complex64)
    shifted = np.fft.ifftshift(arr, axes=(-2, -1))
    out = np.fft.fftshift(np.fft.ifft2(shifted, axes=(-2, -1), norm="ortho"), axes=(-2, -1))
    return out.astype(np.complex64, copy=False)


def center_crop_2d(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Center-crop (or symmetrically zero-pad if smaller) ``(..., H, W)`` to ``(target_h, target_w)``."""
    h, w = arr.shape[-2], arr.shape[-1]
    if h == target_h and w == target_w:
        return arr
    if h < target_h or w < target_w:
        pad_h = max(0, target_h - h)
        pad_w = max(0, target_w - w)
        pad_spec = [(0, 0)] * (arr.ndim - 2) + [
            (pad_h // 2, pad_h - pad_h // 2),
            (pad_w // 2, pad_w - pad_w // 2),
        ]
        arr = np.pad(arr, pad_spec, mode="constant", constant_values=0)
        h, w = arr.shape[-2], arr.shape[-1]
    top = (h - target_h) // 2
    left = (w - target_w) // 2
    return arr[..., top : top + target_h, left : left + target_w]


# ==============================================================================
# Cartesian Undersampling Masks (fastMRI / OCMR and M4Raw 18-Mask Suite)
# ==============================================================================
def default_center_fraction(accel: int) -> float:
    """Return manuscript standard ACS center fraction: 8% (<=4x), 4% (<=8x), 2% (>=12x)."""
    if int(accel) <= 4:
        return 0.08
    if int(accel) <= 8:
        return 0.04
    return 0.02


def make_equispaced_mask(
    height: int,
    width: int,
    accel: int = 8,
    center_fraction: Optional[float] = None,
    acs_lines: Optional[int] = None,
    offset: int = 0,
    axis: str = "w",
    as_tensor: bool = False,
) -> Union[np.ndarray, torch.Tensor]:
    """Build a 1D equispaced Cartesian undersampling mask ``(1, H, W)`` in FP32.

    Supports both fractional ACS width (standard fastMRI/OCMR 8%/4%/2% for
    4x/8x/12x) and explicit integer ``acs_lines`` override for ACS width sweeps
    (e.g., 4, 6, 8, 12, 16, 24 lines on OCMR at AF=8).

    Args:
        height: Spatial height ``H``.
        width: Spatial width ``W``.
        accel: Equispaced outer-line stride (acceleration factor).
        center_fraction: Optional central ACS fraction in ``(0, 1]``. Ignored if
            ``acs_lines`` is given; defaults via :func:`default_center_fraction`.
        acs_lines: Optional explicit central ACS line count override.
        offset: Equispaced phase-encoding grid offset in ``[0, accel)``.
        axis: Undersampled phase-encoding axis: ``"w"`` (OCMR) or ``"h"`` (fastMRI knee).
        as_tensor: Return a ``torch.FloatTensor`` instead of a NumPy array.

    Returns:
        Binary float32 mask of shape ``(1, height, width)``.
    """
    eff_axis = str(axis).lower().strip()
    if eff_axis not in ("h", "w"):
        raise ValueError(f"Unsupported mask axis={axis!r}; expected 'h' or 'w'.")
    n = int(width) if eff_axis == "w" else int(height)
    stride = max(1, int(accel))

    if acs_lines is not None:
        num_low = max(1, min(n, int(acs_lines)))
    else:
        cf = default_center_fraction(stride) if center_fraction is None else float(center_fraction)
        num_low = max(1, min(n, int(round(n * cf))))

    pad = (n - num_low + 1) // 2
    mask_1d = np.zeros(n, dtype=np.float32)
    mask_1d[pad : pad + num_low] = 1.0
    mask_1d[int(offset) % stride :: stride] = 1.0

    if eff_axis == "w":
        mask_3d = np.broadcast_to(mask_1d.reshape(1, 1, width), (1, height, width)).copy()
    else:
        mask_3d = np.broadcast_to(mask_1d.reshape(1, height, 1), (1, height, width)).copy()
    return torch.from_numpy(mask_3d) if as_tensor else mask_3d


# M4Raw 0.3 T 256x256 acquired phase-encoding grid: k1 in [30, 224] (195 lines)
M4RAW_IMAGE_SIZE: Tuple[int, int] = (256, 256)
M4RAW_ACQUIRED_K1: range = range(30, 225)
M4RAW_MASK_SEED: int = 20261103
M4RAW_UNSEEN_MASK_SEED: int = 99999

M4RAW_SEEN_MASKS: Tuple[str, ...] = (
    "vd49",
    "vd6x",
    "vd24",
    "vd12x",
    "vd24x",
    "eq4x",
    "eq6x",
    "eq8x",
    "eq12x",
    "eq24x",
    "rand24",
    "rand12x",
    "rand24x",
)

M4RAW_UNSEEN_MASKS: Tuple[str, ...] = (
    "vd5x",
    "eq7x",
    "eq8x4",
    "rand10x",
    "rand16x",
)

M4RAW_ALL_MASKS: Tuple[str, ...] = M4RAW_SEEN_MASKS + M4RAW_UNSEEN_MASKS

# (family, n_acs, param, sigma, seed) where param is step for "eq" and n_outer for "vd"/"rand"
_M4RAW_MASK_SPECS: Dict[str, Tuple[str, int, int, Optional[float], Optional[int]]] = {
    # 13 seen masks (Section IV-A & Table III)
    "vd49": ("vd", 24, 25, 32.0, M4RAW_MASK_SEED),
    "vd6x": ("vd", 12, 21, 38.0, M4RAW_MASK_SEED),
    "vd24": ("vd", 8, 16, 38.0, M4RAW_MASK_SEED),
    "vd12x": ("vd", 6, 10, 38.0, M4RAW_MASK_SEED),
    "vd24x": ("vd", 4, 4, 38.0, M4RAW_MASK_SEED),
    "eq4x": ("eq", 12, 5, None, None),
    "eq6x": ("eq", 12, 9, None, None),
    "eq8x": ("eq", 8, 11, None, None),
    "eq12x": ("eq", 6, 18, None, None),
    "eq24x": ("eq", 4, 40, None, None),
    "rand24": ("rand", 8, 16, None, M4RAW_MASK_SEED),
    "rand12x": ("rand", 6, 10, None, M4RAW_MASK_SEED),
    "rand24x": ("rand", 4, 4, None, M4RAW_MASK_SEED),
    # 5 unseen masks (Section IV-A & Table III)
    "vd5x": ("vd", 16, 23, 36.0, M4RAW_UNSEEN_MASK_SEED),
    "eq7x": ("eq", 8, 10, None, None),
    "eq8x4": ("eq", 4, 9, None, None),
    "rand10x": ("rand", 6, 14, None, M4RAW_UNSEEN_MASK_SEED),
    "rand16x": ("rand", 4, 8, None, M4RAW_UNSEEN_MASK_SEED),
}


def make_m4raw_mask(
    mask_name: str = "vd49",
    return_meta: bool = False,
    as_tensor: bool = True,
) -> Union[torch.Tensor, np.ndarray, Tuple[Union[torch.Tensor, np.ndarray], Dict[str, Any]]]:
    """Generate a deterministic 1D phase-encoding mask ``(1, 256, 256)`` on the M4Raw grid.

    Supports all 13 seen masks (``M4RAW_SEEN_MASKS``) and 5 unseen masks
    (``M4RAW_UNSEEN_MASKS``: ``vd5x``, ``eq7x``, ``eq8x4``, ``rand10x``, ``rand16x``)
    restricted to M4Raw's 195 acquired phase-encoding lines ``k1 in [30, 224]``.
    """
    key = str(mask_name).lower().strip()
    if key not in _M4RAW_MASK_SPECS:
        raise ValueError(
            f"Unknown M4Raw mask {mask_name!r}; expected one of {M4RAW_ALL_MASKS}."
        )
    family, n_acs, param, sigma, seed = _M4RAW_MASK_SPECS[key]
    h, w = M4RAW_IMAGE_SIZE
    mask_1d = np.zeros(w, dtype=np.float32)
    acs_idx = list(range(128 - n_acs // 2, 128 + n_acs // 2))
    mask_1d[acs_idx] = 1.0

    if family == "eq":
        step = int(param)
        for i in range(30 + (128 - 30) % step, 225, step):
            mask_1d[i] = 1.0
    else:
        n_outer = int(param)
        candidates = [i for i in M4RAW_ACQUIRED_K1 if i not in acs_idx]
        if family == "vd":
            assert sigma is not None
            rel = np.asarray([(i - 128) / float(sigma) for i in candidates], dtype=np.float64)
            weights = np.exp(-0.5 * rel * rel)
            weights /= weights.sum()
        else:
            weights = None
        rng = np.random.default_rng(seed)
        extra = rng.choice(candidates, size=n_outer, replace=False, p=weights)
        mask_1d[extra.astype(int)] = 1.0

    plane = np.broadcast_to(mask_1d.reshape(1, 1, w), (1, h, w)).copy()
    out_mask: Union[torch.Tensor, np.ndarray] = torch.from_numpy(plane) if as_tensor else plane
    if not return_meta:
        return out_mask

    n_sampled = int(mask_1d.sum())
    meta: Dict[str, Any] = {
        "mode": key,
        "family": family,
        "is_unseen": key in M4RAW_UNSEEN_MASKS,
        "effective_af": round(float(len(M4RAW_ACQUIRED_K1)) / max(float(n_sampled), 1.0), 2),
        "n_sampled": n_sampled,
        "n_acs": int(n_acs),
        "acs_k1": acs_idx,
        "sampled_lines": [int(i) for i in np.flatnonzero(mask_1d)],
    }
    if sigma is not None:
        meta["sigma"] = float(sigma)
    if seed is not None:
        meta["seed"] = int(seed)
    return out_mask, meta


def sample_m4raw_online_mask(
    rng: np.random.Generator,
    as_tensor: bool = True,
) -> Union[torch.Tensor, np.ndarray]:
    """Sample a random VD/EQ/RAND 1D mask ``(1, 256, 256)`` across ~3.8x-24.4x on M4Raw."""
    h, w = M4RAW_IMAGE_SIZE
    mask_1d = np.zeros(w, dtype=np.float32)
    fam = int(rng.integers(0, 3))  # 0=vd, 1=eq, 2=rand
    n_sampled = int(np.clip(np.rint(np.exp(rng.uniform(np.log(8.0), np.log(52.0)))), 8, 52))

    if n_sampled <= 10:
        n_acs = 4
    elif n_sampled <= 18:
        n_acs = int(rng.choice([4, 6, 8]))
    elif n_sampled <= 28:
        n_acs = int(rng.choice([4, 6, 8, 10, 12]))
    elif n_sampled <= 38:
        n_acs = int(rng.choice([8, 10, 12, 16]))
    else:
        n_acs = int(rng.choice([12, 16, 20, 24]))
    n_acs = max(4, min(n_acs, n_sampled - 2))
    n_acs = (n_acs // 2) * 2

    acs_idx = list(range(128 - n_acs // 2, 128 + n_acs // 2))
    mask_1d[acs_idx] = 1.0
    n_outer = max(1, n_sampled - n_acs)

    if fam == 1:
        step = int(np.clip(np.rint(float(len(M4RAW_ACQUIRED_K1)) / max(float(n_outer), 1.0)), 4, 60))
        off = int(rng.integers(0, step))
        mask_1d[30 + off : 225 : step] = 1.0
    else:
        candidates = [i for i in M4RAW_ACQUIRED_K1 if i not in acs_idx]
        n_outer = min(len(candidates), n_outer)
        if fam == 0:
            sigma = float(rng.uniform(24.0, 52.0))
            rel = np.asarray([(i - 128) / sigma for i in candidates], dtype=np.float64)
            weights = np.exp(-0.5 * rel * rel)
            weights /= weights.sum()
            extra = rng.choice(candidates, size=n_outer, replace=False, p=weights)
        else:
            extra = rng.choice(candidates, size=n_outer, replace=False)
        mask_1d[extra.astype(int)] = 1.0

    plane = np.broadcast_to(mask_1d.reshape(1, 1, w), (1, h, w)).copy()
    return torch.from_numpy(plane) if as_tensor else plane


# ==============================================================================
# Standardized Multi-Coil Slice & Volume Loading
# ==============================================================================
def _as_complex64_slice(raw_k: np.ndarray) -> np.ndarray:
    arr = np.asarray(raw_k)
    if not np.iscomplexobj(arr) and arr.ndim >= 2 and arr.shape[-1] == 2:
        arr = arr[..., 0] + 1j * arr[..., 1]
    arr = arr.astype(np.complex64, copy=False)
    if arr.ndim == 2:
        arr = arr[np.newaxis, :, :]
    return arr


def _crop_kspace_and_target_np(
    raw_k_slice: np.ndarray,
    raw_gt_slice: Optional[np.ndarray],
    target_h: int,
    target_w: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Center-crop one multi-coil k-space slice ``(Nc, H, W)`` and L2-RSS target."""
    k_slice = _as_complex64_slice(raw_k_slice)
    h, w = k_slice.shape[-2], k_slice.shape[-1]
    if h == target_h and w == target_w:
        k_crop = k_slice
        if raw_gt_slice is not None:
            gt_crop = center_crop_2d(raw_gt_slice.astype(np.float32, copy=False), target_h, target_w)
        else:
            img_coils = ifft2c_np(k_crop)
            gt_crop = np.sqrt(np.sum(np.abs(img_coils) ** 2, axis=0) + 1e-30).astype(np.float32)
    else:
        img_coils = ifft2c_np(k_slice)
        img_crop = center_crop_2d(img_coils, target_h, target_w)
        k_crop = fft2c_np(img_crop)
        if raw_gt_slice is not None and h >= target_h and w >= target_w:
            gt_crop = center_crop_2d(raw_gt_slice.astype(np.float32, copy=False), target_h, target_w)
        else:
            gt_crop = np.sqrt(np.sum(np.abs(img_crop) ** 2, axis=0) + 1e-30).astype(np.float32)
    return k_crop.astype(np.complex64, copy=False), gt_crop.astype(np.float32, copy=False)


def load_multicoil_volume(
    path: Union[str, Path],
    crop_size: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Load one HDF5/NPZ/NPY multi-coil volume as ``(k_vol [S, Nc, H, W], gt_vol [S, H, W])``."""
    fpath = Path(path)
    target_h, target_w = int(crop_size[0]), int(crop_size[1])

    if fpath.suffix in (".h5", ".hdf5"):
        if not _HAS_H5PY:
            raise RuntimeError("h5py is required to read .h5/.hdf5 files.")
        with h5py.File(fpath, "r") as hf:
            k_key = "kspace" if "kspace" in hf else ("kData" if "kData" in hf else None)
            if k_key is None:
                raise KeyError(f"No 'kspace' or 'kData' dataset in {fpath}: {list(hf.keys())}")
            has_rss = "reconstruction_rss" in hf
            n_slices = int(hf[k_key].shape[0])
            k_list: List[np.ndarray] = []
            gt_list: List[np.ndarray] = []
            for s in range(n_slices):
                raw_k = hf[k_key][s]
                raw_gt = hf["reconstruction_rss"][s].astype(np.float32) if has_rss else None
                ks, gts = _crop_kspace_and_target_np(raw_k, raw_gt, target_h, target_w)
                k_list.append(ks)
                gt_list.append(gts)
            return np.stack(k_list, axis=0), np.stack(gt_list, axis=0)

    if fpath.suffix == ".npz":
        with np.load(fpath) as data:
            raw_k = data["kspace"] if "kspace" in data else data[list(data.keys())[0]]
            raw_gt = (
                data["reconstruction_rss"]
                if "reconstruction_rss" in data
                else (data["gt"] if "gt" in data else None)
            )
    elif fpath.suffix == ".npy":
        arr = np.load(fpath)
        if np.iscomplexobj(arr):
            raw_k = arr
        elif arr.ndim >= 3 and arr.shape[-1] == 2:
            raw_k = arr[..., 0] + 1j * arr[..., 1]
        else:
            raw_k = fft2c_np(arr.astype(np.complex64))
        raw_gt = None
    else:
        raise ValueError(f"Unsupported volume file extension: {fpath.suffix}")

    if raw_k.ndim == 3:
        raw_k = raw_k[:, np.newaxis, :, :]
    k_list = []
    gt_list = []
    for s in range(raw_k.shape[0]):
        gt_s = raw_gt[s] if raw_gt is not None else None
        ks, gts = _crop_kspace_and_target_np(raw_k[s], gt_s, target_h, target_w)
        k_list.append(ks)
        gt_list.append(gts)
    return np.stack(k_list, axis=0), np.stack(gt_list, axis=0)


def prepare_multicoil_slice(
    k_slice: np.ndarray,
    gt_slice: np.ndarray,
    mask: np.ndarray,
    return_full_kspace: bool = False,
) -> Dict[str, torch.Tensor]:
    """Apply Cartesian mask and peak zero-filled L2-RSS normalization to one slice."""
    k_c = _as_complex64_slice(k_slice)
    mask_f = np.asarray(mask, dtype=np.float32)
    if mask_f.ndim == 2:
        mask_f = mask_f[np.newaxis, :, :]

    k_u_raw = k_c * mask_f
    zf_coils = ifft2c_np(k_u_raw)
    zf_rss = np.sqrt(np.sum(np.abs(zf_coils) ** 2, axis=0) + 1e-30).astype(np.float32)
    scale = float(max(float(zf_rss.max()), 1e-20))

    k_u = (k_u_raw / scale).astype(np.complex64)
    x_u = (zf_rss / scale)[np.newaxis, :, :].astype(np.float32)
    target = (np.asarray(gt_slice, dtype=np.float32) / scale)[np.newaxis, :, :].astype(np.float32)

    item: Dict[str, torch.Tensor] = {
        "k_u": torch.from_numpy(k_u),
        "x_u": torch.from_numpy(x_u),
        "mask": torch.from_numpy(mask_f.copy()),
        "target": torch.from_numpy(target),
        "scale": torch.tensor(scale, dtype=torch.float32),
        "n_coils": torch.tensor(int(k_u.shape[0]), dtype=torch.long),
    }
    if return_full_kspace:
        item["k_full"] = torch.from_numpy((k_c / scale).astype(np.complex64))
    return item


def _discover_volume_files(directory: Path) -> List[Path]:
    exts = (".h5", ".hdf5", ".npz", ".npy")
    return sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in exts
    )


class _BaseVolumeMultiCoilDataset(Dataset):
    """Base multi-coil volume-backed dataset with lazy HDF5 handle caching."""

    def __init__(
        self,
        split_dir: Path,
        files: Sequence[Path],
        crop_size: Tuple[int, int],
        accel: int = 8,
        center_fraction: Optional[float] = None,
        acs_lines: Optional[int] = None,
        mask_axis: str = "w",
        random_offset: bool = False,
        return_full_kspace: bool = False,
        seed: int = 42,
        max_open_files: int = 32,
    ) -> None:
        super().__init__()
        self.split_dir = split_dir
        self.volume_files: List[Path] = [Path(f) for f in files]
        self.crop_size = (int(crop_size[0]), int(crop_size[1]))
        self.accel = int(accel)
        self.center_fraction = None if center_fraction is None else float(center_fraction)
        self.acs_lines = None if acs_lines is None else int(acs_lines)
        self.mask_axis = str(mask_axis).lower().strip()
        self.random_offset = bool(random_offset)
        self.return_full_kspace = bool(return_full_kspace)
        self.seed = int(seed)
        self.max_open_files = max(1, int(max_open_files))

        self.index: List[Tuple[int, int]] = []
        self.vol_to_indices: Dict[int, List[int]] = {}
        self.vol_coils: Dict[int, int] = {}
        self._in_memory_vols: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self._h5_handles: Dict[int, Any] = {}
        self._worker_pid: Optional[int] = None
        self._rng: Optional[np.random.Generator] = None

        for v_idx, fp in enumerate(self.volume_files):
            if fp.suffix.lower() in (".h5", ".hdf5"):
                if not _HAS_H5PY:
                    raise RuntimeError("h5py is required to read .h5/.hdf5 datasets.")
                with h5py.File(fp, "r") as hf:
                    k_key = "kspace" if "kspace" in hf else "kData"
                    shape = hf[k_key].shape
                    n_slices = int(shape[0])
                    n_coils = int(shape[1]) if len(shape) >= 3 else 1
                self.vol_coils[v_idx] = n_coils
                self.vol_to_indices[v_idx] = []
                for s in range(n_slices):
                    g_idx = len(self.index)
                    self.index.append((v_idx, s))
                    self.vol_to_indices[v_idx].append(g_idx)
            else:
                k_vol, gt_vol = load_multicoil_volume(fp, crop_size=self.crop_size)
                self._in_memory_vols[v_idx] = (k_vol, gt_vol)
                self.vol_coils[v_idx] = int(k_vol.shape[1]) if k_vol.ndim >= 3 else 1
                self.vol_to_indices[v_idx] = []
                for s in range(k_vol.shape[0]):
                    g_idx = len(self.index)
                    self.index.append((v_idx, s))
                    self.vol_to_indices[v_idx].append(g_idx)

    @property
    def num_volumes(self) -> int:
        return len(self.volume_files)

    def __len__(self) -> int:
        return len(self.index)

    def _sync_worker(self) -> np.random.Generator:
        pid = os.getpid()
        if self._worker_pid != pid or self._rng is None:
            for hf in self._h5_handles.values():
                try:
                    hf.close()
                except Exception:
                    pass
            self._h5_handles = {}
            self._worker_pid = pid
            self._rng = np.random.default_rng((self.seed * 1000003 + pid) & 0xFFFFFFFF)
        return self._rng

    def _get_h5(self, v_idx: int) -> Any:
        self._sync_worker()
        hf = self._h5_handles.get(v_idx)
        if hf is None:
            while len(self._h5_handles) >= self.max_open_files and self._h5_handles:
                old_k = next(iter(self._h5_handles))
                try:
                    self._h5_handles.pop(old_k).close()
                except Exception:
                    pass
            hf = h5py.File(self.volume_files[v_idx], "r", rdcc_nbytes=8 * 1024 * 1024)
            self._h5_handles[v_idx] = hf
        return hf

    def load_volume(self, vol_idx: int) -> Tuple[np.ndarray, np.ndarray, str]:
        """Load full standardized volume ``(k_vol [S, Nc, H, W], gt_vol [S, H, W], volume_id)``."""
        fp = self.volume_files[vol_idx]
        if vol_idx in self._in_memory_vols:
            k_vol, gt_vol = self._in_memory_vols[vol_idx]
            return k_vol, gt_vol, fp.stem
        k_vol, gt_vol = load_multicoil_volume(fp, crop_size=self.crop_size)
        return k_vol, gt_vol, fp.stem

    def build_mask(self, height: int, width: int, offset: int = 0) -> np.ndarray:
        """Build the dataset's equispaced Cartesian mask ``(1, H, W)``."""
        mask = make_equispaced_mask(
            height,
            width,
            accel=self.accel,
            center_fraction=self.center_fraction,
            acs_lines=self.acs_lines,
            offset=offset,
            axis=self.mask_axis,
            as_tensor=False,
        )
        assert isinstance(mask, np.ndarray)
        return mask

    def prepare_slice(
        self,
        k_slice: np.ndarray,
        gt_slice: np.ndarray,
        offset: int = 0,
    ) -> Dict[str, torch.Tensor]:
        """Mask and normalize one standardized slice ``(Nc, H, W)``."""
        _, h, w = k_slice.shape
        mask = self.build_mask(h, w, offset=offset)
        return prepare_multicoil_slice(
            k_slice,
            gt_slice,
            mask,
            return_full_kspace=self.return_full_kspace,
        )

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rng = self._sync_worker()
        v_idx, s_idx = self.index[idx]
        fp = self.volume_files[v_idx]
        if v_idx in self._in_memory_vols:
            k_vol, gt_vol = self._in_memory_vols[v_idx]
            k_s, gt_s = k_vol[s_idx], gt_vol[s_idx]
        else:
            hf = self._get_h5(v_idx)
            k_key = "kspace" if "kspace" in hf else "kData"
            raw_k = hf[k_key][s_idx]
            raw_gt = hf["reconstruction_rss"][s_idx].astype(np.float32) if "reconstruction_rss" in hf else None
            k_s, gt_s = _crop_kspace_and_target_np(raw_k, raw_gt, self.crop_size[0], self.crop_size[1])

        offset = int(rng.integers(0, max(1, self.accel))) if self.random_offset else 0
        sample: Dict[str, Any] = self.prepare_slice(k_s, gt_s, offset=offset)
        sample["volume_id"] = fp.stem
        sample["slice_idx"] = int(s_idx)
        return sample


class FastMRIMultiCoilDataset(_BaseVolumeMultiCoilDataset):
    """fastMRI 15-coil knee dataset (320x320, equispaced 4x/8x/12x, Section IV-A).

    Accepts either a split directory containing ``*.h5`` volumes directly or a
    fastMRI root directory containing ``multicoil_{split}/`` or ``{split}/``.
    """

    def __init__(
        self,
        data_root: Union[str, Path],
        split: str = "train",
        accel: int = 8,
        center_fraction: Optional[float] = None,
        acs_lines: Optional[int] = None,
        mask_axis: str = "h",
        crop_size: Tuple[int, int] = (320, 320),
        random_offset: bool = False,
        max_volumes: Optional[int] = None,
        return_full_kspace: bool = False,
        seed: int = 42,
        max_open_files: int = 32,
    ) -> None:
        root = Path(data_root)
        split_dir = self._resolve_split_dir(root, split)
        files = _discover_volume_files(split_dir)
        knee_files = [f for f in files if not f.name.startswith("file_brain")]
        if knee_files:
            files = knee_files
        if max_volumes is not None:
            files = files[: int(max_volumes)]
        if not files:
            raise FileNotFoundError(f"No fastMRI volume files found under {split_dir}")
        super().__init__(
            split_dir=split_dir,
            files=files,
            crop_size=crop_size,
            accel=accel,
            center_fraction=center_fraction,
            acs_lines=acs_lines,
            mask_axis=mask_axis,
            random_offset=random_offset,
            return_full_kspace=return_full_kspace,
            seed=seed,
            max_open_files=max_open_files,
        )

    @staticmethod
    def _resolve_split_dir(root: Path, split: str) -> Path:
        sp = str(split).lower().strip()
        candidates = [
            root / f"multicoil_{sp}",
            root / f"knee_multicoil_{sp}",
            root / sp,
            root,
        ]
        for cand in candidates:
            if cand.is_dir() and _discover_volume_files(cand):
                return cand
        searched = ", ".join(str(c) for c in candidates)
        raise FileNotFoundError(f"Could not locate fastMRI split={split!r}; searched: {searched}")


class OCMRMultiCoilDataset(_BaseVolumeMultiCoilDataset):
    """OCMR 15-38 variable-coil cardiac cine dataset (160x160, frame-independent 2D).

    Loads packed OCMR clips emitted by ``scripts/prepare_ocmr.py`` across
    ``train``, ``val``, ``test``, and ``lowfield_0_55T`` (0.55 T OOD) splits.
    """

    _SPLIT_ALIASES: Dict[str, str] = {
        "train": "train",
        "val": "val",
        "test": "test",
        "lowfield_0_55t": "lowfield_0_55T",
        "0.55t": "lowfield_0_55T",
        "0_55t": "lowfield_0_55T",
        "ood": "lowfield_0_55T",
        "ood_0.55t": "lowfield_0_55T",
    }

    def __init__(
        self,
        data_root: Union[str, Path],
        split: str = "train",
        accel: int = 8,
        center_fraction: Optional[float] = None,
        acs_lines: Optional[int] = None,
        mask_axis: str = "w",
        crop_size: Tuple[int, int] = (160, 160),
        random_offset: bool = False,
        max_volumes: Optional[int] = None,
        return_full_kspace: bool = False,
        seed: int = 42,
        max_open_files: int = 32,
    ) -> None:
        root = Path(data_root)
        split_dir = self._resolve_split_dir(root, split)
        files = _discover_volume_files(split_dir)
        if max_volumes is not None:
            files = files[: int(max_volumes)]
        if not files:
            raise FileNotFoundError(f"No packed OCMR files found under {split_dir}")
        super().__init__(
            split_dir=split_dir,
            files=files,
            crop_size=crop_size,
            accel=accel,
            center_fraction=center_fraction,
            acs_lines=acs_lines,
            mask_axis=mask_axis,
            random_offset=random_offset,
            return_full_kspace=return_full_kspace,
            seed=seed,
            max_open_files=max_open_files,
        )

    @classmethod
    def _resolve_split_dir(cls, root: Path, split: str) -> Path:
        canonical = cls._SPLIT_ALIASES.get(str(split).lower().strip(), str(split))
        candidates = [root / canonical, root / str(split), root]
        for cand in candidates:
            if cand.is_dir() and _discover_volume_files(cand):
                return cand
        searched = ", ".join(str(c) for c in candidates)
        raise FileNotFoundError(f"Could not locate OCMR split={split!r}; searched: {searched}")


class M4RawMultiCoilDataset(Dataset):
    """M4Raw 0.3 T 4-coil multi-mask brain dataset (256x256, Section IV-A).

    Reads the registered L2-RSS memmap cache built by ``scripts/prepare_m4raw.py``
    (``{split}_manifest.json``, ``{split}_kspace.dat``, ``{split}_target.dat``,
    ``{split}_brain.dat``). Supports single fixed mask evaluation across all 18
    masks (13 seen + 5 unseen), fixed training mask pools, or online diverse
    VD/EQ/RAND sampling.
    """

    def __init__(
        self,
        data_root: Union[str, Path],
        split: str = "train",
        mask_mode: str = "vd49",
        train_masks: Optional[Sequence[str]] = None,
        online_diverse_masks: bool = False,
        return_full_kspace: bool = False,
        seed: int = M4RAW_MASK_SEED,
    ) -> None:
        super().__init__()
        self.cache_dir, self.manifest = self._load_manifest(Path(data_root), split)
        self.split = str(split)
        self.items: List[Dict[str, Any]] = list(self.manifest["items"])
        self.n_slices = int(self.manifest["n_slices"])
        h, w = M4RAW_IMAGE_SIZE

        self.kspace = np.memmap(
            self.manifest["kspace"], dtype=np.complex64, mode="r", shape=(self.n_slices, 4, h, w)
        )
        self.target = np.memmap(
            self.manifest["target"], dtype=np.float32, mode="r", shape=(self.n_slices, h, w)
        )
        self.brain = np.memmap(
            self.manifest["brain"], dtype=np.bool_, mode="r", shape=(self.n_slices, h, w)
        )

        self.online_diverse_masks = bool(online_diverse_masks)
        self.return_full_kspace = bool(return_full_kspace)
        self.seed = int(seed)
        self._worker_pid: Optional[int] = None
        self._rng: Optional[np.random.Generator] = None

        self.mask_mode = str(mask_mode).lower().strip()
        fixed_mask = make_m4raw_mask(self.mask_mode, as_tensor=False)
        assert isinstance(fixed_mask, np.ndarray)
        self._fixed_mask_np: np.ndarray = fixed_mask

        self.train_mask_names: Optional[Tuple[str, ...]] = (
            tuple(str(m).lower().strip() for m in train_masks) if train_masks else None
        )
        self._train_masks_np: Optional[List[np.ndarray]] = None
        if self.train_mask_names:
            self._train_masks_np = []
            for m_name in self.train_mask_names:
                m_arr = make_m4raw_mask(m_name, as_tensor=False)
                assert isinstance(m_arr, np.ndarray)
                self._train_masks_np.append(m_arr)

    @staticmethod
    def _load_manifest(root: Path, split: str) -> Tuple[Path, Dict[str, Any]]:
        candidates = [root, root / "prepared_cache"]
        manifest_path: Optional[Path] = None
        cache_dir = root
        for cand in candidates:
            mp = cand / f"{split}_manifest.json"
            if mp.is_file():
                manifest_path = mp
                cache_dir = cand
                break
        if manifest_path is None:
            searched = ", ".join(str(c / f"{split}_manifest.json") for c in candidates)
            raise FileNotFoundError(f"M4Raw manifest not found for split={split!r}; searched: {searched}")

        manifest: Dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key in ("kspace", "target", "brain"):
            raw_p = Path(manifest[key])
            resolved = raw_p if (raw_p.is_absolute() and raw_p.exists()) else (cache_dir / raw_p.name)
            if not resolved.exists():
                resolved = cache_dir / raw_p
            if not resolved.exists():
                raise FileNotFoundError(f"M4Raw {split} {key} file missing: {resolved}")
            manifest[key] = str(resolved)
        return cache_dir, manifest

    def set_mask_mode(self, mask_name: str) -> None:
        """Switch the active fixed evaluation mask without reopening memmaps."""
        self.mask_mode = str(mask_name).lower().strip()
        m_arr = make_m4raw_mask(self.mask_mode, as_tensor=False)
        assert isinstance(m_arr, np.ndarray)
        self._fixed_mask_np = m_arr
        self.online_diverse_masks = False
        self.train_mask_names = None
        self._train_masks_np = None

    def _get_worker_rng(self) -> np.random.Generator:
        pid = os.getpid()
        if self._worker_pid != pid or self._rng is None:
            w_info = torch.utils.data.get_worker_info()
            w_id = int(w_info.id) if w_info is not None else 0
            self._rng = np.random.default_rng(
                (self.seed + 7777 + w_id * 100003 + (pid & 0xFFFF)) & 0xFFFFFFFF
            )
            self._worker_pid = pid
        return self._rng

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        meta = self.items[idx]
        rec_idx = int(meta["index"])
        target_raw = np.array(self.target[rec_idx], dtype=np.float32, copy=True)
        scale = float(max(float(target_raw.max()), 1e-8))
        k_full = np.array(self.kspace[rec_idx], dtype=np.complex64, copy=True) / np.float32(scale)
        target_norm = target_raw / np.float32(scale)
        brain_mask = np.array(self.brain[rec_idx], dtype=np.bool_, copy=True)

        if self.online_diverse_masks:
            mask_np = sample_m4raw_online_mask(self._get_worker_rng(), as_tensor=False)
            assert isinstance(mask_np, np.ndarray)
            mask_name = "online_diverse"
        elif self._train_masks_np is not None and self.train_mask_names is not None:
            m_idx = int(self._get_worker_rng().integers(0, len(self._train_masks_np)))
            mask_np = self._train_masks_np[m_idx]
            mask_name = self.train_mask_names[m_idx]
        else:
            mask_np = self._fixed_mask_np
            mask_name = self.mask_mode

        k_u = (k_full * mask_np).astype(np.complex64, copy=False)
        zf_coils = ifft2c_np(k_u)
        x_u = np.sqrt(np.sum(np.abs(zf_coils) ** 2, axis=0) + 1e-12).astype(np.float32)

        sample: Dict[str, Any] = {
            "k_u": torch.from_numpy(k_u),
            "x_u": torch.from_numpy(x_u[np.newaxis, :, :]),
            "mask": torch.from_numpy(mask_np.copy()),
            "target": torch.from_numpy(target_norm[np.newaxis, :, :]),
            "scale": torch.tensor(scale, dtype=torch.float32),
            "n_coils": torch.tensor(int(k_u.shape[0]), dtype=torch.long),
            "brain_mask": torch.from_numpy(brain_mask[np.newaxis, :, :]),
            "subject": str(meta["subject"]),
            "contrast": str(meta["contrast"]),
            "slice_idx": int(meta["slice"]),
            "mask_name": mask_name,
        }
        if self.return_full_kspace:
            sample["k_full"] = torch.from_numpy(k_full)
        return sample


class SyntheticMultiCoilDataset(Dataset):
    """Lightweight deterministic synthetic multi-coil phantom dataset for smoke tests and CI.

    Generates smooth complex coil sensitivity maps satisfying ``sum_c |S_c|^2 = 1``
    and multi-ellipse phantoms matching the exact sample dictionary contract of
    ``FastMRIMultiCoilDataset``, ``OCMRMultiCoilDataset``, and ``M4RawMultiCoilDataset``.
    """

    def __init__(
        self,
        num_volumes: int = 2,
        slices_per_volume: int = 4,
        num_coils: int = 4,
        image_size: Tuple[int, int] = (64, 64),
        accel: int = 4,
        center_fraction: Optional[float] = None,
        acs_lines: Optional[int] = None,
        mask_axis: str = "w",
        mask_mode: Optional[str] = None,
        return_full_kspace: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.num_volumes = int(num_volumes)
        self.slices_per_volume = int(slices_per_volume)
        self.num_coils = int(num_coils)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.accel = int(accel)
        self.center_fraction = center_fraction
        self.acs_lines = acs_lines
        self.mask_axis = str(mask_axis)
        self.mask_mode = mask_mode
        self.return_full_kspace = bool(return_full_kspace)
        self.seed = int(seed)

        h, w = self.image_size
        rng = np.random.default_rng(self.seed)
        yy, xx = np.meshgrid(
            np.linspace(-1.0, 1.0, h, dtype=np.float32),
            np.linspace(-1.0, 1.0, w, dtype=np.float32),
            indexing="ij",
        )

        # Smooth synthetic coil maps normalized to the complex unit sphere
        angles = np.linspace(0.0, 2.0 * np.pi, self.num_coils, endpoint=False)
        sens_list = []
        for theta in angles:
            cy, cx = 0.85 * np.sin(theta), 0.85 * np.cos(theta)
            amp = np.exp(-0.6 * ((yy - cy) ** 2 + (xx - cx) ** 2))
            phase = 0.5 * (xx * np.cos(theta) + yy * np.sin(theta))
            sens_list.append((amp * np.exp(1j * phase)).astype(np.complex64))
        sens = np.stack(sens_list, axis=0)
        sens = sens / np.sqrt(np.sum(np.abs(sens) ** 2, axis=0, keepdims=True) + 1e-12)

        self._volumes: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.vol_to_indices: Dict[int, List[int]] = {}
        self.vol_coils: Dict[int, int] = {}
        self.index: List[Tuple[int, int]] = []

        for v in range(self.num_volumes):
            k_slices: List[np.ndarray] = []
            gt_slices: List[np.ndarray] = []
            bm_slices: List[np.ndarray] = []
            for s in range(self.slices_per_volume):
                mag = np.zeros((h, w), dtype=np.float32)
                for _ in range(4):
                    cy = float(rng.uniform(-0.4, 0.4))
                    cx = float(rng.uniform(-0.4, 0.4))
                    ry = float(rng.uniform(0.12, 0.45))
                    rx = float(rng.uniform(0.12, 0.45))
                    amp = float(rng.uniform(0.3, 1.0))
                    ell = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
                    mag += amp * np.exp(-ell).astype(np.float32)
                mag = mag / max(float(mag.max()), 1e-6)
                phase = (0.3 * xx - 0.2 * yy).astype(np.float32)
                x_c = (mag * np.exp(1j * phase)).astype(np.complex64)
                k_c = fft2c_np(sens * x_c[np.newaxis, :, :])
                gt_rss = np.sqrt(np.sum(np.abs(ifft2c_np(k_c)) ** 2, axis=0) + 1e-30).astype(np.float32)
                bmask = (gt_rss > 0.1 * float(gt_rss.max())).astype(np.bool_)
                k_slices.append(k_c)
                gt_slices.append(gt_rss)
                bm_slices.append(bmask)
            self._volumes.append(
                (np.stack(k_slices, axis=0), np.stack(gt_slices, axis=0), np.stack(bm_slices, axis=0))
            )
            self.vol_coils[v] = self.num_coils
            self.vol_to_indices[v] = []
            for s in range(self.slices_per_volume):
                g_idx = len(self.index)
                self.index.append((v, s))
                self.vol_to_indices[v].append(g_idx)

    def __len__(self) -> int:
        return len(self.index)

    def load_volume(self, vol_idx: int) -> Tuple[np.ndarray, np.ndarray, str]:
        k_vol, gt_vol, _ = self._volumes[vol_idx]
        return k_vol, gt_vol, f"synthetic_vol{vol_idx:02d}"

    def build_mask(self, height: int, width: int, offset: int = 0) -> np.ndarray:
        if self.mask_mode is not None and (height, width) == M4RAW_IMAGE_SIZE:
            m = make_m4raw_mask(self.mask_mode, as_tensor=False)
            assert isinstance(m, np.ndarray)
            return m
        m = make_equispaced_mask(
            height,
            width,
            accel=self.accel,
            center_fraction=self.center_fraction,
            acs_lines=self.acs_lines,
            offset=offset,
            axis=self.mask_axis,
            as_tensor=False,
        )
        assert isinstance(m, np.ndarray)
        return m

    def prepare_slice(
        self,
        k_slice: np.ndarray,
        gt_slice: np.ndarray,
        offset: int = 0,
    ) -> Dict[str, torch.Tensor]:
        _, h, w = k_slice.shape
        return prepare_multicoil_slice(
            k_slice,
            gt_slice,
            self.build_mask(h, w, offset=offset),
            return_full_kspace=self.return_full_kspace,
        )

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        v_idx, s_idx = self.index[idx]
        k_vol, gt_vol, bm_vol = self._volumes[v_idx]
        sample: Dict[str, Any] = self.prepare_slice(k_vol[s_idx], gt_vol[s_idx], offset=0)
        sample["brain_mask"] = torch.from_numpy(bm_vol[s_idx][np.newaxis, :, :].copy())
        sample["volume_id"] = f"synthetic_vol{v_idx:02d}"
        sample["subject"] = f"subj{v_idx:02d}"
        sample["contrast"] = "T1" if (v_idx % 2 == 0) else "T2"
        sample["slice_idx"] = int(s_idx)
        sample["mask_name"] = self.mask_mode or f"eq{self.accel}x"
        return sample


# ==============================================================================
# Variable-Coil Collation, Volume-Window Sampling, and Worker Threading
# ==============================================================================
def variable_coil_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Lossless collation for variable coil counts (e.g., OCMR 15-38 coils) and widths.

    Zero-pads ``k_u`` (and optional ``k_full``) along the coil axis to the batch
    maximum ``Nc_max``. Silent zero coils contribute identically zero energy to
    orthogonal coil projection, ACS initialization, and preconditioned CG.
    """
    max_w = max(int(item["k_u"].shape[-1]) for item in batch)
    max_c = max(int(item["k_u"].shape[0]) for item in batch)
    has_k_full = all("k_full" in item for item in batch)

    collated_ku: List[torch.Tensor] = []
    collated_xu: List[torch.Tensor] = []
    collated_mk: List[torch.Tensor] = []
    collated_kf: List[torch.Tensor] = []

    for item in batch:
        ku = item["k_u"]
        xu = item["x_u"]
        mk = item["mask"]
        kf = item["k_full"] if has_k_full else None

        w = int(ku.shape[-1])
        if w < max_w:
            pad_left = (max_w - w) // 2
            pad_right = max_w - w - pad_left
            xu = F.pad(xu, (pad_left, pad_right), mode="constant", value=0.0)
            mk = F.pad(mk, (pad_left, pad_right), mode="constant", value=0.0)
            img_coils = _ifft2c_torch(ku)
            ku = _fft2c_torch(F.pad(img_coils, (pad_left, pad_right), mode="constant", value=0.0)) * mk
            if kf is not None:
                img_full = _ifft2c_torch(kf)
                kf = _fft2c_torch(F.pad(img_full, (pad_left, pad_right), mode="constant", value=0.0))

        c = int(ku.shape[0])
        if c < max_c:
            c_pad = torch.zeros((max_c - c, ku.shape[1], ku.shape[2]), dtype=ku.dtype, device=ku.device)
            ku = torch.cat([ku, c_pad], dim=0)
            if kf is not None:
                kf = torch.cat([kf, c_pad], dim=0)

        collated_ku.append(ku)
        collated_xu.append(xu)
        collated_mk.append(mk)
        if kf is not None:
            collated_kf.append(kf)

    out: Dict[str, Any] = {
        "k_u": torch.stack(collated_ku, dim=0),
        "x_u": torch.stack(collated_xu, dim=0),
        "mask": torch.stack(collated_mk, dim=0),
        "target": torch.stack([item["target"] for item in batch], dim=0),
        "scale": torch.stack([item["scale"] for item in batch], dim=0),
        "n_coils": torch.stack([item["n_coils"] for item in batch], dim=0),
    }
    if has_k_full:
        out["k_full"] = torch.stack(collated_kf, dim=0)
    if all("brain_mask" in item for item in batch):
        out["brain_mask"] = torch.stack([item["brain_mask"] for item in batch], dim=0)

    for meta_key in ("volume_id", "subject", "contrast", "mask_name"):
        if all(meta_key in item for item in batch):
            out[meta_key] = [item[meta_key] for item in batch]
    if all("slice_idx" in item for item in batch):
        out["slice_idx"] = torch.tensor([int(item["slice_idx"]) for item in batch], dtype=torch.long)
    return out


class VolumeWindowSampler(Sampler[int]):
    """Sliding-window volume sampler with coil-count bucketing and resumable state.

    Groups slices into small windows of ``window_vols`` volumes to keep HDF5
    file caches warm and buckets trailing slices by coil count to minimize
    variable-coil zero-padding on OCMR.
    """

    def __init__(
        self,
        dataset: Any,
        window_vols: int = 24,
        window_repeats: int = 2,
        batch_size: int = 4,
        num_workers: int = 2,
    ) -> None:
        self.dataset = dataset
        self.window_vols = max(1, int(window_vols))
        self.window_repeats = max(1, int(window_repeats))
        self.batch_size = max(1, int(batch_size))
        self.num_workers = max(1, int(num_workers))
        self._epoch_seed: Optional[int] = None
        self._yielded: int = 0
        self._pending_resume: Optional[Tuple[int, int]] = None

    def state_dict(self) -> Optional[Dict[str, int]]:
        if self._epoch_seed is None:
            return None
        return {"epoch_seed": int(self._epoch_seed), "yielded": int(self._yielded)}

    def load_state_dict(self, state: Optional[Dict[str, Any]]) -> None:
        if isinstance(state, dict) and "epoch_seed" in state:
            self._pending_resume = (int(state["epoch_seed"]), max(0, int(state.get("yielded", 0))))
        else:
            self._pending_resume = None

    def __len__(self) -> int:
        return len(self.dataset) * self.window_repeats

    def __iter__(self):
        if self._pending_resume is not None:
            epoch_seed, skip = self._pending_resume
            self._pending_resume = None
        else:
            epoch_seed = int(torch.randint(0, (1 << 62) - 1, (1,)).item())
            skip = 0

        self._epoch_seed = epoch_seed
        self._yielded = 0
        gen = torch.Generator()
        gen.manual_seed(epoch_seed)

        def _emit(seq: List[int]):
            for item_idx in seq:
                self._yielded += 1
                if self._yielded > skip:
                    yield item_idx

        vol_to_indices = getattr(self.dataset, "vol_to_indices", {})
        vol_ids = [v for v, idxs in vol_to_indices.items() if len(idxs) > 0]
        if not vol_ids:
            for _ in range(self.window_repeats):
                yield from _emit(torch.randperm(len(self.dataset), generator=gen).tolist())
            return

        vol_coils = getattr(self.dataset, "vol_coils", {})
        perm_vols = [vol_ids[i] for i in torch.randperm(len(vol_ids), generator=gen).tolist()]
        for i in range(0, len(perm_vols), self.window_vols):
            chunk_vols = perm_vols[i : i + self.window_vols]
            for _ in range(self.window_repeats):
                worker_batches: List[List[List[int]]] = [[] for _ in range(self.num_workers)]
                leftover_by_coils: Dict[int, List[int]] = {}
                shuf_vols = [chunk_vols[j] for j in torch.randperm(len(chunk_vols), generator=gen).tolist()]
                for v in shuf_vols:
                    v_slices = vol_to_indices[v]
                    v_perm = [v_slices[j] for j in torch.randperm(len(v_slices), generator=gen).tolist()]
                    w_id = v % self.num_workers
                    n_full = (len(v_perm) // self.batch_size) * self.batch_size
                    for start in range(0, n_full, self.batch_size):
                        worker_batches[w_id].append(v_perm[start : start + self.batch_size])
                    if n_full < len(v_perm):
                        nc = int(vol_coils.get(v, 0))
                        leftover_by_coils.setdefault(nc, []).extend(v_perm[n_full:])

                for w_id in range(self.num_workers):
                    b_list = worker_batches[w_id]
                    if len(b_list) > 1:
                        b_perm = torch.randperm(len(b_list), generator=gen).tolist()
                        worker_batches[w_id] = [b_list[p] for p in b_perm]

                max_b = max((len(b_list) for b_list in worker_batches), default=0)
                for b_idx in range(max_b):
                    for w_id in range(self.num_workers):
                        if b_idx < len(worker_batches[w_id]):
                            yield from _emit(worker_batches[w_id][b_idx])

                if leftover_by_coils:
                    bucket_keys = list(leftover_by_coils.keys())
                    if len(bucket_keys) > 1:
                        bucket_keys = [
                            bucket_keys[j] for j in torch.randperm(len(bucket_keys), generator=gen).tolist()
                        ]
                    tail_remainders: List[Tuple[int, List[int]]] = []
                    for nc in bucket_keys:
                        b_slices = leftover_by_coils[nc]
                        if len(b_slices) > 1:
                            b_slices = [
                                b_slices[j] for j in torch.randperm(len(b_slices), generator=gen).tolist()
                            ]
                        n_b_full = (len(b_slices) // self.batch_size) * self.batch_size
                        if n_b_full > 0:
                            yield from _emit(b_slices[:n_b_full])
                        if n_b_full < len(b_slices):
                            tail_remainders.append((nc, b_slices[n_b_full:]))
                    for _nc, rem in sorted(tail_remainders, key=lambda kv: kv[0]):
                        yield from _emit(rem)


def dataloader_worker_init_fn(worker_id: int) -> None:
    """Cap intra-op OpenMP/BLAS/PyTorch threads to 1 inside DataLoader workers."""
    del worker_id
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


__all__ = [
    "fft2c_np",
    "ifft2c_np",
    "center_crop_2d",
    "default_center_fraction",
    "make_equispaced_mask",
    "M4RAW_IMAGE_SIZE",
    "M4RAW_ACQUIRED_K1",
    "M4RAW_MASK_SEED",
    "M4RAW_UNSEEN_MASK_SEED",
    "M4RAW_SEEN_MASKS",
    "M4RAW_UNSEEN_MASKS",
    "M4RAW_ALL_MASKS",
    "make_m4raw_mask",
    "sample_m4raw_online_mask",
    "load_multicoil_volume",
    "prepare_multicoil_slice",
    "FastMRIMultiCoilDataset",
    "OCMRMultiCoilDataset",
    "M4RawMultiCoilDataset",
    "SyntheticMultiCoilDataset",
    "variable_coil_collate_fn",
    "VolumeWindowSampler",
    "dataloader_worker_init_fn",
]
