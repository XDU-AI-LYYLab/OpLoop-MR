#!/usr/bin/env python3
"""Unified training CLI for OpLoop-MR across fastMRI, OCMR, and M4Raw.

Implements the canonical manuscript training recipe (Section III-E & IV-B):
  - Weight-shared unfolding with deterministic cyclic depth sampling (T in {6..10});
  - Composite magnitude unfolding objective with geometric stage weights and
    monotonicity penalty (Eq. 8) evaluated strictly in FP32;
  - AdamW with weight-decay exclusion on 1D/bias/norm/logit/scale parameters and
    warmup + cosine annealing;
  - Exponential moving average (EMA, decay=0.999) weight tracking;
  - Physics-safe BF16/FP32 mixed precision (all FFT, Scheduler, calibration, and
    preconditioned CG operators remain in FP32; validation always runs in FP32);
  - Atomic validation checkpointing (best.pt, last.pt) and JSON metrics logging.

Supports `--synthetic-smoke` for fast end-to-end verification without external data.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from oploop_mr import OpLoopMR, OpLoopMRConfig, build_oploop_mr, set_module_channels_last
from oploop_mr.data import (
    M4RAW_ALL_MASKS,
    FastMRIMultiCoilDataset,
    M4RawMultiCoilDataset,
    OCMRMultiCoilDataset,
    SyntheticMultiCoilDataset,
    VolumeWindowSampler,
    dataloader_worker_init_fn,
    variable_coil_collate_fn,
)
from oploop_mr.losses import (
    UnfoldingLoss,
    aggregate_m4raw_subject_metrics,
    aggregate_volume_metrics,
    compute_m4raw_slice_metrics,
    compute_volume_metrics,
)


def parse_int_list(raw: str) -> List[int]:
    """Parse a comma- or whitespace-separated list of positive integers."""
    tokens = [tok.strip() for tok in raw.replace(" ", ",").split(",") if tok.strip()]
    if not tokens:
        raise ValueError(f"Expected at least one integer, got {raw!r}.")
    values = [int(tok) for tok in tokens]
    if any(v < 1 for v in values):
        raise ValueError(f"All values must be >= 1, got {values}.")
    return values


def parse_str_list(raw: Optional[str]) -> Optional[List[str]]:
    """Parse an optional comma- or whitespace-separated list of non-empty strings."""
    if raw is None or not raw.strip():
        return None
    return [tok.strip() for tok in raw.replace(" ", ",").split(",") if tok.strip()]


def resolve_device(device_arg: str) -> torch.device:
    """Resolve CLI device specification ('auto', 'cpu', 'cuda', 'cuda:N')."""
    spec = str(device_arg).strip().lower()
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(spec)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested CUDA device {device_arg!r}, but CUDA is unavailable.")
    return dev


def seed_everything(seed: int) -> None:
    """Set Python, NumPy, and PyTorch RNG seeds for deterministic training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clean_state_dict(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Strip any torch.compile `_orig_mod.` prefix for eager checkpoint portability."""
    if not any("._orig_mod." in k or k.startswith("_orig_mod.") for k in state_dict):
        return state_dict
    cleaned: Dict[str, Any] = {}
    for key, val in state_dict.items():
        new_key = key.replace("._orig_mod.", ".")
        if new_key.startswith("_orig_mod."):
            new_key = new_key[len("_orig_mod.") :]
        cleaned[new_key] = val
    return cleaned


def atomic_torch_save(payload: Dict[str, Any], path: Path) -> None:
    """Atomically write a PyTorch checkpoint via temporary file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def atomic_write_json(payload: Any, path: Path) -> None:
    """Atomically write formatted JSON via temporary file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


class ModelEMA:
    """Exponential moving average tracker with fused multi-tensor updates."""

    def __init__(self, model: nn.Module, decay: float = 0.999, warmup: bool = True) -> None:
        self.decay = float(decay)
        self.warmup = bool(warmup)
        self.module = copy.deepcopy(model).eval()
        for param in self.module.parameters():
            param.requires_grad_(False)
        self._bind_pairs(model)

    def _bind_pairs(self, model: nn.Module) -> None:
        self._ema_fp: List[torch.Tensor] = []
        self._src_fp: List[torch.Tensor] = []
        self._other_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        src_params = clean_state_dict(dict(model.named_parameters()))
        for name, p_ema in self.module.named_parameters():
            p_src = src_params.get(name)
            if p_src is None:
                continue
            if (
                p_ema.is_floating_point()
                and p_src.is_floating_point()
                and p_ema.dtype == p_src.dtype
                and p_ema.device == p_src.device
            ):
                self._ema_fp.append(p_ema)
                self._src_fp.append(p_src)
            else:
                self._other_pairs.append((p_ema, p_src))
        src_bufs = clean_state_dict(dict(model.named_buffers()))
        self._buf_pairs: List[Tuple[torch.Tensor, torch.Tensor]] = [
            (b_ema, src_bufs[name])
            for name, b_ema in self.module.named_buffers()
            if name in src_bufs
        ]

    @torch.no_grad()
    def update(self, step: int) -> None:
        """Advance EMA parameters toward live model weights."""
        d_eff = min(self.decay, float(1 + step) / float(10 + step)) if self.warmup else self.decay
        weight = 1.0 - float(d_eff)
        if self._ema_fp:
            if hasattr(torch, "_foreach_lerp_"):
                try:
                    torch._foreach_lerp_(self._ema_fp, self._src_fp, weight)
                except RuntimeError:
                    for p_ema, p_src in zip(self._ema_fp, self._src_fp):
                        p_ema.mul_(d_eff).add_(p_src.detach(), alpha=weight)
            else:
                for p_ema, p_src in zip(self._ema_fp, self._src_fp):
                    p_ema.mul_(d_eff).add_(p_src.detach(), alpha=weight)
        for p_ema, p_src in self._other_pairs:
            p_ema.mul_(d_eff).add_(p_src.detach(), alpha=weight)
        for b_ema, b_src in self._buf_pairs:
            b_ema.copy_(b_src)

    def state_dict(self) -> Dict[str, Any]:
        return clean_state_dict(self.module.state_dict())

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.module.load_state_dict(clean_state_dict(state_dict), strict=True)


def build_adamw(param_groups: List[Dict[str, Any]], device: torch.device) -> AdamW:
    """Build AdamW with fused CUDA kernels when all parameters are CUDA floats."""
    if device.type == "cuda" and torch.cuda.is_available():
        all_cuda_fp = all(
            p.is_cuda and p.is_floating_point()
            for grp in param_groups
            for p in grp["params"]
        )
        if all_cuda_fp:
            try:
                return AdamW(param_groups, fused=True)
            except (TypeError, RuntimeError):
                pass
    return AdamW(param_groups)


def build_datasets(args: argparse.Namespace) -> Tuple[Any, Any]:
    """Instantiate train and validation datasets matching Section IV-A protocols."""
    if args.synthetic_smoke:
        mask_axis = args.mask_axis or ("h" if args.dataset == "fastmri" else "w")
        size = (int(args.smoke_image_size), int(args.smoke_image_size))
        train_ds = SyntheticMultiCoilDataset(
            num_volumes=2,
            slices_per_volume=4,
            num_coils=int(args.smoke_coils),
            image_size=size,
            accel=int(args.accel),
            center_fraction=args.acs_frac,
            acs_lines=args.acs_lines,
            mask_axis=mask_axis,
            seed=int(args.seed),
        )
        val_ds = SyntheticMultiCoilDataset(
            num_volumes=1,
            slices_per_volume=4,
            num_coils=int(args.smoke_coils),
            image_size=size,
            accel=int(args.accel),
            center_fraction=args.acs_frac,
            acs_lines=args.acs_lines,
            mask_axis=mask_axis,
            seed=int(args.seed) + 1000,
        )
        return train_ds, val_ds

    if args.data_root is None:
        raise ValueError("--data-root is required unless --synthetic-smoke is set.")
    root = Path(args.data_root)

    if args.dataset == "fastmri":
        mask_axis = args.mask_axis or "h"
        train_ds = FastMRIMultiCoilDataset(
            root,
            split="train",
            accel=int(args.accel),
            center_fraction=args.acs_frac,
            acs_lines=args.acs_lines,
            mask_axis=mask_axis,
            seed=int(args.seed),
        )
        val_ds = FastMRIMultiCoilDataset(
            root,
            split="val",
            accel=int(args.accel),
            center_fraction=args.acs_frac,
            acs_lines=args.acs_lines,
            mask_axis=mask_axis,
            max_volumes=args.max_val_volumes,
            seed=int(args.seed),
        )
        return train_ds, val_ds

    if args.dataset == "ocmr":
        mask_axis = args.mask_axis or "w"
        train_ds = OCMRMultiCoilDataset(
            root,
            split="train",
            accel=int(args.accel),
            center_fraction=args.acs_frac,
            acs_lines=args.acs_lines,
            mask_axis=mask_axis,
            seed=int(args.seed),
        )
        val_ds = OCMRMultiCoilDataset(
            root,
            split="val",
            accel=int(args.accel),
            center_fraction=args.acs_frac,
            acs_lines=args.acs_lines,
            mask_axis=mask_axis,
            max_volumes=args.max_val_volumes,
            seed=int(args.seed),
        )
        return train_ds, val_ds

    if args.dataset == "m4raw":
        train_mask_list = parse_str_list(args.m4raw_train_masks)
        online_diverse = bool(args.m4raw_online_masks and train_mask_list is None)
        train_ds = M4RawMultiCoilDataset(
            root,
            split="train",
            mask_mode=args.m4raw_val_mask,
            train_masks=train_mask_list,
            online_diverse_masks=online_diverse,
            seed=int(args.seed),
        )
        val_ds = M4RawMultiCoilDataset(
            root,
            split="val",
            mask_mode=args.m4raw_val_mask,
            online_diverse_masks=False,
            seed=int(args.seed),
        )
        return train_ds, val_ds

    raise ValueError(f"Unsupported dataset: {args.dataset!r}")


def build_train_loader(
    train_ds: Any,
    dataset_name: str,
    batch_size: int,
    num_workers: int,
    window_vols: int,
    window_repeats: int,
    device: torch.device,
    synthetic_smoke: bool,
    seed: int,
) -> DataLoader:
    """Create training DataLoader with volume-window batching on fastMRI/OCMR."""
    eff_workers = 0 if synthetic_smoke else max(0, int(num_workers))
    eff_batch = min(max(1, int(batch_size)), max(1, len(train_ds)))
    drop_last = len(train_ds) >= eff_batch
    pin_mem = device.type == "cuda"

    if dataset_name in ("fastmri", "ocmr") and hasattr(train_ds, "vol_to_indices"):
        sampler = VolumeWindowSampler(
            train_ds,
            window_vols=window_vols,
            window_repeats=1 if synthetic_smoke else window_repeats,
            batch_size=eff_batch,
            num_workers=max(1, eff_workers),
        )
        return DataLoader(
            train_ds,
            batch_size=eff_batch,
            sampler=sampler,
            num_workers=eff_workers,
            pin_memory=pin_mem,
            drop_last=drop_last,
            persistent_workers=eff_workers > 0,
            prefetch_factor=2 if eff_workers > 0 else None,
            worker_init_fn=dataloader_worker_init_fn if eff_workers > 0 else None,
            collate_fn=variable_coil_collate_fn,
        )

    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return DataLoader(
        train_ds,
        batch_size=eff_batch,
        shuffle=True,
        generator=gen,
        num_workers=eff_workers,
        pin_memory=pin_mem,
        drop_last=drop_last,
        persistent_workers=eff_workers > 0,
        prefetch_factor=2 if eff_workers > 0 else None,
        worker_init_fn=dataloader_worker_init_fn if eff_workers > 0 else None,
        collate_fn=variable_coil_collate_fn,
    )


@torch.inference_mode()
def evaluate_validation(
    model: OpLoopMR,
    val_ds: Any,
    dataset_name: str,
    eval_stages: int,
    eval_batch_size: int,
    device: torch.device,
) -> Tuple[float, Dict[str, float]]:
    """Run strict FP32 validation and return `(primary_psnr, metrics_summary)`."""
    was_training = model.training
    model.eval()

    if dataset_name == "m4raw":
        loader = DataLoader(
            val_ds,
            batch_size=max(1, int(eval_batch_size)),
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
            collate_fn=variable_coil_collate_fn,
        )
        rows: List[Dict[str, Any]] = []
        for batch in loader:
            k_u = batch["k_u"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            pred = model(k_u, mask, num_stages=eval_stages).float().cpu().numpy()
            target = batch["target"].float().numpy()
            scales = batch["scale"].float().numpy()
            bmasks = batch["brain_mask"].numpy()
            subjects = batch["subject"]
            contrasts = batch["contrast"]
            slice_idxs = batch["slice_idx"].tolist()
            for i in range(pred.shape[0]):
                sc = float(scales[i])
                m_row = compute_m4raw_slice_metrics(
                    pred[i, 0] * sc,
                    target[i, 0] * sc,
                    bmasks[i, 0],
                )
                rows.append(
                    {
                        "subject": subjects[i],
                        "contrast": contrasts[i],
                        "slice_idx": int(slice_idxs[i]),
                        **m_row,
                    }
                )
        agg = aggregate_m4raw_subject_metrics(rows)
        summary: Dict[str, float] = {
            "psnr_roi": float(agg["psnr_roi_mean"]),
            "psnr_roi_std": float(agg["psnr_roi_std"]),
            "ssim_roi": float(agg["ssim_roi_mean"]),
            "ssim_roi_std": float(agg["ssim_roi_std"]),
            "psnr_full": float(agg.get("psnr_full_mean", float("nan"))),
            "ssim_full": float(agg.get("ssim_full_mean", float("nan"))),
            "n_subjects": float(agg["n_subjects"]),
            "n_slices": float(agg["n_slices"]),
        }
        primary = summary["psnr_roi"]
    else:
        vol_results: List[Dict[str, float]] = []
        bs = max(1, int(eval_batch_size))
        for v_idx in range(val_ds.num_volumes):
            k_vol, gt_vol, _ = val_ds.load_volume(v_idx)
            n_slices = int(k_vol.shape[0])
            slice_items = [val_ds.prepare_slice(k_vol[s], gt_vol[s], offset=0) for s in range(n_slices)]
            pred_slices: List[np.ndarray] = []
            for start in range(0, n_slices, bs):
                chunk = slice_items[start : start + bs]
                k_u = torch.stack([c["k_u"] for c in chunk], dim=0).to(device, non_blocking=True)
                mask = torch.stack([c["mask"] for c in chunk], dim=0).to(device, non_blocking=True)
                scales = np.asarray([float(c["scale"].item()) for c in chunk], dtype=np.float32)
                pred_mag = model(k_u, mask, num_stages=eval_stages).float().squeeze(1).cpu().numpy()
                for b_i in range(pred_mag.shape[0]):
                    pred_slices.append((pred_mag[b_i] * scales[b_i]).astype(np.float32))
            pred_vol = np.stack(pred_slices, axis=0)
            vol_results.append(compute_volume_metrics(pred_vol, gt_vol))
        summary = aggregate_volume_metrics(vol_results)
        primary = float(summary["psnr_vol"])

    if was_training:
        model.train()
    return primary, summary


def build_model_config(args: argparse.Namespace) -> OpLoopMRConfig:
    """Build `OpLoopMRConfig` from CLI flags (canonical defaults + Table IV ablations)."""
    return OpLoopMRConfig(
        channels=int(args.channels),
        latent_ch=int(args.latent_ch),
        d_state=int(args.d_state),
        ctrl_dim=int(args.ctrl_dim),
        num_stages=int(args.eval_stages),
        pcg_steps=int(args.pcg_steps),
        bias_free_prior=bool(args.bias_free_prior),
        use_u1_gauge=bool(args.use_u1_gauge),
        sens_res_cap=float(args.sens_res_cap),
        rho_out_cap=float(args.rho_out_cap),
        rho_dens_dropout=float(args.rho_dens_dropout),
        rho_dens_jitter=float(args.rho_dens_jitter),
        wavelet_mode=str(args.wavelet_mode),
        ckpt_keep_last=args.ckpt_keep_last,
        use_spherical_csm=bool(args.use_spherical_csm),
        use_pcg=bool(args.use_pcg),
        use_scheduler=bool(args.use_scheduler),
        use_fullres_blocks=bool(args.use_fullres_blocks),
        use_4way_ssm=bool(args.use_4way_ssm),
        use_latent_memory=bool(args.use_latent_memory),
        use_kspace_refiner=bool(args.use_kspace_refiner),
        use_perp_feedback=bool(args.use_perp_feedback),
        use_density_norm=bool(args.use_density_norm),
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train OpLoop-MR on fastMRI, OCMR, or M4Raw multi-coil MRI datasets."
    )

    # Dataset & paths
    p.add_argument(
        "--dataset",
        type=str,
        default="fastmri",
        choices=["fastmri", "ocmr", "m4raw"],
        help="Target multi-coil MRI benchmark (default: fastmri).",
    )
    p.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Root directory of prepared dataset split files (required unless --synthetic-smoke).",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/oploop_mr"),
        help="Directory for checkpoints (best.pt, last.pt), config.json, and metrics.json.",
    )
    p.add_argument("--accel", type=int, default=8, choices=[4, 8, 12], help="Training acceleration factor (fastMRI/OCMR).")
    p.add_argument("--acs-frac", type=float, default=None, help="Optional ACS center fraction override.")
    p.add_argument("--acs-lines", type=int, default=None, help="Optional explicit central ACS line count override.")
    p.add_argument("--mask-axis", type=str, default=None, choices=["h", "w"], help="Optional phase-encoding axis override.")
    p.add_argument(
        "--m4raw-val-mask",
        type=str,
        default="vd49",
        choices=list(M4RAW_ALL_MASKS),
        help="Fixed M4Raw mask used for validation checkpoint selection (default: vd49).",
    )
    p.add_argument(
        "--m4raw-train-masks",
        type=str,
        default=None,
        help="Optional comma-separated M4Raw training mask pool (overrides --m4raw-online-masks).",
    )
    p.add_argument(
        "--m4raw-online-masks",
        dest="m4raw_online_masks",
        action="store_true",
        default=True,
        help="Sample diverse VD/EQ/RAND masks on-the-fly during M4Raw training (default: True).",
    )
    p.add_argument(
        "--no-m4raw-online-masks",
        dest="m4raw_online_masks",
        action="store_false",
        help="Disable online diverse masks on M4Raw and train on --m4raw-val-mask only.",
    )
    p.add_argument("--max-val-volumes", type=int, default=None, help="Optional cap on validation volumes (fastMRI/OCMR).")

    # Architecture & Table IV ablation flags
    p.add_argument("--channels", type=int, default=128, help="Restorer feature channels C (canonical: 128).")
    p.add_argument("--latent-ch", type=int, default=32, help="Persistent memory channels C_mem (canonical: 32).")
    p.add_argument("--d-state", type=int, default=16, help="4-way SSM state dimension (canonical: 16).")
    p.add_argument("--ctrl-dim", type=int, default=64, help="Operator Scheduler GRU width d_ctrl (canonical: 64).")
    p.add_argument("--pcg-steps", type=int, default=3, help="Preconditioned CG steps K_cg (canonical: 3).")
    p.add_argument(
        "--train-depths",
        type=str,
        default="6,7,8,9,10",
        help="Comma-separated cyclic unfolding depth schedule T_train (default: '6,7,8,9,10').",
    )
    p.add_argument("--eval-stages", type=int, default=10, help="Validation and default inference unfolding depth T (default: 10).")
    p.add_argument(
        "--wavelet-mode",
        type=str,
        default="haar",
        choices=["haar", "pixel_unshuffle"],
        help="Multi-scale lifting transform inside the Restorer (default: haar).",
    )
    p.add_argument(
        "--ckpt-keep-last",
        type=int,
        default=None,
        help="Optional selective gradient checkpointing: keep the last K stages uncheckpointed.",
    )
    p.add_argument("--no-bias-free-prior", dest="bias_free_prior", action="store_false", default=True, help="Enable biases in Restorer convolutions.")
    p.add_argument("--no-u1-gauge", dest="use_u1_gauge", action="store_false", default=True, help="Disable global U(1) phasor alignment.")
    p.add_argument("--sens-res-cap", type=float, default=0.80, help="Soft-cap on ACS sensitivity residual (default: 0.80).")
    p.add_argument("--rho-out-cap", type=float, default=2.0, help="Soft-cap on log-regularization residual (default: 2.0).")
    p.add_argument("--rho-dens-dropout", type=float, default=0.50, help="Training dropout on local mask density cues (default: 0.50).")
    p.add_argument("--rho-dens-jitter", type=float, default=0.70, help="Training log-uniform jitter on mask density cues (default: 0.70).")

    # Controlled Table IV ablation switches
    p.add_argument("--no-spherical-csm", dest="use_spherical_csm", action="store_false", default=True, help="Ablation: disable online spherical CSM refinement (static ACS maps).")
    p.add_argument("--no-pcg", dest="use_pcg", action="store_false", default=True, help="Ablation: disable preconditioned CG solve.")
    p.add_argument("--no-scheduler", dest="use_scheduler", action="store_false", default=True, help="Ablation: disable Operator-Conditioned Scheduler.")
    p.add_argument("--no-fullres-blocks", dest="use_fullres_blocks", action="store_false", default=True, help="Ablation: disable full-resolution FiLM blocks and |x_perp| path.")
    p.add_argument("--no-4way-ssm", dest="use_4way_ssm", action="store_false", default=True, help="Ablation: replace 4-way SSM with local directional convolutions.")
    p.add_argument("--no-latent-memory", dest="use_latent_memory", action="store_false", default=True, help="Ablation: zero persistent latent memories (H, H_c).")
    p.add_argument("--no-kspace-refiner", dest="use_kspace_refiner", action="store_false", default=True, help="Ablation: disable unmeasured (1-M) k-space refiner.")
    p.add_argument("--no-perp-feedback", dest="use_perp_feedback", action="store_false", default=True, help="Ablation: disable coil-orthogonal |x_perp|_rss feedback.")
    p.add_argument("--no-density-norm", dest="use_density_norm", action="store_false", default=True, help="Ablation: disable Parseval 1/sqrt(m_bar) residual normalization.")

    # Optimization, EMA, mixed precision, loss
    p.add_argument("--lr", type=float, default=6.5e-4, help="AdamW peak learning rate (default: 6.5e-4).")
    p.add_argument("--min-lr", type=float, default=1e-6, help="Minimum cosine-decayed learning rate (default: 1e-6).")
    p.add_argument("--weight-decay", type=float, default=5e-3, help="AdamW weight decay on 2D+ weights (default: 5e-3).")
    p.add_argument("--warmup-steps", type=int, default=400, help="Linear LR warmup steps (default: 400).")
    p.add_argument("--lr-anneal-frac", type=float, default=0.90, help="Fraction of total steps for cosine LR decay (default: 0.90).")
    p.add_argument("--grad-clip", type=float, default=1.0, help="Global gradient L2 norm clip (default: 1.0).")
    p.add_argument("--batch-size", type=int, default=4, help="Training batch size (default: 4).")
    p.add_argument("--eval-batch-size", type=int, default=4, help="Validation batch size (default: 4).")
    p.add_argument("--num-workers", type=int, default=2, help="DataLoader worker processes (default: 2).")
    p.add_argument("--window-vols", type=int, default=16, help="Volumes per window in VolumeWindowSampler (default: 16).")
    p.add_argument("--window-repeats", type=int, default=2, help="Repeats per volume window (default: 2).")
    p.add_argument("--ema-decay", type=float, default=0.999, help="EMA weight decay (0 disables EMA; default: 0.999).")
    p.add_argument("--no-ema-warmup", action="store_true", default=False, help="Keep constant EMA decay from step 1.")
    p.add_argument("--bf16", action="store_true", default=False, help="Enable physics-safe BF16/FP32 mixed precision on CUDA.")
    p.add_argument("--channels-last-restorer", action="store_true", default=False, help="Convert 4D Restorer convolutions to channels_last format.")

    p.add_argument("--gamma", type=float, default=0.15, help="Eq. (8) geometric stage loss decay gamma (default: 0.15).")
    p.add_argument("--lambda-mono", type=float, default=0.20, help="Eq. (8) monotonicity penalty weight (default: 0.20).")
    p.add_argument("--ssim-weight", type=float, default=None, help="Override L_rec SSIM weight (default: 0.20 fastMRI/OCMR, 0.15 M4Raw).")
    p.add_argument("--freq-weight", type=float, default=None, help="Override L_rec Fourier L1 weight (default: 0.03 fastMRI/OCMR, 0.05 M4Raw).")
    p.add_argument("--extra-rmse-weight", type=float, default=None, help="Override per-sample RMSE weight (default: 0.50 fastMRI/OCMR, 0.0 M4Raw).")

    # Training horizon, checkpointing, reproducibility
    p.add_argument("--max-steps", type=int, default=None, help="Maximum optimizer steps.")
    p.add_argument("--epochs", type=int, default=None, help="Number of training epochs (converted to steps via len(train_loader)).")
    p.add_argument("--val-every", type=int, default=None, help="Validate every N steps (default: 2500 fastMRI/OCMR, 1 epoch M4Raw).")
    p.add_argument("--save-every", type=int, default=500, help="Save resumable last.pt every N steps (default: 500).")
    p.add_argument("--log-every", type=int, default=100, help="Print training telemetry every N steps (default: 100).")
    p.add_argument("--resume", type=Path, default=None, help="Path to checkpoint (last.pt or best.pt) to resume training.")
    p.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    p.add_argument("--device", type=str, default="auto", help="Compute device: 'auto', 'cpu', 'cuda', or 'cuda:N'.")

    # Synthetic smoke-test mode
    p.add_argument(
        "--synthetic-smoke",
        action="store_true",
        default=False,
        help="Run a fast self-contained synthetic multi-coil smoke test without external MRI data.",
    )
    p.add_argument("--smoke-image-size", type=int, default=64, help="Spatial size H=W for --synthetic-smoke (default: 64).")
    p.add_argument("--smoke-coils", type=int, default=4, help="Coil count Nc for --synthetic-smoke (default: 4).")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    train_depths = parse_int_list(args.train_depths)
    seed_everything(int(args.seed))
    device = resolve_device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    use_bf16 = bool(args.bf16 and device.type == "cuda")
    if args.bf16 and device.type != "cuda":
        print("[INFO] --bf16 requested on non-CUDA device; running in strict FP32.", flush=True)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = use_bf16
        torch.backends.cudnn.allow_tf32 = use_bf16
        if args.dataset in ("fastmri", "m4raw"):
            torch.backends.cudnn.benchmark = True

    train_ds, val_ds = build_datasets(args)
    train_loader = build_train_loader(
        train_ds=train_ds,
        dataset_name=args.dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        window_vols=args.window_vols,
        window_repeats=args.window_repeats,
        device=device,
        synthetic_smoke=args.synthetic_smoke,
        seed=args.seed,
    )
    steps_per_epoch = max(1, len(train_loader))

    # Resolve training horizon from --max-steps / --epochs
    if args.max_steps is not None and args.epochs is not None:
        total_steps = min(int(args.max_steps), int(args.epochs) * steps_per_epoch)
    elif args.max_steps is not None:
        total_steps = int(args.max_steps)
    elif args.epochs is not None:
        total_steps = int(args.epochs) * steps_per_epoch
    elif args.synthetic_smoke:
        total_steps = 2
    elif args.dataset == "m4raw":
        total_steps = 50 * steps_per_epoch
    elif args.dataset == "ocmr":
        total_steps = 45000
    else:
        total_steps = 75000
    total_steps = max(1, total_steps)

    if args.val_every is not None:
        val_every = int(args.val_every)
    elif args.synthetic_smoke:
        val_every = total_steps
    elif args.dataset == "m4raw":
        val_every = steps_per_epoch
    else:
        val_every = 2500

    model_cfg = build_model_config(args)
    model: OpLoopMR = build_oploop_mr(model_cfg).to(device)
    if args.channels_last_restorer:
        set_module_channels_last(model.restorer, torch.channels_last)

    param_breakdown = model.parameter_breakdown()
    ema: Optional[ModelEMA] = (
        ModelEMA(model, decay=float(args.ema_decay), warmup=not bool(args.no_ema_warmup))
        if float(args.ema_decay) > 0.0
        else None
    )

    param_groups = model.get_optimizer_param_groups(
        base_lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    optimizer = build_adamw(param_groups, device=device)

    eff_warmup = min(max(0, int(args.warmup_steps)), max(0, total_steps // 10))
    anneal_steps = max(eff_warmup + 1, int(round(total_steps * float(args.lr_anneal_frac))))
    if eff_warmup > 0:
        lr_scheduler: Any = SequentialLR(
            optimizer,
            schedulers=[
                LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=eff_warmup),
                CosineAnnealingLR(
                    optimizer,
                    T_max=max(1, anneal_steps - eff_warmup),
                    eta_min=float(args.min_lr),
                ),
            ],
            milestones=[eff_warmup],
        )
    else:
        lr_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=max(1, anneal_steps),
            eta_min=float(args.min_lr),
        )

    is_m4raw = args.dataset == "m4raw"
    ssim_w = (0.15 if is_m4raw else 0.20) if args.ssim_weight is None else float(args.ssim_weight)
    freq_w = (0.05 if is_m4raw else 0.03) if args.freq_weight is None else float(args.freq_weight)
    extra_rmse_w = (0.0 if is_m4raw else 0.50) if args.extra_rmse_weight is None else float(args.extra_rmse_weight)
    criterion = UnfoldingLoss(
        gamma=float(args.gamma),
        lambda_mono=float(args.lambda_mono),
        ssim_weight=ssim_w,
        freq_weight=freq_w,
        extra_rmse_weight=extra_rmse_w,
        batched=True,
    )

    step = 0
    best_psnr = -float("inf")
    best_step = 0
    history: List[Dict[str, Any]] = []
    resumed_with_sampler = False

    if args.resume is not None:
        resume_path = Path(args.resume)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(clean_state_dict(ckpt["model"]), strict=True)
        if ema is not None and isinstance(ckpt.get("ema_model"), dict):
            ema.load_state_dict(ckpt["ema_model"])
        if isinstance(ckpt.get("optimizer"), dict):
            optimizer.load_state_dict(ckpt["optimizer"])
        step = int(ckpt.get("step", 0))
        if isinstance(ckpt.get("scheduler"), dict):
            try:
                lr_scheduler.load_state_dict(copy.deepcopy(ckpt["scheduler"]))
            except Exception as exc:
                print(f"[WARN] Scheduler state mismatch ({exc}); fast-forwarding {min(step, anneal_steps)} steps.", flush=True)
                for _ in range(min(step, anneal_steps)):
                    lr_scheduler.step()
        best_psnr = float(ckpt.get("best_psnr", -float("inf")))
        best_step = int(ckpt.get("best_step", 0))
        if isinstance(ckpt.get("history"), list):
            history = list(ckpt["history"])
        rng_state = ckpt.get("rng_state")
        if isinstance(rng_state, dict) and "torch_cpu" in rng_state:
            if rng_state.get("python") is not None:
                random.setstate(rng_state["python"])
            if rng_state.get("numpy") is not None:
                np.random.set_state(rng_state["numpy"])
            torch.set_rng_state(rng_state["torch_cpu"].detach().to(device="cpu", dtype=torch.uint8))
            cuda_rng = rng_state.get("torch_cuda_all")
            if cuda_rng is not None and torch.cuda.is_available() and len(cuda_rng) == torch.cuda.device_count():
                torch.cuda.set_rng_state_all(
                    [s.detach().to(device="cpu", dtype=torch.uint8) for s in cuda_rng]
                )
        sampler_state = ckpt.get("sampler_state")
        if sampler_state is not None and hasattr(train_loader.sampler, "load_state_dict"):
            train_loader.sampler.load_state_dict(sampler_state)
            resumed_with_sampler = True
        print(
            f"[RESUME] Restored {resume_path} at step={step}/{total_steps} (best_psnr={best_psnr:.4f} dB)",
            flush=True,
        )

    run_config: Dict[str, Any] = {
        "dataset": args.dataset,
        "synthetic_smoke": bool(args.synthetic_smoke),
        "accel": int(args.accel),
        "acs_frac": args.acs_frac,
        "acs_lines": args.acs_lines,
        "train_depths": train_depths,
        "eval_stages": int(args.eval_stages),
        "model_config": model.get_config(),
        "parameter_breakdown": param_breakdown,
        "training": {
            "total_steps": total_steps,
            "steps_per_epoch": steps_per_epoch,
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "min_lr": float(args.min_lr),
            "weight_decay": float(args.weight_decay),
            "warmup_steps": eff_warmup,
            "lr_anneal_frac": float(args.lr_anneal_frac),
            "grad_clip": float(args.grad_clip),
            "ema_decay": float(args.ema_decay),
            "bf16": use_bf16,
            "gamma": float(args.gamma),
            "lambda_mono": float(args.lambda_mono),
            "ssim_weight": ssim_w,
            "freq_weight": freq_w,
            "extra_rmse_weight": extra_rmse_w,
            "seed": int(args.seed),
        },
    }
    atomic_write_json(run_config, out_dir / "config.json")

    print("=" * 80, flush=True)
    print(f"OpLoop-MR Training | dataset={args.dataset} (smoke={args.synthetic_smoke}) | device={device}", flush=True)
    print(
        f"  Params: total={param_breakdown['total']:,} "
        f"(scheduler={param_breakdown['scheduler']:,}, "
        f"restorer={param_breakdown['restorer']:,}, "
        f"calibrator+dc={param_breakdown['calibrator_and_dc']:,})",
        flush=True,
    )
    print(
        f"  Schedule: steps={total_steps}, train_depths={train_depths}, eval_stages={args.eval_stages}, "
        f"lr={args.lr:.2e}, wd={args.weight_decay:.1e}, ema={args.ema_decay}, bf16={use_bf16}",
        flush=True,
    )
    print(f"  Output: {out_dir}", flush=True)
    print("=" * 80, flush=True)

    best_ckpt_path = out_dir / "best.pt"
    last_ckpt_path = out_dir / "last.pt"
    metrics_json_path = out_dir / "metrics.json"

    def _capture_rng_state() -> Dict[str, Any]:
        return {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state().cpu(),
            "torch_cuda_all": (
                [s.cpu() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else None
            ),
        }

    def _save_last(cur_step: int, val_metrics: Optional[Dict[str, float]] = None) -> None:
        sampler_st = (
            train_loader.sampler.state_dict()
            if hasattr(train_loader.sampler, "state_dict")
            else None
        )
        payload: Dict[str, Any] = {
            "step": int(cur_step),
            "epoch": float(cur_step) / float(steps_per_epoch),
            "dataset": args.dataset,
            "config": model.get_config(),
            "model": clean_state_dict(model.state_dict()),
            "ema_model": ema.state_dict() if ema is not None else None,
            "ema_decay": float(args.ema_decay),
            "optimizer": optimizer.state_dict(),
            "scheduler": lr_scheduler.state_dict(),
            "best_psnr": float(best_psnr),
            "best_step": int(best_step),
            "history": history,
            "val_metrics": val_metrics,
            "rng_state": _capture_rng_state(),
            "sampler_state": sampler_st,
        }
        atomic_torch_save(payload, last_ckpt_path)

    def _save_best(cur_step: int, val_metrics: Dict[str, float]) -> None:
        payload: Dict[str, Any] = {
            "step": int(cur_step),
            "epoch": float(cur_step) / float(steps_per_epoch),
            "dataset": args.dataset,
            "config": model.get_config(),
            "model": clean_state_dict(model.state_dict()),
            "ema_model": ema.state_dict() if ema is not None else None,
            "ema_decay": float(args.ema_decay),
            "best_psnr": float(best_psnr),
            "best_step": int(best_step),
            "val_metrics": val_metrics,
        }
        atomic_torch_save(payload, best_ckpt_path)

    def _write_metrics(cur_step: int, elapsed_sec: float) -> None:
        atomic_write_json(
            {
                "dataset": args.dataset,
                "synthetic_smoke": bool(args.synthetic_smoke),
                "final_step": int(cur_step),
                "best_psnr": float(best_psnr) if np.isfinite(best_psnr) else None,
                "best_step": int(best_step),
                "elapsed_sec": round(elapsed_sec, 2),
                "history": history,
            },
            metrics_json_path,
        )

    def _amp_ctx():
        if use_bf16:
            return torch.amp.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    pre_iter_rng = torch.get_rng_state().clone() if resumed_with_sampler else None
    data_iter = iter(train_loader)
    if pre_iter_rng is not None:
        torch.set_rng_state(pre_iter_rng)

    t0 = time.time()
    step_start = step
    consec_nonfinite = 0
    last_val_metrics: Optional[Dict[str, float]] = None
    last_loss_val = float("nan")
    model.train()

    while step < total_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        k_u = batch["k_u"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)

        depth = train_depths[step % len(train_depths)]
        optimizer.zero_grad(set_to_none=True)

        with _amp_ctx():
            _, stage_outputs = model(k_u, mask, num_stages=depth, return_all_stages=True)

        # UnfoldingLoss always runs in strict FP32 outside autocast
        loss = criterion(stage_outputs, target, mask=(None if is_m4raw else mask))
        if not bool(torch.isfinite(loss).item()):
            consec_nonfinite += 1
            print(f"[WARN] Non-finite loss at step {step + 1} (consec={consec_nonfinite}); skipping step.", flush=True)
            optimizer.zero_grad(set_to_none=True)
            if consec_nonfinite >= 5:
                raise RuntimeError(f"Aborted after {consec_nonfinite} consecutive non-finite loss steps.")
            continue

        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
        if not bool(torch.isfinite(grad_norm).item()):
            consec_nonfinite += 1
            print(
                f"[WARN] Non-finite grad_norm={float(grad_norm):.4g} at step {step + 1} "
                f"(consec={consec_nonfinite}); skipping optimizer step.",
                flush=True,
            )
            optimizer.zero_grad(set_to_none=True)
            if consec_nonfinite >= 5:
                raise RuntimeError(f"Aborted after {consec_nonfinite} consecutive non-finite gradient steps.")
            continue

        consec_nonfinite = 0
        optimizer.step()
        if step < anneal_steps:
            lr_scheduler.step()

        step += 1
        if ema is not None:
            ema.update(step)

        last_loss_val = float(loss.detach().item())
        cur_lr = float(optimizer.param_groups[0]["lr"])

        if (args.log_every > 0 and step % int(args.log_every) == 0) or step == 1 or step == total_steps:
            elapsed = time.time() - t0
            rate = max(1, step - step_start) / max(elapsed, 1e-6)
            print(
                f"[Train] step {step:6d}/{total_steps} | T={depth:2d} | "
                f"loss={last_loss_val:.4f} | lr={cur_lr:.2e} | {rate:.2f} it/s",
                flush=True,
            )

        should_validate = (val_every > 0 and step % val_every == 0) or step == total_steps
        if should_validate:
            eval_model = ema.module if ema is not None else model
            val_psnr, val_metrics = evaluate_validation(
                model=eval_model,
                val_ds=val_ds,
                dataset_name=args.dataset,
                eval_stages=int(args.eval_stages),
                eval_batch_size=int(args.eval_batch_size),
                device=device,
            )
            last_val_metrics = val_metrics
            record: Dict[str, Any] = {
                "step": int(step),
                "epoch": round(float(step) / float(steps_per_epoch), 3),
                "lr": cur_lr,
                "train_loss": round(last_loss_val, 6),
                "val_psnr": round(val_psnr, 4),
                "val_metrics": {k: round(float(v), 6) for k, v in val_metrics.items()},
                "elapsed_sec": round(time.time() - t0, 2),
            }
            history.append(record)

            if val_psnr > best_psnr:
                best_psnr = val_psnr
                best_step = step
                _save_best(step, val_metrics)
                tag = " [BEST]"
            else:
                tag = ""

            if is_m4raw:
                print(
                    f"[Val @ step {step}] ROI PSNR={val_metrics['psnr_roi']:.2f} dB, "
                    f"SSIM={val_metrics['ssim_roi']:.4f} | Full PSNR={val_metrics['psnr_full']:.2f} dB{tag}",
                    flush=True,
                )
            else:
                print(
                    f"[Val @ step {step}] Vol PSNR={val_metrics['psnr_vol']:.2f} dB, "
                    f"SSIM={val_metrics['ssim_vol']:.4f}, NMSE={val_metrics['nmse_vol']:.4f}{tag}",
                    flush=True,
                )

            _save_last(step, val_metrics)
            _write_metrics(step, time.time() - t0)
            model.train()
        elif int(args.save_every) > 0 and step % int(args.save_every) == 0:
            _save_last(step, last_val_metrics)

    # Guarantee best.pt and last.pt exist even if resumed already at total_steps
    if not last_ckpt_path.exists():
        _save_last(step, last_val_metrics)
    if not best_ckpt_path.exists():
        eval_model = ema.module if ema is not None else model
        val_psnr, val_metrics = evaluate_validation(
            model=eval_model,
            val_ds=val_ds,
            dataset_name=args.dataset,
            eval_stages=int(args.eval_stages),
            eval_batch_size=int(args.eval_batch_size),
            device=device,
        )
        best_psnr = val_psnr
        best_step = step
        _save_best(step, val_metrics)
        _write_metrics(step, time.time() - t0)

    total_elapsed = time.time() - t0
    print(
        f"[DONE] Training finished at step {step}/{total_steps} in {total_elapsed:.1f}s | "
        f"best_psnr={best_psnr:.4f} dB (step {best_step}) | saved -> {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
