#!/usr/bin/env python3
"""Unified FP32 evaluation, depth-scaling, and mechanism-probe CLI for OpLoop-MR.

Supports three evaluation modes strictly aligned with Sections IV and V:
  1. Standard / zero-shot volumetric (fastMRI, OCMR, 0.55 T OOD) and subject-level
     dual-FOV (M4Raw Brain-ROI + Full-FOV across 13 seen and 5 unseen masks)
     evaluation in strict FP32 (PSNR, SSIM, NMSE), plus optional ACS-width sweeps.
  2. Elastic test-time depth scaling sweeps across arbitrary `--stages`
     (e.g. `4,6,8,10,12,14`) without retraining.
  3. Zero-retraining mechanism probes:
     - `--probe-csm-rphys`: per-stage online spherical CSM relative L2 error and
       cosine alignment against Hann-smoothed fully-sampled reference coil maps
       (s = 0..T), coil-orthogonal physical mismatch `r_phys`, and Scheduler
       control trajectories (`delta_rho`, `delta_s`, `eta_s`, `dt_fine`, `dt_coarse`).
     - `--probe-psf-swap <mask_name>`: interventional PSF-swap probe feeding a
       swapped mask only to the Scheduler while keeping the true mask `M` intact
       in all physics, data-consistency, PCG, and k-space refiner steps.

Supports `--synthetic-smoke` for fast end-to-end verification without external data.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from oploop_mr import (
    OpLoopMR,
    OpLoopMRConfig,
    build_oploop_mr,
    compute_reference_sensitivity_maps,
    csm_alignment_metrics,
)
from oploop_mr.data import (
    M4RAW_ALL_MASKS,
    M4RAW_IMAGE_SIZE,
    M4RAW_SEEN_MASKS,
    M4RAW_UNSEEN_MASKS,
    FastMRIMultiCoilDataset,
    M4RawMultiCoilDataset,
    OCMRMultiCoilDataset,
    SyntheticMultiCoilDataset,
    make_equispaced_mask,
    make_m4raw_mask,
    variable_coil_collate_fn,
)
from oploop_mr.losses import (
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


def resolve_device(device_arg: str) -> torch.device:
    """Resolve CLI device specification ('auto', 'cpu', 'cuda', 'cuda:N')."""
    spec = str(device_arg).strip().lower()
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(spec)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested CUDA device {device_arg!r}, but CUDA is unavailable.")
    return dev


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


def atomic_write_json(payload: Any, path: Path) -> None:
    """Atomically write formatted JSON via temporary file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def resolve_m4raw_mask_list(raw: Optional[str], synthetic_smoke: bool) -> List[str]:
    """Expand M4Raw mask specification ('seen13', 'unseen5', 'all18', or comma list)."""
    if raw is None or not raw.strip():
        return ["vd49"] if synthetic_smoke else list(M4RAW_ALL_MASKS)
    out: List[str] = []
    for tok in [t.strip().lower() for t in raw.replace(" ", ",").split(",") if t.strip()]:
        if tok == "seen13":
            out.extend(M4RAW_SEEN_MASKS)
        elif tok == "unseen5":
            out.extend(M4RAW_UNSEEN_MASKS)
        elif tok == "all18":
            out.extend(M4RAW_ALL_MASKS)
        elif tok in M4RAW_ALL_MASKS:
            out.append(tok)
        else:
            raise ValueError(
                f"Unknown M4Raw mask {tok!r}; expected 'seen13', 'unseen5', 'all18', or one of {M4RAW_ALL_MASKS}."
            )
    # Deduplicate preserving order
    seen: set[str] = set()
    return [m for m in out if not (m in seen or seen.add(m))]


def resolve_swap_mask(
    swap_mask_name: str,
    height: int,
    width: int,
    axis: str,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Build a `(1, 1, H, W)` float32 swap mask for interventional PSF-swap probing."""
    key = str(swap_mask_name).strip().lower()
    if key in M4RAW_ALL_MASKS:
        mask_t, meta = make_m4raw_mask(key, return_meta=True, as_tensor=True)
        assert isinstance(mask_t, torch.Tensor)
        m4 = mask_t.unsqueeze(0).float()  # (1, 1, 256, 256)
        if (height, width) != M4RAW_IMAGE_SIZE:
            m4 = (F.interpolate(m4, size=(height, width), mode="nearest") > 0.5).float()
        return m4, {**meta, "shape": [int(height), int(width)]}

    af_match = re.fullmatch(r"(?:af|eq)?(\d+)x?", key)
    if af_match is not None:
        af_val = int(af_match.group(1))
        if af_val >= 1:
            mask_t = make_equispaced_mask(
                height, width, accel=af_val, axis=axis, as_tensor=True
            )
            assert isinstance(mask_t, torch.Tensor)
            return mask_t.unsqueeze(0).float(), {
                "mode": f"equispaced_af{af_val}",
                "accel": af_val,
                "axis": axis,
                "shape": [int(height), int(width)],
            }

    raise ValueError(
        f"Unsupported --probe-psf-swap mask {swap_mask_name!r}; expected an M4Raw mask name "
        f"{M4RAW_ALL_MASKS} or an equispaced acceleration spec such as 'af4', 'af8', or 'af12'."
    )


def load_oploop_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
    use_ema: bool = True,
) -> Tuple[OpLoopMR, Dict[str, Any], Path, bool]:
    """Load an OpLoop-MR checkpoint in strict FP32 eval mode.

    Returns:
        `(model, metadata, resolved_ckpt_path, loaded_ema)`.
    """
    ckpt_file = Path(checkpoint_path)
    if ckpt_file.is_dir():
        for cand in ("best.pt", "last.pt"):
            p_cand = ckpt_file / cand
            if p_cand.is_file():
                ckpt_file = p_cand
                break
        else:
            raise FileNotFoundError(f"No best.pt or last.pt found inside {checkpoint_path}")
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    raw = torch.load(ckpt_file, map_location=device, weights_only=False)
    cfg_dict: Dict[str, Any] = {}
    meta: Dict[str, Any] = {}
    loaded_ema = False

    if isinstance(raw, dict):
        if isinstance(raw.get("config"), dict):
            cfg_dict = dict(raw["config"])
        elif (ckpt_file.parent / "config.json").is_file():
            loaded_json = json.loads((ckpt_file.parent / "config.json").read_text(encoding="utf-8"))
            if isinstance(loaded_json.get("model_config"), dict):
                cfg_dict = dict(loaded_json["model_config"])
        if use_ema and isinstance(raw.get("ema_model"), dict) and len(raw["ema_model"]) > 0:
            sd = clean_state_dict(raw["ema_model"])
            loaded_ema = True
        elif isinstance(raw.get("model"), dict):
            sd = clean_state_dict(raw["model"])
        elif isinstance(raw.get("state_dict"), dict):
            sd = clean_state_dict(raw["state_dict"])
        else:
            sd = clean_state_dict(raw)
        for k in ("step", "epoch", "dataset", "ema_decay", "best_psnr", "best_step"):
            if k in raw:
                meta[k] = raw[k]
    else:
        raise TypeError(f"Unexpected checkpoint object type: {type(raw).__name__}")

    model_cfg = OpLoopMRConfig.from_dict(cfg_dict) if cfg_dict else OpLoopMRConfig()
    model = build_oploop_mr(model_cfg).to(device=device, dtype=torch.float32)
    model.disable_fast_inference()
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, meta, ckpt_file, loaded_ema


def build_eval_dataset(
    dataset_name: str,
    data_root: Optional[Path],
    split: str,
    accel: int,
    acs_frac: Optional[float],
    acs_lines: Optional[int],
    mask_axis: str,
    max_volumes: Optional[int],
    return_full_kspace: bool,
    synthetic_smoke: bool,
    smoke_image_size: int,
    smoke_coils: int,
    seed: int,
    m4raw_mask: str = "vd49",
) -> Any:
    """Instantiate evaluation dataset for fastMRI, OCMR, M4Raw, or synthetic smoke."""
    if synthetic_smoke:
        size = (int(smoke_image_size), int(smoke_image_size))
        return SyntheticMultiCoilDataset(
            num_volumes=2 if max_volumes is None else max(1, int(max_volumes)),
            slices_per_volume=4,
            num_coils=int(smoke_coils),
            image_size=size,
            accel=int(accel),
            center_fraction=acs_frac,
            acs_lines=acs_lines,
            mask_axis=mask_axis,
            mask_mode=(m4raw_mask if dataset_name == "m4raw" else None),
            return_full_kspace=return_full_kspace,
            seed=int(seed),
        )

    if data_root is None:
        raise ValueError("--data-root is required unless --synthetic-smoke is set.")

    if dataset_name == "fastmri":
        return FastMRIMultiCoilDataset(
            data_root,
            split=split,
            accel=int(accel),
            center_fraction=acs_frac,
            acs_lines=acs_lines,
            mask_axis=mask_axis,
            max_volumes=max_volumes,
            return_full_kspace=return_full_kspace,
            seed=int(seed),
        )
    if dataset_name == "ocmr":
        return OCMRMultiCoilDataset(
            data_root,
            split=split,
            accel=int(accel),
            center_fraction=acs_frac,
            acs_lines=acs_lines,
            mask_axis=mask_axis,
            max_volumes=max_volumes,
            return_full_kspace=return_full_kspace,
            seed=int(seed),
        )
    if dataset_name == "m4raw":
        return M4RawMultiCoilDataset(
            data_root,
            split=split,
            mask_mode=m4raw_mask,
            online_diverse_masks=False,
            return_full_kspace=return_full_kspace,
            seed=int(seed),
        )
    raise ValueError(f"Unsupported dataset: {dataset_name!r}")


def _limit_m4raw_by_subjects(dataset: Any, max_subjects: Optional[int]) -> Any:
    """Restrict an M4Raw dataset to the first `max_subjects` unique subjects."""
    if max_subjects is None or int(max_subjects) <= 0:
        return dataset
    items = getattr(dataset, "items", None)
    if items is None:
        return dataset
    keep_subjects: List[str] = []
    keep_set: set[str] = set()
    indices: List[int] = []
    for idx, meta in enumerate(items):
        subj = str(meta["subject"])
        if subj not in keep_set:
            if len(keep_subjects) >= int(max_subjects):
                continue
            keep_subjects.append(subj)
            keep_set.add(subj)
        indices.append(idx)
    return Subset(dataset, indices)


def _set_m4raw_mask(dataset: Any, mask_name: str) -> None:
    if hasattr(dataset, "set_mask_mode"):
        dataset.set_mask_mode(mask_name)
    elif hasattr(dataset, "mask_mode"):
        dataset.mask_mode = mask_name


@torch.inference_mode()
def evaluate_volumetric_dataset(
    model: Optional[OpLoopMR],
    dataset: Any,
    num_stages: int,
    batch_size: int,
    device: torch.device,
    save_per_volume: bool = False,
    scheduler_mask: Optional[torch.Tensor] = None,
    collect_delta_rho: bool = False,
) -> Dict[str, Any]:
    """Run strict FP32 volumetric evaluation on fastMRI/OCMR (or zero-filled if `model is None`)."""
    vol_metrics: List[Dict[str, float]] = []
    per_volume: List[Dict[str, Any]] = []
    delta_rho_stages: List[List[float]] = [[] for _ in range(num_stages)]
    bs = max(1, int(batch_size))

    for v_idx in range(dataset.num_volumes):
        k_vol, gt_vol, vol_id = dataset.load_volume(v_idx)
        n_slices = int(k_vol.shape[0])
        slice_items = [dataset.prepare_slice(k_vol[s], gt_vol[s], offset=0) for s in range(n_slices)]

        pred_slices: List[np.ndarray] = []
        for start in range(0, n_slices, bs):
            chunk = slice_items[start : start + bs]
            scales = np.asarray([float(c["scale"].item()) for c in chunk], dtype=np.float32)
            if model is None:
                for idx_c, item in enumerate(chunk):
                    pred_slices.append((item["x_u"][0].numpy() * scales[idx_c]).astype(np.float32))
                continue

            k_u = torch.stack([c["k_u"] for c in chunk], dim=0).to(device, non_blocking=True)
            mask = torch.stack([c["mask"] for c in chunk], dim=0).to(device, non_blocking=True)
            s_mask = scheduler_mask.to(device) if scheduler_mask is not None else None

            if collect_delta_rho:
                pred_mag, diag = model(
                    k_u,
                    mask,
                    num_stages=num_stages,
                    return_diagnostics=True,
                    scheduler_mask=s_mask,
                )
                for st_idx, dr in enumerate(diag["delta_rho"]):
                    delta_rho_stages[st_idx].extend(dr.detach().float().cpu().tolist())
            else:
                pred_mag = model(
                    k_u,
                    mask,
                    num_stages=num_stages,
                    scheduler_mask=s_mask,
                )
            pred_np = pred_mag.float().squeeze(1).cpu().numpy()
            for idx_c in range(pred_np.shape[0]):
                pred_slices.append((pred_np[idx_c] * scales[idx_c]).astype(np.float32))

        pred_vol = np.stack(pred_slices, axis=0)
        m_vol = compute_volume_metrics(pred_vol, gt_vol)
        vol_metrics.append(m_vol)
        if save_per_volume:
            per_volume.append({"volume_id": vol_id, "num_slices": n_slices, **m_vol})

    out: Dict[str, Any] = {"summary": aggregate_volume_metrics(vol_metrics)}
    if save_per_volume:
        out["per_volume"] = per_volume
    if collect_delta_rho:
        out["delta_rho_mean"] = [
            round(float(np.mean(vals)), 5) if vals else 0.0 for vals in delta_rho_stages
        ]
        out["delta_rho_std"] = [
            round(float(np.std(vals)), 5) if vals else 0.0 for vals in delta_rho_stages
        ]
    return out


@torch.inference_mode()
def evaluate_m4raw_single_mask(
    model: Optional[OpLoopMR],
    dataset: Any,
    mask_name: str,
    num_stages: int,
    batch_size: int,
    device: torch.device,
    max_subjects: Optional[int] = None,
    save_per_subject: bool = False,
    scheduler_mask: Optional[torch.Tensor] = None,
    collect_delta_rho: bool = False,
) -> Dict[str, Any]:
    """Run strict FP32 subject-level dual-FOV (Brain-ROI & Full-FOV) evaluation on one M4Raw mask."""
    _set_m4raw_mask(dataset, mask_name)
    eval_ds = _limit_m4raw_by_subjects(dataset, max_subjects)
    loader = DataLoader(
        eval_ds,
        batch_size=max(1, int(batch_size)),
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=variable_coil_collate_fn,
    )

    rows: List[Dict[str, Any]] = []
    delta_rho_stages: List[List[float]] = [[] for _ in range(num_stages)]

    for batch in loader:
        target = batch["target"].float().numpy()
        scales = batch["scale"].float().numpy()
        bmasks = batch["brain_mask"].numpy()
        subjects = batch["subject"]
        contrasts = batch["contrast"]
        slice_idxs = batch["slice_idx"].tolist()

        if model is None:
            pred_np = batch["x_u"].float().numpy()
        else:
            k_u = batch["k_u"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            s_mask = scheduler_mask.to(device) if scheduler_mask is not None else None
            if collect_delta_rho:
                pred_t, diag = model(
                    k_u,
                    mask,
                    num_stages=num_stages,
                    return_diagnostics=True,
                    scheduler_mask=s_mask,
                )
                for st_idx, dr in enumerate(diag["delta_rho"]):
                    delta_rho_stages[st_idx].extend(dr.detach().float().cpu().tolist())
            else:
                pred_t = model(k_u, mask, num_stages=num_stages, scheduler_mask=s_mask)
            pred_np = pred_t.float().cpu().numpy()

        for i in range(pred_np.shape[0]):
            sc = float(scales[i])
            metrics_i = compute_m4raw_slice_metrics(
                pred_np[i, 0] * sc,
                target[i, 0] * sc,
                bmasks[i, 0],
            )
            rows.append(
                {
                    "subject": subjects[i],
                    "contrast": contrasts[i],
                    "slice_idx": int(slice_idxs[i]),
                    **metrics_i,
                }
            )

    agg = aggregate_m4raw_subject_metrics(rows)
    summary = {k: v for k, v in agg.items() if k != "subjects"}
    out: Dict[str, Any] = {"mask": mask_name, "summary": summary}
    if save_per_subject:
        out["subjects"] = agg["subjects"]
    if collect_delta_rho:
        out["delta_rho_mean"] = [
            round(float(np.mean(vals)), 5) if vals else 0.0 for vals in delta_rho_stages
        ]
        out["delta_rho_std"] = [
            round(float(np.std(vals)), 5) if vals else 0.0 for vals in delta_rho_stages
        ]
    return out


def summarize_m4raw_macros(per_mask_results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Compute seen-13 and unseen-5 macro-averages matching Table III."""
    macros: Dict[str, Any] = {}
    for group_name, group_masks in (("seen_macro", M4RAW_SEEN_MASKS), ("unseen_macro", M4RAW_UNSEEN_MASKS)):
        present = [m for m in group_masks if m in per_mask_results]
        if not present:
            continue
        macros[group_name] = {
            "num_masks": len(present),
            "masks": present,
            "psnr_roi_mean": float(np.mean([per_mask_results[m]["summary"]["psnr_roi_mean"] for m in present])),
            "ssim_roi_mean": float(np.mean([per_mask_results[m]["summary"]["ssim_roi_mean"] for m in present])),
            "psnr_full_mean": float(np.mean([per_mask_results[m]["summary"]["psnr_full_mean"] for m in present])),
            "ssim_full_mean": float(np.mean([per_mask_results[m]["summary"]["ssim_full_mean"] for m in present])),
        }
    return macros


@torch.inference_mode()
def run_csm_rphys_probe(
    model: OpLoopMR,
    dataset: Any,
    dataset_name: str,
    num_stages: int,
    device: torch.device,
    hann_width: int = 32,
    max_slices_per_vol: int = 6,
    max_subjects: Optional[int] = None,
    m4raw_mask: Optional[str] = None,
) -> Dict[str, Any]:
    """Probe per-stage online spherical CSM error, `r_phys`, and Scheduler controls (Fig. 3)."""
    csm_cos: List[List[float]] = [[] for _ in range(num_stages + 1)]
    csm_rel_l2: List[List[float]] = [[] for _ in range(num_stages + 1)]
    stage_scalars: Dict[str, List[List[float]]] = {
        key: [[] for _ in range(num_stages)]
        for key in (
            "r_phys",
            "delta_rho",
            "delta_s",
            "eta_s",
            "dt_fine",
            "dt_coarse",
            "dt_fine_abs",
            "dt_coarse_abs",
        )
    }

    def _probe_single_sample(sample: Dict[str, Any]) -> None:
        k_u = sample["k_u"].unsqueeze(0).to(device=device, dtype=torch.complex64)
        mask = sample["mask"].unsqueeze(0).to(device=device, dtype=torch.float32)
        k_full = sample["k_full"].unsqueeze(0).to(device=device, dtype=torch.complex64)
        gt = sample["target"].unsqueeze(0).to(device=device, dtype=torch.float32)

        if "brain_mask" in sample:
            tissue_mask = sample["brain_mask"].unsqueeze(0).to(device=device, dtype=torch.bool)
            if int(tissue_mask.sum().item()) < 32:
                tissue_mask = gt > (0.10 * gt.amax(dim=(-2, -1), keepdim=True))
        else:
            tissue_mask = gt > (0.10 * gt.amax(dim=(-2, -1), keepdim=True))

        s_ref = compute_reference_sensitivity_maps(k_full, hann_width=hann_width)
        _, diag = model(k_u, mask, num_stages=num_stages, return_diagnostics=True)

        csm_hist = diag["csm_history"]
        if len(csm_hist) == num_stages + 1:
            for st in range(num_stages + 1):
                cos_val, l2_val = csm_alignment_metrics(csm_hist[st], s_ref, tissue_mask)
                csm_cos[st].append(cos_val)
                csm_rel_l2[st].append(l2_val)

        for st in range(num_stages):
            stage_scalars["r_phys"][st].append(float(diag["r_phys"][st].mean().item()))
            stage_scalars["delta_rho"][st].append(float(diag["delta_rho"][st].mean().item()))
            stage_scalars["delta_s"][st].append(float(diag["delta_s"][st].mean().item()))
            stage_scalars["eta_s"][st].append(float(diag["eta_s"][st].mean().item()))
            stage_scalars["dt_fine"][st].append(float(diag["dt_fine"][st].mean().item()))
            stage_scalars["dt_coarse"][st].append(float(diag["dt_coarse"][st].mean().item()))
            stage_scalars["dt_fine_abs"][st].append(float(diag["dt_fine"][st].abs().mean().item()))
            stage_scalars["dt_coarse_abs"][st].append(float(diag["dt_coarse"][st].abs().mean().item()))

    n_slices_probed = 0
    if dataset_name == "m4raw":
        if m4raw_mask is not None:
            _set_m4raw_mask(dataset, m4raw_mask)
        eval_ds = _limit_m4raw_by_subjects(dataset, max_subjects)
        step = max(1, len(eval_ds) // max(1, max_slices_per_vol * 25)) if max_slices_per_vol > 0 and len(eval_ds) > max_slices_per_vol * 25 else 1
        for idx in range(0, len(eval_ds), step):
            _probe_single_sample(eval_ds[idx])
            n_slices_probed += 1
        n_units = len(eval_ds)
    else:
        n_units = int(dataset.num_volumes)
        for v_idx in range(n_units):
            k_vol, gt_vol, _ = dataset.load_volume(v_idx)
            n_sl = int(k_vol.shape[0])
            if max_slices_per_vol > 0 and n_sl > max_slices_per_vol:
                idxs = np.linspace(0, n_sl - 1, max_slices_per_vol, dtype=int).tolist()
            else:
                idxs = list(range(n_sl))
            for s_idx in idxs:
                sample = dataset.prepare_slice(k_vol[s_idx], gt_vol[s_idx], offset=0)
                _probe_single_sample(sample)
                n_slices_probed += 1

    summary: Dict[str, Any] = {
        "num_stages": int(num_stages),
        "hann_width": int(hann_width),
        "num_units": int(n_units),
        "num_slices_probed": int(n_slices_probed),
        "csm_cos_mean": [round(float(np.mean(v)), 5) if v else float("nan") for v in csm_cos],
        "csm_cos_std": [round(float(np.std(v)), 5) if v else 0.0 for v in csm_cos],
        "csm_rel_l2_mean": [round(float(np.mean(v)), 5) if v else float("nan") for v in csm_rel_l2],
        "csm_rel_l2_std": [round(float(np.std(v)), 5) if v else 0.0 for v in csm_rel_l2],
    }
    for key, vals in stage_scalars.items():
        summary[f"{key}_mean"] = [round(float(np.mean(v)), 5) if v else float("nan") for v in vals]
        summary[f"{key}_std"] = [round(float(np.std(v)), 5) if v else 0.0 for v in vals]
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluate OpLoop-MR checkpoints in strict FP32 (standard, depth sweep, and mechanism probes)."
    )
    p.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to a checkpoint (.pt/.pth) or run directory containing best.pt / last.pt.",
    )
    p.add_argument(
        "--dataset",
        type=str,
        default=None,
        choices=["fastmri", "ocmr", "m4raw"],
        help="Target dataset (defaults to checkpoint metadata or 'fastmri').",
    )
    p.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Root directory of prepared dataset split files (required unless --synthetic-smoke).",
    )
    p.add_argument(
        "--split",
        type=str,
        default=None,
        help="Dataset split (default: 'val' for fastmri, 'test' for ocmr/m4raw; OCMR also accepts 'lowfield_0_55T').",
    )
    p.add_argument("--accel", type=int, default=8, choices=[4, 8, 12], help="Acceleration factor for fastMRI/OCMR (default: 8).")
    p.add_argument("--acs-frac", type=float, default=None, help="Optional ACS center fraction override.")
    p.add_argument("--acs-lines", type=int, default=None, help="Optional explicit central ACS line count override.")
    p.add_argument(
        "--acs-sweep",
        type=str,
        default=None,
        help="Optional comma-separated ACS line counts to sweep (e.g. '4,6,8,12,16,24' on OCMR AF=8).",
    )
    p.add_argument("--mask-axis", type=str, default=None, choices=["h", "w"], help="Optional phase-encoding axis override.")
    p.add_argument(
        "--m4raw-masks",
        type=str,
        default=None,
        help="M4Raw evaluation masks: 'seen13', 'unseen5', 'all18', or comma-separated mask names (e.g. 'vd49,vd24,eq24x').",
    )
    p.add_argument(
        "--stages",
        type=str,
        default="10",
        help="Comma-separated test-time unfolding depths T (e.g. '10' or '4,6,8,10,12,14').",
    )

    ema_group = p.add_mutually_exclusive_group()
    ema_group.add_argument(
        "--use-ema",
        dest="use_ema",
        action="store_true",
        default=True,
        help="Load EMA weights from checkpoint when available (default: True).",
    )
    ema_group.add_argument(
        "--no-ema",
        dest="use_ema",
        action="store_false",
        help="Load raw non-EMA weights from checkpoint.",
    )

    p.add_argument("--batch-size", type=int, default=4, help="Slice batch size during FP32 inference (default: 4).")
    p.add_argument("--max-volumes", type=int, default=None, help="Optional cap on evaluated volumes (or M4Raw subjects).")
    p.add_argument("--save-per-volume", action="store_true", default=False, help="Include per-volume / per-subject metrics in output JSON.")
    p.add_argument("--skip-zero-filled", action="store_true", default=False, help="Skip zero-filled reference evaluation.")
    p.add_argument("--output-json", type=Path, default=None, help="Optional path to save complete FP32 evaluation results as JSON.")
    p.add_argument("--device", type=str, default="auto", help="Compute device: 'auto', 'cpu', 'cuda', or 'cuda:N'.")
    p.add_argument("--seed", type=int, default=42, help="Random seed for deterministic dataset indexing (default: 42).")

    # Mechanism probes (Section V-D / Fig. 3)
    p.add_argument(
        "--probe-csm-rphys",
        action="store_true",
        default=False,
        help="Run per-stage mechanism probe logging CSM rel-L2 vs smooth reference, r_phys, and Scheduler controls.",
    )
    p.add_argument("--csm-ref-hann-width", type=int, default=32, help="2D Hann window width for smooth reference CSM (default: 32).")
    p.add_argument(
        "--probe-max-slices-per-vol",
        type=int,
        default=6,
        help="Evenly spaced slices per volume for --probe-csm-rphys (0 probes all slices; default: 6).",
    )
    p.add_argument(
        "--probe-psf-swap",
        type=str,
        default=None,
        metavar="SWAP_MASK",
        help="Run interventional PSF-swap probe feeding SWAP_MASK (e.g. 'eq24x', 'vd49', 'af4') only to the Scheduler.",
    )

    # Synthetic smoke mode
    p.add_argument(
        "--synthetic-smoke",
        action="store_true",
        default=False,
        help="Evaluate on synthetic multi-coil phantom data without external MRI files.",
    )
    p.add_argument("--smoke-image-size", type=int, default=64, help="Spatial size H=W for --synthetic-smoke (default: 64).")
    p.add_argument("--smoke-coils", type=int, default=4, help="Coil count Nc for --synthetic-smoke (default: 4).")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    stages = parse_int_list(args.stages)
    device = resolve_device(args.device)
    t0 = time.time()

    model, ckpt_meta, ckpt_file, loaded_ema = load_oploop_checkpoint(
        args.checkpoint,
        device=device,
        use_ema=bool(args.use_ema),
    )
    dataset_name = args.dataset or str(ckpt_meta.get("dataset", "fastmri"))
    if dataset_name not in ("fastmri", "ocmr", "m4raw"):
        dataset_name = "fastmri"

    split = args.split or ("val" if dataset_name == "fastmri" else "test")
    mask_axis = args.mask_axis or ("h" if dataset_name == "fastmri" else "w")
    param_breakdown = model.parameter_breakdown()

    print("=" * 80, flush=True)
    print(
        f"OpLoop-MR FP32 Evaluation | ckpt={ckpt_file} (ema={loaded_ema}) | "
        f"dataset={dataset_name} split={split} | device={device}",
        flush=True,
    )
    print(
        f"  Params: total={param_breakdown['total']:,} | stages={stages} | "
        f"accel={args.accel} acs_frac={args.acs_frac} acs_lines={args.acs_lines}",
        flush=True,
    )
    print("=" * 80, flush=True)

    payload: Dict[str, Any] = {
        "checkpoint": str(ckpt_file),
        "loaded_ema": bool(loaded_ema),
        "checkpoint_meta": ckpt_meta,
        "model_config": model.get_config(),
        "parameter_breakdown": param_breakdown,
        "dataset": dataset_name,
        "split": split,
        "synthetic_smoke": bool(args.synthetic_smoke),
        "accel": int(args.accel),
        "acs_frac": args.acs_frac,
        "acs_lines": args.acs_lines,
        "mask_axis": mask_axis,
        "stages": stages,
    }

    any_special_mode = bool(args.probe_csm_rphys or args.probe_psf_swap or args.acs_sweep)

    # 1. Standard / zero-shot evaluation & depth scaling sweep
    if not any_special_mode:
        if dataset_name == "m4raw":
            m4raw_masks = resolve_m4raw_mask_list(args.m4raw_masks, args.synthetic_smoke)
            ds = build_eval_dataset(
                dataset_name="m4raw",
                data_root=args.data_root,
                split=split,
                accel=args.accel,
                acs_frac=args.acs_frac,
                acs_lines=args.acs_lines,
                mask_axis=mask_axis,
                max_volumes=args.max_volumes,
                return_full_kspace=False,
                synthetic_smoke=args.synthetic_smoke,
                smoke_image_size=args.smoke_image_size,
                smoke_coils=args.smoke_coils,
                seed=args.seed,
                m4raw_mask=m4raw_masks[0],
            )
            if not args.skip_zero_filled:
                zf_by_mask: Dict[str, Any] = {}
                for m_name in m4raw_masks:
                    zf_by_mask[m_name] = evaluate_m4raw_single_mask(
                        None, ds, m_name, stages[0], args.batch_size, device, max_subjects=args.max_volumes
                    )
                payload["zero_filled"] = {
                    "by_mask": zf_by_mask,
                    **summarize_m4raw_macros(zf_by_mask),
                }

            stages_out: Dict[str, Any] = {}
            for t_depth in stages:
                per_mask: Dict[str, Any] = {}
                for m_name in m4raw_masks:
                    res_m = evaluate_m4raw_single_mask(
                        model,
                        ds,
                        m_name,
                        t_depth,
                        args.batch_size,
                        device,
                        max_subjects=args.max_volumes,
                        save_per_subject=args.save_per_volume,
                    )
                    per_mask[m_name] = res_m
                    s_m = res_m["summary"]
                    print(
                        f"  [T={t_depth:2d} | {m_name:8s}] ROI {s_m['psnr_roi_mean']:.2f}±{s_m['psnr_roi_std']:.2f} dB / "
                        f"{s_m['ssim_roi_mean']:.4f} | Full {s_m['psnr_full_mean']:.2f} dB / {s_m['ssim_full_mean']:.4f}",
                        flush=True,
                    )
                macros = summarize_m4raw_macros(per_mask)
                stages_out[f"T={t_depth}"] = {"by_mask": per_mask, **macros}
                for g_name, g_val in macros.items():
                    print(
                        f"  [T={t_depth:2d} | {g_name}] ({g_val['num_masks']} masks) "
                        f"ROI {g_val['psnr_roi_mean']:.2f} dB / {g_val['ssim_roi_mean']:.4f} | "
                        f"Full {g_val['psnr_full_mean']:.2f} dB / {g_val['ssim_full_mean']:.4f}",
                        flush=True,
                    )
            payload["results_by_stage"] = stages_out
        else:
            ds = build_eval_dataset(
                dataset_name=dataset_name,
                data_root=args.data_root,
                split=split,
                accel=args.accel,
                acs_frac=args.acs_frac,
                acs_lines=args.acs_lines,
                mask_axis=mask_axis,
                max_volumes=args.max_volumes,
                return_full_kspace=False,
                synthetic_smoke=args.synthetic_smoke,
                smoke_image_size=args.smoke_image_size,
                smoke_coils=args.smoke_coils,
                seed=args.seed,
            )
            if not args.skip_zero_filled:
                zf_out = evaluate_volumetric_dataset(
                    None, ds, stages[0], args.batch_size, device, save_per_volume=False
                )
                payload["zero_filled"] = zf_out["summary"]
                zf_s = zf_out["summary"]
                print(
                    f"  [Zero-Filled] Vol PSNR={zf_s['psnr_vol']:.2f}±{zf_s['psnr_vol_std']:.2f} dB, "
                    f"SSIM={zf_s['ssim_vol']:.4f}, NMSE={zf_s['nmse_vol']:.4f}",
                    flush=True,
                )

            stages_out = {}
            for t_depth in stages:
                res_t = evaluate_volumetric_dataset(
                    model,
                    ds,
                    t_depth,
                    args.batch_size,
                    device,
                    save_per_volume=args.save_per_volume,
                )
                stages_out[f"T={t_depth}"] = res_t
                st = res_t["summary"]
                print(
                    f"  [T={t_depth:2d}] Vol PSNR={st['psnr_vol']:.2f}±{st['psnr_vol_std']:.2f} dB, "
                    f"SSIM={st['ssim_vol']:.4f}±{st['ssim_vol_std']:.4f}, NMSE={st['nmse_vol']:.4f} | "
                    f"Slice PSNR={st['psnr_slice']:.2f} dB",
                    flush=True,
                )
            payload["results_by_stage"] = stages_out

    # 2. Optional ACS-width sweep (Fig. 3(c))
    if args.acs_sweep:
        acs_list = parse_int_list(args.acs_sweep)
        acs_out: Dict[str, Any] = {}
        for n_acs in acs_list:
            ds_acs = build_eval_dataset(
                dataset_name=dataset_name,
                data_root=args.data_root,
                split=split,
                accel=args.accel,
                acs_frac=None,
                acs_lines=n_acs,
                mask_axis=mask_axis,
                max_volumes=args.max_volumes,
                return_full_kspace=False,
                synthetic_smoke=args.synthetic_smoke,
                smoke_image_size=args.smoke_image_size,
                smoke_coils=args.smoke_coils,
                seed=args.seed,
            )
            t_depth = stages[0]
            res_acs = evaluate_volumetric_dataset(
                model,
                ds_acs,
                t_depth,
                args.batch_size,
                device,
                save_per_volume=args.save_per_volume,
            )
            acs_out[str(n_acs)] = {"acs_lines": n_acs, "T": t_depth, **res_acs}
            st = res_acs["summary"]
            print(
                f"  [ACS={n_acs:2d} lines | T={t_depth}] Vol PSNR={st['psnr_vol']:.2f} dB, "
                f"SSIM={st['ssim_vol']:.4f}, NMSE={st['nmse_vol']:.4f}",
                flush=True,
            )
        payload["acs_sweep"] = acs_out

    # 3. Mechanism Probe A: per-stage CSM rel-L2, r_phys, and Scheduler controls
    if args.probe_csm_rphys:
        probe_out: Dict[str, Any] = {}
        if dataset_name == "m4raw":
            m4raw_masks = resolve_m4raw_mask_list(args.m4raw_masks, args.synthetic_smoke)
            ds_probe = build_eval_dataset(
                dataset_name="m4raw",
                data_root=args.data_root,
                split=split,
                accel=args.accel,
                acs_frac=args.acs_frac,
                acs_lines=args.acs_lines,
                mask_axis=mask_axis,
                max_volumes=args.max_volumes,
                return_full_kspace=True,
                synthetic_smoke=args.synthetic_smoke,
                smoke_image_size=args.smoke_image_size,
                smoke_coils=args.smoke_coils,
                seed=args.seed,
                m4raw_mask=m4raw_masks[0],
            )
            for t_depth in stages:
                per_mask_probe: Dict[str, Any] = {}
                for m_name in m4raw_masks:
                    p_res = run_csm_rphys_probe(
                        model,
                        ds_probe,
                        dataset_name="m4raw",
                        num_stages=t_depth,
                        device=device,
                        hann_width=int(args.csm_ref_hann_width),
                        max_slices_per_vol=int(args.probe_max_slices_per_vol),
                        max_subjects=args.max_volumes,
                        m4raw_mask=m_name,
                    )
                    per_mask_probe[m_name] = p_res
                    print(
                        f"  [PROBE T={t_depth:2d} | {m_name:8s}] CSM relL2 {p_res['csm_rel_l2_mean'][0]:.4f}->{p_res['csm_rel_l2_mean'][-1]:.4f} | "
                        f"r_phys {p_res['r_phys_mean'][0]:.4f}->{p_res['r_phys_mean'][-1]:.4f} | "
                        f"delta_rho {p_res['delta_rho_mean'][0]:+.4f}->{p_res['delta_rho_mean'][-1]:+.4f}",
                        flush=True,
                    )
                probe_out[f"T={t_depth}"] = per_mask_probe
        else:
            ds_probe = build_eval_dataset(
                dataset_name=dataset_name,
                data_root=args.data_root,
                split=split,
                accel=args.accel,
                acs_frac=args.acs_frac,
                acs_lines=args.acs_lines,
                mask_axis=mask_axis,
                max_volumes=args.max_volumes,
                return_full_kspace=True,
                synthetic_smoke=args.synthetic_smoke,
                smoke_image_size=args.smoke_image_size,
                smoke_coils=args.smoke_coils,
                seed=args.seed,
            )
            for t_depth in stages:
                p_res = run_csm_rphys_probe(
                    model,
                    ds_probe,
                    dataset_name=dataset_name,
                    num_stages=t_depth,
                    device=device,
                    hann_width=int(args.csm_ref_hann_width),
                    max_slices_per_vol=int(args.probe_max_slices_per_vol),
                )
                probe_out[f"T={t_depth}"] = p_res
                print(
                    f"  [PROBE T={t_depth:2d}] CSM relL2 {p_res['csm_rel_l2_mean'][0]:.4f}->{p_res['csm_rel_l2_mean'][-1]:.4f} "
                    f"(cos {p_res['csm_cos_mean'][0]:.4f}->{p_res['csm_cos_mean'][-1]:.4f}) | "
                    f"r_phys {p_res['r_phys_mean'][0]:.4f}->{p_res['r_phys_mean'][-1]:.4f} | "
                    f"delta_rho {p_res['delta_rho_mean'][0]:+.4f}->{p_res['delta_rho_mean'][-1]:+.4f}",
                    flush=True,
                )
        payload["probe_csm_rphys"] = probe_out

    # 4. Mechanism Probe B: interventional PSF-swap probe (Fig. 3(d))
    if args.probe_psf_swap is not None:
        t_depth = stages[0]
        if dataset_name == "m4raw":
            m4raw_masks = resolve_m4raw_mask_list(args.m4raw_masks, args.synthetic_smoke)
            ds_swap = build_eval_dataset(
                dataset_name="m4raw",
                data_root=args.data_root,
                split=split,
                accel=args.accel,
                acs_frac=args.acs_frac,
                acs_lines=args.acs_lines,
                mask_axis=mask_axis,
                max_volumes=args.max_volumes,
                return_full_kspace=False,
                synthetic_smoke=args.synthetic_smoke,
                smoke_image_size=args.smoke_image_size,
                smoke_coils=args.smoke_coils,
                seed=args.seed,
                m4raw_mask=m4raw_masks[0],
            )
            sample0 = ds_swap[0]
            h, w = int(sample0["mask"].shape[-2]), int(sample0["mask"].shape[-1])
            swap_mask_t, swap_meta = resolve_swap_mask(args.probe_psf_swap, h, w, axis=mask_axis)

            swap_by_mask: Dict[str, Any] = {}
            for m_name in m4raw_masks:
                base_res = evaluate_m4raw_single_mask(
                    model,
                    ds_swap,
                    m_name,
                    t_depth,
                    args.batch_size,
                    device,
                    max_subjects=args.max_volumes,
                    save_per_subject=args.save_per_volume,
                    scheduler_mask=None,
                    collect_delta_rho=True,
                )
                swapped_res = evaluate_m4raw_single_mask(
                    model,
                    ds_swap,
                    m_name,
                    t_depth,
                    args.batch_size,
                    device,
                    max_subjects=args.max_volumes,
                    save_per_subject=args.save_per_volume,
                    scheduler_mask=swap_mask_t,
                    collect_delta_rho=True,
                )
                b_sum = base_res["summary"]
                s_sum = swapped_res["summary"]
                drop_roi_psnr = float(s_sum["psnr_roi_mean"] - b_sum["psnr_roi_mean"])
                drop_roi_ssim = float(s_sum["ssim_roi_mean"] - b_sum["ssim_roi_mean"])
                drop_full_psnr = float(s_sum["psnr_full_mean"] - b_sum["psnr_full_mean"])
                swap_by_mask[m_name] = {
                    "true_mask": m_name,
                    "swap_mask": args.probe_psf_swap,
                    "baseline": base_res,
                    "swapped": swapped_res,
                    "delta_psnr_roi": round(drop_roi_psnr, 4),
                    "delta_ssim_roi": round(drop_roi_ssim, 5),
                    "delta_psnr_full": round(drop_full_psnr, 4),
                }
                print(
                    f"  [PSF-SWAP T={t_depth:2d} | true={m_name} -> sched={args.probe_psf_swap}] "
                    f"ROI PSNR {b_sum['psnr_roi_mean']:.2f} -> {s_sum['psnr_roi_mean']:.2f} dB "
                    f"(delta={drop_roi_psnr:+.2f} dB) | Full delta={drop_full_psnr:+.2f} dB",
                    flush=True,
                )
            payload["probe_psf_swap"] = {
                "T": t_depth,
                "swap_mask": args.probe_psf_swap,
                "swap_mask_meta": swap_meta,
                "by_mask": swap_by_mask,
            }
        else:
            ds_swap = build_eval_dataset(
                dataset_name=dataset_name,
                data_root=args.data_root,
                split=split,
                accel=args.accel,
                acs_frac=args.acs_frac,
                acs_lines=args.acs_lines,
                mask_axis=mask_axis,
                max_volumes=args.max_volumes,
                return_full_kspace=False,
                synthetic_smoke=args.synthetic_smoke,
                smoke_image_size=args.smoke_image_size,
                smoke_coils=args.smoke_coils,
                seed=args.seed,
            )
            k0, _, _ = ds_swap.load_volume(0)
            h, w = int(k0.shape[-2]), int(k0.shape[-1])
            swap_mask_t, swap_meta = resolve_swap_mask(args.probe_psf_swap, h, w, axis=mask_axis)

            base_res = evaluate_volumetric_dataset(
                model,
                ds_swap,
                t_depth,
                args.batch_size,
                device,
                save_per_volume=args.save_per_volume,
                scheduler_mask=None,
                collect_delta_rho=True,
            )
            swapped_res = evaluate_volumetric_dataset(
                model,
                ds_swap,
                t_depth,
                args.batch_size,
                device,
                save_per_volume=args.save_per_volume,
                scheduler_mask=swap_mask_t,
                collect_delta_rho=True,
            )
            b_sum = base_res["summary"]
            s_sum = swapped_res["summary"]
            drop_psnr = float(s_sum["psnr_vol"] - b_sum["psnr_vol"])
            drop_ssim = float(s_sum["ssim_vol"] - b_sum["ssim_vol"])
            payload["probe_psf_swap"] = {
                "T": t_depth,
                "swap_mask": args.probe_psf_swap,
                "swap_mask_meta": swap_meta,
                "baseline": base_res,
                "swapped": swapped_res,
                "delta_psnr_vol": round(drop_psnr, 4),
                "delta_ssim_vol": round(drop_ssim, 5),
            }
            print(
                f"  [PSF-SWAP T={t_depth:2d} | sched={args.probe_psf_swap}] "
                f"Vol PSNR {b_sum['psnr_vol']:.2f} -> {s_sum['psnr_vol']:.2f} dB "
                f"(delta={drop_psnr:+.2f} dB) | SSIM delta={drop_ssim:+.4f}",
                flush=True,
            )

    payload["elapsed_sec"] = round(time.time() - t0, 2)
    if args.output_json is not None:
        atomic_write_json(payload, Path(args.output_json))
        print(f"[DONE] Saved FP32 evaluation results -> {args.output_json} ({payload['elapsed_sec']:.1f}s)", flush=True)
    else:
        print(f"[DONE] FP32 evaluation completed in {payload['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
