#!/usr/bin/env python3
"""Prepare M4Raw 0.3 T 4-coil multi-repetition brain scans into a registered L2-RSS cache.

Follows the M4Raw benchmark protocol in Section IV-A:
  - Input k-space: lowest-numbered acquisition repetition (rep 1) in each
    ``(subject, T1/T2)`` group (split strictly by subject across train/val/test).
  - Target reference: centered-IFFT L2-RSS magnitude of each remaining
    repetition ``[2..R]``, subpixel-registered onto rep 1's L2-RSS image and
    averaged to suppress single-repetition thermal noise.
  - Foreground brain ROI mask: hybrid Otsu + border-noise threshold followed by
    morphological closing, small-component removal, and hole filling.

Automatically discovers raw M4Raw layouts:
  1) ``<data_root>/multicoil_{train,val,test}/*.h5``
  2) ``<data_root>/{train,val,test}/multicoil_{train,val,test}/*.h5``
  3) ``<data_root>/{train,val,test}/*.h5``
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage

try:
    import h5py
except ImportError:
    h5py = None  # type: ignore[assignment]

try:
    from skimage.filters import threshold_otsu as _sk_threshold_otsu
except ImportError:
    _sk_threshold_otsu = None

try:
    from skimage.registration import phase_cross_correlation as _sk_pcc
except ImportError:
    _sk_pcc = None

_GROUP_RE = re.compile(r"^(?P<subject>[^_]+)_(?P<contrast>T[12])(?P<rep>\d+)$")


def _threshold_otsu(image: np.ndarray, nbins: int = 256) -> float:
    """Compute Otsu threshold (uses scikit-image if available, else exact NumPy)."""
    if _sk_threshold_otsu is not None:
        return float(_sk_threshold_otsu(image, nbins=nbins))
    flat = np.asarray(image, dtype=np.float64).ravel()
    lo, hi = float(flat.min()), float(flat.max())
    if hi - lo <= 1e-12:
        return lo
    hist, bin_edges = np.histogram(flat, bins=nbins, range=(lo, hi))
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    hist_f = hist.astype(np.float64)
    w1 = np.cumsum(hist_f)
    w2 = np.cumsum(hist_f[::-1])[::-1]
    mean1 = np.cumsum(hist_f * bin_centers) / np.maximum(w1, 1e-12)
    mean2 = (np.cumsum((hist_f * bin_centers)[::-1]) / np.maximum(w2[::-1], 1e-12))[::-1]
    var_between = w1[:-1] * w2[1:] * (mean1[:-1] - mean2[1:]) ** 2
    idx = int(np.argmax(var_between))
    return float(bin_centers[idx])


def _phase_cross_correlation(
    reference: np.ndarray,
    moving: np.ndarray,
    upsample_factor: int = 20,
) -> np.ndarray:
    """Estimate 2D subpixel shift aligning ``moving`` onto ``reference`` (unnormalized)."""
    if _sk_pcc is not None:
        shift, _, _ = _sk_pcc(
            reference,
            moving,
            upsample_factor=int(upsample_factor),
            normalization=None,
        )
        return np.asarray(shift, dtype=np.float64)

    ref = np.asarray(reference, dtype=np.float64)
    mov = np.asarray(moving, dtype=np.float64)
    h, w = ref.shape
    cross_power = np.fft.fft2(ref) * np.conj(np.fft.fft2(mov))
    cc = np.fft.ifft2(cross_power)
    r0, c0 = np.unravel_index(int(np.argmax(np.abs(cc))), cc.shape)
    sr = float(r0 - h if r0 > h // 2 else r0)
    sc = float(c0 - w if c0 > w // 2 else c0)

    us = int(upsample_factor)
    if us > 1:
        region = int(np.ceil(us * 1.5))
        half = region // 2
        r_vals = sr + (np.arange(region, dtype=np.float64) - half) / float(us)
        c_vals = sc + (np.arange(region, dtype=np.float64) - half) / float(us)
        fr = np.fft.fftfreq(h) * float(h)
        fc = np.fft.fftfreq(w) * float(w)
        ker_r = np.exp((2j * np.pi / float(h)) * np.outer(r_vals, fr))
        ker_c = np.exp((2j * np.pi / float(w)) * np.outer(fc, c_vals))
        cc_up = ker_r @ cross_power @ ker_c
        ur, uc = np.unravel_index(int(np.argmax(np.abs(cc_up))), cc_up.shape)
        sr = float(r_vals[ur])
        sc = float(c_vals[uc])
    return np.array([sr, sc], dtype=np.float64)


def resolve_split_dir(data_root: Path, split: str) -> Path:
    """Locate the raw ``.h5`` directory for a given M4Raw split."""
    candidates = [
        data_root / f"multicoil_{split}",
        data_root / split / f"multicoil_{split}",
        data_root / split,
    ]
    for cand in candidates:
        if cand.is_dir() and any(cand.glob("*.h5")):
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(f"No .h5 files found for split={split!r}; searched: {searched}")


def discover_t1_t2_groups(
    split_dir: Path,
    max_groups: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Group M4Raw T1/T2 repetition files by ``(subject, contrast)`` in sorted order."""
    grouped: Dict[Tuple[str, str], List[Tuple[int, Path]]] = {}
    for h5_path in sorted(split_dir.glob("*.h5")):
        match = _GROUP_RE.match(h5_path.stem)
        if match is None:
            continue
        key = (match.group("subject"), match.group("contrast"))
        grouped.setdefault(key, []).append((int(match.group("rep")), h5_path))

    groups: List[Dict[str, Any]] = []
    for (subject, contrast), entries in sorted(grouped.items()):
        entries.sort(key=lambda item: (item[0], item[1].name))
        if len(entries) < 2:
            raise RuntimeError(
                f"Group {(subject, contrast)} in {split_dir} has < 2 repetitions: {entries}"
            )
        groups.append(
            {
                "subject": subject,
                "contrast": contrast,
                "reps": [int(rep) for rep, _ in entries],
                "paths": [path for _, path in entries],
            }
        )
    if max_groups is not None and max_groups > 0:
        groups = groups[: int(max_groups)]
    return groups


def compute_l2_rss_from_kspace(kspace: np.ndarray) -> np.ndarray:
    """Compute centered orthonormal IFFT L2-RSS magnitude from multi-coil k-space."""
    k = np.asarray(kspace, dtype=np.complex64)
    img = np.fft.fftshift(
        np.fft.ifft2(np.fft.ifftshift(k, axes=(-2, -1)), axes=(-2, -1), norm="ortho"),
        axes=(-2, -1),
    )
    mag_sq = img.real.astype(np.float64) ** 2 + img.imag.astype(np.float64) ** 2
    return np.sqrt(np.sum(mag_sq, axis=-3)).astype(np.float32)


def register_target_repetitions(
    ref_rss: np.ndarray,
    rep_rss_list: List[np.ndarray],
    upsample_factor: int = 20,
) -> Tuple[np.ndarray, float, float, float]:
    """Subpixel-register target repetition magnitudes onto ``ref_rss`` and average them."""
    aligned_list: List[np.ndarray] = []
    shifts: List[float] = []
    raw_avg = np.mean(rep_rss_list, axis=0, dtype=np.float32)
    for mov in rep_rss_list:
        shift = _phase_cross_correlation(ref_rss, mov, upsample_factor=upsample_factor)
        shifts.append(float(np.hypot(float(shift[0]), float(shift[1]))))
        warped = ndimage.shift(
            mov.astype(np.float32, copy=False), shift=shift, order=3, mode="nearest"
        )
        aligned_list.append(np.clip(warped, 0.0, None).astype(np.float32))
    reg_avg = np.mean(aligned_list, axis=0, dtype=np.float32)
    denom = float(np.mean(ref_rss.astype(np.float64) ** 2)) + 1e-12
    raw_rel_mse = float(np.mean((raw_avg.astype(np.float64) - ref_rss.astype(np.float64)) ** 2)) / denom
    reg_rel_mse = float(np.mean((reg_avg.astype(np.float64) - ref_rss.astype(np.float64)) ** 2)) / denom
    return reg_avg, float(np.mean(shifts)), raw_rel_mse, reg_rel_mse


def build_brain_mask(target_slice: np.ndarray, min_component_pixels: int = 128) -> np.ndarray:
    """Build foreground brain/head ROI mask excluding dark noise background."""
    img = np.asarray(target_slice, dtype=np.float32)
    if img.ndim != 2:
        raise ValueError(f"Expected 2D slice for brain mask generation, got shape {img.shape}")
    if float(img.max() - img.min()) <= 1e-12:
        return np.ones_like(img, dtype=bool)

    b = max(4, min(8, min(img.shape) // 8))
    border = np.concatenate(
        [img[:b, :].ravel(), img[-b:, :].ravel(), img[:, :b].ravel(), img[:, -b:].ravel()]
    )
    mu = float(border.mean())
    sd = float(border.std())
    th_otsu = _threshold_otsu(img)
    th = max(0.45 * th_otsu, mu + 3.5 * sd)

    mask = ndimage.binary_closing(img > th, structure=np.ones((5, 5), dtype=bool))
    lbl, n_comp = ndimage.label(mask)
    if n_comp > 0:
        counts = np.bincount(lbl.ravel())
        counts[0] = 0
        keep = counts >= int(min_component_pixels)
        if not bool(keep.any()):
            keep[int(np.argmax(counts))] = True
        mask = keep[lbl]
    mask = ndimage.binary_fill_holes(mask)
    if int(mask.sum()) < 64:
        mask = ndimage.binary_fill_holes(img > max(0.25 * float(img.max()), mu + 2.0 * sd))
        if int(mask.sum()) < 64:
            mask = np.ones_like(img, dtype=bool)
    return mask.astype(bool, copy=False)


def process_group(
    task: Tuple[int, Dict[str, Any], int, int],
) -> Tuple[int, str, str, List[int], np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Process one ``(subject, contrast)`` repetition group into k-space, target, and masks."""
    if h5py is None:
        raise RuntimeError("h5py is required to read raw M4Raw .h5 files.")
    start_idx, group, upsample_factor, expected_slices = task
    paths: List[Path] = group["paths"]
    with h5py.File(paths[0], "r") as f0:
        kspace_in = np.asarray(f0["kspace"][:], dtype=np.complex64)
    if kspace_in.ndim != 4 or kspace_in.shape[1] != 4:
        raise ValueError(f"Unexpected kspace shape {kspace_in.shape} in {paths[0]}")
    n_slices, _n_coils, h, w = kspace_in.shape
    if expected_slices > 0 and n_slices != expected_slices:
        raise ValueError(f"Expected {expected_slices} slices in {paths[0]}, got {n_slices}")

    ref_rss_vol = compute_l2_rss_from_kspace(kspace_in)
    rep_rss_vols: List[np.ndarray] = []
    for rep_path in paths[1:]:
        with h5py.File(rep_path, "r") as fr:
            k_rep = np.asarray(fr["kspace"][:], dtype=np.complex64)
        if k_rep.shape != kspace_in.shape:
            raise ValueError(f"Shape mismatch {k_rep.shape} vs {kspace_in.shape} in {rep_path}")
        rep_rss_vols.append(compute_l2_rss_from_kspace(k_rep))

    targets = np.empty((n_slices, h, w), dtype=np.float32)
    brains = np.empty((n_slices, h, w), dtype=np.bool_)
    shifts: List[float] = []
    raw_mses: List[float] = []
    reg_mses: List[float] = []
    fracs: List[float] = []

    for s in range(n_slices):
        reg_avg, mean_shift, raw_mse, reg_mse = register_target_repetitions(
            ref_rss_vol[s],
            [vol[s] for vol in rep_rss_vols],
            upsample_factor=upsample_factor,
        )
        mask = build_brain_mask(reg_avg)
        targets[s] = reg_avg
        brains[s] = mask
        shifts.append(mean_shift)
        raw_mses.append(raw_mse)
        reg_mses.append(reg_mse)
        fracs.append(float(mask.mean()))

    stats = {
        "mean_shift_px": float(np.mean(shifts)),
        "raw_rel_mse": float(np.mean(raw_mses)),
        "reg_rel_mse": float(np.mean(reg_mses)),
        "mean_brain_frac": float(np.mean(fracs)),
    }
    return (
        start_idx,
        str(group["subject"]),
        str(group["contrast"]),
        list(group["reps"]),
        kspace_in,
        targets,
        brains,
        stats,
    )


def build_split_cache(
    split: str,
    data_root: Path,
    out_root: Path,
    upsample_factor: int = 20,
    workers: int = 1,
    max_groups: Optional[int] = None,
    overwrite: bool = False,
) -> Path:
    """Build ``<split>_{kspace,target,brain}.dat`` and ``<split>_manifest.json``."""
    if h5py is None:
        raise RuntimeError("h5py is required to build M4Raw caches.")
    manifest_path = out_root / f"{split}_manifest.json"
    if manifest_path.exists() and not overwrite:
        print(
            f"[{split}] skipping existing manifest at {manifest_path} (use --overwrite to rebuild)",
            flush=True,
        )
        return manifest_path

    split_dir = resolve_split_dir(data_root, split)
    groups = discover_t1_t2_groups(split_dir, max_groups=max_groups)
    if not groups:
        raise RuntimeError(f"No T1/T2 repetition groups found in {split_dir}")

    with h5py.File(groups[0]["paths"][0], "r") as f0:
        slices_per_group, n_coils, h, w = f0["kspace"].shape
    total_slices = len(groups) * int(slices_per_group)

    kspace_name = f"{split}_kspace.dat"
    target_name = f"{split}_target.dat"
    brain_name = f"{split}_brain.dat"
    out_root.mkdir(parents=True, exist_ok=True)
    k_mm = np.memmap(out_root / kspace_name, dtype=np.complex64, mode="w+", shape=(total_slices, n_coils, h, w))
    t_mm = np.memmap(out_root / target_name, dtype=np.float32, mode="w+", shape=(total_slices, h, w))
    b_mm = np.memmap(out_root / brain_name, dtype=np.bool_, mode="w+", shape=(total_slices, h, w))

    tasks = [
        (idx * int(slices_per_group), group, int(upsample_factor), int(slices_per_group))
        for idx, group in enumerate(groups)
    ]
    items: List[Dict[str, Any]] = [{} for _ in range(total_slices)]
    shift_vals: List[float] = []
    raw_mse_vals: List[float] = []
    reg_mse_vals: List[float] = []
    brain_frac_vals: List[float] = []
    t0 = time.time()

    def _record_result(res: Tuple[Any, ...]) -> None:
        start_idx, subject, contrast, reps, k_in, tgt, brn, st = res
        end_idx = start_idx + k_in.shape[0]
        k_mm[start_idx:end_idx] = k_in
        t_mm[start_idx:end_idx] = tgt
        b_mm[start_idx:end_idx] = brn
        for s in range(k_in.shape[0]):
            items[start_idx + s] = {
                "subject": subject,
                "contrast": contrast,
                "slice": s,
                "index": start_idx + s,
                "input_rep": int(reps[0]),
                "target_reps": [int(r) for r in reps[1:]],
            }
        shift_vals.append(st["mean_shift_px"])
        raw_mse_vals.append(st["raw_rel_mse"])
        reg_mse_vals.append(st["reg_rel_mse"])
        brain_frac_vals.append(st["mean_brain_frac"])

    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for done_idx, res in enumerate(pool.map(process_group, tasks, chunksize=1), start=1):
                _record_result(res)
                if done_idx % 50 == 0 or done_idx == len(tasks):
                    print(
                        f"[{split}] processed {done_idx}/{len(tasks)} groups ({time.time() - t0:.1f}s)",
                        flush=True,
                    )
    else:
        for done_idx, task in enumerate(tasks, start=1):
            _record_result(process_group(task))
            if done_idx % 50 == 0 or done_idx == len(tasks):
                print(
                    f"[{split}] processed {done_idx}/{len(tasks)} groups ({time.time() - t0:.1f}s)",
                    flush=True,
                )

    k_mm.flush()
    t_mm.flush()
    b_mm.flush()

    subjects = sorted({str(g["subject"]) for g in groups})
    manifest = {
        "split": split,
        "n_slices": total_slices,
        "n_subjects": len(subjects),
        "n_groups": len(groups),
        "slices_per_group": int(slices_per_group),
        "subjects": subjects,
        "coil_norm": "l2",
        "target_formula": "sqrt(sum_c |ifft2c(k_c)|^2), registered across target reps onto rep 1",
        "brain_mask_method": "otsu_border_noise_closing_fill_holes",
        "registration": {
            "method": "phase_cross_correlation",
            "upsample_factor": int(upsample_factor),
            "normalization": None,
            "order": 3,
        },
        "stats": {
            "mean_shift_px": round(float(np.mean(shift_vals)), 4),
            "unaligned_rel_mse_vs_rep1": round(float(np.mean(raw_mse_vals)), 5),
            "registered_rel_mse_vs_rep1": round(float(np.mean(reg_mse_vals)), 5),
            "mean_brain_fraction": round(float(np.mean(brain_frac_vals)), 4),
        },
        "kspace": kspace_name,
        "target": target_name,
        "brain": brain_name,
        "items": items,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[{split}] wrote {total_slices} slices ({len(subjects)} subjects, {len(groups)} groups) "
        f"shift={manifest['stats']['mean_shift_px']:.2f}px "
        f"rel_mse {manifest['stats']['unaligned_rel_mse_vs_rep1']:.5f}->"
        f"{manifest['stats']['registered_rel_mse_vs_rep1']:.5f} "
        f"brain_frac={manifest['stats']['mean_brain_fraction']:.3f} in {time.time() - t0:.1f}s",
        flush=True,
    )
    return manifest_path


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build registered L2-RSS M4Raw memmap caches for OpLoop-MR."
    )
    parser.add_argument(
        "--data-root",
        "--data_root",
        dest="data_root",
        required=True,
        help="Raw M4Raw root directory containing multicoil_{train,val,test}/*.h5.",
    )
    parser.add_argument(
        "--out-root",
        "--out_root",
        dest="out_root",
        default=None,
        help="Output cache directory (defaults to <data-root>/prepared_cache).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        choices=["train", "val", "test"],
    )
    parser.add_argument(
        "--upsample-factor",
        "--upsample_factor",
        dest="upsample_factor",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, max(1, os.cpu_count() or 1)),
    )
    parser.add_argument(
        "--max-groups",
        "--max_groups",
        dest="max_groups",
        type=int,
        default=None,
        help="Optional cap on (subject, contrast) groups per split for smoke testing.",
    )
    parser.add_argument("--overwrite", action="store_true", default=False)
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_argparser().parse_args(argv)
    data_root = Path(args.data_root).resolve()
    out_root = Path(args.out_root).resolve() if args.out_root else (data_root / "prepared_cache")
    for split in args.splits:
        build_split_cache(
            split=split,
            data_root=data_root,
            out_root=out_root,
            upsample_factor=args.upsample_factor,
            workers=args.workers,
            max_groups=args.max_groups,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
