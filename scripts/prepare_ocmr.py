#!/usr/bin/env python3
"""Prepare raw OCMR ISMRMRD HDF5 scans into standardized 2D+t multi-coil clips.

Reads raw ``dataset/data`` and ``dataset/xml`` ISMRMRD acquisitions from OCMR
(``fs_*.h5``), filters out noise calibration scans (``ACQ_IS_NOISE_MEASUREMENT``),
centers asymmetric readouts (``center_sample -> enc_x // 2``) and partial-Fourier
phase encoding (``k1_center -> enc_y // 2``), averages repeated acquisitions,
removes readout/PE oversampling to ``reconSpace.matrixSize``, and writes per-
``(set, slice)`` complex64 k-space clips shaped ``(T_phase, Nc, H, W)`` alongside
L2-RSS magnitude references ``reconstruction_rss``.

High-field scans (1.5 T and 3 T) are deterministically stratified by base scan ID
into ``train``, ``val``, and ``test`` (preventing multi-slice leakage across
splits), while 0.55 T scans are separated into ``lowfield_0_55T/`` for external
out-of-distribution evaluation (Section IV-A).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

import numpy as np

try:
    import h5py
except ImportError:
    h5py = None  # type: ignore[assignment]

ISMRMRD_NS = {"m": "http://www.ismrm.org/ISMRMRD"}
ACQ_IS_NOISE_MEASUREMENT = 1 << 18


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


def center_crop_2d_np(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Center-crop (or symmetrically zero-pad) ``(..., H, W)`` to ``(target_h, target_w)``."""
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


def parse_ismrmrd_xml_geometry(xml_raw: Any) -> Dict[str, Any]:
    """Parse encoded/recon matrix sizes, PE center, and trajectory from ISMRMRD XML."""
    if isinstance(xml_raw, bytes):
        xml_str = xml_raw.decode("utf-8", errors="ignore")
    elif not isinstance(xml_raw, str):
        xml_str = str(xml_raw)
    else:
        xml_str = xml_raw

    root = ET.fromstring(xml_str)
    enc = root.find(".//m:encodedSpace/m:matrixSize", ISMRMRD_NS)
    rec = root.find(".//m:reconSpace/m:matrixSize", ISMRMRD_NS)
    if enc is None or rec is None:
        raise ValueError("Missing encodedSpace or reconSpace matrixSize in ISMRMRD XML")

    enc_x_el = enc.find("m:x", ISMRMRD_NS)
    enc_y_el = enc.find("m:y", ISMRMRD_NS)
    rec_x_el = rec.find("m:x", ISMRMRD_NS)
    rec_y_el = rec.find("m:y", ISMRMRD_NS)
    if None in (enc_x_el, enc_y_el, rec_x_el, rec_y_el):
        raise ValueError("Incomplete matrixSize x/y fields in ISMRMRD XML")
    assert enc_x_el is not None and enc_y_el is not None and rec_x_el is not None and rec_y_el is not None

    enc_x = int(enc_x_el.text or 0)
    enc_y = int(enc_y_el.text or 0)
    rec_x = int(rec_x_el.text or 0)
    rec_y = int(rec_y_el.text or 0)

    k1c_node = root.find(".//m:encodingLimits/m:kspace_encoding_step_1/m:center", ISMRMRD_NS)
    k1_center = (
        int(k1c_node.text)
        if (k1c_node is not None and k1c_node.text is not None)
        else (enc_y // 2)
    )
    traj_node = root.find(".//m:trajectory", ISMRMRD_NS)
    trajectory = (
        traj_node.text.strip().lower()
        if (traj_node is not None and traj_node.text)
        else "cartesian"
    )
    return {
        "enc_x": enc_x,
        "enc_y": enc_y,
        "rec_x": rec_x,
        "rec_y": rec_y,
        "k1_center": k1_center,
        "trajectory": trajectory,
    }


def extract_ocmr_clips_from_h5(
    h5_path: Path,
    crop_size: Optional[Tuple[int, int]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Decode one raw OCMR ISMRMRD scan into standardized ``(T_phase, Nc, H, W)`` clips."""
    if h5py is None:
        raise RuntimeError("h5py is required to decode raw OCMR .h5 files.")

    with h5py.File(h5_path, "r") as hf:
        geom = parse_ismrmrd_xml_geometry(hf["dataset/xml"][0])
        if geom["trajectory"] != "cartesian":
            raise ValueError(f"Unsupported trajectory {geom['trajectory']!r} in {h5_path.name}")
        rows = hf["dataset/data"][:]

    heads = rows["head"]
    valid_mask = (heads["flags"] & ACQ_IS_NOISE_MEASUREMENT) == 0
    valid_rows = rows[valid_mask]
    if len(valid_rows) == 0:
        raise ValueError(f"No non-noise k-space acquisitions in {h5_path.name}")

    v_heads = valid_rows["head"]
    v_idx = v_heads["idx"]
    n_sets = int(v_idx["set"].max()) + 1
    n_slices = int(v_idx["slice"].max()) + 1
    n_phases = int(v_idx["phase"].max()) + 1
    n_coils = int(v_heads["active_channels"].max())

    enc_x, enc_y = geom["enc_x"], geom["enc_y"]
    rec_x, rec_y = geom["rec_x"], geom["rec_y"]
    y_offset = (enc_y // 2) - geom["k1_center"]

    k_accum = np.zeros((n_sets, n_slices, n_phases, n_coils, enc_y, enc_x), dtype=np.complex64)
    counts = np.zeros((n_sets, n_slices, n_phases, enc_y), dtype=np.int32)

    for row in valid_rows:
        h = row["head"]
        idx = h["idx"]
        st = int(idx["set"])
        sl = int(idx["slice"])
        ph = int(idx["phase"])
        k1 = int(idx["kspace_encode_step_1"]) + y_offset
        if k1 < 0 or k1 >= enc_y:
            continue

        nsamp = int(h["number_of_samples"])
        csamp = int(h["center_sample"])
        nch = int(h["active_channels"])
        if nsamp <= 0 or nch <= 0 or row["data"].size < 2 * nch * nsamp:
            continue
        line = row["data"][: 2 * nch * nsamp].view(np.complex64).reshape(nch, nsamp)

        x_dst0 = (enc_x // 2) - csamp
        x_dst1 = x_dst0 + nsamp
        x_src0 = max(0, -x_dst0)
        x_src1 = nsamp - max(0, x_dst1 - enc_x)
        d0 = max(0, x_dst0)
        d1 = min(enc_x, x_dst1)
        if d1 <= d0:
            continue

        k_accum[st, sl, ph, :nch, k1, d0:d1] += line[:, x_src0:x_src1]
        counts[st, sl, ph, k1] += 1

    counts_f = np.maximum(counts, 1)[:, :, :, np.newaxis, :, np.newaxis].astype(np.float32)
    k_accum = k_accum / counts_f

    clips: List[Dict[str, Any]] = []
    for st in range(n_sets):
        for sl in range(n_slices):
            if int(counts[st, sl].sum()) == 0:
                continue
            # Transform to image space (T, Nc, enc_y, enc_x), crop to (rec_y, rec_x),
            # and transpose to (T, Nc, H=rec_x, W=rec_y) so phase-encoding aligns with W.
            img_yx = ifft2c_np(k_accum[st, sl])
            img_rec_yx = center_crop_2d_np(img_yx, rec_y, rec_x)
            img_hw = np.swapaxes(img_rec_yx, -2, -1)
            if crop_size is not None:
                img_hw = center_crop_2d_np(img_hw, crop_size[0], crop_size[1])
            k_hw = fft2c_np(img_hw).astype(np.complex64)
            gt_rss = np.sqrt(np.sum(np.abs(img_hw) ** 2, axis=1) + 1e-30).astype(np.float32)
            clips.append(
                {
                    "set": st,
                    "slice": sl,
                    "kspace": k_hw,
                    "reconstruction_rss": gt_rss,
                    "n_phases": int(k_hw.shape[0]),
                    "n_coils": int(k_hw.shape[1]),
                    "height": int(k_hw.shape[2]),
                    "width": int(k_hw.shape[3]),
                }
            )

    meta = {
        "source": h5_path.name,
        "geometry": geom,
        "n_clips": len(clips),
    }
    return clips, meta


def classify_field_strength(fname: str) -> str:
    """Infer scanner field strength tag (``0_55T``, ``1_5T``, ``3T``) from OCMR filename."""
    low = fname.lower()
    if "_0_55t" in low or "_0.55t" in low:
        return "0_55T"
    if "_1_5t" in low or "_1.5t" in low:
        return "1_5T"
    if "_3t" in low:
        return "3T"
    return "unknown"


def assign_stratified_splits(
    files: List[Path],
    val_frac: float = 0.12,
    test_frac: float = 0.18,
    seed: int = 20261114,
) -> Dict[str, str]:
    """Deterministically split 1.5 T / 3 T scans into train/val/test by scan ID; isolate 0.55 T."""
    buckets: Dict[str, List[Path]] = {"1_5T": [], "3T": [], "0_55T": [], "unknown": []}
    for fp in sorted(files, key=lambda p: p.name):
        buckets[classify_field_strength(fp.name)].append(fp)

    split_map: Dict[str, str] = {}
    for fp in buckets["0_55T"]:
        split_map[fp.name] = "lowfield_0_55T"

    for field in ("1_5T", "3T", "unknown"):
        group = buckets[field]
        if not group:
            continue
        scored = sorted(
            group,
            key=lambda p: hashlib.sha256(f"{seed}:{p.name}".encode("utf-8")).hexdigest(),
        )
        n = len(scored)
        n_test = max(1, int(round(n * test_frac))) if n >= 5 else (1 if n >= 3 else 0)
        n_val = max(1, int(round(n * val_frac))) if n >= 5 else (1 if n - n_test >= 2 else 0)
        for i, fp in enumerate(scored):
            if i < n_test:
                split_map[fp.name] = "test"
            elif i < n_test + n_val:
                split_map[fp.name] = "val"
            else:
                split_map[fp.name] = "train"
    return split_map


def _process_one_file(
    fp: Path,
    split_name: str,
    out_root: Path,
    fmt: str,
    crop_size: Optional[Tuple[int, int]],
) -> Dict[str, Any]:
    clips, meta = extract_ocmr_clips_from_h5(fp, crop_size=crop_size)
    stem = fp.stem
    field = classify_field_strength(fp.name)
    target_dir = out_root / split_name
    target_dir.mkdir(parents=True, exist_ok=True)
    written: List[Dict[str, Any]] = []

    for clip in clips:
        suffix_name = f"{stem}_s{clip['slice']:02d}_t{clip['set']:01d}.{fmt}"
        out_file = target_dir / suffix_name
        if fmt == "npz":
            np.savez(
                out_file,
                kspace=clip["kspace"],
                reconstruction_rss=clip["reconstruction_rss"],
            )
        else:
            if h5py is None:
                raise RuntimeError("h5py is required to write .h5 output clips.")
            with h5py.File(out_file, "w") as out_hf:
                out_hf.create_dataset("kspace", data=clip["kspace"])
                out_hf.create_dataset("reconstruction_rss", data=clip["reconstruction_rss"])
                out_hf.attrs["source"] = fp.name
                out_hf.attrs["field"] = field
                out_hf.attrs["slice"] = clip["slice"]
                out_hf.attrs["set"] = clip["set"]
        written.append(
            {
                "file": f"{split_name}/{suffix_name}",
                "source": fp.name,
                "field": field,
                "split": split_name,
                "n_phases": clip["n_phases"],
                "n_coils": clip["n_coils"],
                "shape": [clip["n_phases"], clip["n_coils"], clip["height"], clip["width"]],
            }
        )
    return {"source": fp.name, "field": field, "split": split_name, "clips": written, "meta": meta}


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pack raw OCMR ISMRMRD HDF5 scans into standardized multi-coil clips."
    )
    parser.add_argument(
        "--raw-dir",
        "--raw_dir",
        dest="raw_dir",
        type=str,
        required=True,
        help="Directory containing raw OCMR fs_*.h5 scans.",
    )
    parser.add_argument(
        "--out-dir",
        "--out_dir",
        dest="out_dir",
        type=str,
        required=True,
        help="Output root for train/, val/, test/, and lowfield_0_55T/ splits.",
    )
    parser.add_argument("--format", type=str, default="npz", choices=["npz", "h5"])
    parser.add_argument(
        "--crop-h",
        "--crop_h",
        dest="crop_h",
        type=int,
        default=None,
        help="Optional spatial height crop at pack time (e.g., 160).",
    )
    parser.add_argument(
        "--crop-w",
        "--crop_w",
        dest="crop_w",
        type=int,
        default=None,
        help="Optional spatial width crop at pack time (e.g., 160).",
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--val-frac", "--val_frac", dest="val_frac", type=float, default=0.12)
    parser.add_argument("--test-frac", "--test_frac", dest="test_frac", type=float, default=0.18)
    parser.add_argument("--seed", type=int, default=20261114)
    parser.add_argument(
        "--include-lowfield",
        "--include_lowfield",
        dest="include_lowfield",
        action="store_true",
        default=True,
        help="Include 0.55 T scans under lowfield_0_55T/ (default).",
    )
    parser.add_argument(
        "--highfield-only",
        "--highfield_only",
        dest="include_lowfield",
        action="store_false",
        help="Skip 0.55 T scans and pack only 1.5 T / 3 T scans.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_argparser().parse_args(argv)
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    crop_size = (args.crop_h, args.crop_w) if (args.crop_h and args.crop_w) else None

    files = sorted(raw_dir.glob("fs_*.h5"))
    if not args.include_lowfield:
        files = [f for f in files if classify_field_strength(f.name) != "0_55T"]
    if not files:
        raise FileNotFoundError(f"No fs_*.h5 files found under {raw_dir}")

    split_map = assign_stratified_splits(
        files, val_frac=args.val_frac, test_frac=args.test_frac, seed=args.seed
    )
    t0 = time.time()
    all_records: List[Dict[str, Any]] = []
    errors: List[Tuple[str, str]] = []

    print(
        f"Preparing {len(files)} OCMR scans -> {out_dir} "
        f"(format={args.format}, crop={crop_size}, workers={args.workers})",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {
            ex.submit(_process_one_file, fp, split_map[fp.name], out_dir, args.format, crop_size): fp
            for fp in files
        }
        done_cnt = 0
        for fut in as_completed(futs):
            fp = futs[fut]
            done_cnt += 1
            try:
                all_records.append(fut.result())
            except Exception as exc:
                errors.append((fp.name, str(exc)))
                print(f"[WARN] Failed {fp.name}: {exc}", flush=True)
            if done_cnt % 20 == 0 or done_cnt == len(files):
                print(f"  Processed {done_cnt}/{len(files)} scans ({time.time() - t0:.1f}s)", flush=True)

    summary_counts: Dict[str, Dict[str, int]] = {}
    clip_manifest: List[Dict[str, Any]] = []
    for rec in sorted(all_records, key=lambda r: r["source"]):
        sp = rec["split"]
        d = summary_counts.setdefault(sp, {"scans": 0, "clips": 0, "frames": 0})
        d["scans"] += 1
        d["clips"] += len(rec["clips"])
        d["frames"] += sum(c["n_phases"] for c in rec["clips"])
        clip_manifest.extend(rec["clips"])

    manifest = {
        "created_sec": round(time.time() - t0, 2),
        "format": args.format,
        "crop_size": list(crop_size) if crop_size is not None else None,
        "seed": args.seed,
        "split_summary": summary_counts,
        "errors": errors,
        "clips": clip_manifest,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"Done preparing OCMR in {time.time() - t0:.1f}s | "
        f"summary={summary_counts} | errors={len(errors)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
