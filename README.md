# OpLoop-MR

**Operator-Conditioned Weight-Shared Unfolding for Cross-Protocol Multi-Coil MRI Reconstruction**

*Yu Deng, Yangyang Li\*, Lingling Li, Ronghua Shang, and Licheng Jiao*  
*School of Artificial Intelligence, Xidian University (XDU-AI-LYYLab)*

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

PyTorch implementation of **OpLoop-MR**, a compact weight-shared physics-guided unfolding solver for accelerated multi-coil MRI reconstruction across changing sampling patterns, receiver coil arrays, and field strengths.

---

## Overview

- **`OperatorScheduler`** (`oploop_mr/modules.py`): encodes the sampling PSF, stage progress, and coil-orthogonal mismatch residual via a lightweight GRU to modulate restoration, regularization, and calibration per iteration.
- **`WaveletSSMRestorer`** (`oploop_mr/modules.py`): dual-domain restorer combining FiLM-conditioned full-resolution residual blocks, a 3-level 2D Haar wavelet hierarchy with 4-way diagonal SSM scans (`oploop_mr/scan.py`), persistent spatial memory, and an unmeasured $k$-space refiner.
- **`SphericalCoilCalibrator` & `SpectralRegularizer`** (`oploop_mr/modules.py`, `oploop_mr/physics.py`): online unit-sphere coil sensitivity refinement and frequency-varying $k$-space regularization ahead of preconditioned conjugate gradient (PCG) data consistency.
- **Flexible Inference Depth**: cyclic depth training lets a single checkpoint run at arbitrary inference depths $T$ without retraining.

---

## Repository Structure

```text
OpLoop-MR/
├── oploop_mr/
│   ├── __init__.py             # Public exports
│   ├── data.py                 # Cartesian masks and dataset loaders (fastMRI, OCMR, M4Raw, synthetic)
│   ├── losses.py               # Unfolding losses and evaluation metrics
│   ├── model.py                # OpLoopMRConfig, OpLoopMR, build_oploop_mr
│   ├── modules.py              # Scheduler, Restorer, Calibrator, SpectralRegularizer
│   ├── physics.py              # Centered FFTs, ACS init, orthogonal coil projection, PCG
│   └── scan.py                 # 4-way diagonal SSM scan (PyTorch + optional Triton kernel)
├── scripts/
│   ├── prepare_ocmr.py         # Pack raw OCMR ISMRMRD HDF5 scans
│   ├── prepare_m4raw.py        # Build registered multi-repetition M4Raw cache
│   ├── train.py                # Training CLI (supports --synthetic-smoke)
│   └── eval.py                 # Evaluation, depth/ACS sweeps, and diagnostics CLI
├── tests/
│   ├── __init__.py
│   └── test_oploop_mr.py       # Unit and CLI smoke tests
├── .gitignore
├── LICENSE
├── pyproject.toml
├── README.md
└── requirements.txt
```

---

## Installation

Requires **Python >= 3.9** and **PyTorch >= 2.1**.

```bash
git clone https://github.com/XDU-AI-LYYLab/OpLoop-MR.git
cd OpLoop-MR

pip install -e .

# Optional: Triton (Linux/CUDA) and pytest
pip install -e ".[triton,dev]"
```

Or install dependencies directly:

```bash
pip install -r requirements.txt
```

> `oploop_mr/scan.py` automatically uses Triton when available on CUDA and falls back to an exact PyTorch implementation otherwise.

---

## Quick Start

### Python API

```python
import torch
from oploop_mr import OpLoopMRConfig, build_oploop_mr

cfg = OpLoopMRConfig(channels=128, num_stages=10)
model = build_oploop_mr(cfg).eval()
print(model.parameter_breakdown())

# k_u: (B, Nc, H, W) complex64, mask: (B, 1, H, W) float32
k_u = torch.randn(1, 15, 160, 160, dtype=torch.complex64)
mask = (torch.rand(1, 1, 160, 160) < 0.125).float()

with torch.no_grad():
    # Run at any inference depth T without retraining
    recon = model(k_u, mask, num_stages=10)

    # Return per-stage diagnostics (r_phys, delta_rho, csm_history, x_stages)
    recon, diag = model(k_u, mask, num_stages=10, return_diagnostics=True)

    # Optional: override Scheduler mask independently of DC/PCG mask
    alt_mask = (torch.rand(1, 1, 160, 160) < 0.25).float()
    recon_swapped, _ = model(
        k_u, mask, num_stages=10, return_diagnostics=True, scheduler_mask=alt_mask
    )
```

### Tests & Synthetic Smoke Run

Run unit tests and a quick synthetic train/eval check without downloading datasets:

```bash
pytest -q

python scripts/train.py \
  --synthetic-smoke --dataset ocmr \
  --channels 16 --train-depths 2,3 --eval-stages 2 \
  --max-steps 2 --output-dir outputs/smoke

python scripts/eval.py \
  --checkpoint outputs/smoke/best.pt \
  --synthetic-smoke --stages 2,3,4 \
  --output-json outputs/smoke/eval.json
```

---

## Dataset Preparation

Supported public multi-coil $k$-space datasets:

1. **fastMRI Knee** (`multicoil_train/`, `multicoil_val/`):
   Point `--data-root` directly to the directory containing `multicoil_train/` and `multicoil_val/`.

2. **OCMR Cardiac Cine**:
   Pack raw ISMRMRD `.h5` scans (`fs_*.h5`) into scan-ID-stratified `train/`, `val/`, `test/`, and `lowfield_0_55T/` folders:
   ```bash
   python scripts/prepare_ocmr.py \
     --raw-dir data/ocmr_raw \
     --out-dir data/ocmr_packed \
     --format npz --crop-h 160 --crop-w 160 --workers 6
   ```

3. **M4Raw Brain ($0.3\,\mathrm{T}$)**:
   Build the subpixel-registered multi-repetition cache and foreground ROI masks from raw `multicoil_{train,val,test}/*.h5` scans:
   ```bash
   python scripts/prepare_m4raw.py \
     --data-root data/m4raw_raw \
     --out-root data/m4raw_cache \
     --splits train val test --upsample-factor 20 --workers 8
   ```

---

## Training

Example training commands (pass `--resume <path/to/last.pt>` to resume from a checkpoint):

```bash
# fastMRI knee (AF=8)
python scripts/train.py \
  --dataset fastmri --data-root data/fastmri_knee \
  --output-dir outputs/fastmri_c128 \
  --accel 8 --channels 128 --train-depths 6,7,8,9,10 --eval-stages 10 \
  --lr 6.5e-4 --batch-size 4 --ema-decay 0.999 --bf16 --max-steps 75000

# OCMR cardiac (AF=8)
python scripts/train.py \
  --dataset ocmr --data-root data/ocmr_packed \
  --output-dir outputs/ocmr_c128 \
  --accel 8 --channels 128 --train-depths 6,7,8,9,10 --eval-stages 10 \
  --lr 6.5e-4 --batch-size 4 --ema-decay 0.999 --bf16 --max-steps 45000

# M4Raw brain (multi-mask)
python scripts/train.py \
  --dataset m4raw --data-root data/m4raw_cache \
  --output-dir outputs/m4raw_c128 \
  --channels 128 --train-depths 6,7,8,9,10 --eval-stages 10 \
  --lr 6.5e-4 --batch-size 4 --ema-decay 0.999 --bf16 --epochs 50
```

Optional module toggles in `scripts/train.py`: `--no-spherical-csm`, `--no-pcg`, `--no-scheduler`, `--no-fullres-blocks`, `--no-4way-ssm`, `--no-latent-memory`, `--no-kspace-refiner`, `--no-perp-feedback`, `--no-density-norm`.

---

## Evaluation

Example evaluation and diagnostic commands (EMA weights are loaded by default via `--use-ema`):

```bash
# fastMRI (AF=8, 4, 12)
for AF in 8 4 12; do
  python scripts/eval.py \
    --checkpoint outputs/fastmri_c128/best.pt \
    --dataset fastmri --data-root data/fastmri_knee \
    --split val --accel ${AF} --stages 10 --use-ema \
    --output-json outputs/fastmri_c128/eval_af${AF}.json
done

# OCMR 0.55 T transfer and inference depth sweep
python scripts/eval.py \
  --checkpoint outputs/ocmr_c128/best.pt \
  --dataset ocmr --data-root data/ocmr_packed \
  --split lowfield_0_55T --accel 8 --stages 4,6,8,10,12,14 --use-ema \
  --output-json outputs/ocmr_c128/eval_055t_depth_sweep.json

# OCMR ACS width sweep (4 to 24 lines)
python scripts/eval.py \
  --checkpoint outputs/ocmr_c128/best.pt \
  --dataset ocmr --data-root data/ocmr_packed \
  --split test --accel 8 --acs-sweep 4,6,8,12,16,24 --stages 10 --use-ema \
  --output-json outputs/ocmr_c128/eval_acs_sweep.json

# M4Raw 18-mask evaluation
python scripts/eval.py \
  --checkpoint outputs/m4raw_c128/best.pt \
  --dataset m4raw --data-root data/m4raw_cache \
  --split test --m4raw-masks all18 --stages 10 --use-ema \
  --output-json outputs/m4raw_c128/eval_all18.json

# Diagnostics: per-stage CSM error and physical residuals
python scripts/eval.py \
  --checkpoint outputs/ocmr_c128/best.pt \
  --dataset ocmr --data-root data/ocmr_packed \
  --split test --accel 12 --stages 10 --probe-csm-rphys \
  --output-json outputs/ocmr_c128/probe_af12_csm_rphys.json

# Diagnostics: Scheduler PSF swap on M4Raw
python scripts/eval.py \
  --checkpoint outputs/m4raw_c128/best.pt \
  --dataset m4raw --data-root data/m4raw_cache \
  --split test --m4raw-masks vd49,eq24x,rand16x --stages 10 \
  --probe-psf-swap eq24x \
  --output-json outputs/m4raw_c128/probe_psf_swap.json
```

---

## Checkpoints & Citation

Pretrained checkpoints and citation details will be added upon publication.

---

## License

This project is released under the [MIT License](LICENSE).
