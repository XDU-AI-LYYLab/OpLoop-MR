"""Training objectives and FP32 evaluation metrics for OpLoop-MR.

Implements the composite magnitude reconstruction loss ``L_rec`` and cyclic
multi-depth unfolding objective (Eq. 8, Section III-E), together with exact
FP32 volumetric, slice-wise, and M4Raw brain-ROI / full-FOV evaluation metrics
following the fastMRI 7x7 uniform-window SSIM protocol (Section IV-B).
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import ndimage
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .physics import fft2c as _physics_fft2c
except ImportError:
    _physics_fft2c = None


ArrayLike = Union[np.ndarray, torch.Tensor]

_SSIM_KERNEL_CACHE: Dict[Tuple[torch.device, torch.dtype, int], torch.Tensor] = {}


def _fft2c(x: torch.Tensor) -> torch.Tensor:
    """Centered orthonormal 2D FFT matching ``oploop_mr.physics.fft2c``."""
    if _physics_fft2c is not None:
        return _physics_fft2c(x)
    if not torch.is_complex(x) and x.dtype in (torch.float16, torch.bfloat16):
        x = x.float()
    return torch.fft.fftshift(
        torch.fft.fft2(torch.fft.ifftshift(x, dim=(-2, -1)), norm="ortho"),
        dim=(-2, -1),
    )


def _to_magnitude_tensor(pred: torch.Tensor, target_channels: int = 1) -> torch.Tensor:
    """Convert complex, 2-channel real/imag, or real magnitude tensor to FP32 ``(B, 1, H, W)``."""
    if torch.is_complex(pred):
        mag = torch.sqrt(pred.real.float().square() + pred.imag.float().square() + 1e-12)
    elif pred.ndim == 4 and pred.shape[1] == 2 and target_channels == 1:
        mag = torch.sqrt(pred[:, 0:1].float().square() + pred[:, 1:2].float().square() + 1e-12)
    else:
        mag = pred.float()
    if mag.ndim == 3:
        mag = mag.unsqueeze(1)
    return mag


def _center_crop_tensor(x: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    """Center-crop spatial dimensions ``(..., H, W)`` to ``(target_h, target_w)``."""
    h, w = int(x.shape[-2]), int(x.shape[-1])
    if h == target_h and w == target_w:
        return x
    top = max(0, (h - target_h) // 2)
    left = max(0, (w - target_w) // 2)
    return x[..., top : top + target_h, left : left + target_w]


def _get_uniform_ssim_kernel(
    device: torch.device,
    dtype: torch.dtype,
    win_size: int = 7,
) -> torch.Tensor:
    """Return cached 5-channel grouped uniform box kernel ``(5, 1, K, K)``."""
    key = (device, dtype, int(win_size))
    cached = _SSIM_KERNEL_CACHE.get(key)
    if cached is not None and not cached.is_inference():
        return cached
    val = 1.0 / float(win_size * win_size)
    kernel = torch.full((5, 1, win_size, win_size), val, device=device, dtype=dtype)
    if not kernel.is_inference():
        _SSIM_KERNEL_CACHE[key] = kernel
    return kernel


def _ssim_batch_uniform(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: Union[float, torch.Tensor],
    win_size: int = 7,
) -> torch.Tensor:
    """Differentiable uniform-window SSIM over a batch ``(B, 1, H, W) -> (B,)``."""
    x = pred.unsqueeze(1) if pred.ndim == 3 else pred
    y = target.unsqueeze(1) if target.ndim == 3 else target
    x = x.float()
    y = y.float()

    kernel = _get_uniform_ssim_kernel(x.device, x.dtype, win_size=win_size)
    if x.shape[-2] < win_size or x.shape[-1] < win_size:
        pad_h = max(0, win_size - x.shape[-2])
        pad_w = max(0, win_size - x.shape[-1])
        mode_x = "reflect" if (x.shape[-2] > pad_h and x.shape[-1] > pad_w) else "replicate"
        mode_y = "reflect" if (y.shape[-2] > pad_h and y.shape[-1] > pad_w) else "replicate"
        x = F.pad(x, (0, pad_w, 0, pad_h), mode=mode_x)
        y = F.pad(y, (0, pad_w, 0, pad_h), mode=mode_y)

    stacked = torch.cat([x, y, x * x, y * y, x * y], dim=1)
    moments = F.conv2d(stacked, kernel, groups=5, padding=0)
    ux, uy, uxx, uyy, uxy = moments.unbind(dim=1)

    n_pix = float(win_size * win_size)
    cov_norm = n_pix / max(n_pix - 1.0, 1.0)
    vx = ((uxx - ux * ux) * cov_norm).clamp_min(0.0)
    vy = ((uyy - uy * uy) * cov_norm).clamp_min(0.0)
    vxy = (uxy - ux * uy) * cov_norm

    if isinstance(data_range, torch.Tensor):
        dr = data_range.to(dtype=x.dtype, device=x.device).view(-1, 1, 1)
    else:
        dr = float(data_range)
    c1 = (0.01 * dr) ** 2
    c2 = (0.03 * dr) ** 2
    denom = ((ux * ux + uy * uy + c1) * (vx + vy + c2)).clamp_min(1e-12)
    s_map = ((2.0 * ux * uy + c1) * (2.0 * vxy + c2)) / denom
    return s_map.flatten(1).mean(dim=1)


def _adapt_mask_shape(mask: Optional[torch.Tensor], th: int, tw: int) -> Optional[torch.Tensor]:
    """Align sampling mask shape to ``(B_or_1, 1, th, tw)`` in FP32."""
    if mask is None:
        return None
    if mask.ndim == 4:
        m = mask.float()
    elif mask.ndim == 3:
        m = mask.float().unsqueeze(1)
    elif mask.ndim == 2:
        m = mask.float().view(1, 1, mask.shape[-2], mask.shape[-1])
    else:
        raise ValueError(f"Unsupported mask shape: {tuple(mask.shape)}")
    if m.shape[-2:] != (th, tw):
        m = F.adaptive_avg_pool2d(m, (th, tw))
    return m


class CompositeReconstructionLoss(nn.Module):
    """Composite magnitude reconstruction loss ``L_rec`` (Section III-E).

    Combines raw and peak-normalized L1 + 0.5*RMSE intensity errors,
    first-order (or multi-scale) spatial edge gradients, differentiable
    7x7 uniform-window SSIM, and Fourier L1 error on ``F(|x|)`` (with
    unmeasured-band weighting when ``mask`` is provided). Always executes
    in FP32 with autocast disabled to prevent BF16/FP16 SSIM variance
    cancellation.

    Args:
        ssim_weight: Weight on ``1 - SSIM`` (default ``0.15``; fastMRI/OCMR runs use ``0.20``).
        freq_weight: Weight on Fourier magnitude-image L1 loss (default ``0.05``; fastMRI/OCMR ``0.03``).
        grad_weight: Weight on spatial gradient L1 loss (default ``0.20``).
        norm_weight: Weight on per-slice peak-normalized L1 + 0.5*RMSE loss (default ``0.50``).
        extra_rmse_weight: Optional additional per-sample RMSE weight (default ``0.0``; fastMRI/OCMR ``0.50``).
        grad_scales: Number of spatial scales for gradient loss (default ``1``, first-order).
        ssim_win_size: Uniform SSIM window size (default ``7``).
    """

    def __init__(
        self,
        ssim_weight: float = 0.15,
        freq_weight: float = 0.05,
        grad_weight: float = 0.20,
        norm_weight: float = 0.50,
        extra_rmse_weight: float = 0.0,
        grad_scales: int = 1,
        ssim_win_size: int = 7,
    ) -> None:
        super().__init__()
        self.ssim_weight = float(ssim_weight)
        self.freq_weight = float(freq_weight)
        self.grad_weight = float(grad_weight)
        self.norm_weight = float(norm_weight)
        self.extra_rmse_weight = float(extra_rmse_weight)
        self.grad_scales = max(1, int(grad_scales))
        self.ssim_win_size = int(ssim_win_size)

    def _gradient_loss(self, pred_mag: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute first-order (or multi-scale pyramid) spatial gradient L1 loss."""
        p, g = pred_mag, target
        total = pred_mag.new_zeros(())
        scale_weight_sum = 0.0
        for scale_idx in range(self.grad_scales):
            if p.shape[-2] < 2 or p.shape[-1] < 2:
                break
            dx_p = p[..., :, 1:] - p[..., :, :-1]
            dx_g = g[..., :, 1:] - g[..., :, :-1]
            dy_p = p[..., 1:, :] - p[..., :-1, :]
            dy_g = g[..., 1:, :] - g[..., :-1, :]
            w = 0.5 ** scale_idx
            total = total + w * (F.l1_loss(dx_p, dx_g) + F.l1_loss(dy_p, dy_g))
            scale_weight_sum += w
            if scale_idx + 1 < self.grad_scales:
                p = F.avg_pool2d(p, kernel_size=2, stride=2)
                g = F.avg_pool2d(g, kernel_size=2, stride=2)
        if scale_weight_sum <= 0.0:
            return total
        return total / scale_weight_sum

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Evaluate ``L_rec(|x|, x_gt)`` in FP32.

        Args:
            pred: Predicted image ``(B, 1, H, W)``, ``(B, 2, H, W)``, or complex ``(B, 1, H, W)``.
            target: Ground-truth RSS magnitude ``(B, 1, H, W)`` or ``(B, H, W)``.
            mask: Optional sampling mask ``(B, 1, H, W)`` or ``(1, 1, H, W)``.

        Returns:
            Scalar FP32 loss tensor.
        """
        dev_type = "cuda" if target.is_cuda else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            gt = target.float()
            if gt.ndim == 3:
                gt = gt.unsqueeze(1)
            th, tw = int(gt.shape[-2]), int(gt.shape[-1])

            pred_mag = _to_magnitude_tensor(pred, target_channels=int(gt.shape[1]))
            cropped = pred_mag.shape[-2:] != (th, tw)
            if cropped:
                pred_mag = _center_crop_tensor(pred_mag, th, tw)
            eff_mask = _adapt_mask_shape(mask, th, tw) if mask is not None else None

            g_max = gt.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)

            # Raw intensity: L1 + 0.5 * RMSE (+ optional per-sample RMSE)
            loss = F.l1_loss(pred_mag, gt) + 0.5 * torch.sqrt(F.mse_loss(pred_mag, gt) + 1e-8)
            if self.extra_rmse_weight > 0.0:
                extra_rmse = torch.sqrt(
                    (pred_mag - gt).square().mean(dim=(1, 2, 3)) + 1e-10
                ).mean()
                loss = loss + self.extra_rmse_weight * extra_rmse

            # Peak-normalized intensity alignment
            if self.norm_weight > 0.0:
                pn = pred_mag / g_max
                gn = gt / g_max
                l_norm = F.l1_loss(pn, gn) + 0.5 * torch.sqrt(F.mse_loss(pn, gn) + 1e-8)
                loss = loss + self.norm_weight * l_norm

            # Spatial edge gradient error
            if self.grad_weight > 0.0 and th >= 2 and tw >= 2:
                loss = loss + self.grad_weight * self._gradient_loss(pred_mag, gt)

            # Differentiable 7x7 uniform-window SSIM
            if self.ssim_weight > 0.0 and th >= self.ssim_win_size and tw >= self.ssim_win_size:
                l_ssim = 1.0 - _ssim_batch_uniform(
                    pred_mag, gt, data_range=g_max, win_size=self.ssim_win_size
                ).mean()
                loss = loss + self.ssim_weight * l_ssim

            # Fourier L1 error on F(|x|), emphasizing unmeasured k-space lines
            if self.freq_weight > 0.0:
                k_pred = _fft2c(pred_mag.to(torch.complex64))
                k_gt = _fft2c(gt.to(torch.complex64))
                l_freq_full = F.l1_loss(k_pred.real, k_gt.real) + F.l1_loss(k_pred.imag, k_gt.imag)
                if eff_mask is not None and eff_mask.shape[-2:] == (th, tw):
                    k_diff = k_pred - k_gt
                    k_mag = torch.sqrt(k_diff.real.square() + k_diff.imag.square() + 1e-8)
                    unmeasured = 1.0 - eff_mask.float()
                    denom = unmeasured.mean().clamp_min(1e-4)
                    l_freq_hole = (k_mag * unmeasured).mean() / denom
                    l_freq = 0.75 * l_freq_full + 0.25 * l_freq_hole
                else:
                    l_freq = l_freq_full
                loss = loss + self.freq_weight * l_freq

            return loss


class UnfoldingLoss(nn.Module):
    """Multi-stage unfolding loss with geometric weights and monotonicity penalty (Eq. 8).

    Given stage iterates ``[x^(1), ..., x^(T)]``, evaluates per-stage magnitude
    loss ``L_s = L_rec(|x^(s)|, x_gt)`` and computes::

        L_total = sum_{s=1}^T w_s L_s
                  + (lambda_mono / (T - 1)) * sum_{s=2}^T max(0, L_s - sg(L_{s-1})),

    where ``w_s = gamma^(T - s) / sum_{j=1}^T gamma^(T - j)`` and ``sg(.)``
    denotes stop-gradient. When ``batched=True`` (default) and ``grad_scales == 1``,
    ground-truth moments and FFTs are computed once and all ``T`` stages are
    evaluated in a single ``(T * B, 1, H, W)`` FP32 pass.

    Args:
        rec_loss: Optional pre-configured ``CompositeReconstructionLoss`` instance.
        gamma: Exponential decay base for earlier stage weights (default ``0.15``).
        lambda_mono: Monotonicity non-deterioration penalty weight (default ``0.20``).
        ssim_weight: Forwarded to ``CompositeReconstructionLoss`` if ``rec_loss`` is ``None``.
        freq_weight: Forwarded to ``CompositeReconstructionLoss`` if ``rec_loss`` is ``None``.
        grad_weight: Forwarded to ``CompositeReconstructionLoss`` if ``rec_loss`` is ``None``.
        norm_weight: Forwarded to ``CompositeReconstructionLoss`` if ``rec_loss`` is ``None``.
        extra_rmse_weight: Forwarded to ``CompositeReconstructionLoss`` if ``rec_loss`` is ``None``.
        grad_scales: Forwarded to ``CompositeReconstructionLoss`` if ``rec_loss`` is ``None``.
        batched: Use fused batched multi-stage computation in FP32 (default ``True``).
    """

    def __init__(
        self,
        rec_loss: Optional[CompositeReconstructionLoss] = None,
        gamma: float = 0.15,
        lambda_mono: float = 0.20,
        ssim_weight: float = 0.15,
        freq_weight: float = 0.05,
        grad_weight: float = 0.20,
        norm_weight: float = 0.50,
        extra_rmse_weight: float = 0.0,
        grad_scales: int = 1,
        batched: bool = True,
    ) -> None:
        super().__init__()
        self.rec_loss = (
            rec_loss
            if rec_loss is not None
            else CompositeReconstructionLoss(
                ssim_weight=ssim_weight,
                freq_weight=freq_weight,
                grad_weight=grad_weight,
                norm_weight=norm_weight,
                extra_rmse_weight=extra_rmse_weight,
                grad_scales=grad_scales,
            )
        )
        self.gamma = float(gamma)
        self.lambda_mono = float(lambda_mono)
        self.batched = bool(batched)

    @staticmethod
    def _unwrap_stages(
        preds: Union[torch.Tensor, Sequence[torch.Tensor], Tuple[Any, ...]],
    ) -> Optional[List[torch.Tensor]]:
        """Normalize single tensor, stage list, or ``(x_final, stage_list)`` into a list."""
        if not isinstance(preds, (list, tuple)):
            return None
        if len(preds) >= 2 and isinstance(preds[1], (list, tuple)) and len(preds[1]) > 0:
            stages = [p for p in preds[1] if torch.is_tensor(p)]
            return stages if stages else None
        stages = [p for p in preds if torch.is_tensor(p)]
        return stages if stages else None

    def _compute_stage_losses_batched(
        self,
        stage_list: List[torch.Tensor],
        gt: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Evaluate ``L_s`` for all ``T`` stages in one batched FP32 pass -> ``(T,)``."""
        rc = self.rec_loss
        B, _, th, tw = gt.shape
        T = len(stage_list)

        cropped_stages: List[torch.Tensor] = []
        any_cropped = False
        for p_s in stage_list:
            pm = _to_magnitude_tensor(p_s, target_channels=int(gt.shape[1]))
            if pm.shape[-2:] != (th, tw):
                any_cropped = True
                pm = _center_crop_tensor(pm, th, tw)
            cropped_stages.append(pm)

        eff_mask = _adapt_mask_shape(mask, th, tw) if mask is not None else None

        preds_s = torch.stack(cropped_stages, dim=0)  # (T, B, 1, th, tw)
        preds_tb = preds_s.reshape(T * B, 1, th, tw)
        gt_1 = gt.unsqueeze(0)  # (1, B, 1, th, tw)
        g_max = gt.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)  # (B, 1, 1, 1)
        g_max_1 = g_max.unsqueeze(0)

        # 1. Raw L1 + 0.5 * RMSE (+ optional per-sample RMSE)
        diff_raw = preds_s - gt_1
        diff_raw_sq = diff_raw.square()
        l1_raw = diff_raw.abs().mean(dim=(1, 2, 3, 4))
        mse_raw = diff_raw_sq.mean(dim=(1, 2, 3, 4))
        stage_losses = l1_raw + 0.5 * torch.sqrt(mse_raw + 1e-8)
        if rc.extra_rmse_weight > 0.0:
            extra_rmse = torch.sqrt(diff_raw_sq.mean(dim=(2, 3, 4)) + 1e-10).mean(dim=1)
            stage_losses = stage_losses + rc.extra_rmse_weight * extra_rmse

        # 2. Peak-normalized L1 + 0.5 * RMSE
        if rc.norm_weight > 0.0:
            gn_1 = gt_1 / g_max_1
            pn_s = preds_s / g_max_1
            diff_n = pn_s - gn_1
            l_norm = diff_n.abs().mean(dim=(1, 2, 3, 4)) + 0.5 * torch.sqrt(
                diff_n.square().mean(dim=(1, 2, 3, 4)) + 1e-8
            )
            stage_losses = stage_losses + rc.norm_weight * l_norm

        # 3. First-order spatial edge gradient L1
        if rc.grad_weight > 0.0 and th >= 2 and tw >= 2:
            dx_g = gt_1[..., :, 1:] - gt_1[..., :, :-1]
            dy_g = gt_1[..., 1:, :] - gt_1[..., :-1, :]
            dx_p = preds_s[..., :, 1:] - preds_s[..., :, :-1]
            dy_p = preds_s[..., 1:, :] - preds_s[..., :-1, :]
            l_grad = (
                (dx_p - dx_g).abs().mean(dim=(1, 2, 3, 4))
                + (dy_p - dy_g).abs().mean(dim=(1, 2, 3, 4))
            )
            stage_losses = stage_losses + rc.grad_weight * l_grad

        # 4. Batched 7x7 uniform SSIM (GT moments computed once)
        win = rc.ssim_win_size
        if rc.ssim_weight > 0.0 and th >= win and tw >= win:
            kernel5 = _get_uniform_ssim_kernel(gt.device, torch.float32, win_size=win)
            gt_mom = F.conv2d(torch.cat([gt, gt * gt], dim=1), kernel5[:2], groups=2, padding=0)
            uy, uyy = gt_mom.unbind(dim=1)
            n_pix = float(win * win)
            cov_norm = n_pix / max(n_pix - 1.0, 1.0)
            vy = ((uyy - uy * uy) * cov_norm).clamp_min(0.0)

            gt_rep = gt.unsqueeze(0).expand(T, -1, -1, -1, -1).reshape(T * B, 1, th, tw)
            p_mom = F.conv2d(
                torch.cat([preds_tb, preds_tb * preds_tb, preds_tb * gt_rep], dim=1),
                kernel5[:3],
                groups=3,
                padding=0,
            )
            ux, uxx, uxy = p_mom.unbind(dim=1)
            oh, ow = ux.shape[-2], ux.shape[-1]
            ux = ux.view(T, B, oh, ow)
            uxx = uxx.view(T, B, oh, ow)
            uxy = uxy.view(T, B, oh, ow)
            uy_1 = uy.unsqueeze(0)
            vy_1 = vy.unsqueeze(0)

            vx = ((uxx - ux * ux) * cov_norm).clamp_min(0.0)
            vxy = (uxy - ux * uy_1) * cov_norm
            dr = g_max.view(1, B, 1, 1)
            c1 = (0.01 * dr) ** 2
            c2 = (0.03 * dr) ** 2
            denom_s = ((ux * ux + uy_1 * uy_1 + c1) * (vx + vy_1 + c2)).clamp_min(1e-12)
            s_map = ((2.0 * ux * uy_1 + c1) * (2.0 * vxy + c2)) / denom_s
            l_ssim = 1.0 - s_map.mean(dim=(1, 2, 3))
            stage_losses = stage_losses + rc.ssim_weight * l_ssim

        # 5. Batched Fourier L1 error (GT FFT computed once; shift-free on even grids)
        if rc.freq_weight > 0.0:
            even_hw = (th % 2 == 0) and (tw % 2 == 0)
            if even_hw:
                k_gt = torch.fft.fft2(gt.to(torch.complex64), norm="ortho").unsqueeze(0)
                k_preds = torch.fft.fft2(preds_tb.to(torch.complex64), norm="ortho").view(
                    T, B, 1, th, tw
                )
            else:
                k_gt = _fft2c(gt.to(torch.complex64)).unsqueeze(0)
                k_preds = _fft2c(preds_tb.to(torch.complex64)).view(T, B, 1, th, tw)
            k_diff = k_preds - k_gt
            l_freq_full = (
                k_diff.real.abs().mean(dim=(1, 2, 3, 4))
                + k_diff.imag.abs().mean(dim=(1, 2, 3, 4))
            )
            if eff_mask is not None and eff_mask.shape[-2:] == (th, tw):
                k_mag = torch.sqrt(k_diff.real.square() + k_diff.imag.square() + 1e-8)
                unmeasured = 1.0 - eff_mask.float()
                denom_m = unmeasured.mean().clamp_min(1e-4)
                if unmeasured.ndim == 2:
                    unmeasured_5d = unmeasured.view(1, 1, 1, th, tw)
                elif unmeasured.ndim == 3:
                    unmeasured_5d = unmeasured.view(1, -1, 1, th, tw)
                else:
                    unmeasured_5d = unmeasured.unsqueeze(0)
                if even_hw:
                    unmeasured_5d = torch.fft.ifftshift(unmeasured_5d, dim=(-2, -1))
                l_freq_hole = (k_mag * unmeasured_5d).mean(dim=(1, 2, 3, 4)) / denom_m
                l_freq = 0.75 * l_freq_full + 0.25 * l_freq_hole
            else:
                l_freq = l_freq_full
            stage_losses = stage_losses + rc.freq_weight * l_freq

        return stage_losses

    def forward(
        self,
        preds: Union[torch.Tensor, Sequence[torch.Tensor], Tuple[Any, ...]],
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        return_components: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, float]]]:
        """Compute Eq. (8) unfolding loss in FP32.

        Args:
            preds: Single tensor ``(B, 1, H, W)``, sequence ``[x^(1), ..., x^(T)]``,
                or tuple ``(x_final, [x^(1), ..., x^(T)])``.
            target: Ground-truth magnitude ``(B, 1, H, W)`` or ``(B, H, W)``.
            mask: Optional sampling mask ``(B, 1, H, W)`` or ``(1, 1, H, W)``.
            return_components: If ``True``, also return detached scalar breakdown dict.

        Returns:
            Scalar FP32 total loss, or ``(total_loss, components)``.
        """
        dev_type = "cuda" if target.is_cuda else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            gt = target.float()
            if gt.ndim == 3:
                gt = gt.unsqueeze(1)

            stage_list = self._unwrap_stages(preds)
            if (
                stage_list is None
                or len(stage_list) <= 1
                or (self.gamma <= 0.0 and self.lambda_mono <= 0.0)
            ):
                final_pred = (
                    stage_list[-1]
                    if (stage_list is not None and len(stage_list) > 0)
                    else preds
                )
                assert torch.is_tensor(final_pred)
                total = self.rec_loss(final_pred, gt, mask=mask)
                if return_components:
                    v = float(total.detach().item())
                    return total, {"total": v, "weighted_rec": v, "final_rec": v, "mono": 0.0}
                return total

            if self.batched and self.rec_loss.grad_scales == 1:
                stage_losses = self._compute_stage_losses_batched(stage_list, gt, mask)
            else:
                stage_losses = torch.stack(
                    [self.rec_loss(p_s, gt, mask=mask) for p_s in stage_list], dim=0
                )

            T = int(stage_losses.shape[0])
            if self.gamma > 0.0:
                weights = torch.tensor(
                    [self.gamma ** (T - 1 - i) for i in range(T)],
                    device=stage_losses.device,
                    dtype=torch.float32,
                )
                weighted_rec = (stage_losses * weights).sum() / weights.sum().clamp_min(1e-8)
            else:
                weighted_rec = stage_losses[-1]

            if self.lambda_mono > 0.0 and T > 1:
                mono_loss = F.relu(stage_losses[1:] - stage_losses[:-1].detach()).mean()
                total = weighted_rec + self.lambda_mono * mono_loss
            else:
                mono_loss = stage_losses.new_zeros(())
                total = weighted_rec

            if return_components:
                info = {
                    "total": float(total.detach().item()),
                    "weighted_rec": float(weighted_rec.detach().item()),
                    "final_rec": float(stage_losses[-1].detach().item()),
                    "mono": float(mono_loss.detach().item()),
                }
                return total, info
            return total


# ==============================================================================
# Exact FP32 Evaluation Metrics (fastMRI 7x7 uniform-window SSIM, OCMR, M4Raw)
# ==============================================================================
def _to_mag_f64_np(arr: ArrayLike) -> np.ndarray:
    """Convert Tensor or ndarray (complex or real) to non-negative float64 magnitude array."""
    if torch.is_tensor(arr):
        t = arr.detach()
        if torch.is_complex(t):
            np_arr = torch.sqrt(t.real.float().square() + t.imag.float().square()).cpu().numpy()
        else:
            np_arr = t.float().cpu().numpy()
    else:
        np_arr = np.asarray(arr)
        if np.iscomplexobj(np_arr):
            np_arr = np.abs(np_arr.astype(np.complex64))
        else:
            np_arr = np_arr.astype(np.float32, copy=False)
    return np.abs(np_arr).astype(np.float64)


def _center_crop_np(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Center-crop last two spatial dimensions ``(..., H, W)`` to ``(target_h, target_w)``."""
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
        arr = np.pad(arr, pad_spec, mode="constant", constant_values=0.0)
        h, w = arr.shape[-2], arr.shape[-1]
    top = (h - target_h) // 2
    left = (w - target_w) // 2
    return arr[..., top : top + target_h, left : left + target_w]


def _align_mag_pair(pred: ArrayLike, target: ArrayLike) -> Tuple[np.ndarray, np.ndarray]:
    """Convert ``(pred, target)`` to aligned float64 magnitude arrays (squeezing channel dim 1)."""
    p = _to_mag_f64_np(pred)
    g = _to_mag_f64_np(target)
    if p.ndim == 4 and p.shape[1] == 1:
        p = p[:, 0]
    if g.ndim == 4 and g.shape[1] == 1:
        g = g[:, 0]
    if p.ndim == 3 and p.shape[0] == 1 and g.ndim == 2:
        p = p[0]
    if g.ndim == 3 and g.shape[0] == 1 and p.ndim == 2:
        g = g[0]
    if p.shape[-2:] != g.shape[-2:]:
        p = _center_crop_np(p, g.shape[-2], g.shape[-1])
    if p.shape != g.shape:
        raise ValueError(f"Metric shape mismatch: pred={p.shape} vs target={g.shape}")
    return p, g


def _ssim_map_2d_uniform(
    pred_2d: np.ndarray,
    gt_2d: np.ndarray,
    data_range: float,
    win_size: int = 7,
) -> Tuple[float, np.ndarray]:
    """Compute exact 2D uniform-window SSIM matching fastMRI / skimage ``win_size=7``."""
    x = np.asarray(pred_2d, dtype=np.float64)
    y = np.asarray(gt_2d, dtype=np.float64)
    if x.shape[0] < win_size or x.shape[1] < win_size:
        ones = np.ones_like(x, dtype=np.float64)
        return 1.0, ones

    ux = ndimage.uniform_filter(x, size=win_size)
    uy = ndimage.uniform_filter(y, size=win_size)
    uxx = ndimage.uniform_filter(x * x, size=win_size)
    uyy = ndimage.uniform_filter(y * y, size=win_size)
    uxy = ndimage.uniform_filter(x * y, size=win_size)

    n_pix = float(win_size * win_size)
    cov_norm = n_pix / max(n_pix - 1.0, 1.0)
    vx = np.maximum(0.0, (uxx - ux * ux) * cov_norm)
    vy = np.maximum(0.0, (uyy - uy * uy) * cov_norm)
    vxy = (uxy - ux * uy) * cov_norm

    dr = max(float(data_range), 1e-12)
    c1 = (0.01 * dr) ** 2
    c2 = (0.03 * dr) ** 2
    num = (2.0 * ux * uy + c1) * (2.0 * vxy + c2)
    den = (ux * ux + uy * uy + c1) * (vx + vy + c2)
    s_map = num / np.maximum(den, 1e-30)

    pad = (win_size - 1) // 2
    mssim = float(np.mean(s_map[pad:-pad, pad:-pad])) if pad > 0 else float(np.mean(s_map))
    return mssim, s_map


def compute_psnr(
    pred: ArrayLike,
    target: ArrayLike,
    data_range: Optional[float] = None,
    mask: Optional[ArrayLike] = None,
) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) on FP32 magnitudes."""
    p, g = _align_mag_pair(pred, target)
    if mask is not None:
        m = mask.detach().cpu().numpy() if torch.is_tensor(mask) else np.asarray(mask)
        m = np.squeeze(m).astype(bool)
        if m.shape != g.shape:
            m = np.broadcast_to(m, g.shape)
        if int(m.sum()) > 0:
            p = p[m]
            g = g[m]
    dr = float(data_range) if data_range is not None else max(float(g.max()), 1e-30)
    mse = float(np.mean((p - g) ** 2))
    return float(10.0 * math.log10((dr * dr) / max(mse, 1e-30)))


def compute_nmse(
    pred: ArrayLike,
    target: ArrayLike,
    mask: Optional[ArrayLike] = None,
) -> float:
    """Compute Normalized Mean Squared Error ``||x - y||_2^2 / ||y||_2^2``."""
    p, g = _align_mag_pair(pred, target)
    if mask is not None:
        m = mask.detach().cpu().numpy() if torch.is_tensor(mask) else np.asarray(mask)
        m = np.squeeze(m).astype(bool)
        if m.shape != g.shape:
            m = np.broadcast_to(m, g.shape)
        if int(m.sum()) > 0:
            p = p[m]
            g = g[m]
    num = float(np.sum((p - g) ** 2))
    den = max(float(np.sum(g ** 2)), 1e-30)
    return float(num / den)


def compute_ssim(
    pred: ArrayLike,
    target: ArrayLike,
    data_range: Optional[float] = None,
    win_size: int = 7,
    return_map: bool = False,
) -> Union[float, Tuple[float, np.ndarray]]:
    """Compute fastMRI-protocol 7x7 uniform-window SSIM for 2D slices or 3D volumes.

    For 3D volumes ``(S, H, W)``, averages 2D slice SSIM using the volumetric
    peak ``max(target)`` as ``data_range`` unless overridden.
    """
    p, g = _align_mag_pair(pred, target)
    dr = float(data_range) if data_range is not None else max(float(g.max()), 1e-30)

    if g.ndim == 2:
        val, s_map = _ssim_map_2d_uniform(p, g, data_range=dr, win_size=win_size)
        return (val, s_map) if return_map else val

    if g.ndim == 3:
        vals: List[float] = []
        maps: List[np.ndarray] = []
        for s in range(g.shape[0]):
            v, sm = _ssim_map_2d_uniform(p[s], g[s], data_range=dr, win_size=win_size)
            vals.append(v)
            if return_map:
                maps.append(sm)
        mean_val = float(np.mean(vals)) if vals else 1.0
        if return_map:
            return mean_val, np.stack(maps, axis=0)
        return mean_val

    raise ValueError(f"compute_ssim expects 2D (H, W) or 3D (S, H, W) inputs, got {g.shape}")


def compute_volume_metrics(
    pred_vol: ArrayLike,
    target_vol: ArrayLike,
) -> Dict[str, float]:
    """Compute volumetric (primary) and slice-wise FP32 metrics on ``(S, H, W)``.

    Matches the fastMRI and OCMR evaluation protocol in Section IV-B:
    volumetric PSNR/SSIM/NMSE use the full 3D volume dynamic range ``max(gt_vol)``
    with 7x7 uniform-window SSIM averaged across slices.
    """
    p, g = _align_mag_pair(pred_vol, target_vol)
    if g.ndim == 2:
        p = p[np.newaxis, :, :]
        g = g[np.newaxis, :, :]
    if g.ndim != 3:
        raise ValueError(f"Expected 3D volume (S, H, W), got {g.shape}")

    vol_max = max(float(g.max()), 1e-30)
    vol_mse = float(np.mean((p - g) ** 2))
    psnr_vol = float(10.0 * math.log10((vol_max * vol_max) / max(vol_mse, 1e-30)))
    nmse_vol = float(np.sum((p - g) ** 2) / max(float(np.sum(g ** 2)), 1e-30))

    ssim_vol_list: List[float] = []
    psnr_slice_list: List[float] = []
    ssim_slice_list: List[float] = []
    nmse_slice_list: List[float] = []
    for s in range(g.shape[0]):
        ps, gs = p[s], g[s]
        s_max = max(float(gs.max()), 1e-30)
        s_mse = float(np.mean((ps - gs) ** 2))
        psnr_slice_list.append(float(10.0 * math.log10((s_max * s_max) / max(s_mse, 1e-30))))
        nmse_slice_list.append(float(np.sum((ps - gs) ** 2) / max(float(np.sum(gs ** 2)), 1e-30)))
        ssim_vol_list.append(_ssim_map_2d_uniform(ps, gs, data_range=vol_max, win_size=7)[0])
        ssim_slice_list.append(_ssim_map_2d_uniform(ps, gs, data_range=s_max, win_size=7)[0])

    return {
        "psnr_vol": psnr_vol,
        "ssim_vol": float(np.mean(ssim_vol_list)),
        "nmse_vol": nmse_vol,
        "psnr_slice": float(np.mean(psnr_slice_list)),
        "ssim_slice": float(np.mean(ssim_slice_list)),
        "nmse_slice": float(np.mean(nmse_slice_list)),
    }


def aggregate_volume_metrics(volume_results: Sequence[Dict[str, float]]) -> Dict[str, float]:
    """Aggregate per-volume metric dicts into mean and population std across volumes."""
    keys = ("psnr_vol", "ssim_vol", "nmse_vol", "psnr_slice", "ssim_slice", "nmse_slice")
    summary: Dict[str, float] = {"num_volumes": float(len(volume_results))}
    if not volume_results:
        for k in keys:
            summary[k] = float("nan")
            summary[f"{k}_std"] = 0.0
        return summary
    for k in keys:
        if all(k in r for r in volume_results):
            vals = np.asarray([float(r[k]) for r in volume_results], dtype=np.float64)
            summary[k] = float(np.mean(vals))
            summary[f"{k}_std"] = float(np.std(vals, ddof=0))
    return summary


def compute_m4raw_slice_metrics(
    pred_slice: ArrayLike,
    target_slice: ArrayLike,
    brain_mask: ArrayLike,
    erosion_iters: int = 3,
) -> Dict[str, float]:
    """Compute M4Raw dual-FOV (Brain-ROI and Full-FOV) metrics for one 2D slice.

    Matches the M4Raw evaluation protocol (Table III):
    - Brain-ROI PSNR uses ``peak_roi = max(target[brain_mask])`` and MSE inside ``brain_mask``.
    - Brain-ROI SSIM averages the 7x7 uniform-window SSIM map over the 3-pixel eroded
      brain mask so border windows stay inside foreground anatomy.
    - Full-FOV PSNR/SSIM evaluate over the complete 256x256 image grid.
    """
    p, g = _align_mag_pair(pred_slice, target_slice)
    if g.ndim != 2:
        raise ValueError(f"Expected 2D slice (H, W), got {g.shape}")
    m_raw = brain_mask.detach().cpu().numpy() if torch.is_tensor(brain_mask) else np.asarray(brain_mask)
    mask = np.squeeze(m_raw).astype(bool)
    if mask.shape != g.shape:
        raise ValueError(f"brain_mask shape {mask.shape} != slice shape {g.shape}")
    if int(mask.sum()) < 64:
        mask = np.ones_like(g, dtype=bool)

    peak_roi = max(float(g[mask].max()), 1e-8)
    mse_roi = float(np.mean((p[mask] - g[mask]) ** 2))
    psnr_roi = float(10.0 * math.log10((peak_roi * peak_roi) / max(mse_roi, 1e-12)))
    nmse_roi = float(np.sum((p[mask] - g[mask]) ** 2) / max(float(np.sum(g[mask] ** 2)), 1e-12))

    _, ssim_map_roi = _ssim_map_2d_uniform(p, g, data_range=peak_roi, win_size=7)
    eroded = ndimage.binary_erosion(mask, iterations=int(erosion_iters)) if erosion_iters > 0 else mask
    if int(eroded.sum()) < 32:
        eroded = mask
    ssim_roi = float(np.mean(ssim_map_roi[eroded]))

    peak_full = max(float(g.max()), 1e-8)
    mse_full = float(np.mean((p - g) ** 2))
    psnr_full = float(10.0 * math.log10((peak_full * peak_full) / max(mse_full, 1e-12)))
    nmse_full = float(np.sum((p - g) ** 2) / max(float(np.sum(g ** 2)), 1e-12))
    if abs(peak_roi - peak_full) <= 1e-12 * max(peak_full, 1.0):
        ssim_map_full = ssim_map_roi
    else:
        _, ssim_map_full = _ssim_map_2d_uniform(p, g, data_range=peak_full, win_size=7)
    ssim_full = float(np.mean(ssim_map_full))

    return {
        "psnr_roi": psnr_roi,
        "ssim_roi": ssim_roi,
        "nmse_roi": nmse_roi,
        "psnr_full": psnr_full,
        "ssim_full": ssim_full,
        "nmse_full": nmse_full,
    }


def aggregate_m4raw_subject_metrics(slice_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate M4Raw slice metric rows to subject-level mean and population std.

    Each row must contain ``"subject"``, ``"psnr_roi"``, and ``"ssim_roi"``
    (optionally ``"psnr_full"``, ``"ssim_full"``, and ``"contrast"``).
    """
    by_subject: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in slice_rows:
        by_subject[str(row["subject"])].append(row)

    has_full = bool(slice_rows) and ("psnr_full" in slice_rows[0])
    subject_rows: List[Dict[str, Any]] = []
    for subject, grp in sorted(by_subject.items()):
        entry: Dict[str, Any] = {
            "subject": subject,
            "psnr_roi": float(np.mean([float(r["psnr_roi"]) for r in grp])),
            "ssim_roi": float(np.mean([float(r["ssim_roi"]) for r in grp])),
            "n_slices": len(grp),
        }
        if has_full:
            entry["psnr_full"] = float(np.mean([float(r["psnr_full"]) for r in grp]))
            entry["ssim_full"] = float(np.mean([float(r["ssim_full"]) for r in grp]))
        subject_rows.append(entry)

    psnr_roi_arr = np.asarray([r["psnr_roi"] for r in subject_rows], dtype=np.float64)
    ssim_roi_arr = np.asarray([r["ssim_roi"] for r in subject_rows], dtype=np.float64)

    by_contrast: Dict[str, Dict[str, float]] = {}
    for contrast in ("T1", "T2"):
        chosen = [r for r in slice_rows if r.get("contrast") == contrast]
        if chosen:
            by_contrast[contrast] = {
                "psnr_roi": float(np.mean([float(r["psnr_roi"]) for r in chosen])),
                "ssim_roi": float(np.mean([float(r["ssim_roi"]) for r in chosen])),
                "n_slices": float(len(chosen)),
            }

    out: Dict[str, Any] = {
        "n_subjects": len(subject_rows),
        "n_slices": len(slice_rows),
        "psnr_roi_mean": float(psnr_roi_arr.mean()) if len(psnr_roi_arr) else float("nan"),
        "psnr_roi_std": float(psnr_roi_arr.std(ddof=0)) if len(psnr_roi_arr) else 0.0,
        "ssim_roi_mean": float(ssim_roi_arr.mean()) if len(ssim_roi_arr) else float("nan"),
        "ssim_roi_std": float(ssim_roi_arr.std(ddof=0)) if len(ssim_roi_arr) else 0.0,
        "by_contrast": by_contrast,
        "subjects": subject_rows,
    }
    if has_full:
        psnr_f = np.asarray([r["psnr_full"] for r in subject_rows], dtype=np.float64)
        ssim_f = np.asarray([r["ssim_full"] for r in subject_rows], dtype=np.float64)
        out["psnr_full_mean"] = float(psnr_f.mean()) if len(psnr_f) else float("nan")
        out["psnr_full_std"] = float(psnr_f.std(ddof=0)) if len(psnr_f) else 0.0
        out["ssim_full_mean"] = float(ssim_f.mean()) if len(ssim_f) else float("nan")
        out["ssim_full_std"] = float(ssim_f.std(ddof=0)) if len(ssim_f) else 0.0
    return out


__all__ = [
    "CompositeReconstructionLoss",
    "UnfoldingLoss",
    "compute_psnr",
    "compute_ssim",
    "compute_nmse",
    "compute_volume_metrics",
    "aggregate_volume_metrics",
    "compute_m4raw_slice_metrics",
    "aggregate_m4raw_subject_metrics",
]
