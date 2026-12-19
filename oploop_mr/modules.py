"""Core architectural submodules of OpLoop-MR (Section III-B, III-C, III-D).

Implements the three weight-shared solver modules:
  1. `OperatorScheduler`: PSF encoder (Eq. 2) + recurrent GRU state (Eq. 3) producing
     bounded modulation controls for the Restorer and Calibrator/DC.
  2. `WaveletSSMRestorer`: Global phasor alignment, normalization-free FiLM residual
     blocks, 3-level orthonormal Haar wavelet hierarchy (`HaarWavelet2D`) with
     4-way diagonal SSM scans (`FourWaySSM2D`, Eq. 4), real-symmetric 2D Fourier
     gate (`CoarseSpectralBlock`), dual-scale persistent memories (`H`, `H_c`),
     and unmeasured `(1 - M)` k-space refiner (`UnmeasuredKSpaceRefiner`, Eq. 5).
  3. `SphericalCoilCalibrator` & `SpectralRegularizer`: Hann-ACS initial coil-map
     refiner, low-resolution unit-sphere tangent-space sensitivity refinement (Eq. 6),
     and frequency-adaptive k-space regularization field `rho^(s)(k)`.
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .physics import (
    compute_sampling_psf,
    estimate_acs_sensitivity_maps,
    fft2c,
    global_coil_phasor,
    ifft2c,
    smooth_mask_density_pyramid,
)
from .scan import fused_nhwc_4way_scan


def _fp32_autocast(device: torch.device):
    """Disable mixed-precision autocast on CUDA/CPU so physics/FFT ops stay in FP32."""
    dev_type = "cuda" if device.type == "cuda" else "cpu"
    return torch.amp.autocast(device_type=dev_type, enabled=False)


def haar_dwt2(x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
    """Orthonormal 2D Haar DWT: `(B, C, H, W)` -> `((B, 4*C, Hp, Wp) [LL, LH, HL, HH], (H, W))`."""
    _, _, H, W = x.shape
    pad_h, pad_w = H % 2, W % 2
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    x00 = x[:, :, 0::2, 0::2]
    x01 = x[:, :, 0::2, 1::2]
    x10 = x[:, :, 1::2, 0::2]
    x11 = x[:, :, 1::2, 1::2]
    ll = 0.5 * (x00 + x01 + x10 + x11)
    lh = 0.5 * (x00 + x01 - x10 - x11)
    hl = 0.5 * (x00 - x01 + x10 - x11)
    hh = 0.5 * (x00 - x01 - x10 + x11)
    return torch.cat([ll, lh, hl, hh], dim=1), (H, W)


def haar_iwt2(w: torch.Tensor, out_size: tuple[int, int]) -> torch.Tensor:
    """Inverse orthonormal 2D Haar DWT: `(B, 4*C, Hp, Wp)` -> `(B, C, H, W)` (channels_last safe)."""
    H, W = out_size
    B, C4, Hp, Wp = w.shape
    C = C4 // 4
    ll, lh, hl, hh = w.split(C, dim=1)
    x00 = 0.5 * (ll + lh + hl + hh)
    x01 = 0.5 * (ll + lh - hl - hh)
    x10 = 0.5 * (ll - lh + hl - hh)
    x11 = 0.5 * (ll - lh - hl + hh)
    if w.is_contiguous(memory_format=torch.channels_last):
        row0 = torch.stack([x00.permute(0, 2, 3, 1), x01.permute(0, 2, 3, 1)], dim=3)
        row1 = torch.stack([x10.permute(0, 2, 3, 1), x11.permute(0, 2, 3, 1)], dim=3)
        nhwc = torch.stack([row0, row1], dim=2).reshape(B, Hp * 2, Wp * 2, C)
        if Hp * 2 != H or Wp * 2 != W:
            nhwc = nhwc[:, :H, :W, :].contiguous()
        return nhwc.permute(0, 3, 1, 2)
    out = torch.stack([x00, x01, x10, x11], dim=2).reshape(B, C, 2, 2, Hp, Wp)
    out = out.permute(0, 1, 4, 2, 5, 3).reshape(B, C, Hp * 2, Wp * 2)
    if Hp * 2 != H or Wp * 2 != W:
        out = out[:, :, :H, :W]
    return out


def pixel_unshuffle2(x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
    """Zero-parameter 2x2 spatial space-to-depth ablation replacing `haar_dwt2`."""
    _, _, H, W = x.shape
    pad_h, pad_w = H % 2, W % 2
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    x00 = x[:, :, 0::2, 0::2]
    x01 = x[:, :, 0::2, 1::2]
    x10 = x[:, :, 1::2, 0::2]
    x11 = x[:, :, 1::2, 1::2]
    return torch.cat([x00, x01, x10, x11], dim=1), (H, W)


def pixel_shuffle2(w: torch.Tensor, out_size: tuple[int, int]) -> torch.Tensor:
    """Exact inverse of `pixel_unshuffle2` preserving `torch.channels_last`."""
    H, W = out_size
    B, C4, Hp, Wp = w.shape
    C = C4 // 4
    x00, x01, x10, x11 = w.split(C, dim=1)
    if w.is_contiguous(memory_format=torch.channels_last):
        row0 = torch.stack([x00.permute(0, 2, 3, 1), x01.permute(0, 2, 3, 1)], dim=3)
        row1 = torch.stack([x10.permute(0, 2, 3, 1), x11.permute(0, 2, 3, 1)], dim=3)
        nhwc = torch.stack([row0, row1], dim=2).reshape(B, Hp * 2, Wp * 2, C)
        if Hp * 2 != H or Wp * 2 != W:
            nhwc = nhwc[:, :H, :W, :].contiguous()
        return nhwc.permute(0, 3, 1, 2)
    out = torch.stack([x00, x01, x10, x11], dim=2).reshape(B, C, 2, 2, Hp, Wp)
    out = out.permute(0, 1, 4, 2, 5, 3).reshape(B, C, Hp * 2, Wp * 2)
    if Hp * 2 != H or Wp * 2 != W:
        out = out[:, :, :H, :W]
    return out


class HaarWavelet2D(nn.Module):
    """Parameter-free orthonormal 2D Haar wavelet transform (`forward` = DWT, `inverse` = IWT)."""

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        return haar_dwt2(x)

    def inverse(self, w: torch.Tensor, out_size: tuple[int, int]) -> torch.Tensor:
        return haar_iwt2(w, out_size)


class WaveletJointNorm(nn.Module):
    """Cross-subband shared RMS normalization preserving relative `[LL, LH, HL, HH]` energy."""

    def __init__(self, num_channels: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, int(num_channels), 1, 1))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.float().square().mean(dim=(1, 2, 3), keepdim=True) + self.eps)
        return (x / rms.to(x.dtype)) * self.weight.to(x.dtype)


class FourWaySSM2D(nn.Module):
    """Channel-wise 4-way diagonal linear state-space layer on 2D wavelet grids (Eq. 4).

    Applies a gain-modulated convex exponential moving average forward and backward
    along both horizontal and vertical axes (`{h+, h-, v+, v-}`), steered by Scheduler
    time-step (`dt_bias`) and directional gain (`gain_h`, `gain_v`) controls.
    Setting `use_4way_ssm=False` substitutes separable 1x5 / 5x1 depthwise convolutions
    for the Table IV ablation.
    """

    def __init__(self, d_model: int, d_state: int = 16, use_4way_ssm: bool = True):
        super().__init__()
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.use_4way_ssm = bool(use_4way_ssm)

        self.in_proj = nn.Linear(self.d_model, self.d_model * 2 + self.d_state)
        self.dt_up = nn.Linear(self.d_state, self.d_model, bias=True)
        self.gain_h_up = nn.Linear(self.d_state, self.d_model, bias=False)
        self.gain_v_up = nn.Linear(self.d_state, self.d_model, bias=False)
        with torch.no_grad():
            nn.init.normal_(self.dt_up.weight, std=0.05)
            nn.init.normal_(self.gain_h_up.weight, std=0.05)
            nn.init.normal_(self.gain_v_up.weight, std=0.05)
            # Multi-timescale pole spectrum per wavelet subband [LL, LH, HL, HH]
            if self.d_model % 4 == 0:
                c_sub = self.d_model // 4
                base_spec = torch.linspace(0.2, 2.2, c_sub)
                sub_offsets = torch.tensor([0.4, 0.0, 0.0, -0.3]).view(4, 1)
                self.dt_up.bias.copy_((base_spec.unsqueeze(0) + sub_offsets).reshape(-1))
            else:
                self.dt_up.bias.copy_(torch.linspace(0.2, 2.2, self.d_model))

        self.D = nn.Parameter(torch.zeros(self.d_model))
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.local_dwconv = nn.Conv2d(self.d_model, self.d_model, kernel_size=3, padding=1, groups=self.d_model)

        if not self.use_4way_ssm:
            self.local_conv_h = nn.Conv2d(
                self.d_model, self.d_model, kernel_size=(1, 5), padding=(0, 2), groups=self.d_model
            )
            self.local_conv_v = nn.Conv2d(
                self.d_model, self.d_model, kernel_size=(5, 1), padding=(2, 0), groups=self.d_model
            )
        else:
            self.local_conv_h = None
            self.local_conv_v = None

    def _project_gain(self, proj: nn.Linear, mod: torch.Tensor) -> torch.Tensor:
        if mod.shape[-1] == self.d_model:
            return mod
        if mod.shape[-1] == self.d_state:
            return torch.tanh(proj(mod.to(proj.weight.dtype)))
        B, ds = mod.shape
        reps = (self.d_model + ds - 1) // ds
        return mod.unsqueeze(-1).expand(B, ds, reps).reshape(B, ds * reps)[:, : self.d_model]

    def forward(
        self,
        feat: torch.Tensor,
        spectral_mod: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Apply 4-way diagonal SSM over 2D feature map `(B, d_model, H, W)` -> `(B, d_model, H, W)`."""
        B, C, _, _ = feat.shape
        x_grid = feat.permute(0, 2, 3, 1)
        u, gate, dt = self.in_proj(x_grid).split([C, C, self.d_state], dim=-1)

        u_chw = u.permute(0, 3, 1, 2)
        u = (u_chw + self.local_dwconv(u_chw)).permute(0, 2, 3, 1)

        if spectral_mod is not None:
            dt_mod = spectral_mod.get("dt_bias")
            if dt_mod is not None:
                dt = dt + dt_mod.view(B, 1, 1, self.d_state).to(dt.dtype)
        u = u * torch.sigmoid(gate)

        a = torch.sigmoid(self.dt_up(dt))
        b_mod = (1.0 - a) * u

        gh = spectral_mod.get("gain_h") if spectral_mod is not None else None
        gv = spectral_mod.get("gain_v") if spectral_mod is not None else None
        gh_c = self._project_gain(self.gain_h_up, gh) if gh is not None else None
        gv_c = self._project_gain(self.gain_v_up, gv) if gv is not None else None

        if not self.use_4way_ssm:
            b_nchw = b_mod.permute(0, 3, 1, 2)
            if (
                self.local_conv_h.weight.is_contiguous(memory_format=torch.channels_last)
                and not b_nchw.is_contiguous(memory_format=torch.channels_last)
            ):
                b_nchw = b_nchw.contiguous(memory_format=torch.channels_last)
            bh_loc = self.local_conv_h(b_nchw)
            bv_loc = self.local_conv_v(b_nchw)
            if gh_c is not None:
                bh_loc = bh_loc * (1.0 + gh_c.view(B, C, 1, 1).to(bh_loc.dtype))
            elif torch.is_grad_enabled():
                bh_loc = bh_loc + 0.0 * self.gain_h_up.weight.sum()
            if gv_c is not None:
                bv_loc = bv_loc * (1.0 + gv_c.view(B, C, 1, 1).to(bv_loc.dtype))
            elif torch.is_grad_enabled():
                bv_loc = bv_loc + 0.0 * self.gain_v_up.weight.sum()
            h_avg = (0.5 * (bh_loc + bv_loc)).permute(0, 2, 3, 1) + a * u
        else:
            gh_in = gh_c.to(b_mod.dtype) if gh_c is not None else None
            gv_in = gv_c.to(b_mod.dtype) if gv_c is not None else None
            h_avg = fused_nhwc_4way_scan(a, b_mod, gh_in, gv_in)
            if gh_c is None and torch.is_grad_enabled():
                h_avg = h_avg + 0.0 * self.gain_h_up.weight.sum()
            if gv_c is None and torch.is_grad_enabled():
                h_avg = h_avg + 0.0 * self.gain_v_up.weight.sum()

        y = self.out_proj(h_avg + self.D * u)
        return y.permute(0, 3, 1, 2)


class CoarseSpectralBlock(nn.Module):
    """Coarse-scale (`H/4 x W/4`) FiLM spatial block with real-symmetric 2D Fourier gate (Section III-C)."""

    def __init__(self, channels: int, ctrl_dim: int):
        super().__init__()
        c = int(channels)
        self.dw = nn.Conv2d(c, c, kernel_size=3, padding=1, groups=c)
        self.norm = WaveletJointNorm(c)
        self.film = nn.Linear(int(ctrl_dim), 2 * c)
        self.ffn = nn.Sequential(
            nn.Conv2d(c, c * 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(c * 2, c, kernel_size=1),
        )
        spec_mid = max(8, c // 4)
        self.spec_gate = nn.Sequential(
            nn.Conv2d(c + 1, spec_mid, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(spec_mid, c, kernel_size=1),
        )
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        nn.init.normal_(self.ffn[-1].weight, std=1e-2)
        nn.init.zeros_(self.ffn[-1].bias)
        nn.init.normal_(self.spec_gate[-1].weight, std=1e-2)
        nn.init.zeros_(self.spec_gate[-1].bias)
        self._cached_r2: torch.Tensor | None = None
        self._cached_key: tuple[int, int, torch.device] | None = None

    def _rfft_r2(self, H: int, W_half: int, W_full: int, device: torch.device) -> torch.Tensor:
        key = (H, W_full, device)
        if self._cached_r2 is None or self._cached_key != key:
            ky = torch.fft.fftfreq(H, d=0.5, device=device, dtype=torch.float32).view(1, 1, H, 1)
            kx = torch.fft.rfftfreq(W_full, d=0.5, device=device, dtype=torch.float32).view(1, 1, 1, W_half)
            r2 = (0.5 * (ky.square() + kx.square())).clamp(0.0, 1.0)
            if not torch.is_inference_mode_enabled():
                self._cached_r2 = r2
                self._cached_key = key
            return r2
        if not torch.is_inference_mode_enabled() and self._cached_r2.is_inference():
            return self._cached_r2.clone()
        return self._cached_r2

    def forward(
        self,
        x: torch.Tensor,
        ctrl_vec: torch.Tensor | None,
        is_last_stage: bool = True,
    ) -> torch.Tensor:
        B, _, H, W = x.shape
        h = self.norm(self.dw(x))
        if ctrl_vec is not None:
            gamma, beta = self.film(ctrl_vec.to(h.dtype)).chunk(2, dim=-1)
            h = h * (1.0 + gamma.view(B, -1, 1, 1)) + beta.view(B, -1, 1, 1)
        elif is_last_stage and torch.is_grad_enabled():
            h = h + 0.0 * (self.film.weight.sum() + self.film.bias.sum())
        h_ffn = self.ffn(h)

        # Keep 2D rfft2/irfft2 strictly in FP32 for autocast safety
        with _fp32_autocast(x.device):
            xf = torch.fft.rfft2(h.float(), norm="ortho")
            r2 = self._rfft_r2(H, xf.shape[-1], W, x.device).expand(B, -1, -1, -1)
            sg_in = torch.cat([torch.log1p(xf.abs()), r2], dim=1)
            sg_w = self.spec_gate[0].weight
            if sg_in.dtype != sg_w.dtype:
                sg_in = sg_in.to(sg_w.dtype)
            gain_k = (0.5 * torch.tanh(self.spec_gate(sg_in))).float()
            h_spec = torch.fft.irfft2(xf * gain_k, s=(H, W), norm="ortho").to(x.dtype)
        return x + h_ffn + h_spec


class FullResFiLMBlock(nn.Module):
    """Normalization-free full-resolution residual block with bounded FiLM conditioning (Section III-C)."""

    def __init__(self, channels: int, ctrl_dim: int, bias_free: bool = True):
        super().__init__()
        c = int(channels)
        use_b = not bool(bias_free)
        self.film = nn.Linear(int(ctrl_dim), 2 * c)
        self.conv1 = nn.Conv2d(c, c, kernel_size=3, padding=1, bias=use_b)
        self.conv2 = nn.Conv2d(c, c, kernel_size=3, padding=1, bias=use_b)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        nn.init.normal_(self.conv2.weight, std=1e-2)
        if self.conv2.bias is not None:
            nn.init.zeros_(self.conv2.bias)

    def forward(
        self,
        x: torch.Tensor,
        ctrl_vec: torch.Tensor | None = None,
        is_last_stage: bool = True,
    ) -> torch.Tensor:
        h = x
        if ctrl_vec is not None:
            g, b = self.film(ctrl_vec.to(h.dtype)).chunk(2, dim=-1)
            h = h * (1.0 + 0.5 * torch.tanh(g).view(x.shape[0], -1, 1, 1)) + 0.5 * torch.tanh(b).view(
                x.shape[0], -1, 1, 1
            )
        elif is_last_stage and torch.is_grad_enabled():
            h = h + 0.0 * (self.film.weight.sum() + self.film.bias.sum())
        return x + self.conv2(F.gelu(self.conv1(h)))


class UnmeasuredKSpaceRefiner(nn.Module):
    """Global U(1)-equivariant k-space refiner restricted strictly to unmeasured lines `(1 - M)` (Eq. 5)."""

    def __init__(self, hidden: int = 48):
        super().__init__()
        h = int(hidden)
        self.asinh_logit = nn.Parameter(torch.tensor(2.0))
        self.k_step_logit = nn.Parameter(torch.tensor(-2.0))
        self.conv1 = nn.Conv2d(5, h, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(h, h, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(h, h, kernel_size=3, padding=2, dilation=2)
        self.stage_film = nn.Linear(1, 2 * h)
        self.out_proj = nn.Conv2d(h, 2, kernel_size=3, padding=1)
        nn.init.zeros_(self.stage_film.weight)
        nn.init.zeros_(self.stage_film.bias)
        nn.init.normal_(self.out_proj.weight, std=1e-3)
        nn.init.zeros_(self.out_proj.bias)
        self._cached_kcoords: torch.Tensor | None = None
        self._cached_key: tuple[int, int, torch.device] | None = None

    def _k_coords(self, H: int, W: int, device: torch.device) -> torch.Tensor:
        key = (H, W, device)
        if self._cached_kcoords is None or self._cached_key != key:
            ky = ((torch.arange(H, device=device, dtype=torch.float32) - (H // 2)) / float(max(1, H // 2))).square().view(
                1, 1, H, 1
            )
            kx = ((torch.arange(W, device=device, dtype=torch.float32) - (W // 2)) / float(max(1, W // 2))).square().view(
                1, 1, 1, W
            )
            kc = torch.cat([ky.expand(1, 1, H, W), kx.expand(1, 1, H, W)], dim=1)
            if not torch.is_inference_mode_enabled():
                self._cached_kcoords = kc
                self._cached_key = key
            return kc
        if not torch.is_inference_mode_enabled() and self._cached_kcoords.is_inference():
            return self._cached_kcoords.clone()
        return self._cached_kcoords

    def forward(
        self,
        z_c: torch.Tensor,
        mask: torch.Tensor,
        u_g: torch.Tensor,
        stage_frac: float | torch.Tensor,
    ) -> torch.Tensor:
        """Refine complex image `z_c (B, 1, H, W)` strictly inside `(1 - M)` while keeping `M` exact."""
        with _fp32_autocast(z_c.device):
            B, _, H, W = z_c.shape
            k_z = fft2c(z_c.to(torch.complex64))
            k_inv = k_z * u_g.conj()
            mag = torch.sqrt(k_inv.real.square() + k_inv.imag.square() + 1e-12)
            alpha = F.softplus(self.asinh_logit).to(torch.float32).clamp_min(1e-3)
            comp = torch.asinh(alpha * mag) / (alpha * mag + 1e-12)
            k_comp_re = k_inv.real * comp
            k_comp_im = k_inv.imag * comp
            k_coords = self._k_coords(H, W, z_c.device).expand(B, -1, -1, -1)
            m_f = mask.to(device=z_c.device, dtype=torch.float32)
            if m_f.ndim == 2:
                m_f = m_f.view(1, 1, H, W)
            elif m_f.ndim == 3:
                m_f = m_f.unsqueeze(1)
            else:
                m_f = m_f[:, :1]
            if m_f.shape[0] == 1 and B > 1:
                m_f = m_f.expand(B, -1, -1, -1)
            inp = torch.cat([k_comp_re, k_comp_im, m_f, k_coords], dim=1)

            h = F.gelu(self.conv1(inp))
            h = h + F.gelu(self.conv2(h))
            if isinstance(stage_frac, torch.Tensor):
                sf = stage_frac.reshape(1, 1).expand(B, 1).to(dtype=inp.dtype, device=inp.device)
            else:
                sf = inp.new_full((B, 1), float(stage_frac))
            g, b = self.stage_film(sf).chunk(2, dim=-1)
            h_mod = h * (1.0 + g.view(B, -1, 1, 1)) + b.view(B, -1, 1, 1)
            h = h + F.gelu(self.conv3(h_mod))
            dk = torch.tanh(self.out_proj(h))

            local_env = F.avg_pool2d(mag, kernel_size=5, stride=1, padding=2).detach()
            k_step = F.softplus(self.k_step_logit).to(torch.float32)
            dk_c = torch.complex(dk[:, 0:1].float(), dk[:, 1:2].float()) * u_g
            k_new = k_z + (1.0 - m_f) * k_step * local_env * dk_c
            return ifft2c(k_new)


class OperatorScheduler(nn.Module):
    """Operator-Conditioned Recurrent Scheduler (Section III-B, Eq. 2-3; 73.8K params at ctrl_dim=64).

    Encodes the binary mask `M` and log-compressed sampling PSF `P = F^{-1}(M)` (Eq. 2)
    into a compact `ctrl_dim`-dimensional operator descriptor `f_op`, then updates a
    recurrent GRU state (Eq. 3) from `[f_op, 2*tau_s - 1, log(1 + r_phys)]` to emit
    bounded Restorer controls `c_prior` and Calibrator/DC controls `c_dc`.
    """

    def __init__(self, d_state: int = 16, ctrl_dim: int = 64):
        super().__init__()
        self.d_state = int(d_state)
        self.ctrl_dim = int(ctrl_dim)

        # Learnable positive gains kappa_1, kappa_2, kappa_3 initialized to 5.0 (Eq. 2)
        self.psf_scale = nn.Parameter(torch.full((3,), math.log(math.expm1(5.0)), dtype=torch.float32))

        self.op_net = nn.Sequential(
            nn.Conv2d(4, 12, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(12, 16, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 24, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        self.op_proj = nn.Sequential(
            nn.Linear(24 * 8, self.ctrl_dim),
            nn.LayerNorm(self.ctrl_dim),
        )
        self.op_conv_scale = nn.Parameter(torch.tensor(0.35, dtype=torch.float32))
        self.op_skip = nn.Sequential(
            nn.Linear(4 * (1 + 16 + 8 + 8), self.ctrl_dim),
            nn.GELU(),
            nn.Linear(self.ctrl_dim, self.ctrl_dim),
            nn.LayerNorm(self.ctrl_dim),
        )

        self.xt_net = nn.Sequential(
            nn.Linear(self.ctrl_dim + 2, self.ctrl_dim),
            nn.LayerNorm(self.ctrl_dim),
            nn.GELU(),
            nn.Linear(self.ctrl_dim, self.ctrl_dim),
        )
        self.h0 = nn.Parameter(torch.randn(1, self.ctrl_dim) * 0.05)
        self.gru = nn.GRUCell(self.ctrl_dim, self.ctrl_dim)
        self.obs_norm = nn.LayerNorm(self.ctrl_dim)

        # Controls: dt_fine(d), dt_coarse(d), gain_h(d), gain_v(d), wband_mod(4), coarse_mod(1)
        #         + rho_mod(4), rho_step_mod(1), sens_step_mod(1)
        out_dim = 4 * self.d_state + 5 + 6
        self.meta_readout = nn.Sequential(
            nn.Linear(self.ctrl_dim + 1, self.ctrl_dim),
            nn.GELU(),
            nn.Linear(self.ctrl_dim, out_dim),
        )
        nn.init.normal_(self.meta_readout[-1].weight, std=0.015)
        nn.init.zeros_(self.meta_readout[-1].bias)
        self.ctrl_log_scales = nn.Parameter(
            torch.tensor([0.0, 0.0, -0.7, -0.7, -0.7, -0.7, 0.0, 0.0, 0.0], dtype=torch.float32)
        )

    def zero_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Initial recurrent state `h_ctrl^(0)` of shape `(B, ctrl_dim)` in FP32."""
        return self.h0.to(device=device, dtype=torch.float32).expand(batch_size, -1).contiguous()

    def encode_mask(self, mask: torch.Tensor) -> torch.Tensor:
        """Encode centered binary sampling mask `M` into operator descriptor `f_op (B, ctrl_dim)` (Eq. 2)."""
        with _fp32_autocast(mask.device):
            m = mask.float()
            if m.ndim == 2:
                m = m.unsqueeze(0).unsqueeze(0)
            elif m.ndim == 3:
                m = m.unsqueeze(1)
            else:
                m = m[:, :1]
            psf = compute_sampling_psf(m)
            psf_abs = torch.sqrt(psf.real.square() + psf.imag.square() + 1e-12).to(m.dtype)
            g = F.softplus(self.psf_scale).to(m.dtype)
            inp = torch.cat(
                [
                    m,
                    torch.asinh(g[0] * psf.real.to(m.dtype)),
                    torch.asinh(g[1] * psf.imag.to(m.dtype)),
                    torch.asinh(g[2] * psf_abs),
                ],
                dim=1,
            )
            feat = self.op_net(inp)
            pooled = torch.cat(
                [
                    F.adaptive_avg_pool2d(feat, (2, 2)).flatten(1),
                    F.adaptive_max_pool2d(feat, (2, 2)).flatten(1),
                ],
                dim=1,
            )
            skip_pooled = torch.cat(
                [
                    F.adaptive_avg_pool2d(inp, (1, 1)).flatten(1),
                    F.adaptive_avg_pool2d(inp, (4, 4)).flatten(1),
                    F.adaptive_avg_pool2d(inp, (8, 1)).flatten(1),
                    F.adaptive_avg_pool2d(inp, (1, 8)).flatten(1),
                ],
                dim=1,
            )
            return self.op_skip(skip_pooled).float() + self.op_conv_scale.float() * self.op_proj(pooled).float()

    @staticmethod
    def build_stage_scalars(
        r_phys: torch.Tensor,
        stage_frac: float | torch.Tensor,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Pack centered progress `p_s = 2*tau_s - 1` and `p_phys = log(1 + r_phys)` -> `(B, 2)`."""
        if isinstance(stage_frac, torch.Tensor):
            p_t = (2.0 * stage_frac.reshape(1, 1) - 1.0).expand(batch_size, 1).to(device=device, dtype=torch.float32)
        else:
            p_t = torch.full((batch_size, 1), 2.0 * float(stage_frac) - 1.0, device=device, dtype=torch.float32)
        p_phys = torch.log1p(r_phys.to(device=device, dtype=torch.float32).clamp_min(0.0)).view(batch_size, 1)
        return torch.cat([p_t, p_phys], dim=-1)

    def forward(
        self,
        scalars: torch.Tensor,
        op_feat: torch.Tensor,
        state_prev: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor]:
        """Step the recurrent GRU state (Eq. 3) and emit bounded `(prior_ctrl, dc_ctrl, state_next)`."""
        with _fp32_autocast(scalars.device):
            B = scalars.shape[0]
            if op_feat.shape[0] == 1 and B > 1:
                op_feat = op_feat.expand(B, -1)
            xt_in = torch.cat([op_feat.float(), scalars.float()], dim=-1)
            x_t = self.xt_net(xt_in)
            state_next = self.gru(x_t, state_prev.float())
            sim = F.cosine_similarity(state_next, state_prev.float(), dim=-1, eps=1e-6).unsqueeze(-1)
            raw = self.meta_readout(torch.cat([self.obs_norm(state_next), sim.to(state_next.dtype)], dim=-1))

            d = self.d_state
            chunks = list(raw.split([d, d, d, d, 4, 1, 4, 1, 1], dim=-1))
            scales = F.softplus(self.ctrl_log_scales)
            prior_ctrl: dict[str, torch.Tensor] = {
                "dt_fine": scales[0] * torch.tanh(chunks[0]),
                "dt_coarse": scales[1] * torch.tanh(chunks[1]),
                "gain_h": scales[2] * torch.tanh(chunks[2]),
                "gain_v": scales[3] * torch.tanh(chunks[3]),
                "wband_mod": scales[4] * torch.tanh(chunks[4]),
                "coarse_mod": (scales[5] * torch.tanh(chunks[5])).squeeze(-1),
            }
            dc_ctrl: dict[str, torch.Tensor] = {
                "rho_mod": scales[6] * torch.tanh(chunks[6]),
                "rho_step_mod": (scales[7] * torch.tanh(chunks[7])).squeeze(-1),
                "sens_step_mod": (scales[8] * torch.tanh(chunks[8])).squeeze(-1),
            }
            return prior_ctrl, dc_ctrl, state_next


class WaveletSSMRestorer(nn.Module):
    """Dual-Domain Wavelet State-Space Restorer (Section III-C, Eq. 4-5; 2.51M params at C=128)."""

    def __init__(
        self,
        channels: int = 128,
        latent_ch: int = 32,
        d_state: int = 16,
        kspace_refiner_hidden: int = 48,
        use_fullres_blocks: bool = True,
        use_4way_ssm: bool = True,
        use_kspace_refiner: bool = True,
        use_perp_feedback: bool = True,
        bias_free_prior: bool = True,
        wavelet_mode: str = "haar",
    ):
        super().__init__()
        self.channels = int(channels)
        self.latent_ch = int(latent_ch)
        self.d_state = int(d_state)
        self.use_fullres_blocks = bool(use_fullres_blocks)
        self.use_4way_ssm = bool(use_4way_ssm)
        self.use_kspace_refiner = bool(use_kspace_refiner)
        self.use_perp_feedback = bool(use_perp_feedback)
        self.bias_free_prior = bool(bias_free_prior)

        wm = str(wavelet_mode).lower().strip()
        if wm not in ("haar", "pixel_unshuffle"):
            raise ValueError(f"Unsupported wavelet_mode={wavelet_mode!r}; expected 'haar' or 'pixel_unshuffle'.")
        self.wavelet_mode = wm
        self.wavelet = HaarWavelet2D()

        c = self.channels
        w_ch = 4 * c
        ctrl_dim = 2 * self.d_state + 5

        # Inputs: [x, x_hard, z_prev, x_0, Y] (10 ch) + optional |x_perp|_rss (1 ch) + H (latent_ch)
        in_ch = (11 if self.use_fullres_blocks else 10) + self.latent_ch
        self.in_proj = nn.Sequential(
            nn.Conv2d(in_ch, c, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.enc_res = (
            FullResFiLMBlock(c, ctrl_dim=ctrl_dim, bias_free=self.bias_free_prior)
            if self.use_fullres_blocks
            else None
        )
        self.dual_beta_logit = nn.Parameter(torch.tensor(0.4))

        self.w3_in_norm = WaveletJointNorm(w_ch)
        self.w3_out_norm = WaveletJointNorm(c)
        self.w2_in_norm = WaveletJointNorm(w_ch)
        self.w2_out_norm = WaveletJointNorm(c)
        self.w1_in_norm = WaveletJointNorm(w_ch)
        self.w1_out_norm = WaveletJointNorm(w_ch)

        self.global_logit = nn.Parameter(torch.full((1, c, 1, 1), -1.1))
        self.coarse_logit = nn.Parameter(torch.full((1, c, 1, 1), -1.1))
        self.subband_logits = nn.Parameter(torch.zeros(1, 4, 1, 1, 1))

        # Dedicated fine (W1) and coarse (W3/W2) 4-way diagonal SSM branches
        self.ssm = FourWaySSM2D(w_ch, d_state=self.d_state, use_4way_ssm=self.use_4way_ssm)
        self.ssm_coarse = copy.deepcopy(self.ssm)

        # H/4 coarse persistent memory H_c and real-symmetric Fourier gate
        self.coarse_mem_in = nn.Conv2d(self.latent_ch, c, kernel_size=1)
        self.coarse_block = CoarseSpectralBlock(c, ctrl_dim=ctrl_dim)
        self.to_coarse_latent = nn.Conv2d(c, self.latent_ch, kernel_size=1, bias=(not self.bias_free_prior))
        self.coarse_mem_gate = nn.Conv2d(2 * self.latent_ch, self.latent_ch, kernel_size=1)

        self.refine = nn.Sequential(
            nn.Conv2d(c * 2 + 4, c, kernel_size=1),
            nn.GELU(),
        )
        self.refine_film = nn.Linear(ctrl_dim, 2 * c)
        self.dec_res = (
            FullResFiLMBlock(c, ctrl_dim=ctrl_dim, bias_free=self.bias_free_prior)
            if self.use_fullres_blocks
            else None
        )
        self.refine_d3 = nn.Conv2d(c, c, kernel_size=3, padding=3, dilation=3, groups=c)
        self.to_img = nn.Conv2d(c, 2, kernel_size=3, padding=1, bias=(not self.bias_free_prior))
        self.to_latent = nn.Conv2d(c, self.latent_ch, kernel_size=1, bias=(not self.bias_free_prior))
        self.mem_gate = nn.Conv2d(2 * self.latent_ch, self.latent_ch, kernel_size=1)
        self.prior_step_logit = nn.Parameter(torch.tensor(-0.5))
        self.kspace_refiner = (
            UnmeasuredKSpaceRefiner(hidden=int(kspace_refiner_hidden)) if self.use_kspace_refiner else None
        )

        nn.init.normal_(self.coarse_mem_in.weight, std=0.02)
        nn.init.zeros_(self.coarse_mem_in.bias)
        nn.init.normal_(self.to_coarse_latent.weight, std=0.02)
        if self.to_coarse_latent.bias is not None:
            nn.init.zeros_(self.to_coarse_latent.bias)
        nn.init.normal_(self.coarse_mem_gate.weight, std=0.02)
        nn.init.zeros_(self.coarse_mem_gate.bias)
        nn.init.zeros_(self.refine_film.weight)
        nn.init.zeros_(self.refine_film.bias)
        nn.init.normal_(self.to_img.weight, std=0.01)
        if self.to_img.bias is not None:
            nn.init.zeros_(self.to_img.bias)
        nn.init.normal_(self.to_latent.weight, std=0.02)
        if self.to_latent.bias is not None:
            nn.init.zeros_(self.to_latent.bias)
        nn.init.normal_(self.mem_gate.weight, std=0.02)
        nn.init.zeros_(self.mem_gate.bias)

    def forward(
        self,
        x: torch.Tensor,
        x_hard: torch.Tensor,
        z_prev: torch.Tensor,
        x_0: torch.Tensor,
        H_t: torch.Tensor,
        prior_ctrl: dict[str, torch.Tensor] | None = None,
        use_latent: bool = True,
        y_dual: torch.Tensor | None = None,
        H_coarse: torch.Tensor | None = None,
        x_perp_rss: torch.Tensor | None = None,
        is_last_stage: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Real-valued 2-channel gauge-aligned restoration step -> `(z_pred, H_next, Y_next, H_c_next)`."""
        B, C = x.shape[0], self.channels
        in_w = self.in_proj[0].weight
        in_dtype = in_w.dtype
        use_cl = in_w.is_contiguous(memory_format=torch.channels_last)

        if x.dtype != in_dtype:
            x = x.to(in_dtype)
        if x_hard.dtype != in_dtype:
            x_hard = x_hard.to(in_dtype)
        if z_prev.dtype != in_dtype:
            z_prev = z_prev.to(in_dtype)
        if x_0.dtype != in_dtype:
            x_0 = x_0.to(in_dtype)

        if use_latent:
            H_in = H_t.to(in_dtype) if H_t.dtype != in_dtype else H_t
        else:
            H_in = torch.zeros(H_t.shape, device=x.device, dtype=in_dtype)
        y_in = torch.zeros_like(x) if y_dual is None else (y_dual.to(in_dtype) if y_dual.dtype != in_dtype else y_dual)

        if self.use_fullres_blocks:
            perp_in = (
                x_perp_rss.to(in_dtype)
                if (self.use_perp_feedback and x_perp_rss is not None)
                else x.new_zeros(B, 1, x.shape[-2], x.shape[-1])
            )
            cat_in = torch.cat([x, x_hard, z_prev, x_0, y_in, perp_in, H_in], dim=1)
        else:
            cat_in = torch.cat([x, x_hard, z_prev, x_0, y_in, H_in], dim=1)
        if use_cl and not cat_in.is_contiguous(memory_format=torch.channels_last):
            cat_in = cat_in.contiguous(memory_format=torch.channels_last)
        feat = self.in_proj(cat_in)

        beta_dual = torch.sigmoid(self.dual_beta_logit).to(feat.dtype)
        y_next = beta_dual * y_in + (x - z_prev)

        mod_fine = None
        mod_coarse = None
        ctrl_vec = None
        base_sb_log = 0.5 * torch.tanh(self.subband_logits)

        if prior_ctrl is not None:
            mod_fine = {
                "dt_bias": prior_ctrl["dt_fine"],
                "gain_h": prior_ctrl["gain_h"],
                "gain_v": prior_ctrl["gain_v"],
            }
            mod_coarse = {
                "dt_bias": prior_ctrl["dt_coarse"],
                "gain_h": prior_ctrl["gain_h"],
                "gain_v": prior_ctrl["gain_v"],
            }
            c_mod = prior_ctrl["coarse_mod"].view(B, 1, 1, 1).to(feat.dtype)
            g_gate = torch.sigmoid(self.global_logit.to(feat.dtype) + c_mod)
            c_gate = torch.sigmoid(self.coarse_logit.to(feat.dtype) + c_mod)
            wb_mod = 0.6 * torch.tanh(prior_ctrl["wband_mod"]).view(B, 4, 1, 1, 1).to(feat.dtype)
            sb_w = torch.exp(base_sb_log.to(feat.dtype) + wb_mod)
            step_scale = F.softplus(self.prior_step_logit).view(1, 1, 1, 1).to(feat.dtype)
            ctrl_vec = torch.cat(
                [
                    prior_ctrl["dt_fine"],
                    prior_ctrl["dt_coarse"],
                    prior_ctrl["wband_mod"],
                    prior_ctrl["coarse_mod"].unsqueeze(-1),
                ],
                dim=-1,
            )
        else:
            g_gate = torch.sigmoid(self.global_logit).to(feat.dtype)
            c_gate = torch.sigmoid(self.coarse_logit).to(feat.dtype)
            sb_w = torch.exp(base_sb_log).to(feat.dtype)
            step_scale = F.softplus(self.prior_step_logit).view(1, 1, 1, 1).to(feat.dtype)

        if self.enc_res is not None:
            feat = self.enc_res(feat, ctrl_vec, is_last_stage=is_last_stage)

        # 3-level orthonormal 2D Haar wavelet hierarchy (W1: H/2, W2: H/4, W3: H/8)
        if self.wavelet_mode == "haar":
            down_fn, up_fn = self.wavelet.forward, self.wavelet.inverse
        else:
            down_fn, up_fn = pixel_unshuffle2, pixel_shuffle2

        w1_raw, orig_hw = down_fn(feat)
        ll1 = w1_raw[:, :C]
        w2_raw, hw1 = down_fn(ll1)
        ll2 = w2_raw[:, :C]

        if use_latent:
            hc_in = (
                H_coarse.to(ll2.dtype)
                if H_coarse is not None
                else feat.new_zeros(B, self.latent_ch, ll2.shape[-2], ll2.shape[-1])
            )
            if use_cl and not hc_in.is_contiguous(memory_format=torch.channels_last):
                hc_in = hc_in.contiguous(memory_format=torch.channels_last)
            ll2_seeded = ll2 + self.coarse_mem_in(hc_in)
        else:
            hc_in = feat.new_zeros(B, self.latent_ch, ll2.shape[-2], ll2.shape[-1])
            ll2_seeded = ll2

        w3_raw, hw2 = down_fn(ll2_seeded)
        y3_w = self.ssm_coarse(self.w3_in_norm(w3_raw), spectral_mod=mod_coarse)
        ll2_mid = ll2 + g_gate * self.w3_out_norm(up_fn(y3_w, hw2))
        ll2_c = self.coarse_block(ll2_mid, ctrl_vec, is_last_stage=is_last_stage)

        w2_in = self.w2_in_norm(torch.cat([ll2_c, w2_raw[:, C:]], dim=1))
        y2_w = self.ssm_coarse(w2_in, spectral_mod=mod_coarse)
        ll1_c = ll1 + c_gate * self.w2_out_norm(up_fn(y2_w, hw1))

        w1_in = self.w1_in_norm(torch.cat([ll1_c, w1_raw[:, C:]], dim=1))
        y1_w = self.ssm(w1_in, spectral_mod=mod_fine)
        w1_rms = torch.sqrt(y1_w.float().square().mean(dim=(1, 2, 3), keepdim=True) + self.w1_out_norm.eps)
        w1_scale = (self.w1_out_norm.weight.view(1, 4, C, 1, 1).to(y1_w.dtype) * sb_w).reshape(-1, 4 * C, 1, 1)
        y1_w_scaled = (y1_w / w1_rms.to(y1_w.dtype)) * w1_scale
        feat_q = up_fn(y1_w_scaled, orig_hw)

        ref_in = torch.cat([feat, feat_q, x, x_hard], dim=1)
        if use_cl and not ref_in.is_contiguous(memory_format=torch.channels_last):
            ref_in = ref_in.contiguous(memory_format=torch.channels_last)
        ref = self.refine(ref_in)
        if ctrl_vec is not None:
            r_g, r_b = self.refine_film(ctrl_vec.to(ref.dtype)).chunk(2, dim=-1)
            ref = ref * (1.0 + r_g.view(B, C, 1, 1)) + r_b.view(B, C, 1, 1)
        elif is_last_stage and torch.is_grad_enabled():
            ref = ref + 0.0 * (self.refine_film.weight.sum() + self.refine_film.bias.sum())
        if self.dec_res is not None:
            ref = self.dec_res(ref, ctrl_vec, is_last_stage=is_last_stage)

        # Run grouped dilated conv in NCHW to avoid NHWC cuDNN slowdown
        ref_d3_in = ref.contiguous() if use_cl else ref
        ref = ref + F.gelu(self.refine_d3(ref_d3_in))
        feat_out = feat + ref
        z_pred = x_hard + step_scale * self.to_img(feat_out)

        if use_latent:
            h_cand = self.to_latent(feat_out)
            gate_h = torch.sigmoid(self.mem_gate(torch.cat([H_in, h_cand], dim=1)))
            H_next = (1.0 - gate_h) * H_in + gate_h * h_cand

            hc_cand = self.to_coarse_latent(ll2_c)
            gate_hc = torch.sigmoid(self.coarse_mem_gate(torch.cat([hc_in, hc_cand], dim=1)))
            H_coarse_next = (1.0 - gate_hc) * hc_in + gate_hc * hc_cand
            if is_last_stage and torch.is_grad_enabled():
                z_pred = z_pred + 0.0 * (H_next.sum() + H_coarse_next.sum() + self.dual_beta_logit + y_next.sum())
        else:
            H_next = torch.zeros_like(H_in)
            H_coarse_next = torch.zeros_like(hc_in)
            if is_last_stage and torch.is_grad_enabled():
                z_pred = z_pred + 0.0 * (
                    sum(p.sum() for p in self.to_latent.parameters())
                    + sum(p.sum() for p in self.mem_gate.parameters())
                    + sum(p.sum() for p in self.coarse_mem_in.parameters())
                    + sum(p.sum() for p in self.to_coarse_latent.parameters())
                    + sum(p.sum() for p in self.coarse_mem_gate.parameters())
                    + self.dual_beta_logit
                    + y_next.sum()
                )
        return z_pred, H_next, y_next, H_coarse_next

    def step_complex(
        self,
        x_c: torch.Tensor,
        x_c0: torch.Tensor,
        x_hard_c: torch.Tensor,
        z_prev_c: torch.Tensor,
        y_dual_c: torch.Tensor,
        H_t: torch.Tensor,
        H_coarse: torch.Tensor,
        u_g: torch.Tensor,
        prior_ctrl: dict[str, torch.Tensor] | None = None,
        use_latent: bool = True,
        x_perp_rss: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        stage_frac: float | torch.Tensor = 0.0,
        *,
        x0_inv_2ch: torch.Tensor | None = None,
        y_dual_is_gauge_inv: bool = False,
        is_last_stage: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Global U(1)-aligned complex dual-domain restoration step (Section III-C)."""
        with _fp32_autocast(x_c.device):
            u_g_conj = u_g.conj()
            xc_inv = x_c * u_g_conj
            xh_inv = x_hard_c * u_g_conj
            zp_inv = z_prev_c * u_g_conj

            x_2ch = torch.cat([xc_inv.real, xc_inv.imag], dim=1)
            xh_2ch = torch.cat([xh_inv.real, xh_inv.imag], dim=1)
            zp_2ch = torch.cat([zp_inv.real, zp_inv.imag], dim=1)
            if x0_inv_2ch is not None:
                x0_2ch = x0_inv_2ch
            else:
                x0_inv = x_c0 * u_g_conj
                x0_2ch = torch.cat([x0_inv.real, x0_inv.imag], dim=1)
            if y_dual_is_gauge_inv and not torch.is_complex(y_dual_c):
                yd_2ch = y_dual_c
            else:
                yd_inv = y_dual_c * u_g_conj
                yd_2ch = torch.cat([yd_inv.real, yd_inv.imag], dim=1)

        # Neural wavelet SSM backbone runs under caller's autocast context (e.g. BF16 or FP32)
        fwd_fn = getattr(self, "_compiled_forward", None) or self.forward
        z_inv_2ch, H_next, y_next_2ch, H_coarse_next = fwd_fn(
            x_2ch,
            xh_2ch,
            zp_2ch,
            x0_2ch,
            H_t,
            prior_ctrl=prior_ctrl,
            use_latent=use_latent,
            y_dual=yd_2ch,
            H_coarse=H_coarse,
            x_perp_rss=x_perp_rss,
            is_last_stage=is_last_stage,
        )

        with _fp32_autocast(x_c.device):
            z_c = torch.complex(z_inv_2ch[:, 0:1].float(), z_inv_2ch[:, 1:2].float()) * u_g
            if self.kspace_refiner is not None and mask is not None:
                z_c = self.kspace_refiner(z_c, mask, u_g, stage_frac=stage_frac)
            if y_dual_is_gauge_inv:
                return z_c, H_next, y_next_2ch, H_coarse_next
            y_dual_next_c = torch.complex(y_next_2ch[:, 0:1].float(), y_next_2ch[:, 1:2].float()) * u_g
            return z_c, H_next, y_dual_next_c, H_coarse_next


class SphericalCoilCalibrator(nn.Module):
    """Online Unit-Sphere Coil Sensitivity Calibrator (Section III-D, Eq. 6; 5.1K params).

    Combines:
      1. `acs_refiner`: lightweight low-resolution residual refiner on Hann-tapered ACS maps
         producing `S^(0)` with exact `sum_c |S_c^(0)|^2 = 1`.
      2. `sens_net`: low-resolution (`<= 64x64`) per-stage residual estimator projecting
         updates onto the unit-sphere tangent space (Eq. 6) before renormalizing to `S^(s)`.
    """

    def __init__(
        self,
        acs_hidden: int = 16,
        sens_hidden: int = 12,
        use_u1_gauge: bool = True,
        sens_res_cap: float = 0.80,
        anneal_sens_anchor: bool = False,
    ):
        super().__init__()
        self.sens_hidden = int(sens_hidden)
        self.use_u1_gauge = bool(use_u1_gauge)
        self.sens_res_cap = max(0.0, float(sens_res_cap))
        self.anneal_sens_anchor = bool(anneal_sens_anchor)

        h_mid = max(16, int(acs_hidden))
        self.acs_refiner = nn.Sequential(
            nn.Conv2d(3, h_mid, kernel_size=3, padding=1),
            nn.GroupNorm(min(4, h_mid), h_mid),
            nn.GELU(),
            nn.Conv2d(h_mid, h_mid, kernel_size=3, dilation=2, padding=2),
            nn.GroupNorm(min(4, h_mid), h_mid),
            nn.GELU(),
            nn.Conv2d(h_mid, 2, kernel_size=3, padding=1),
        )
        nn.init.normal_(self.acs_refiner[-1].weight, std=2e-3)
        nn.init.zeros_(self.acs_refiner[-1].bias)

        self.sens_step_logit = nn.Parameter(torch.tensor(-1.7))
        self.sens_anchor_logit = nn.Parameter(torch.tensor(-2.0))
        self.sens_net = nn.Sequential(
            nn.Conv2d(4, self.sens_hidden, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(self.sens_hidden, self.sens_hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(self.sens_hidden, 2, kernel_size=3, padding=1),
        )
        nn.init.normal_(self.sens_net[-1].weight, std=1e-3)
        nn.init.zeros_(self.sens_net[-1].bias)

    def estimate_initial_maps(
        self,
        k_u: torch.Tensor,
        mask: torch.Tensor | None = None,
        coil_active: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Estimate initial unit-sphere sensitivity maps `S^(0)` `(B, Nc, H, W)` in FP32."""
        if k_u.ndim != 4 or k_u.shape[1] < 1:
            return None
        with _fp32_autocast(k_u.device):
            B, Nc, H, W = k_u.shape
            s_base, rss = estimate_acs_sensitivity_maps(k_u, mask, return_rss=True)
            if coil_active is None:
                coil_active = (k_u.real.square() + k_u.imag.square()).amax(dim=(-2, -1), keepdim=True) > 0.0

            gH, gW = max(16, min(64, H // 2)), max(16, min(64, W // 2))
            rss_norm = rss.float() / rss.float().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
            u_g: torch.Tensor | None = None
            if self.use_u1_gauge:
                u_g = global_coil_phasor(s_base.detach())
                s_in = s_base * u_g.conj()
            else:
                s_in = s_base

            inp_full = torch.stack(
                [s_in.real.float(), s_in.imag.float(), rss_norm.expand_as(s_in.real)], dim=2
            ).reshape(B * Nc, 3, H, W)
            inp_sub = F.adaptive_avg_pool2d(inp_full, (gH, gW)) if (gH, gW) != (H, W) else inp_full
            ds_sub = self.acs_refiner(inp_sub)
            ds_full = (
                F.interpolate(ds_sub.float(), size=(H, W), mode="bilinear", align_corners=False)
                if (gH, gW) != (H, W)
                else ds_sub.float()
            ).view(B, Nc, 2, H, W)
            ds_c = torch.complex(ds_full[:, :, 0].float(), ds_full[:, :, 1].float())
            if self.use_u1_gauge and u_g is not None:
                ds_c = ds_c * u_g
            ds_c = ds_c * coil_active.to(ds_c.real.dtype)

            if self.sens_res_cap > 0.0:
                ds_c = ds_c - (ds_c * s_base.conj()).sum(dim=1, keepdim=True) * s_base
                ds_r = torch.sqrt((ds_c.real.square() + ds_c.imag.square()).sum(dim=1, keepdim=True) + 1e-12)
                ds_c = ds_c * (self.sens_res_cap * torch.tanh(ds_r / self.sens_res_cap) / ds_r)

            s_full = s_base + ds_c
            norm = torch.sqrt((s_full.real.square() + s_full.imag.square()).sum(dim=1, keepdim=True) + 1e-12)
            return s_full / norm

    def refine_maps(
        self,
        sens_maps: torch.Tensor,
        x_dc_coils: torch.Tensor,
        x_ref_c: torch.Tensor,
        coil_active: torch.Tensor | None = None,
        sens_step_mod: torch.Tensor | None = None,
        sens_anchor: torch.Tensor | None = None,
        stage_frac: float | torch.Tensor = 0.0,
    ) -> torch.Tensor:
        """One online unit-sphere tangent-space sensitivity refinement step (Eq. 6)."""
        with _fp32_autocast(sens_maps.device):
            B, C, H, W = sens_maps.shape
            norm_sq = (x_ref_c.real.square() + x_ref_c.imag.square()).amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
            grad_s = (sens_maps * x_ref_c - x_dc_coils) * x_ref_c.conj() / norm_sq

            raw_inp = torch.stack(
                [sens_maps.real, sens_maps.imag, grad_s.real, grad_s.imag], dim=2
            ).reshape(B * C, 4, H, W)
            if H > 128 or W > 128:
                raw_inp = F.interpolate(raw_inp, size=(min(H, 128), min(W, 128)), mode="bilinear", align_corners=False)

            if self.use_u1_gauge:
                u_g = global_coil_phasor(sens_maps.detach())
                ur = u_g.real.expand(B, C, 1, 1).reshape(B * C, 1, 1, 1)
                ui = u_g.imag.expand(B, C, 1, 1).reshape(B * C, 1, 1, 1)
                sr, si, gr, gi = raw_inp[:, 0:1], raw_inp[:, 1:2], raw_inp[:, 2:3], raw_inp[:, 3:4]
                inp = torch.cat([sr * ur + si * ui, si * ur - sr * ui, gr * ur + gi * ui, gi * ur - gr * ui], dim=1)
            else:
                ur = ui = None
                inp = raw_inp

            ds_sub = self.sens_net(inp)
            if ur is not None and ui is not None:
                dr, di = ds_sub[:, 0:1], ds_sub[:, 1:2]
                ds_sub = torch.cat([dr * ur - di * ui, dr * ui + di * ur], dim=1)
            ds_full = F.interpolate(ds_sub, size=(H, W), mode="bilinear", align_corners=False).view(B, C, 2, H, W)
            ds_c = torch.complex(ds_full[:, :, 0].float(), ds_full[:, :, 1].float())

            # Unit-sphere tangent projection: dS_tan = dS - Re(sum_c S_c^* dS_c) S (Eq. 6)
            radial = (sens_maps.real * ds_c.real + sens_maps.imag * ds_c.imag).sum(dim=1, keepdim=True)
            ds_tan = ds_c - radial * sens_maps

            logit_eta = self.sens_step_logit.view(1, 1, 1, 1)
            if sens_step_mod is not None:
                logit_eta = logit_eta + sens_step_mod.view(B, 1, 1, 1).to(logit_eta.dtype)
            eta = torch.sigmoid(logit_eta).to(ds_tan.real.dtype)

            s_new = sens_maps + eta * ds_tan
            if sens_anchor is not None:
                anchor_w = (torch.sigmoid(self.sens_anchor_logit).to(eta.dtype) * eta).clamp(0.0, 0.5)
                if self.anneal_sens_anchor:
                    if isinstance(stage_frac, torch.Tensor):
                        anchor_w = anchor_w * (1.0 - stage_frac.to(eta.dtype)).clamp_min(0.0)
                    else:
                        anchor_w = anchor_w * max(0.0, 1.0 - float(stage_frac))
                s_new = (1.0 - anchor_w) * s_new + anchor_w * sens_anchor
            if coil_active is not None:
                s_new = s_new * coil_active.to(s_new.real.dtype)

            s_norm = torch.sqrt((s_new.real.square() + s_new.imag.square()).sum(dim=1, keepdim=True) + 1e-12)
            return s_new / s_norm

    def unused_param_zero(self) -> torch.Tensor:
        """Zero-valued scalar touching online refinement parameters for DDP/autograd safety."""
        return 0.0 * (sum(p.sum() for p in self.sens_net.parameters()) + self.sens_step_logit + self.sens_anchor_logit)


class SpectralRegularizer(nn.Module):
    """Frequency-adaptive k-space regularization field `rho^(s)(k) in [e^-8, e^4]` (Section III-D; 291 params)."""

    def __init__(
        self,
        init_rho: float = 0.08,
        rho_dens_dropout: float = 0.50,
        rho_dens_jitter: float = 0.70,
        rho_out_cap: float = 2.0,
    ):
        super().__init__()
        self.rho_dens_dropout = min(1.0, max(0.0, float(rho_dens_dropout)))
        self.rho_dens_jitter = max(0.0, float(rho_dens_jitter))
        self.rho_out_cap = max(0.0, float(rho_out_cap))

        self.log_rho = nn.Parameter(torch.tensor(float(math.log(init_rho))))
        self.delta_log_rho = nn.Parameter(torch.tensor(0.0))
        self.rho_mlp_in = nn.Conv2d(6, 16, kernel_size=1)
        self.rho_film = nn.Linear(4, 32)
        self.rho_mlp_out = nn.Conv2d(16, 1, kernel_size=1)
        nn.init.normal_(self.rho_mlp_out.weight, std=1e-2)
        nn.init.zeros_(self.rho_mlp_out.bias)
        nn.init.normal_(self.rho_film.weight, std=0.05)
        nn.init.zeros_(self.rho_film.bias)

        self._cached_coords: torch.Tensor | None = None
        self._cached_key: tuple[int, int, torch.device, torch.dtype] | None = None

    def _spectral_coords(self, H: int, W: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (H, W, device, dtype)
        if self._cached_coords is None or self._cached_key != key:
            cy_f = float(max(1, H // 2))
            cx_f = float(max(1, W // 2))
            ky = ((torch.arange(H, device=device, dtype=dtype) - (H // 2)) / cy_f).view(H, 1)
            kx = ((torch.arange(W, device=device, dtype=dtype) - (W // 2)) / cx_f).view(1, W)
            r2 = 0.5 * (ky.square() + kx.square())
            aniso = 0.5 * (ky.square() - kx.square())
            diag = ky * kx
            coords = torch.stack([r2.expand(H, W), aniso.expand(H, W), diag], dim=0).unsqueeze(0)
            if not torch.is_inference_mode_enabled():
                self._cached_coords = coords
                self._cached_key = key
            return coords
        if not torch.is_inference_mode_enabled() and self._cached_coords.is_inference():
            return self._cached_coords.clone()
        return self._cached_coords

    def precompute_spec_feat(self, mask: torch.Tensor, B: int, H: int, W: int) -> torch.Tensor:
        """Build 6-channel centered frequency feature map `[r^2, aniso, diag, M, d_mid, d_wide]`."""
        with _fp32_autocast(mask.device):
            mask_m = mask[:, :1].float() if mask.ndim == 4 else mask.float().view(1, 1, H, W)
            if mask_m.shape[0] == 1 and B > 1:
                mask_m = mask_m.expand(B, -1, -1, -1)
            dens_mid, dens_wide = smooth_mask_density_pyramid(mask_m)
            if self.training and (self.rho_dens_jitter > 0.0 or self.rho_dens_dropout > 0.0):
                if self.rho_dens_jitter > 0.0:
                    j_scale = (
                        torch.empty((B, 1, 1, 1), device=mask_m.device, dtype=dens_mid.dtype)
                        .uniform_(-self.rho_dens_jitter, self.rho_dens_jitter)
                        .exp()
                    )
                    dens_mid = dens_mid * j_scale
                    dens_wide = dens_wide * j_scale
                if self.rho_dens_dropout > 0.0:
                    keep = (torch.rand((B, 1, 1, 1), device=mask_m.device) >= self.rho_dens_dropout).to(dens_mid.dtype)
                    dens_mid = dens_mid * keep
                    dens_wide = dens_wide * keep
            coords = self._spectral_coords(H, W, mask.device, torch.float32).expand(B, -1, -1, -1)
            return torch.cat([coords, mask_m, dens_mid, dens_wide], dim=1)

    def forward(
        self,
        mask: torch.Tensor,
        stage_frac: float | torch.Tensor,
        B: int,
        H: int,
        W: int,
        dc_ctrl: dict[str, torch.Tensor] | None = None,
        spec_feat: torch.Tensor | None = None,
        h_rho_base: torch.Tensor | None = None,
        is_last_stage: bool = True,
    ) -> torch.Tensor:
        """Evaluate stage-dependent regularization map `rho^(s)(k)` with shape `(B, 1, H, W)` in FP32."""
        with _fp32_autocast(mask.device):
            if h_rho_base is not None:
                h_rho = h_rho_base
            else:
                if spec_feat is None:
                    spec_feat = self.precompute_spec_feat(mask, B, H, W)
                h_rho = self.rho_mlp_in(spec_feat)

            if dc_ctrl is not None and "rho_mod" in dc_ctrl:
                gamma_f, beta_f = self.rho_film(dc_ctrl["rho_mod"].to(h_rho.dtype)).chunk(2, dim=-1)
                h_rho = h_rho * (1.0 + gamma_f.view(B, 16, 1, 1)) + beta_f.view(B, 16, 1, 1)
            elif is_last_stage and torch.is_grad_enabled():
                h_rho = h_rho + 0.0 * (self.rho_film.weight.sum() + self.rho_film.bias.sum())

            if isinstance(stage_frac, torch.Tensor):
                sf_1 = (1.0 - stage_frac.to(dtype=self.log_rho.dtype, device=self.log_rho.device)).view(1, 1, 1, 1)
            else:
                sf_1 = 1.0 - float(stage_frac)
            base_log = self.log_rho + sf_1 * self.delta_log_rho
            if dc_ctrl is not None and "rho_step_mod" in dc_ctrl:
                base_log = base_log + dc_ctrl["rho_step_mod"].view(B, 1, 1, 1).to(h_rho.dtype)

            rho_delta = self.rho_mlp_out(F.gelu(h_rho))
            if self.rho_out_cap > 0.0:
                rho_delta = self.rho_out_cap * torch.tanh(rho_delta / self.rho_out_cap)
            log_rho_map = base_log + rho_delta
            return torch.exp(log_rho_map.clamp(-8.0, 4.0)).to(torch.float32)


__all__ = [
    "haar_dwt2",
    "haar_iwt2",
    "pixel_unshuffle2",
    "pixel_shuffle2",
    "HaarWavelet2D",
    "WaveletJointNorm",
    "FourWaySSM2D",
    "CoarseSpectralBlock",
    "FullResFiLMBlock",
    "UnmeasuredKSpaceRefiner",
    "OperatorScheduler",
    "WaveletSSMRestorer",
    "SphericalCoilCalibrator",
    "SpectralRegularizer",
]
