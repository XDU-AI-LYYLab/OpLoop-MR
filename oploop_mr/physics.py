"""Multi-coil MRI forward physics, coil-subspace projection, and preconditioned CG.

Implements the physical operators of OpLoop-MR (Section III-A & III-D):
  - Centered and shift-free uncentered orthonormal 2D FFTs (`fft2c`, `ifft2c`,
    `fft2_uncentered`, `ifft2_uncentered`).
  - Hann-windowed autocalibration (ACS) initial sensitivity estimation
    (`estimate_acs_sensitivity_maps`) with unit-sphere normalization sum_c |S_c|^2 = 1.
  - Single-FFT orthogonal coil projection (`ortho_coil_projection`) extracting
    `x_hard`, scalar physical mismatch `r_phys`, and coil-orthogonal residual
    `|x_perp|_rss` with Parseval sampling-density normalization.
  - Truncated preconditioned conjugate gradient (`preconditioned_cg`, Eq. 7)
    with k-space preconditioner Q^{-1}.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

_UNCENTERED_PHASE_CACHE: dict[tuple[int, int, torch.device, bool], torch.Tensor] = {}


def _get_uncentered_shift_phase(
    h: int, w: int, device: torch.device, inverse: bool = False
) -> torch.Tensor:
    """Cached exact shift phase mapping centered `fft2c(x)` <-> uncentered `fft2(x, norm='ortho')`.

    For even `(h, w)`, this reduces to the real `+/-1` checkerboard `(-1)^(ky + kx)`;
    for odd dimensions, it uses the exact complex linear phase ramp.
    """
    even_hw = (h % 2 == 0) and (w % 2 == 0)
    eff_inv = False if even_hw else bool(inverse)
    key = (int(h), int(w), device, eff_inv)
    cached = _UNCENTERED_PHASE_CACHE.get(key)
    if cached is not None:
        if not torch.is_inference_mode_enabled() and cached.is_inference():
            return cached.clone()
        return cached
    if even_hw:
        ky = (1.0 - 2.0 * (torch.arange(h, device=device, dtype=torch.int64) & 1).to(torch.float32)).view(1, 1, h, 1)
        kx = (1.0 - 2.0 * (torch.arange(w, device=device, dtype=torch.int64) & 1).to(torch.float32)).view(1, 1, 1, w)
        phase = (ky * kx).contiguous()
    else:
        sign = 1.0 if eff_inv else -1.0
        ky = torch.arange(h, device=device, dtype=torch.float64) * (float(h // 2) / float(h))
        kx = torch.arange(w, device=device, dtype=torch.float64) * (float(w // 2) / float(w))
        ang = (sign * 2.0 * math.pi) * (ky.view(1, 1, h, 1) + kx.view(1, 1, 1, w))
        phase = torch.complex(torch.cos(ang).to(torch.float32), torch.sin(ang).to(torch.float32)).contiguous()
    if len(_UNCENTERED_PHASE_CACHE) >= 64:
        _UNCENTERED_PHASE_CACHE.clear()
    if not torch.is_inference_mode_enabled():
        _UNCENTERED_PHASE_CACHE[key] = phase
    return phase


def fft2c(x: torch.Tensor) -> torch.Tensor:
    """Centered orthonormal 2D FFT (`(..., H, W)` real/complex -> complex k-space)."""
    if not torch.is_complex(x) and x.dtype in (torch.float16, torch.bfloat16):
        x = x.float()
    return torch.fft.fftshift(
        torch.fft.fft2(torch.fft.ifftshift(x, dim=(-2, -1)), norm="ortho"),
        dim=(-2, -1),
    )


def ifft2c(k: torch.Tensor) -> torch.Tensor:
    """Centered orthonormal 2D IFFT (`(..., H, W)` complex k-space -> complex image)."""
    if not torch.is_complex(k) and k.dtype in (torch.float16, torch.bfloat16):
        k = k.float()
    return torch.fft.fftshift(
        torch.fft.ifft2(torch.fft.ifftshift(k, dim=(-2, -1)), norm="ortho"),
        dim=(-2, -1),
    )


def fft2_uncentered(x: torch.Tensor) -> torch.Tensor:
    """Uncentered orthonormal 2D FFT (`torch.fft.fft2(..., norm='ortho')`)."""
    if not torch.is_complex(x) and x.dtype in (torch.float16, torch.bfloat16):
        x = x.float()
    return torch.fft.fft2(x, norm="ortho")


def ifft2_uncentered(k: torch.Tensor) -> torch.Tensor:
    """Uncentered orthonormal 2D IFFT (`torch.fft.ifft2(..., norm='ortho')`)."""
    if not torch.is_complex(k) and k.dtype in (torch.float16, torch.bfloat16):
        k = k.float()
    return torch.fft.ifft2(k, norm="ortho")


def center_to_uncentered_kspace(k_centered: torch.Tensor) -> torch.Tensor:
    """Convert centered `fft2c(x)` (`(..., H, W)`) to exact uncentered `fft2(x, norm='ortho')`."""
    if not torch.is_complex(k_centered) and k_centered.dtype in (torch.float16, torch.bfloat16):
        k_centered = k_centered.float()
    h, w = int(k_centered.shape[-2]), int(k_centered.shape[-1])
    phase = _get_uncentered_shift_phase(h, w, k_centered.device, inverse=False)
    if k_centered.ndim != 4:
        phase = phase.view((1,) * max(0, k_centered.ndim - 2) + (h, w))
    return torch.fft.ifftshift(k_centered, dim=(-2, -1)) * phase


def uncentered_to_center_kspace(k_uncentered: torch.Tensor) -> torch.Tensor:
    """Exact inverse of `center_to_uncentered_kspace` (`fft2` -> `fft2c`)."""
    if not torch.is_complex(k_uncentered) and k_uncentered.dtype in (torch.float16, torch.bfloat16):
        k_uncentered = k_uncentered.float()
    h, w = int(k_uncentered.shape[-2]), int(k_uncentered.shape[-1])
    phase = _get_uncentered_shift_phase(h, w, k_uncentered.device, inverse=True)
    if k_uncentered.ndim != 4:
        phase = phase.view((1,) * max(0, k_uncentered.ndim - 2) + (h, w))
    return torch.fft.fftshift(k_uncentered * phase, dim=(-2, -1))


def complex_abs(z: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Singularity-free complex magnitude `sqrt(Re^2 + Im^2 + eps)`."""
    if not torch.is_complex(z):
        return z.abs()
    return torch.sqrt(z.real.float().square() + z.imag.float().square() + eps).to(z.real.dtype)


def unit_phasor(z: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Unit-modulus complex phasor `z / |z|` with smooth fallback to `1 + 0j` where `|z| <= eps`."""
    re = z.real.float()
    im = z.imag.float()
    mag_sq = re.square() + im.square()
    mag = torch.sqrt(mag_sq + eps * eps)
    valid = mag_sq > (eps * eps)
    u_re = torch.where(valid, re / mag, torch.ones_like(re))
    u_im = torch.where(valid, im / mag, torch.zeros_like(im))
    return torch.complex(u_re, u_im)


def global_coil_phasor(z: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Peak-weighted global U(1)-equivariant unit phasor `(B, 1, 1, 1)` (Section III-C)."""
    mag = complex_abs(z, eps=eps).float()
    peak = mag.amax(dim=(-3, -2, -1), keepdim=True).clamp_min(1e-6)
    w = (mag / peak).pow(8)
    anchor = (w * z.to(torch.complex64)).sum(dim=(-3, -2, -1), keepdim=True)
    return unit_phasor(anchor).view(z.shape[0], 1, 1, 1)


def multicoil_forward(
    x: torch.Tensor,
    sens_maps: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    uncentered: bool = False,
) -> torch.Tensor:
    """Multi-coil MRI forward operator `M F(S x)`: `(B, 1, H, W)` -> `(B, Nc, H, W)` complex64."""
    fft_fn = fft2_uncentered if uncentered else fft2c
    k = fft_fn(x.to(torch.complex64) * sens_maps.to(torch.complex64))
    if mask is not None:
        k = k * mask.float()
    return k


def multicoil_adjoint(
    k: torch.Tensor,
    sens_maps: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    uncentered: bool = False,
) -> torch.Tensor:
    """Multi-coil MRI adjoint operator `S^H F^{-1}(M k)`: `(B, Nc, H, W)` -> `(B, 1, H, W)` complex64."""
    ifft_fn = ifft2_uncentered if uncentered else ifft2c
    k_eff = (k.to(torch.complex64) * mask.float()) if mask is not None else k.to(torch.complex64)
    return (ifft_fn(k_eff) * sens_maps.to(torch.complex64).conj()).sum(dim=1, keepdim=True)


def compute_sampling_psf(mask: torch.Tensor) -> torch.Tensor:
    """Compute the centered 2D sampling PSF `P = F^{-1}(M)` with shape `(B, 1, H, W)` complex64."""
    m = mask.float()
    if m.ndim == 2:
        m = m.unsqueeze(0).unsqueeze(0)
    elif m.ndim == 3:
        m = m.unsqueeze(1)
    else:
        m = m[:, :1]
    return ifft2c(m.squeeze(1).to(torch.complex64)).unsqueeze(1)


def smooth_mask_density_pyramid(mask_m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Two-scale cascaded 5x5 zero-phase low-pass sampling density estimator `(d_mid, d_wide)`."""
    d1 = mask_m
    for _ in range(4):
        d1 = F.avg_pool2d(d1, kernel_size=5, stride=1, padding=2, count_include_pad=False)
    d2 = d1
    for _ in range(4):
        d2 = F.avg_pool2d(d2, kernel_size=5, stride=1, padding=2, count_include_pad=False)
    return d1, d2


def detect_acs_bounds_1d_batch(
    active_1d: torch.Tensor, default_frac: float = 0.08
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-tensor zero-sync batched contiguous center ACS `(start, span)` detector.

    Args:
        active_1d: Boolean tensor of shape `(B, N)` indicating sampled k-space lines.
        default_frac: Fallback center fraction when the center line is unsampled.

    Returns:
        Tuple `(start, span)` of `int64` tensors with shape `(B,)`.
    """
    n = int(active_1d.shape[-1])
    c = n // 2
    fallback = max(4, min(n, min(32, int(round(n * default_frac)))))
    fallback_start = (n - fallback + 1) // 2

    is_full = active_1d.float().mean(dim=-1) >= 0.95
    center_on = active_1d[:, c]

    right_run = active_1d[:, c:].to(torch.int64).cumprod(dim=-1).sum(dim=-1)
    left_run = active_1d[:, : c + 1].flip(dims=(-1,)).to(torch.int64).cumprod(dim=-1).sum(dim=-1)
    left = c - left_run + 1
    raw_span = left_run + right_run - 1

    max_cap = min(n, 64)
    in_range = (raw_span >= 2) & (raw_span <= 64)
    span_clamped = raw_span.clamp(min=2, max=max_cap)
    start_center_on = torch.where(
        in_range,
        left,
        torch.div(n - span_clamped + 1, 2, rounding_mode="floor"),
    )
    span_center_on = torch.where(in_range, raw_span.clamp(max=n), span_clamped)

    start_nonfull = torch.where(
        center_on,
        start_center_on,
        torch.full_like(start_center_on, fallback_start),
    )
    span_nonfull = torch.where(
        center_on,
        span_center_on,
        torch.full_like(span_center_on, fallback),
    )
    start = torch.where(is_full, torch.zeros_like(start_nonfull), start_nonfull)
    span = torch.where(is_full, torch.full_like(span_nonfull, n), span_nonfull)

    span = span.clamp(max=n)
    start = start.clamp(min=0)
    start = torch.minimum(start, (n - span).clamp(min=0))
    return start, span


def build_acs_window_1d_batch(start: torch.Tensor, span: torch.Tensor, n: int) -> torch.Tensor:
    """Build batched 1D Hann-tapered ACS windows `(B, N)` clamped to `[0.05, 1.0]` inside the ACS."""
    idx = torch.arange(n, device=start.device, dtype=torch.int64).view(1, n)
    start_u = start.unsqueeze(1)
    span_u = span.unsqueeze(1)
    in_win = (idx >= start_u) & (idx < (start_u + span_u))
    pos = (idx - start_u).clamp(min=0).to(torch.float64)
    denom = (span_u - 1).clamp(min=1).to(torch.float64)
    hann = (0.5 - 0.5 * torch.cos((2.0 * math.pi) * (pos / denom))).to(torch.float32).clamp_min(0.05)
    hann = torch.where(span_u <= 1, torch.ones_like(hann), hann)
    win = torch.where(in_win, hann, torch.zeros_like(hann))
    return torch.where(span_u >= n, torch.ones_like(win), win)


def estimate_acs_sensitivity_maps(
    k_u: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    default_acs_frac: float = 0.08,
    return_rss: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Estimate smooth unit-sphere coil sensitivity maps `S^(0)` from Hann-tapered ACS lines.

    Args:
        k_u: Centered undersampled multi-coil k-space `(B, Nc, H, W)` complex64.
        mask: Optional centered binary sampling mask `(B, 1, H, W)`.
        default_acs_frac: Fallback center fraction when `mask` is omitted.
        return_rss: If True, also return the low-resolution RSS magnitude `(B, 1, H, W)`.

    Returns:
        Complex unit-sphere maps `s_base` `(B, Nc, H, W)` satisfying `sum_c |S_c|^2 = 1`,
        or `(s_base, rss)` when `return_rss=True`.
    """
    _, _, H, W = k_u.shape
    if mask is not None and mask.ndim == 4 and mask.shape[-2:] == (H, W):
        m_b = mask[:, 0]
        if m_b.shape[0] > 1 and m_b.stride(0) == 0:
            m_b = m_b[:1]
        b_m = int(m_b.shape[0])
        col_active = m_b.amax(dim=-1) > 0.5
        row_active = m_b.amax(dim=-2) > 0.5
        sy, acs_h = detect_acs_bounds_1d_batch(col_active, default_frac=default_acs_frac)
        sx, acs_w = detect_acs_bounds_1d_batch(row_active, default_frac=default_acs_frac)
        win_y = build_acs_window_1d_batch(sy, acs_h, H).view(b_m, 1, H, 1)
        win_x = build_acs_window_1d_batch(sx, acs_w, W).view(b_m, 1, 1, W)
        k_acs_full = k_u * (win_y * win_x)
    else:
        k_acs_full = torch.zeros_like(k_u)
        acs_h = min(H, max(4, min(32, int(round(H * default_acs_frac)))))
        acs_w = min(W, max(4, min(32, int(round(W * default_acs_frac)))))
        sy, sx = (H - acs_h + 1) // 2, (W - acs_w + 1) // 2
        win_y = (
            torch.ones((1, 1, H, 1), device=k_u.device, dtype=torch.float32)
            if acs_h >= H
            else torch.hann_window(acs_h, periodic=False, device=k_u.device, dtype=torch.float32)
            .clamp_min(0.05)
            .view(1, 1, acs_h, 1)
        )
        win_x = (
            torch.ones((1, 1, 1, W), device=k_u.device, dtype=torch.float32)
            if acs_w >= W
            else torch.hann_window(acs_w, periodic=False, device=k_u.device, dtype=torch.float32)
            .clamp_min(0.05)
            .view(1, 1, 1, acs_w)
        )
        k_acs_full[:, :, sy : sy + acs_h, sx : sx + acs_w] = (
            k_u[:, :, sy : sy + acs_h, sx : sx + acs_w] * (win_y * win_x)
        )
    x_low = ifft2c(k_acs_full)
    rss = torch.sqrt((x_low.real.square() + x_low.imag.square()).sum(dim=1, keepdim=True) + 1e-12)
    s_base = x_low / rss
    return (s_base, rss) if return_rss else s_base


def compute_reference_sensitivity_maps(
    k_full: torch.Tensor, hann_width: int = 32
) -> torch.Tensor:
    """Compute smooth unit-sphere reference coil maps from fully-sampled k-space `(B, Nc, H, W)`."""
    _, _, H, W = k_full.shape
    wy = torch.zeros(H, device=k_full.device, dtype=torch.float32)
    wx = torch.zeros(W, device=k_full.device, dtype=torch.float32)
    hy = min(H, int(hann_width))
    hx = min(W, int(hann_width))
    y0 = (H - hy) // 2
    x0 = (W - hx) // 2
    wy[y0 : y0 + hy] = torch.hann_window(hy, periodic=False, device=k_full.device)
    wx[x0 : x0 + hx] = torch.hann_window(hx, periodic=False, device=k_full.device)
    win = (wy[:, None] * wx[None, :]).view(1, 1, H, W)
    img_low = ifft2c(k_full.to(torch.complex64) * win)
    rss = torch.sqrt((img_low.real.square() + img_low.imag.square()).sum(dim=1, keepdim=True).clamp_min(1e-12))
    return img_low / rss


def csm_alignment_metrics(
    sens_pred: torch.Tensor, sens_ref: torch.Tensor, tissue_mask: torch.Tensor
) -> tuple[float, float]:
    """Phase-invariant unit-sphere CSM cosine alignment and relative L2 error inside `tissue_mask`.

    Args:
        sens_pred: Estimated unit-norm maps `(B, Nc, H, W)` complex.
        sens_ref: Reference unit-norm maps `(B, Nc, H, W)` complex.
        tissue_mask: Foreground mask `(B, 1, H, W)` bool or float.

    Returns:
        `(mean_cosine_alignment, relative_l2_error)`.
    """
    inner = (sens_pred.conj() * sens_ref).sum(dim=1, keepdim=True)
    cos_abs = torch.abs(inner).clamp(0.0, 1.0)
    m = tissue_mask.to(dtype=torch.float32)
    denom = m.sum().clamp_min(1.0)
    mean_cos = float((cos_abs * m).sum().item() / denom.item())
    rel_l2 = float(math.sqrt(max(0.0, (2.0 * (1.0 - cos_abs) * m).sum().item() / denom.item())))
    return mean_cos, rel_l2


def compute_density_norm_scale(
    mask: torch.Tensor,
    *,
    enabled: bool = True,
    ref_density: float | None = None,
    min_density: float = 0.01,
) -> torch.Tensor | None:
    """Parseval sampling-density normalization scale `1 / sqrt(max(mean(M), m_min))` (Section III-D)."""
    if (ref_density is None or float(ref_density) <= 0.0) and not enabled:
        return None
    m_f = mask.to(dtype=torch.float32)
    if m_f.ndim == 4:
        m_density = m_f.mean(dim=(1, 2, 3), keepdim=True).clamp_min(min_density)
    elif m_f.ndim == 3:
        m_density = m_f.mean(dim=(1, 2)).view(m_f.shape[0], 1, 1, 1).clamp_min(min_density)
    else:
        m_density = m_f.mean().view(1, 1, 1, 1).clamp_min(min_density)
    if ref_density is not None and float(ref_density) > 0.0:
        ref_t = torch.tensor(float(ref_density), device=m_f.device, dtype=torch.float32)
        return torch.sqrt(ref_t / m_density)
    return torch.rsqrt(m_density)


def ortho_coil_projection(
    x_c: torch.Tensor,
    k_u: torch.Tensor,
    mask: torch.Tensor,
    sens_maps: torch.Tensor | None,
    x_c0: torch.Tensor,
    *,
    return_perp_map: bool = False,
    density_norm: bool = True,
    ref_density: float | None = None,
    uncentered: bool = False,
    k_u_masked: torch.Tensor | None = None,
    k_x_coils: torch.Tensor | None = None,
    x_ref_norm: torch.Tensor | None = None,
    perp_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-FFT orthogonal coil projection (Section III-D).

    Under `sum_c |S_c|^2 = 1`, decomposes the k-space residual `x_res = F^{-1}(M (y - F(S x)))`
    into its coil-subspace update `x_hard = x + S^H x_res` and coil-orthogonal complement
    `x_perp = (I - S S^H) x_res`, returning `(x_hard, r_phys)` or `(x_hard, r_phys, |x_perp|_rss)`.
    """
    if x_ref_norm is None:
        x_ref_norm = complex_abs(x_c0).flatten(1).norm(p=2, dim=1).clamp_min(1e-6)

    fft_fn = fft2_uncentered if uncentered else fft2c
    ifft_fn = ifft2_uncentered if uncentered else ifft2c

    if sens_maps is not None:
        xc_f = x_c.to(torch.complex64)
        k_x = k_x_coils if k_x_coils is not None else fft_fn(xc_f * sens_maps)
        k_res = (k_u_masked - mask * k_x) if k_u_masked is not None else (mask * (k_u - k_x))
        x_res = ifft_fn(k_res)
        x_par = (x_res * sens_maps.conj()).sum(dim=1, keepdim=True)
        x_hard_c = xc_f + x_par
        x_perp = x_res - x_par * sens_maps
        x_perp_sq = (x_perp.real.square() + x_perp.imag.square()).sum(dim=1, keepdim=True)

        eff_scale = perp_scale
        if eff_scale is None:
            eff_scale = compute_density_norm_scale(mask, enabled=density_norm, ref_density=ref_density)
        r_phys = torch.sqrt(x_perp_sq.flatten(1).sum(dim=1) + 1e-12) / x_ref_norm
        if eff_scale is not None:
            r_phys = r_phys * eff_scale.view(-1)
        if return_perp_map:
            x_perp_rss = (torch.sqrt(x_perp_sq + 1e-12) - 1e-6).clamp_min(0.0)
            if eff_scale is not None:
                x_perp_rss = x_perp_rss * eff_scale
            return x_hard_c, r_phys, x_perp_rss
        return x_hard_c, r_phys

    k_cur = fft_fn(x_c.to(torch.complex64))
    k_u_eff = k_u if k_u.shape[1] == 1 else k_u.mean(dim=1, keepdim=True)
    x_hard_c = ifft_fn(mask * k_u_eff + (1.0 - mask) * k_cur)
    r_phys = torch.zeros_like(x_ref_norm)
    if return_perp_map:
        return x_hard_c, r_phys, torch.zeros_like(x_c0.real)
    return x_hard_c, r_phys


def preconditioned_cg(
    x_init: torch.Tensor,
    sens_maps: torch.Tensor,
    total_w: torch.Tensor,
    *,
    k_rhs_coils: torch.Tensor | None = None,
    rhs: torch.Tensor | None = None,
    num_steps: int = 3,
    uncentered: bool = False,
    inv_total_w: torch.Tensor | None = None,
    return_k_x: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Solve the multi-coil normal equation (Eq. 7) via `K_cg` steps of preconditioned CG.

    Solves `(S^H F^{-1} (M + rho) F S) x = rhs` using the k-space preconditioner
    `Q^{-1}(r) = S^H F^{-1} ((M + rho)^{-1} F(S r))`.

    Args:
        x_init: Initial complex iterate `(B, 1, H, W)` complex64.
        sens_maps: Unit-sphere coil maps `(B, Nc, H, W)` complex64.
        total_w: Frequency weights `M + rho` `(B, 1, H, W)` float32.
        k_rhs_coils: Optional multi-coil k-space RHS `M y + rho F(S z)` `(B, Nc, H, W)`.
        rhs: Optional image-domain RHS `(B, 1, H, W)` when `k_rhs_coils` is None.
        num_steps: Number of truncated PCG steps `K_cg`.
        uncentered: Whether `total_w` and `k_rhs_coils` are in uncentered FFT layout.
        inv_total_w: Optional precomputed `1 / (M + rho)`.
        return_k_x: If True, also return `F(S x)` for single-FFT reuse in the next stage.
    """
    fft_fn = fft2_uncentered if uncentered else fft2c
    ifft_fn = ifft2_uncentered if uncentered else ifft2c
    sens_conj = sens_maps.conj()
    inv_w = (1.0 / total_w) if inv_total_w is None else inv_total_w

    x = x_init
    k_x = fft_fn(x * sens_maps)
    if num_steps <= 0:
        return (x, k_x) if return_k_x else x

    if k_rhs_coils is not None:
        r = (ifft_fn(k_rhs_coils - total_w * k_x) * sens_conj).sum(dim=1, keepdim=True)
    elif rhs is not None:
        r = rhs - (ifft_fn(total_w * k_x) * sens_conj).sum(dim=1, keepdim=True)
    else:
        raise ValueError("Either `k_rhs_coils` or `rhs` must be provided to `preconditioned_cg`.")

    z = (ifft_fn(fft_fn(r * sens_maps) * inv_w) * sens_conj).sum(dim=1, keepdim=True)
    p = z
    rz = (r.real * z.real + r.imag * z.imag).sum(dim=(-2, -1), keepdim=True).clamp_min(0.0)

    for cg_step in range(int(num_steps)):
        k_p = fft_fn(p * sens_maps)
        ap = (ifft_fn(total_w * k_p) * sens_conj).sum(dim=1, keepdim=True)
        pap = (p.real * ap.real + p.imag * ap.imag).sum(dim=(-2, -1), keepdim=True).clamp_min(0.0)
        alpha = rz / (pap + 1e-12)
        x = x + alpha * p
        if return_k_x:
            k_x = k_x + alpha * k_p
        if cg_step == int(num_steps) - 1:
            break
        r = r - alpha * ap
        z = (ifft_fn(fft_fn(r * sens_maps) * inv_w) * sens_conj).sum(dim=1, keepdim=True)
        rz_new = (r.real * z.real + r.imag * z.imag).sum(dim=(-2, -1), keepdim=True).clamp_min(0.0)
        beta = rz_new / (rz + 1e-12)
        p = z + beta * p
        rz = rz_new

    return (x, k_x) if return_k_x else x


__all__ = [
    "fft2c",
    "ifft2c",
    "fft2_uncentered",
    "ifft2_uncentered",
    "center_to_uncentered_kspace",
    "uncentered_to_center_kspace",
    "complex_abs",
    "unit_phasor",
    "global_coil_phasor",
    "multicoil_forward",
    "multicoil_adjoint",
    "compute_sampling_psf",
    "smooth_mask_density_pyramid",
    "detect_acs_bounds_1d_batch",
    "build_acs_window_1d_batch",
    "estimate_acs_sensitivity_maps",
    "compute_reference_sensitivity_maps",
    "csm_alignment_metrics",
    "compute_density_norm_scale",
    "ortho_coil_projection",
    "preconditioned_cg",
]
