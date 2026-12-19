"""OpLoop-MR: Operator-Conditioned Weight-Shared Unfolding Solver (Section III).

Coordinates the Operator-Conditioned Scheduler, Dual-Domain Wavelet State-Space
Restorer, Online Spherical Coil Sensitivity Calibrator, Adaptive Spectral
Regularizer, and Preconditioned CG across `T` weight-shared unfolding stages.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any

import torch
import torch.nn as nn
import torch.utils.checkpoint as torch_ckpt

from .modules import (
    OperatorScheduler,
    SpectralRegularizer,
    SphericalCoilCalibrator,
    WaveletSSMRestorer,
    _fp32_autocast,
)
from .physics import (
    center_to_uncentered_kspace,
    complex_abs,
    compute_density_norm_scale,
    fft2_uncentered,
    global_coil_phasor,
    ifft2_uncentered,
    ortho_coil_projection,
    preconditioned_cg,
)

_STAGE_FRAC_CACHE: dict[tuple[int, torch.device], torch.Tensor] = {}


def _get_stage_fracs(num_stages: int, device: torch.device) -> torch.Tensor:
    """Cached 1D FP32 tensor of stage progress values `tau_s = (s - 1) / max(1, T - 1)`."""
    n_s = max(1, int(num_stages))
    key = (n_s, device)
    cached = _STAGE_FRAC_CACHE.get(key)
    if cached is not None:
        if not torch.is_inference_mode_enabled() and cached.is_inference():
            return cached.clone()
        return cached
    if n_s == 1:
        fracs = torch.zeros(1, device=device, dtype=torch.float32)
    else:
        fracs = torch.linspace(0.0, 1.0, n_s, device=device, dtype=torch.float32)
    if len(_STAGE_FRAC_CACHE) >= 32:
        _STAGE_FRAC_CACHE.clear()
    if not torch.is_inference_mode_enabled():
        _STAGE_FRAC_CACHE[key] = fracs
    return fracs


def set_module_channels_last(
    module: nn.Module,
    memory_format: torch.memory_format = torch.channels_last,
    exclude_submodules: tuple[str, ...] = ("kspace_refiner", "refine_d3"),
) -> nn.Module:
    """Convert 4D parameters/buffers of `module` to `memory_format`, skipping excluded submodules."""
    excluded_ids: set[int] = set()
    for ex_name in exclude_submodules:
        sub = getattr(module, ex_name, None)
        if isinstance(sub, nn.Module):
            for p in sub.parameters():
                excluded_ids.add(id(p))
            for b in sub.buffers():
                excluded_ids.add(id(b))
    with torch.no_grad():
        for p in module.parameters():
            if id(p) not in excluded_ids and p.ndim == 4:
                p.data = p.data.contiguous(memory_format=memory_format)
        for b in module.buffers():
            if id(b) not in excluded_ids and b.ndim == 4:
                b.data = b.data.contiguous(memory_format=memory_format)
    return module


@dataclass
class OpLoopMRConfig:
    """Configuration for OpLoop-MR.

    Default values define the canonical manuscript solver (`channels=128`, `T=10`,
    total `2,588,047` parameters: Scheduler `73,788`, Restorer `2,508,874`,
    Calibrator + SpectralRegularizer `5,385`).
    """

    # Core architecture dimensions
    channels: int = 128
    latent_ch: int = 32
    d_state: int = 16
    ctrl_dim: int = 64
    num_stages: int = 10
    pcg_steps: int = 3
    sens_hidden: int = 12
    kspace_refiner_hidden: int = 48
    init_rho: float = 0.08
    coil_norm: str = "l2"

    # Canonical regularization & stability settings
    bias_free_prior: bool = True
    use_u1_gauge: bool = True
    sens_res_cap: float = 0.80
    rho_out_cap: float = 2.0
    rho_dens_dropout: float = 0.50
    rho_dens_jitter: float = 0.70
    wavelet_mode: str = "haar"
    ckpt_keep_last: int | None = None

    # Controlled ablation toggles (Table IV)
    use_spherical_csm: bool = True
    use_pcg: bool = True
    use_scheduler: bool = True
    use_fullres_blocks: bool = True
    use_4way_ssm: bool = True
    use_latent_memory: bool = True
    use_kspace_refiner: bool = True
    use_perp_feedback: bool = True
    use_density_norm: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "OpLoopMRConfig":
        """Construct an `OpLoopMRConfig` from a dictionary, ignoring unknown keys."""
        valid = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in cfg.items() if k in valid}
        return cls(**filtered)


class OpLoopMR(nn.Module):
    """Operator-Conditioned Weight-Shared Unfolding Solver for Multi-Coil MRI (Section III).

    Unrolls Eq. (1) over `T` weight-shared stages coordinating:
      - `scheduler` (`OperatorScheduler`, Eq. 2-3): PSF + physical residual GRU controller;
      - `restorer` (`WaveletSSMRestorer`, Eq. 4-5): full-res FiLM + 3-level Haar 4-way SSM + k-space refiner;
      - `calibrator` (`SphericalCoilCalibrator`, Eq. 6): Hann-ACS init + online unit-sphere CSM refinement;
      - `regularizer` (`SpectralRegularizer`) & `preconditioned_cg` (Eq. 7): adaptive k-space DC solve.

    Mixed-precision safety: when invoked inside a BF16 autocast context, FFTs,
    `scheduler`, `calibrator`, `regularizer`, `ortho_coil_projection`, `preconditioned_cg`,
    and the unmeasured k-space refiner automatically execute in FP32/complex64 while
    the neural wavelet SSM backbone accelerates in BF16.
    """

    def __init__(self, config: OpLoopMRConfig | None = None):
        super().__init__()
        self.config = config if config is not None else OpLoopMRConfig()
        cfg = self.config
        if cfg.coil_norm not in ("l2", "l1_sum"):
            raise ValueError(f"Unsupported coil_norm={cfg.coil_norm!r}; expected 'l2' or 'l1_sum'.")

        self.scheduler: OperatorScheduler | None = (
            OperatorScheduler(d_state=cfg.d_state, ctrl_dim=cfg.ctrl_dim) if cfg.use_scheduler else None
        )
        self.restorer = WaveletSSMRestorer(
            channels=cfg.channels,
            latent_ch=cfg.latent_ch,
            d_state=cfg.d_state,
            kspace_refiner_hidden=cfg.kspace_refiner_hidden,
            use_fullres_blocks=cfg.use_fullres_blocks,
            use_4way_ssm=cfg.use_4way_ssm,
            use_kspace_refiner=cfg.use_kspace_refiner,
            use_perp_feedback=cfg.use_perp_feedback,
            bias_free_prior=cfg.bias_free_prior,
            wavelet_mode=cfg.wavelet_mode,
        )
        self.calibrator = SphericalCoilCalibrator(
            acs_hidden=16,
            sens_hidden=cfg.sens_hidden,
            use_u1_gauge=cfg.use_u1_gauge,
            sens_res_cap=cfg.sens_res_cap,
        )
        self.regularizer = SpectralRegularizer(
            init_rho=cfg.init_rho,
            rho_dens_dropout=cfg.rho_dens_dropout,
            rho_dens_jitter=cfg.rho_dens_jitter,
            rho_out_cap=cfg.rho_out_cap,
        )

    def get_config(self) -> dict[str, Any]:
        """Return serialized `OpLoopMRConfig` dictionary."""
        return self.config.to_dict()

    def parameter_breakdown(self) -> dict[str, int]:
        """Return exact parameter counts by module (`scheduler`, `restorer`, `calibrator`, `regularizer`, `total`)."""
        sched_p = sum(p.numel() for p in self.scheduler.parameters()) if self.scheduler is not None else 0
        rest_p = sum(p.numel() for p in self.restorer.parameters())
        calib_p = sum(p.numel() for p in self.calibrator.parameters())
        reg_p = sum(p.numel() for p in self.regularizer.parameters())
        return {
            "scheduler": sched_p,
            "restorer": rest_p,
            "calibrator": calib_p,
            "regularizer": reg_p,
            "calibrator_and_dc": calib_p + reg_p,
            "total": sched_p + rest_p + calib_p + reg_p,
        }

    def get_optimizer_param_groups(
        self, base_lr: float = 6.5e-4, weight_decay: float = 5e-3
    ) -> list[dict[str, Any]]:
        """Partition parameters into weight-decay and no-decay groups for AdamW."""
        decay_params: list[nn.Parameter] = []
        nodecay_params: list[nn.Parameter] = []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if (
                p.ndim < 2
                or name.endswith(".bias")
                or "norm" in name
                or "logit" in name
                or name.endswith(".h0")
                or "scale" in name
            ):
                nodecay_params.append(p)
            else:
                decay_params.append(p)
        groups: list[dict[str, Any]] = []
        if decay_params:
            groups.append({"params": decay_params, "lr": base_lr, "weight_decay": weight_decay})
        if nodecay_params:
            groups.append({"params": nodecay_params, "lr": base_lr, "weight_decay": 0.0})
        return groups

    def enable_fast_inference(
        self,
        use_bf16_restorer: bool = True,
        channels_last: bool = True,
        compile_restorer: bool = False,
        compile_mode: str = "default",
    ) -> "OpLoopMR":
        """Accelerate eval-time inference while keeping all physics/FFT modules strictly in FP32."""
        self.eval()
        if use_bf16_restorer:
            self.restorer.to(dtype=torch.bfloat16)
            if self.restorer.kspace_refiner is not None:
                self.restorer.kspace_refiner.to(dtype=torch.float32)
            self.restorer.coarse_block.spec_gate.to(dtype=torch.float32)
            self.calibrator.to(dtype=torch.float32)
            self.regularizer.to(dtype=torch.float32)
            if self.scheduler is not None:
                self.scheduler.to(dtype=torch.float32)
        if channels_last:
            set_module_channels_last(self.restorer, torch.channels_last, exclude_submodules=("kspace_refiner", "refine_d3"))
            if self.restorer.kspace_refiner is not None:
                set_module_channels_last(self.restorer.kspace_refiner, torch.contiguous_format, exclude_submodules=())
            set_module_channels_last(self.restorer.refine_d3, torch.contiguous_format, exclude_submodules=())
        if compile_restorer:
            object.__setattr__(
                self.restorer,
                "_compiled_forward",
                torch.compile(self.restorer.forward, mode=str(compile_mode)),
            )
        elif "_compiled_forward" in self.restorer.__dict__:
            del self.restorer.__dict__["_compiled_forward"]
        return self

    def disable_fast_inference(self) -> "OpLoopMR":
        """Restore eager FP32 NCHW execution."""
        if "_compiled_forward" in self.restorer.__dict__:
            del self.restorer.__dict__["_compiled_forward"]
        self.restorer.to(dtype=torch.float32)
        set_module_channels_last(self.restorer, torch.contiguous_format, exclude_submodules=())
        return self

    @staticmethod
    def _normalize_kspace(k_u: torch.Tensor) -> torch.Tensor:
        """Convert complex `(B, Nc, H, W)` or real/imag 5D k-space to `(B, Nc, H, W)` complex64."""
        if torch.is_complex(k_u):
            if k_u.ndim != 4:
                raise ValueError(f"Expected 4D complex k_u (B, Nc, H, W), got shape {tuple(k_u.shape)}.")
            return k_u.to(torch.complex64)
        if k_u.ndim == 5 and k_u.shape[2] == 2:
            return torch.complex(k_u[:, :, 0].float(), k_u[:, :, 1].float())
        if k_u.ndim == 5 and k_u.shape[-1] == 2:
            return torch.complex(k_u[..., 0].float(), k_u[..., 1].float())
        raise ValueError(
            f"Unsupported k_u shape {tuple(k_u.shape)}; expected complex (B, Nc, H, W) "
            "or real (B, Nc, 2, H, W) / (B, Nc, H, W, 2)."
        )

    @staticmethod
    def _normalize_mask(mask: torch.Tensor, batch_size: int, device: torch.device) -> tuple[torch.Tensor, bool]:
        """Normalize sampling mask to `(B, 1, H, W)` float32 and detect whether it is shared across batch."""
        m = mask.to(device=device, dtype=torch.float32)
        if m.ndim == 5:
            m = m.squeeze(2)
        if m.ndim == 2:
            return m.unsqueeze(0).unsqueeze(0).expand(batch_size, -1, -1, -1), True
        if m.ndim == 3:
            is_shared = m.shape[0] == 1
            m4 = m.unsqueeze(1)
            if is_shared and batch_size > 1:
                m4 = m4.expand(batch_size, -1, -1, -1)
            return m4, is_shared
        if m.ndim == 4:
            m4 = m[:, :1]
            is_shared = (m4.shape[0] == 1) or (batch_size > 1 and m4.stride(0) == 0)
            if m4.shape[0] == 1 and batch_size > 1:
                m4 = m4.expand(batch_size, -1, -1, -1)
            if not is_shared and batch_size > 1:
                is_capturing = bool(m4.is_cuda and torch.cuda.is_current_stream_capturing())
                if not is_capturing:
                    is_shared = bool((m4 == m4[:1]).all())
            return m4, is_shared
        raise ValueError(f"Unsupported mask shape {tuple(mask.shape)}; expected 2D, 3D, or 4D tensor.")

    def _readout(
        self,
        x_c: torch.Tensor,
        sens_maps: torch.Tensor | None,
        coil_active: torch.Tensor,
        return_complex: bool = False,
    ) -> torch.Tensor:
        xc = x_c
        if sens_maps is not None and self.config.coil_norm == "l1_sum":
            sens_mag = complex_abs(sens_maps) * coil_active.to(sens_maps.real.dtype)
            xc = xc * sens_mag.sum(dim=1, keepdim=True)
        if return_complex:
            return xc.to(torch.complex64).contiguous()
        return complex_abs(xc).float().contiguous()

    def _run_stage(
        self,
        x_c: torch.Tensor,
        x_c0: torch.Tensor,
        z_prev_c: torch.Tensor,
        y_dual_inv: torch.Tensor,
        H_t: torch.Tensor,
        H_coarse: torch.Tensor,
        sens_maps: torch.Tensor | None,
        sens_anchor: torch.Tensor | None,
        k_u_unc: torch.Tensor,
        mask_unc: torch.Tensor,
        k_u_masked_unc: torch.Tensor,
        mask_centered: torch.Tensor,
        coil_active: torch.Tensor,
        op_feat: torch.Tensor | None,
        u_g: torch.Tensor,
        stage_frac: torch.Tensor,
        sched_state: torch.Tensor | None,
        h_rho_base: torch.Tensor,
        x_ref_norm: torch.Tensor,
        perp_scale: torch.Tensor | None,
        x0_inv_2ch: torch.Tensor,
        k_x_coils: torch.Tensor | None,
        is_last_stage: bool,
        collect_diag: bool = False,
    ):
        cfg = self.config
        B, _, H, W = x_c.shape

        # Step 1 & 2 (FP32): Orthogonal coil projection + Operator-Conditioned Scheduler
        with _fp32_autocast(x_c.device):
            if cfg.use_fullres_blocks:
                x_hard_c, r_phys, x_perp_rss = ortho_coil_projection(
                    x_c,
                    k_u_unc,
                    mask_unc,
                    sens_maps,
                    x_c0,
                    return_perp_map=True,
                    density_norm=cfg.use_density_norm,
                    uncentered=True,
                    k_u_masked=k_u_masked_unc,
                    k_x_coils=k_x_coils,
                    x_ref_norm=x_ref_norm,
                    perp_scale=perp_scale,
                )
            else:
                x_hard_c, r_phys = ortho_coil_projection(
                    x_c,
                    k_u_unc,
                    mask_unc,
                    sens_maps,
                    x_c0,
                    return_perp_map=False,
                    density_norm=cfg.use_density_norm,
                    uncentered=True,
                    k_u_masked=k_u_masked_unc,
                    k_x_coils=k_x_coils,
                    x_ref_norm=x_ref_norm,
                    perp_scale=perp_scale,
                )
                x_perp_rss = None

            if self.scheduler is not None and sched_state is not None and op_feat is not None:
                scalars = self.scheduler.build_stage_scalars(r_phys, stage_frac, B, x_c.device)
                prior_ctrl, dc_ctrl, next_sched_state = self.scheduler(scalars, op_feat, sched_state)
            else:
                prior_ctrl, dc_ctrl, next_sched_state = None, None, sched_state

        # Step 3 (BF16-safe backbone + FP32 FFT/k-space refiner): Dual-Domain Wavelet SSM Restorer
        z_c, H_next, y_dual_next, H_coarse_next = self.restorer.step_complex(
            x_c=x_c,
            x_c0=x_c0,
            x_hard_c=x_hard_c,
            z_prev_c=z_prev_c,
            y_dual_c=y_dual_inv,
            H_t=H_t,
            H_coarse=H_coarse,
            u_g=u_g,
            prior_ctrl=prior_ctrl,
            use_latent=cfg.use_latent_memory,
            x_perp_rss=x_perp_rss,
            mask=mask_centered,
            stage_frac=stage_frac,
            x0_inv_2ch=x0_inv_2ch,
            y_dual_is_gauge_inv=True,
            is_last_stage=is_last_stage,
        )

        # Step 4 (FP32): Adaptive k-space regularization + Online spherical CSM + Preconditioned CG
        with _fp32_autocast(x_c.device):
            rho_map = self.regularizer(
                mask_unc,
                stage_frac,
                B,
                H,
                W,
                dc_ctrl=dc_ctrl,
                h_rho_base=h_rho_base,
                is_last_stage=is_last_stage,
            )
            denom_f = (mask_unc.float() + rho_map.float()).clamp_min(1e-8)
            inv_denom_f = 1.0 / denom_f

            if sens_maps is None:
                k_u_eff = k_u_masked_unc if k_u_masked_unc.shape[1] == 1 else k_u_masked_unc.mean(dim=1, keepdim=True)
                if is_last_stage and torch.is_grad_enabled():
                    k_u_eff = k_u_eff + self.calibrator.unused_param_zero()
                x_next_c = ifft2_uncentered((k_u_eff + rho_map * fft2_uncentered(z_c)) * inv_denom_f)
                next_sens = None
                k_x_next = None
            else:
                k_prior_coils = fft2_uncentered(z_c * sens_maps)
                k_rhs_coils = k_u_masked_unc + rho_map * k_prior_coils
                x_dc_coils = ifft2_uncentered(k_rhs_coils * inv_denom_f)

                if cfg.use_spherical_csm:
                    sens_step_mod = dc_ctrl.get("sens_step_mod") if dc_ctrl is not None else None
                    sens_eff = self.calibrator.refine_maps(
                        sens_maps=sens_maps,
                        x_dc_coils=x_dc_coils,
                        x_ref_c=z_c,
                        coil_active=coil_active,
                        sens_step_mod=sens_step_mod,
                        sens_anchor=sens_anchor,
                        stage_frac=stage_frac,
                    )
                    k_prior_coils = fft2_uncentered(z_c * sens_eff)
                    k_rhs_coils = k_u_masked_unc + rho_map * k_prior_coils
                    x_dc_coils = ifft2_uncentered(k_rhs_coils * inv_denom_f)
                else:
                    sens_eff = sens_maps

                x_next_c = (x_dc_coils * sens_eff.conj()).sum(dim=1, keepdim=True)
                eff_cg_steps = cfg.pcg_steps if cfg.use_pcg else 0
                k_x_next = None
                if eff_cg_steps > 0:
                    x_next_c, k_x_next = preconditioned_cg(
                        x_next_c.to(torch.complex64),
                        sens_eff.to(torch.complex64),
                        denom_f,
                        k_rhs_coils=k_rhs_coils.to(torch.complex64),
                        num_steps=eff_cg_steps,
                        uncentered=True,
                        inv_total_w=inv_denom_f,
                        return_k_x=True,
                    )

                if (not cfg.use_spherical_csm) and is_last_stage and torch.is_grad_enabled():
                    x_next_c = x_next_c + self.calibrator.unused_param_zero()
                next_sens = sens_eff

        if collect_diag:
            stage_diag = {
                "r_phys": r_phys.detach().float(),
                "prior_ctrl": prior_ctrl,
                "dc_ctrl": dc_ctrl,
            }
            return x_next_c, H_next, H_coarse_next, y_dual_next, next_sens, next_sched_state, z_c, k_x_next, stage_diag
        return x_next_c, H_next, H_coarse_next, y_dual_next, next_sens, next_sched_state, z_c, k_x_next

    def _run_stage_ckpt(
        self,
        x_c: torch.Tensor,
        x_c0: torch.Tensor,
        z_prev_c: torch.Tensor,
        y_dual_inv: torch.Tensor,
        H_t: torch.Tensor,
        H_coarse: torch.Tensor,
        sens_maps: torch.Tensor | None,
        sens_anchor: torch.Tensor | None,
        k_u_unc: torch.Tensor,
        mask_unc: torch.Tensor,
        k_u_masked_unc: torch.Tensor,
        mask_centered: torch.Tensor,
        coil_active: torch.Tensor,
        op_feat: torch.Tensor | None,
        u_g: torch.Tensor,
        stage_frac: torch.Tensor,
        sched_state: torch.Tensor | None,
        h_rho_base: torch.Tensor,
        x_ref_norm: torch.Tensor,
        perp_scale: torch.Tensor | None,
        x0_inv_2ch: torch.Tensor,
        k_x_coils: torch.Tensor | None,
        is_last_stage: bool,
    ):
        """Positional entry point for `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`."""
        return self._run_stage(
            x_c,
            x_c0,
            z_prev_c,
            y_dual_inv,
            H_t,
            H_coarse,
            sens_maps,
            sens_anchor,
            k_u_unc,
            mask_unc,
            k_u_masked_unc,
            mask_centered,
            coil_active,
            op_feat,
            u_g,
            stage_frac,
            sched_state,
            h_rho_base,
            x_ref_norm,
            perp_scale,
            x0_inv_2ch,
            k_x_coils,
            is_last_stage,
            collect_diag=False,
        )

    def forward(
        self,
        k_u: torch.Tensor,
        mask: torch.Tensor,
        *,
        num_stages: int | None = None,
        return_all_stages: bool = False,
        return_complex: bool = False,
        return_diagnostics: bool = False,
        scheduler_mask: torch.Tensor | None = None,
    ) -> (
        torch.Tensor
        | tuple[torch.Tensor, list[torch.Tensor]]
        | tuple[torch.Tensor, dict[str, Any]]
        | tuple[torch.Tensor, list[torch.Tensor], dict[str, Any]]
    ):
        """Reconstruct a multi-coil MRI batch from undersampled centered k-space.

        Args:
            k_u: Undersampled centered multi-coil k-space, shape `(B, Nc, H, W)` complex64
                (or `(B, Nc, 2, H, W)` / `(B, Nc, H, W, 2)` real/imag).
            mask: Centered binary sampling mask, shape `(B, 1, H, W)`, `(1, 1, H, W)`,
                `(B, H, W)`, or `(H, W)`.
            num_stages: Optional test-time unfolding depth `T` override (defaults to `config.num_stages`).
            return_all_stages: If True, also return intermediate reconstructions `[x^(1), ..., x^(T)]`.
            return_complex: If True, return complex64 reconstructions instead of FP32 magnitude images.
            return_diagnostics: If True, also return a dictionary containing per-stage
                `r_phys`, `delta_rho`, `delta_s`, `eta_s`, `dt_fine`, `dt_coarse`,
                `csm_history` (`[S^(0), ..., S^(T)]`), and `x_stages` (`[x^(1), ..., x^(T)]`).
            scheduler_mask: Optional mask override fed *only* to `OperatorScheduler.encode_mask`
                for interventional PSF-swap probes while keeping `mask` intact for all physics
                and data-consistency operators.

        Returns:
            - `x_final` `(B, 1, H, W)` when `return_all_stages=False, return_diagnostics=False`;
            - `(x_final, x_stages)` when `return_all_stages=True, return_diagnostics=False`;
            - `(x_final, diagnostics)` when `return_all_stages=False, return_diagnostics=True`;
            - `(x_final, x_stages, diagnostics)` when `return_all_stages=True, return_diagnostics=True`.
        """
        cfg = self.config
        active_stages = int(num_stages) if num_stages is not None else cfg.num_stages
        if active_stages < 1:
            raise ValueError(f"num_stages must be >= 1, got {active_stages}.")

        with _fp32_autocast(k_u.device):
            k_u_c = self._normalize_kspace(k_u)
            B = int(k_u_c.shape[0])
            mask_4d, mask_is_shared = self._normalize_mask(mask, B, k_u_c.device)
            if scheduler_mask is not None:
                sched_mask_4d, sched_mask_shared = self._normalize_mask(scheduler_mask, B, k_u_c.device)
            else:
                sched_mask_4d, sched_mask_shared = mask_4d, mask_is_shared

            # Shift-free uncentered FFT layout & loop-invariant physics precomputation
            k_u_unc = center_to_uncentered_kspace(k_u_c)
            mask_unc = torch.fft.ifftshift(mask_4d, dim=(-2, -1))
            k_u_masked_unc = mask_unc * k_u_unc
            coil_active = (k_u_c.real.square() + k_u_c.imag.square()).amax(dim=(-2, -1), keepdim=True) > 0.0

            sens_maps = self.calibrator.estimate_initial_maps(k_u_c, mask_4d, coil_active=coil_active)
            sens_0 = sens_maps
            x_coils = ifft2_uncentered(k_u_unc)
            if sens_maps is None:
                x_c0 = x_coils if k_u_c.shape[1] == 1 else x_coils.mean(dim=1, keepdim=True)
            else:
                x_c0 = (x_coils * sens_maps.conj()).sum(dim=1, keepdim=True)

            u_g = (
                global_coil_phasor(x_c0.detach())
                if cfg.use_u1_gauge
                else torch.ones((B, 1, 1, 1), dtype=torch.complex64, device=x_c0.device)
            )
            _, _, H, W = x_c0.shape

            # Encode sampling operator once per forward pass
            if self.scheduler is not None:
                if sched_mask_shared and B > 1:
                    op_feat = self.scheduler.encode_mask(sched_mask_4d[:1]).expand(B, -1)
                else:
                    op_feat = self.scheduler.encode_mask(sched_mask_4d)
            else:
                op_feat = None

            per_sample_dens_aug = bool(
                self.training and (self.regularizer.rho_dens_dropout > 0.0 or self.regularizer.rho_dens_jitter > 0.0)
            )
            if mask_is_shared and B > 1 and not per_sample_dens_aug:
                spec_feat_1 = self.regularizer.precompute_spec_feat(mask_4d[:1], 1, H, W)
                h_rho_base = self.regularizer.rho_mlp_in(torch.fft.ifftshift(spec_feat_1, dim=(-2, -1))).expand(
                    B, -1, -1, -1
                )
            else:
                spec_feat = self.regularizer.precompute_spec_feat(mask_4d, B, H, W)
                h_rho_base = self.regularizer.rho_mlp_in(torch.fft.ifftshift(spec_feat, dim=(-2, -1)))

            x_ref_norm = complex_abs(x_c0).flatten(1).norm(p=2, dim=1).clamp_min(1e-6)
            perp_scale = compute_density_norm_scale(mask_unc, enabled=cfg.use_density_norm)
            sched_state = self.scheduler.zero_state(B, k_u_c.device) if self.scheduler is not None else None
            stage_fracs = _get_stage_fracs(active_stages, k_u_c.device)

            prior_w = self.restorer.in_proj[0].weight
            prior_dtype = prior_w.dtype
            prior_cl = prior_w.is_contiguous(memory_format=torch.channels_last)
            mem_fmt = torch.channels_last if prior_cl else torch.contiguous_format

            x0_inv = x_c0 * u_g.conj()
            x0_inv_2ch = torch.cat([x0_inv.real, x0_inv.imag], dim=1).to(dtype=prior_dtype)
            if prior_cl:
                x0_inv_2ch = x0_inv_2ch.contiguous(memory_format=torch.channels_last)

            H_t = torch.empty((B, cfg.latent_ch, H, W), device=k_u_c.device, dtype=prior_dtype, memory_format=mem_fmt).zero_()
            h2 = ((H + 1) // 2 + 1) // 2
            w2 = ((W + 1) // 2 + 1) // 2
            H_coarse = torch.empty(
                (B, cfg.latent_ch, h2, w2), device=k_u_c.device, dtype=prior_dtype, memory_format=mem_fmt
            ).zero_()
            y_dual_inv = torch.empty((B, 2, H, W), device=k_u_c.device, dtype=prior_dtype, memory_format=mem_fmt).zero_()

        x_c_cur = x_c0
        z_prev_c = x_c0
        k_x_coils: torch.Tensor | None = None
        stage_outputs: list[torch.Tensor] = []

        diagnostics: dict[str, Any] | None = None
        if return_diagnostics:
            diagnostics = {
                "r_phys": [],
                "delta_rho": [],
                "delta_s": [],
                "eta_s": [],
                "dt_fine": [],
                "dt_coarse": [],
                "csm_history": [sens_0.detach()] if sens_0 is not None else [],
                "x_stages": [],
            }

        need_stage_readouts = return_all_stages or return_diagnostics
        for s in range(active_stages):
            sf_t = stage_fracs[s : s + 1]
            is_last = s == active_stages - 1
            use_ckpt = (
                self.training
                and torch.is_grad_enabled()
                and cfg.ckpt_keep_last is not None
                and (not return_diagnostics)
                and s < active_stages - cfg.ckpt_keep_last
            )
            if use_ckpt:
                x_c_next, H_t, H_coarse, y_dual_inv, sens_maps, sched_state, last_z_c, k_x_coils = (
                    torch_ckpt.checkpoint(
                        self._run_stage_ckpt,
                        x_c_cur,
                        x_c0,
                        z_prev_c,
                        y_dual_inv,
                        H_t,
                        H_coarse,
                        sens_maps,
                        sens_0,
                        k_u_unc,
                        mask_unc,
                        k_u_masked_unc,
                        mask_4d,
                        coil_active,
                        op_feat,
                        u_g,
                        sf_t,
                        sched_state,
                        h_rho_base,
                        x_ref_norm,
                        perp_scale,
                        x0_inv_2ch,
                        k_x_coils,
                        is_last,
                        use_reentrant=False,
                    )
                )
                stage_diag = None
            elif return_diagnostics:
                x_c_next, H_t, H_coarse, y_dual_inv, sens_maps, sched_state, last_z_c, k_x_coils, stage_diag = (
                    self._run_stage(
                        x_c_cur,
                        x_c0,
                        z_prev_c,
                        y_dual_inv,
                        H_t,
                        H_coarse,
                        sens_maps,
                        sens_0,
                        k_u_unc,
                        mask_unc,
                        k_u_masked_unc,
                        mask_4d,
                        coil_active,
                        op_feat,
                        u_g,
                        sf_t,
                        sched_state,
                        h_rho_base,
                        x_ref_norm,
                        perp_scale,
                        x0_inv_2ch,
                        k_x_coils,
                        is_last,
                        collect_diag=True,
                    )
                )
            else:
                x_c_next, H_t, H_coarse, y_dual_inv, sens_maps, sched_state, last_z_c, k_x_coils = self._run_stage(
                    x_c_cur,
                    x_c0,
                    z_prev_c,
                    y_dual_inv,
                    H_t,
                    H_coarse,
                    sens_maps,
                    sens_0,
                    k_u_unc,
                    mask_unc,
                    k_u_masked_unc,
                    mask_4d,
                    coil_active,
                    op_feat,
                    u_g,
                    sf_t,
                    sched_state,
                    h_rho_base,
                    x_ref_norm,
                    perp_scale,
                    x0_inv_2ch,
                    k_x_coils,
                    is_last,
                    collect_diag=False,
                )
                stage_diag = None

            x_c_cur = x_c_next
            z_prev_c = last_z_c

            if need_stage_readouts:
                with _fp32_autocast(k_u_c.device):
                    stage_out = self._readout(x_c_cur, sens_maps, coil_active, return_complex=return_complex)
                stage_outputs.append(stage_out)

            if diagnostics is not None and stage_diag is not None:
                diagnostics["r_phys"].append(stage_diag["r_phys"])
                dc_ctrl = stage_diag["dc_ctrl"]
                prior_ctrl = stage_diag["prior_ctrl"]
                if dc_ctrl is not None:
                    d_rho = dc_ctrl["rho_step_mod"].detach().float()
                    d_s = dc_ctrl["sens_step_mod"].detach().float()
                else:
                    d_rho = torch.zeros(B, device=k_u_c.device, dtype=torch.float32)
                    d_s = torch.zeros(B, device=k_u_c.device, dtype=torch.float32)
                diagnostics["delta_rho"].append(d_rho)
                diagnostics["delta_s"].append(d_s)
                if cfg.use_spherical_csm:
                    eta_s = torch.sigmoid(self.calibrator.sens_step_logit.detach().float() + d_s)
                else:
                    eta_s = torch.zeros_like(d_s)
                diagnostics["eta_s"].append(eta_s)
                if prior_ctrl is not None:
                    diagnostics["dt_fine"].append(prior_ctrl["dt_fine"].detach().float())
                    diagnostics["dt_coarse"].append(prior_ctrl["dt_coarse"].detach().float())
                else:
                    zeros_ds = torch.zeros(B, cfg.d_state, device=k_u_c.device, dtype=torch.float32)
                    diagnostics["dt_fine"].append(zeros_ds)
                    diagnostics["dt_coarse"].append(zeros_ds)
                if sens_maps is not None:
                    diagnostics["csm_history"].append(sens_maps.detach())
                diagnostics["x_stages"].append(stage_outputs[-1])

        if need_stage_readouts:
            x_final = stage_outputs[-1]
        else:
            with _fp32_autocast(k_u_c.device):
                x_final = self._readout(x_c_cur, sens_maps, coil_active, return_complex=return_complex)

        if return_all_stages and return_diagnostics:
            return x_final, stage_outputs, diagnostics
        if return_diagnostics:
            return x_final, diagnostics
        if return_all_stages:
            return x_final, stage_outputs
        return x_final


def build_oploop_mr(
    config: OpLoopMRConfig | dict[str, Any] | None = None,
    **overrides: Any,
) -> OpLoopMR:
    """Instantiate `OpLoopMR` from an `OpLoopMRConfig`, dict, or keyword overrides."""
    if config is None:
        base_dict: dict[str, Any] = {}
    elif isinstance(config, OpLoopMRConfig):
        base_dict = config.to_dict()
    elif isinstance(config, dict):
        base_dict = dict(config)
    else:
        raise TypeError(f"Expected OpLoopMRConfig, dict, or None; got {type(config).__name__}.")
    base_dict.update(overrides)
    return OpLoopMR(OpLoopMRConfig.from_dict(base_dict))


__all__ = [
    "OpLoopMRConfig",
    "OpLoopMR",
    "build_oploop_mr",
    "set_module_channels_last",
]
