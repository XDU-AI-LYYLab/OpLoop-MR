"""Standalone unit and integration test suite for OpLoop-MR.

Run with either pytest or unittest from the repository root:
    pytest -v tests/test_oploop_mr.py
    python -m unittest -v tests/test_oploop_mr.py
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from oploop_mr import (  # noqa: E402
    OpLoopMR,
    OpLoopMRConfig,
    UnmeasuredKSpaceRefiner,
    build_oploop_mr,
    fft2c,
    global_coil_phasor,
)
from oploop_mr.data import (  # noqa: E402
    M4RAW_ACQUIRED_K1,
    M4RAW_ALL_MASKS,
    M4RAW_SEEN_MASKS,
    M4RAW_UNSEEN_MASKS,
    SyntheticMultiCoilDataset,
    default_center_fraction,
    make_equispaced_mask,
    make_m4raw_mask,
    sample_m4raw_online_mask,
    variable_coil_collate_fn,
)
from oploop_mr.losses import (  # noqa: E402
    CompositeReconstructionLoss,
    UnfoldingLoss,
    aggregate_m4raw_subject_metrics,
    aggregate_volume_metrics,
    compute_m4raw_slice_metrics,
    compute_nmse,
    compute_psnr,
    compute_ssim,
    compute_volume_metrics,
)


def _make_synthetic_multicoil(
    batch_size: int = 1,
    num_coils: int = 4,
    height: int = 64,
    width: int = 64,
    accel: int = 4,
    axis: str = "w",
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate a smooth multi-coil phantom `(k_u, mask, target_rss)` on CPU."""
    gen = torch.Generator().manual_seed(seed)
    yy = torch.linspace(-1.0, 1.0, height).view(1, 1, height, 1)
    xx = torch.linspace(-1.0, 1.0, width).view(1, 1, 1, width)
    img_mag = torch.exp(-2.5 * (yy**2 + xx**2)) + 0.35 * torch.exp(-18.0 * ((yy - 0.25) ** 2 + (xx + 0.2) ** 2))
    img_phase = 0.4 * yy - 0.3 * xx
    img_c = torch.polar(img_mag.expand(batch_size, 1, height, width), img_phase.expand(batch_size, 1, height, width))

    angles = torch.linspace(0.0, 2.0 * math.pi, num_coils + 1)[:-1]
    sens_list = []
    for c_idx in range(num_coils):
        cy = 0.65 * math.sin(float(angles[c_idx]))
        cx = 0.65 * math.cos(float(angles[c_idx]))
        s_mag = torch.exp(-0.9 * ((yy - cy) ** 2 + (xx - cx) ** 2))
        s_ph = 0.35 * (yy * cx - xx * cy) + 0.2 * float(c_idx)
        sens_list.append(torch.polar(s_mag, s_ph))
    sens = torch.cat(sens_list, dim=1)
    sens = sens / torch.sqrt((sens.real**2 + sens.imag**2).sum(dim=1, keepdim=True).clamp_min(1e-8))
    sens = sens.expand(batch_size, num_coils, height, width)

    coil_imgs = img_c * sens
    noise_re = 0.01 * torch.randn((batch_size, num_coils, height, width), generator=gen)
    noise_im = 0.01 * torch.randn((batch_size, num_coils, height, width), generator=gen)
    k_full = fft2c(coil_imgs) + torch.complex(noise_re, noise_im)
    mask = make_equispaced_mask(height, width, accel=accel, axis=axis, as_tensor=True).unsqueeze(0).expand(
        batch_size, -1, -1, -1
    ).contiguous()
    k_u = k_full * mask
    target = torch.sqrt((coil_imgs.real**2 + coil_imgs.imag**2).sum(dim=1, keepdim=True).clamp_min(1e-12))
    return k_u.to(torch.complex64), mask.float(), target.float()


def _make_small_config(**overrides) -> OpLoopMRConfig:
    base = dict(
        channels=16,
        latent_ch=8,
        d_state=4,
        ctrl_dim=16,
        num_stages=4,
        pcg_steps=2,
        sens_hidden=8,
        kspace_refiner_hidden=16,
    )
    base.update(overrides)
    return OpLoopMRConfig(**base)


class TestOpLoopMRCore(unittest.TestCase):
    """Core architectural, physical, and mathematical invariants of OpLoop-MR."""

    def test_canonical_parameter_breakdown_and_config_roundtrip(self) -> None:
        cfg = OpLoopMRConfig(channels=128)
        model = build_oploop_mr(cfg)
        bd = model.parameter_breakdown()

        self.assertEqual(bd["total"], 2_588_047)
        self.assertEqual(bd["scheduler"], 73_788)
        self.assertEqual(bd["restorer"], 2_508_874)
        self.assertEqual(bd["calibrator_and_dc"], 5_385)
        self.assertEqual(sum(p.numel() for p in model.parameters()), bd["total"])

        cfg_rt = OpLoopMRConfig.from_dict({**model.get_config(), "unknown_extra_key": 123})
        self.assertEqual(cfg_rt.to_dict(), cfg.to_dict())

    def test_forward_and_backward_gradient_flow(self) -> None:
        torch.manual_seed(7)
        model = OpLoopMR(_make_small_config(num_stages=3)).train()
        loss_fn = UnfoldingLoss(gamma=0.15, lambda_mono=0.20)

        k_u, mask, target = _make_synthetic_multicoil(batch_size=1, num_coils=4, height=64, width=64, accel=4, seed=1)
        x_final, x_stages = model(k_u, mask, return_all_stages=True)

        self.assertEqual(tuple(x_final.shape), (1, 1, 64, 64))
        self.assertEqual(x_final.dtype, torch.float32)
        self.assertEqual(len(x_stages), 3)
        self.assertTrue(torch.isfinite(x_final).all())

        loss = loss_fn((x_final, x_stages), target, mask=mask)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        for mod_name in ("scheduler", "restorer", "calibrator", "regularizer"):
            submod = getattr(model, mod_name)
            grads = [p.grad for p in submod.parameters() if p.requires_grad and p.grad is not None]
            self.assertGreater(len(grads), 0, f"No gradients reached {mod_name}")
            for g in grads:
                self.assertTrue(torch.isfinite(g).all(), f"Non-finite gradient in {mod_name}")
            total_gnorm = sum(float(g.abs().sum().item()) for g in grads)
            self.assertGreater(total_gnorm, 0.0, f"Zero total gradient norm in {mod_name}")

    def test_spherical_csm_unit_norm_constraint(self) -> None:
        torch.manual_seed(11)
        model = OpLoopMR(_make_small_config(num_stages=4)).eval()
        k_u, mask, _ = _make_synthetic_multicoil(batch_size=2, num_coils=4, height=64, width=64, accel=8, seed=2)
        # Append a zero-padded virtual coil channel to verify active-coil masking on the unit sphere
        k_u_pad = torch.cat([k_u, torch.zeros_like(k_u[:, :1])], dim=1)

        with torch.no_grad():
            _, diag = model(k_u_pad, mask, return_diagnostics=True)

        csm_hist = diag["csm_history"]
        self.assertEqual(len(csm_hist), 5)  # S^(0) .. S^(4)
        for stage_idx, sens in enumerate(csm_hist):
            self.assertEqual(tuple(sens.shape), (2, 5, 64, 64))
            norm_sq = (sens.real**2 + sens.imag**2).sum(dim=1)
            max_err = float((norm_sq - 1.0).abs().max().item())
            self.assertLess(max_err, 1e-5, f"Unit-sphere CSM violated at stage {stage_idx}: max_err={max_err:.3e}")
            virtual_coil_max = float(sens[:, 4].abs().max().item())
            self.assertLess(virtual_coil_max, 1e-7, f"Virtual coil leaked non-zero sensitivity: {virtual_coil_max:.3e}")

    def test_unmeasured_kspace_refiner_preserves_acquired_lines(self) -> None:
        torch.manual_seed(13)
        refiner = UnmeasuredKSpaceRefiner(hidden=16).eval()
        # Amplify output projection weights so the unmeasured-line update is clearly non-trivial
        with torch.no_grad():
            refiner.out_proj.weight.mul_(50.0)
            refiner.k_step_logit.fill_(0.5)

        k_u, mask, _ = _make_synthetic_multicoil(batch_size=2, num_coils=4, height=64, width=64, accel=4, seed=3)
        z_c = torch.complex(torch.randn(2, 1, 64, 64), torch.randn(2, 1, 64, 64))
        u_g = global_coil_phasor(z_c)

        with torch.no_grad():
            z_out = refiner(z_c, mask, u_g, stage_frac=0.5)
            k_in = fft2c(z_c)
            k_out = fft2c(z_out)

        acquired_diff = ((k_out - k_in) * mask).abs().max().item()
        unmeasured_diff = ((k_out - k_in) * (1.0 - mask)).abs().max().item()
        self.assertLess(acquired_diff, 1e-6, f"Acquired k-space lines modified: max_diff={acquired_diff:.3e}")
        self.assertGreater(unmeasured_diff, 1e-4, f"Unmeasured k-space lines did not update: {unmeasured_diff:.3e}")

    def test_elastic_test_time_depth_scaling(self) -> None:
        torch.manual_seed(17)
        model = OpLoopMR(_make_small_config(num_stages=6)).eval()
        k_u, mask, _ = _make_synthetic_multicoil(batch_size=1, num_coils=4, height=64, width=64, accel=8, seed=4)

        outputs = {}
        for depth in (4, 6, 8, 10, 12):
            with torch.no_grad():
                x_out, x_stages, diag = model(
                    k_u,
                    mask,
                    num_stages=depth,
                    return_all_stages=True,
                    return_diagnostics=True,
                )
            self.assertEqual(tuple(x_out.shape), (1, 1, 64, 64))
            self.assertTrue(torch.isfinite(x_out).all())
            self.assertEqual(len(x_stages), depth)
            self.assertEqual(len(diag["r_phys"]), depth)
            self.assertEqual(len(diag["delta_rho"]), depth)
            self.assertEqual(len(diag["csm_history"]), depth + 1)
            outputs[depth] = x_out

        self.assertGreater(float((outputs[12] - outputs[4]).abs().max().item()), 1e-6)

    def test_interventional_psf_swap_override(self) -> None:
        torch.manual_seed(19)
        model = OpLoopMR(_make_small_config(num_stages=4)).eval()
        # Give scheduler readout non-zero projection variance so PSF changes visibly modulate control signals
        with torch.no_grad():
            model.scheduler.meta_readout[-1].weight.normal_(0.0, 0.25)

        k_u, mask_af4, _ = _make_synthetic_multicoil(batch_size=1, num_coils=4, height=64, width=64, accel=4, seed=5)
        mask_af12 = make_equispaced_mask(64, 64, accel=12, axis="w", as_tensor=True).unsqueeze(0)

        with torch.no_grad():
            out_nom, diag_nom = model(k_u, mask_af4, return_diagnostics=True)
            out_swap, diag_swap = model(k_u, mask_af4, scheduler_mask=mask_af12, return_diagnostics=True)

        self.assertTrue(torch.isfinite(out_swap).all())
        self.assertEqual(out_nom.shape, out_swap.shape)
        out_diff = float((out_swap - out_nom).abs().max().item())
        drho_diff = max(
            float((a - b).abs().max().item()) for a, b in zip(diag_swap["delta_rho"], diag_nom["delta_rho"])
        )
        self.assertGreater(out_diff, 1e-6, "Interventional scheduler_mask swap had no effect on output")
        self.assertGreater(drho_diff, 1e-6, "Interventional scheduler_mask swap had no effect on delta_rho")

    def test_table_iv_ablation_toggles(self) -> None:
        torch.manual_seed(23)
        k_u, mask, _ = _make_synthetic_multicoil(batch_size=1, num_coils=4, height=48, width=48, accel=4, seed=6)
        base_params = OpLoopMR(_make_small_config(num_stages=2)).parameter_breakdown()["total"]

        ablation_cases = [
            {"use_spherical_csm": False},
            {"use_pcg": False},
            {"use_scheduler": False},
            {"use_fullres_blocks": False},
            {"use_4way_ssm": False},
            {"use_latent_memory": False},
            {"use_kspace_refiner": False},
            {"use_perp_feedback": False},
            {"use_density_norm": False},
            {"wavelet_mode": "pixel_unshuffle"},
            {"bias_free_prior": False},
        ]
        for overrides in ablation_cases:
            with self.subTest(overrides=overrides):
                cfg = _make_small_config(num_stages=2, **overrides)
                m = OpLoopMR(cfg).eval()
                with torch.no_grad():
                    y = m(k_u, mask)
                self.assertEqual(tuple(y.shape), (1, 1, 48, 48))
                self.assertTrue(torch.isfinite(y).all())
                if overrides.get("use_scheduler") is False:
                    self.assertEqual(m.parameter_breakdown()["scheduler"], 0)
                    self.assertLess(m.parameter_breakdown()["total"], base_params)
                if overrides.get("use_kspace_refiner") is False:
                    self.assertLess(m.parameter_breakdown()["total"], base_params)


class TestLossesMetricsAndData(unittest.TestCase):
    """Verification of Eq. (8) losses, FP32 metrics, masks, and variable-coil collation."""

    def test_losses_and_fp32_metrics(self) -> None:
        torch.manual_seed(29)
        target = torch.rand(2, 1, 64, 64, dtype=torch.float32) + 0.05
        mask = make_equispaced_mask(64, 64, accel=8, axis="w", as_tensor=True).unsqueeze(0).expand(2, -1, -1, -1)
        stages = [
            (target + (0.25 / (s + 1)) * torch.randn_like(target)).clamp_min(0.0).requires_grad_(True)
            for s in range(4)
        ]

        rec_loss = CompositeReconstructionLoss(ssim_weight=0.20, freq_weight=0.03, extra_rmse_weight=0.50)
        unfold_loss = UnfoldingLoss(rec_loss=rec_loss, gamma=0.15, lambda_mono=0.20, batched=True)

        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            l_single = rec_loss(stages[-1], target, mask=mask)
            l_total, comps = unfold_loss((stages[-1], stages), target, mask=mask, return_components=True)

        self.assertEqual(l_single.dtype, torch.float32)
        self.assertEqual(l_total.dtype, torch.float32)
        self.assertTrue(torch.isfinite(l_single))
        self.assertTrue(torch.isfinite(l_total))
        for key in ("total", "weighted_rec", "final_rec", "mono"):
            self.assertIn(key, comps)
            self.assertTrue(math.isfinite(float(comps[key])))
        l_total.backward()
        self.assertTrue(all(s.grad is not None and torch.isfinite(s.grad).all() for s in stages))

        # Exact analytic metric checks
        rng = np.random.default_rng(0)
        gt = rng.uniform(0.1, 1.0, size=(3, 48, 48)).astype(np.float32)
        self.assertAlmostEqual(compute_ssim(gt[0], gt[0]), 1.0, places=6)
        self.assertAlmostEqual(compute_nmse(gt[0], gt[0]), 0.0, places=7)

        eps = 0.01
        pred_shifted = gt + eps
        expected_psnr = 20.0 * math.log10(float(gt.max()) / eps)
        self.assertAlmostEqual(compute_psnr(pred_shifted, gt), expected_psnr, places=4)

        vol_m = compute_volume_metrics(pred_shifted, gt)
        self.assertAlmostEqual(vol_m["psnr_vol"], expected_psnr, places=4)
        self.assertGreater(vol_m["ssim_vol"], 0.99)
        agg_v = aggregate_volume_metrics([vol_m, vol_m])
        self.assertEqual(agg_v["num_volumes"], 2)
        self.assertAlmostEqual(agg_v["psnr_vol"], vol_m["psnr_vol"], places=5)

        brain = np.zeros((48, 48), dtype=bool)
        brain[8:40, 8:40] = True
        m4_slice = compute_m4raw_slice_metrics(pred_shifted[0], gt[0], brain_mask=brain)
        for key in ("psnr_roi", "ssim_roi", "nmse_roi", "psnr_full", "ssim_full", "nmse_full"):
            self.assertIn(key, m4_slice)
            self.assertTrue(math.isfinite(m4_slice[key]))
        agg_m4 = aggregate_m4raw_subject_metrics(
            [{"subject": "S01", "contrast": "T1", **m4_slice}, {"subject": "S02", "contrast": "T2", **m4_slice}]
        )
        self.assertEqual(agg_m4["n_subjects"], 2)
        self.assertEqual(agg_m4["n_slices"], 2)

    def test_masks_acs_sweeps_and_variable_coil_collation(self) -> None:
        # Equispaced 4x/8x/12x center fractions
        self.assertAlmostEqual(default_center_fraction(4), 0.08)
        self.assertAlmostEqual(default_center_fraction(8), 0.04)
        self.assertAlmostEqual(default_center_fraction(12), 0.02)

        prev_density = 1.0
        for accel in (4, 8, 12):
            m_w = make_equispaced_mask(160, 160, accel=accel, axis="w")
            m_h = make_equispaced_mask(320, 320, accel=accel, axis="h")
            self.assertEqual(m_w.shape, (1, 160, 160))
            self.assertEqual(m_h.shape, (1, 320, 320))
            self.assertTrue(set(np.unique(m_w)).issubset({0.0, 1.0}))
            density = float(m_w.mean())
            self.assertLess(density, prev_density)
            prev_density = density

        # Explicit ACS line sweep monotonicity
        acs_counts = []
        for acs in (4, 6, 8, 12, 16, 24):
            m = make_equispaced_mask(160, 160, accel=8, acs_lines=acs, axis="w")
            acs_counts.append(int(m[0, 0, :].sum()))
        self.assertEqual(acs_counts, sorted(acs_counts))
        self.assertGreater(acs_counts[-1], acs_counts[0])

        # M4Raw 13 seen + 5 unseen = 18 deterministic masks strictly inside acquired lines [30, 224]
        self.assertEqual(len(M4RAW_SEEN_MASKS), 13)
        self.assertEqual(len(M4RAW_UNSEEN_MASKS), 5)
        self.assertEqual(len(M4RAW_ALL_MASKS), 18)
        self.assertEqual(M4RAW_UNSEEN_MASKS, ("vd5x", "eq7x", "eq8x4", "rand10x", "rand16x"))
        min_k1, max_k1 = min(M4RAW_ACQUIRED_K1), max(M4RAW_ACQUIRED_K1)

        for name in M4RAW_ALL_MASKS:
            m1, meta = make_m4raw_mask(name, return_meta=True, as_tensor=False)
            m2 = make_m4raw_mask(name, as_tensor=False)
            self.assertEqual(m1.shape, (1, 256, 256))
            np.testing.assert_array_equal(m1, m2)
            active_cols = np.where(m1[0, 0, :] > 0.5)[0]
            self.assertGreater(len(active_cols), 0)
            self.assertGreaterEqual(int(active_cols.min()), min_k1, f"Mask {name} sampled below acquired k1")
            self.assertLessEqual(int(active_cols.max()), max_k1, f"Mask {name} sampled above acquired k1")
            self.assertEqual(int(meta["n_sampled"]), len(active_cols))
            self.assertEqual(meta["sampled_lines"], [int(i) for i in active_cols])

        m_online = sample_m4raw_online_mask(np.random.default_rng(123), as_tensor=True)
        self.assertEqual(tuple(m_online.shape), (1, 256, 256))

        # Variable-coil collation zero-pads smaller coil count cleanly
        ds4 = SyntheticMultiCoilDataset(num_volumes=1, slices_per_volume=1, num_coils=4, image_size=(32, 32), seed=1)
        ds6 = SyntheticMultiCoilDataset(num_volumes=1, slices_per_volume=1, num_coils=6, image_size=(32, 32), seed=2)
        batch = variable_coil_collate_fn([ds4[0], ds6[0]])
        self.assertEqual(tuple(batch["k_u"].shape), (2, 6, 32, 32))
        self.assertEqual(float(batch["k_u"][0, 4:].abs().max().item()), 0.0)


class TestCLISmokeEndToEnd(unittest.TestCase):
    """End-to-end subprocess CLI smoke test of scripts/train.py -> scripts/eval.py."""

    def test_train_then_eval_and_probes_smoke(self) -> None:
        with tempfile.TemporaryDirectory(prefix="oploop_mr_smoke_") as tmpdir:
            out_dir = Path(tmpdir) / "run"
            eval_json = Path(tmpdir) / "eval.json"

            train_cmd = [
                sys.executable,
                str(REPO_ROOT / "scripts" / "train.py"),
                "--synthetic-smoke",
                "--dataset",
                "ocmr",
                "--channels",
                "16",
                "--latent-ch",
                "8",
                "--d-state",
                "4",
                "--ctrl-dim",
                "16",
                "--pcg-steps",
                "2",
                "--train-depths",
                "2,3",
                "--eval-stages",
                "2",
                "--max-steps",
                "2",
                "--batch-size",
                "2",
                "--eval-batch-size",
                "2",
                "--num-workers",
                "0",
                "--smoke-image-size",
                "48",
                "--smoke-coils",
                "4",
                "--device",
                "cpu",
                "--output-dir",
                str(out_dir),
            ]
            tr = subprocess.run(train_cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=180)
            self.assertEqual(tr.returncode, 0, f"train.py failed:\nSTDOUT:\n{tr.stdout}\nSTDERR:\n{tr.stderr}")

            for fname in ("best.pt", "last.pt", "config.json", "metrics.json"):
                self.assertTrue((out_dir / fname).is_file(), f"Missing training artifact: {fname}")

            eval_cmd = [
                sys.executable,
                str(REPO_ROOT / "scripts" / "eval.py"),
                "--checkpoint",
                str(out_dir / "best.pt"),
                "--synthetic-smoke",
                "--stages",
                "2,4",
                "--batch-size",
                "2",
                "--device",
                "cpu",
                "--output-json",
                str(eval_json),
            ]
            ev = subprocess.run(eval_cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=180)
            self.assertEqual(ev.returncode, 0, f"eval.py failed:\nSTDOUT:\n{ev.stdout}\nSTDERR:\n{ev.stderr}")
            self.assertTrue(eval_json.is_file(), "eval.py did not emit output JSON")

            payload = json.loads(eval_json.read_text(encoding="utf-8"))
            self.assertEqual(payload["stages"], [2, 4])
            self.assertIn("results_by_stage", payload)
            self.assertIn("T=2", payload["results_by_stage"])
            self.assertIn("T=4", payload["results_by_stage"])

            probe_json = Path(tmpdir) / "probe.json"
            probe_cmd = [
                sys.executable,
                str(REPO_ROOT / "scripts" / "eval.py"),
                "--checkpoint",
                str(out_dir / "best.pt"),
                "--synthetic-smoke",
                "--stages",
                "2,4",
                "--batch-size",
                "2",
                "--probe-csm-rphys",
                "--probe-max-slices-per-vol",
                "2",
                "--probe-psf-swap",
                "af4",
                "--device",
                "cpu",
                "--output-json",
                str(probe_json),
            ]
            pr = subprocess.run(probe_cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=180)
            self.assertEqual(pr.returncode, 0, f"eval.py probes failed:\nSTDOUT:\n{pr.stdout}\nSTDERR:\n{pr.stderr}")
            probe_payload = json.loads(probe_json.read_text(encoding="utf-8"))
            self.assertIn("probe_csm_rphys", probe_payload)
            self.assertIn("T=2", probe_payload["probe_csm_rphys"])
            self.assertEqual(len(probe_payload["probe_csm_rphys"]["T=2"]["csm_rel_l2_mean"]), 3)
            self.assertEqual(len(probe_payload["probe_csm_rphys"]["T=4"]["r_phys_mean"]), 4)
            self.assertIn("probe_psf_swap", probe_payload)
            self.assertIn("baseline", probe_payload["probe_psf_swap"])
            self.assertIn("swapped", probe_payload["probe_psf_swap"])


if __name__ == "__main__":
    unittest.main()
