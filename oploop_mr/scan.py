"""Four-way linear-time diagonal state-space scan (Eq. 4) with optional Triton acceleration.

Implements the gain-modulated first-order linear recurrence `h_k = a_k * h_{k-1} + b_k`
along four cardinal directions `{h+, h-, v+, v-}` on `(B, H, W, C)` tensors:
  - Pure PyTorch parallel-prefix reference (`pytorch_assoc_scan`, `pytorch_nhwc_4way_scan`),
    used automatically on CPU, MPS, or environments without Triton.
  - Optional fused NHWC streaming Triton kernels on CUDA (`fused_nhwc_4way_scan`),
    recomputing hidden states on-chip in SRAM during backward to minimize activation memory.
"""
from __future__ import annotations

import inspect
from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = hasattr(tl, "associative_scan")
    if HAS_TRITON:
        try:
            _scan_fn = getattr(tl.associative_scan, "fn", tl.associative_scan)
            _HAS_TRITON_REVERSE = "reverse" in inspect.signature(_scan_fn).parameters
        except Exception:
            _HAS_TRITON_REVERSE = True
    else:
        _HAS_TRITON_REVERSE = False
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False
    _HAS_TRITON_REVERSE = False

_HAS_TRITON_OP = False
_triton_op = None
_wrap_triton = None
if HAS_TRITON:
    try:
        from torch.library import triton_op as _triton_op
        from torch.library import wrap_triton as _wrap_triton

        _HAS_TRITON_OP = True
    except Exception:
        _HAS_TRITON_OP = False
        _triton_op = None
        _wrap_triton = None


def pytorch_assoc_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact Blelloch-style parallel prefix scan for `h_0 = b_0`, `h_k = a_k * h_{k-1} + b_k`."""
    seq_len = int(a.shape[-1])
    step = 1
    while step < seq_len:
        a_curr = a[..., step:]
        a_prev = a[..., :-step]
        b_curr = b[..., step:]
        b_prev = b[..., :-step]
        b = torch.cat([b[..., :step], a_curr * b_prev + b_curr], dim=-1)
        if step * 2 < seq_len:
            a = torch.cat([a[..., :step], a_curr * a_prev], dim=-1)
        step *= 2
    return b


def pytorch_nhwc_4way_scan(
    a: torch.Tensor,
    b: torch.Tensor,
    gh: Optional[torch.Tensor] = None,
    gv: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Pure-PyTorch reference for 4-way 2D linear SSM scan on `(B, H, W, C)` tensors.

    Computes `0.25 * ((1 + gh) * (h_h+ + h_h-) + (1 + gv) * (h_v+ + h_v-))` in FP32
    and casts back to `torch.promote_types(a.dtype, b.dtype)`.
    """
    B, H, W, C = a.shape
    out_dtype = torch.promote_types(a.dtype, b.dtype)
    acc_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
    a_f = a.to(acc_dtype)
    b_f = b.to(acc_dtype)

    ah = a_f.reshape(B * H, W, C).transpose(1, 2)
    bh = b_f.reshape(B * H, W, C).transpose(1, 2)
    hh_f = pytorch_assoc_scan(ah, bh)
    hh_b = torch.flip(pytorch_assoc_scan(torch.flip(ah, dims=[-1]), torch.flip(bh, dims=[-1])), dims=[-1])
    hh = (hh_f + hh_b).transpose(1, 2).reshape(B, H, W, C)
    if gh is not None:
        hh = hh * (1.0 + gh.reshape(B, 1, 1, C).to(acc_dtype))

    av = a_f.permute(0, 2, 1, 3).reshape(B * W, H, C).transpose(1, 2)
    bv = b_f.permute(0, 2, 1, 3).reshape(B * W, H, C).transpose(1, 2)
    hv_f = pytorch_assoc_scan(av, bv)
    hv_b = torch.flip(pytorch_assoc_scan(torch.flip(av, dims=[-1]), torch.flip(bv, dims=[-1])), dims=[-1])
    hv = (hv_f + hv_b).transpose(1, 2).reshape(B, W, H, C).permute(0, 2, 1, 3)
    if gv is not None:
        hv = hv * (1.0 + gv.reshape(B, 1, 1, C).to(acc_dtype))

    out = 0.25 * (hh + hv)
    return out if out.dtype == out_dtype else out.to(out_dtype)


if HAS_TRITON:

    @triton.jit
    def _linear_scan_combine(a_left, b_left, a_right, b_right):
        return a_right * a_left, a_right * b_left + b_right

    @triton.jit
    def _linear_scan_fwd_kernel(
        A_ptr,
        B_ptr,
        H_ptr,
        M,
        L: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_L: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
        cols = tl.arange(0, BLOCK_L)[None, :]
        mask = (rows < M) & (cols < L)
        idx = rows * L + cols
        a = tl.load(A_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(B_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        _, h = tl.associative_scan((a, b), axis=1, combine_fn=_linear_scan_combine)
        tl.store(H_ptr + idx, h, mask=mask)

    @triton.jit
    def _linear_scan_bwd_kernel(
        A_ptr,
        H_ptr,
        G_ptr,
        DA_ptr,
        DB_ptr,
        M,
        L: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_L: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
        offs = tl.arange(0, BLOCK_L)[None, :]
        rev_cols = (L - 1) - offs
        row_ok = rows < M
        valid = row_ok & (rev_cols >= 0) & (rev_cols < L)
        rev_idx = rows * L + rev_cols

        g_rev = tl.load(G_ptr + rev_idx, mask=valid, other=0.0).to(tl.float32)
        a_next_valid = valid & (offs > 0)
        a_next_rev = tl.load(A_ptr + rev_idx + 1, mask=a_next_valid, other=0.0).to(tl.float32)
        _, lam_rev = tl.associative_scan((a_next_rev, g_rev), axis=1, combine_fn=_linear_scan_combine)
        tl.store(DB_ptr + rev_idx, lam_rev, mask=valid)

        h_prev_valid = valid & (rev_cols > 0)
        h_prev = tl.load(H_ptr + rev_idx - 1, mask=h_prev_valid, other=0.0).to(tl.float32)
        tl.store(DA_ptr + rev_idx, lam_rev * h_prev, mask=valid)

    @triton.jit
    def _nhwc_scan_axis_fwd_kernel(
        A_ptr,
        B_ptr,
        G_ptr,
        OUT_ptr,
        L,
        C,
        stride_ab,
        stride_aline,
        stride_astep,
        stride_bb,
        stride_bline,
        stride_bstep,
        stride_gb,
        stride_ob,
        stride_oline,
        stride_ostep,
        ACCUMULATE: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """NHWC streaming bidirectional scan along one spatial axis (H or W) in FP32 state."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_line = tl.program_id(1).to(tl.int64)
        pid_c = tl.program_id(2)

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        c_offs64 = c_offs.to(tl.int64)

        g_val = tl.load(G_ptr + pid_b * stride_gb + c_offs64, mask=c_mask, other=0.0).to(tl.float32)
        scale = 0.25 * (1.0 + g_val)

        a_base = pid_b * stride_ab + pid_line * stride_aline + c_offs64
        b_base = pid_b * stride_bb + pid_line * stride_bline + c_offs64
        o_base = pid_b * stride_ob + pid_line * stride_oline + c_offs64

        h_fwd = tl.zeros([BLOCK_C], dtype=tl.float32)
        a_off = a_base
        b_off = b_base
        o_off = o_base
        for _ in range(0, L):
            a_t = tl.load(A_ptr + a_off, mask=c_mask, other=0.0).to(tl.float32)
            b_t = tl.load(B_ptr + b_off, mask=c_mask, other=0.0).to(tl.float32)
            h_fwd = a_t * h_fwd + b_t
            val = h_fwd * scale
            if ACCUMULATE:
                prev = tl.load(OUT_ptr + o_off, mask=c_mask, other=0.0).to(tl.float32)
                tl.store(OUT_ptr + o_off, prev + val, mask=c_mask)
            else:
                tl.store(OUT_ptr + o_off, val, mask=c_mask)
            a_off = a_off + stride_astep
            b_off = b_off + stride_bstep
            o_off = o_off + stride_ostep

        h_rev = tl.zeros([BLOCK_C], dtype=tl.float32)
        for _ in range(0, L):
            a_off = a_off - stride_astep
            b_off = b_off - stride_bstep
            o_off = o_off - stride_ostep
            a_t = tl.load(A_ptr + a_off, mask=c_mask, other=0.0).to(tl.float32)
            b_t = tl.load(B_ptr + b_off, mask=c_mask, other=0.0).to(tl.float32)
            h_rev = a_t * h_rev + b_t
            prev = tl.load(OUT_ptr + o_off, mask=c_mask, other=0.0).to(tl.float32)
            tl.store(OUT_ptr + o_off, prev + h_rev * scale, mask=c_mask)

    @triton.jit
    def _nhwc_scan_axis_bwd_kernel(
        GO_ptr,
        A_ptr,
        B_ptr,
        G_ptr,
        DA_ptr,
        DB_ptr,
        DG_PART_ptr,
        CHK_ptr,
        L,
        C,
        n_chunks,
        stride_gob,
        stride_goline,
        stride_gostep,
        stride_ab,
        stride_aline,
        stride_astep,
        stride_bb,
        stride_bline,
        stride_bstep,
        stride_gb,
        stride_dab,
        stride_daline,
        stride_dastep,
        stride_dbb,
        stride_dbline,
        stride_dbstep,
        stride_dgpb,
        stride_dgpline,
        stride_chkb,
        stride_chkline,
        stride_chkk,
        ACCUMULATE: tl.constexpr,
        CHUNK_L: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Chunked SRAM-recomputing backward kernel for one NHWC bidirectional scan axis."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_line = tl.program_id(1).to(tl.int64)
        pid_c = tl.program_id(2)

        t_loc = tl.arange(0, CHUNK_L)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        c_offs64 = c_offs.to(tl.int64)

        g_val = tl.load(G_ptr + pid_b * stride_gb + c_offs64, mask=c_mask, other=0.0).to(tl.float32)
        scale = 0.25 * (1.0 + g_val)

        go_base = pid_b * stride_gob + pid_line * stride_goline + c_offs64[None, :]
        a_base = pid_b * stride_ab + pid_line * stride_aline + c_offs64[None, :]
        b_base = pid_b * stride_bb + pid_line * stride_bline + c_offs64[None, :]
        da_base = pid_b * stride_dab + pid_line * stride_daline + c_offs64[None, :]
        db_base = pid_b * stride_dbb + pid_line * stride_dbline + c_offs64[None, :]
        chk_base = pid_b * stride_chkb + pid_line * stride_chkline + c_offs64

        dg_acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        zero_2d = tl.zeros([CHUNK_L, BLOCK_C], dtype=tl.float32)

        # Forward sub-scan (+)
        h_carry = tl.zeros([BLOCK_C], dtype=tl.float32)
        for k in range(0, n_chunks):
            tl.store(CHK_ptr + chk_base + k * stride_chkk, h_carry, mask=c_mask)

            t_glob = k * CHUNK_L + t_loc
            t_glob64 = t_glob.to(tl.int64)
            mask_2d = (t_glob[:, None] < L) & c_mask[None, :]

            a_tile = tl.load(A_ptr + a_base + t_glob64[:, None] * stride_astep, mask=mask_2d, other=0.0).to(tl.float32)
            b_tile = tl.load(B_ptr + b_base + t_glob64[:, None] * stride_bstep, mask=mask_2d, other=0.0).to(tl.float32)
            b_init = tl.where(t_loc[:, None] == 0, a_tile * h_carry[None, :] + b_tile, b_tile)
            _, h_tile = tl.associative_scan((a_tile, b_init), axis=0, combine_fn=_linear_scan_combine, reverse=False)

            go_tile = tl.load(GO_ptr + go_base + t_glob64[:, None] * stride_gostep, mask=mask_2d, other=0.0).to(tl.float32)
            dg_acc += 0.25 * tl.sum(go_tile * h_tile, axis=0)
            h_carry = tl.sum(tl.where(t_loc[:, None] == (CHUNK_L - 1), h_tile, zero_2d), axis=0)

        lam_carry = tl.zeros([BLOCK_C], dtype=tl.float32)
        for idx in range(0, n_chunks):
            k = (n_chunks - 1) - idx
            t_glob = k * CHUNK_L + t_loc
            t_glob64 = t_glob.to(tl.int64)
            mask_2d = (t_glob[:, None] < L) & c_mask[None, :]

            h_carry = tl.load(CHK_ptr + chk_base + k * stride_chkk, mask=c_mask, other=0.0).to(tl.float32)
            t_prev = t_glob - 1
            t_prev64 = t_prev.to(tl.int64)
            prev_mask = (t_loc[:, None] > 0) & (t_prev[:, None] < L) & c_mask[None, :]
            a_sh = tl.load(A_ptr + a_base + t_prev64[:, None] * stride_astep, mask=prev_mask, other=0.0).to(tl.float32)
            b_sh = tl.load(B_ptr + b_base + t_prev64[:, None] * stride_bstep, mask=prev_mask, other=0.0).to(tl.float32)
            b_sh = tl.where(t_loc[:, None] == 0, h_carry[None, :], b_sh)
            _, h_prev_tile = tl.associative_scan((a_sh, b_sh), axis=0, combine_fn=_linear_scan_combine, reverse=False)

            go_tile = tl.load(GO_ptr + go_base + t_glob64[:, None] * stride_gostep, mask=mask_2d, other=0.0).to(tl.float32)
            g_tile = go_tile * scale[None, :]
            t_next = t_glob + 1
            t_next64 = t_next.to(tl.int64)
            next_mask = (t_next[:, None] < L) & c_mask[None, :]
            a_next_tile = tl.load(A_ptr + a_base + t_next64[:, None] * stride_astep, mask=next_mask, other=0.0).to(tl.float32)
            g_init = tl.where(t_loc[:, None] == (CHUNK_L - 1), g_tile + a_next_tile * lam_carry[None, :], g_tile)
            _, lam_tile = tl.associative_scan((a_next_tile, g_init), axis=0, combine_fn=_linear_scan_combine, reverse=True)
            lam_carry = tl.sum(tl.where(t_loc[:, None] == 0, lam_tile, zero_2d), axis=0)

            da_add = lam_tile * h_prev_tile
            db_add = lam_tile
            if ACCUMULATE:
                da_old = tl.load(DA_ptr + da_base + t_glob64[:, None] * stride_dastep, mask=mask_2d, other=0.0).to(tl.float32)
                db_old = tl.load(DB_ptr + db_base + t_glob64[:, None] * stride_dbstep, mask=mask_2d, other=0.0).to(tl.float32)
                tl.store(DA_ptr + da_base + t_glob64[:, None] * stride_dastep, da_old + da_add, mask=mask_2d)
                tl.store(DB_ptr + db_base + t_glob64[:, None] * stride_dbstep, db_old + db_add, mask=mask_2d)
            else:
                tl.store(DA_ptr + da_base + t_glob64[:, None] * stride_dastep, da_add, mask=mask_2d)
                tl.store(DB_ptr + db_base + t_glob64[:, None] * stride_dbstep, db_add, mask=mask_2d)

        # Reverse sub-scan (-)
        h_carry = tl.zeros([BLOCK_C], dtype=tl.float32)
        for idx in range(0, n_chunks):
            k = (n_chunks - 1) - idx
            tl.store(CHK_ptr + chk_base + k * stride_chkk, h_carry, mask=c_mask)

            t_glob = k * CHUNK_L + t_loc
            t_glob64 = t_glob.to(tl.int64)
            mask_2d = (t_glob[:, None] < L) & c_mask[None, :]

            a_tile = tl.load(A_ptr + a_base + t_glob64[:, None] * stride_astep, mask=mask_2d, other=0.0).to(tl.float32)
            b_tile = tl.load(B_ptr + b_base + t_glob64[:, None] * stride_bstep, mask=mask_2d, other=0.0).to(tl.float32)
            b_init = tl.where(t_loc[:, None] == (CHUNK_L - 1), a_tile * h_carry[None, :] + b_tile, b_tile)
            _, h_tile = tl.associative_scan((a_tile, b_init), axis=0, combine_fn=_linear_scan_combine, reverse=True)

            go_tile = tl.load(GO_ptr + go_base + t_glob64[:, None] * stride_gostep, mask=mask_2d, other=0.0).to(tl.float32)
            dg_acc += 0.25 * tl.sum(go_tile * h_tile, axis=0)
            h_carry = tl.sum(tl.where(t_loc[:, None] == 0, h_tile, zero_2d), axis=0)

        lam_carry = tl.zeros([BLOCK_C], dtype=tl.float32)
        for k in range(0, n_chunks):
            t_glob = k * CHUNK_L + t_loc
            t_glob64 = t_glob.to(tl.int64)
            mask_2d = (t_glob[:, None] < L) & c_mask[None, :]

            h_carry = tl.load(CHK_ptr + chk_base + k * stride_chkk, mask=c_mask, other=0.0).to(tl.float32)
            t_next = t_glob + 1
            t_next64 = t_next.to(tl.int64)
            next_mask = (t_loc[:, None] < (CHUNK_L - 1)) & (t_next[:, None] < L) & c_mask[None, :]
            a_sh = tl.load(A_ptr + a_base + t_next64[:, None] * stride_astep, mask=next_mask, other=0.0).to(tl.float32)
            b_sh = tl.load(B_ptr + b_base + t_next64[:, None] * stride_bstep, mask=next_mask, other=0.0).to(tl.float32)
            b_sh = tl.where(t_loc[:, None] == (CHUNK_L - 1), h_carry[None, :], b_sh)
            _, h_next_tile = tl.associative_scan((a_sh, b_sh), axis=0, combine_fn=_linear_scan_combine, reverse=True)

            go_tile = tl.load(GO_ptr + go_base + t_glob64[:, None] * stride_gostep, mask=mask_2d, other=0.0).to(tl.float32)
            g_tile = go_tile * scale[None, :]
            t_prev = t_glob - 1
            t_prev64 = t_prev.to(tl.int64)
            prev_mask = (t_glob[:, None] > 0) & (t_glob[:, None] < L) & c_mask[None, :]
            a_prev_tile = tl.load(A_ptr + a_base + t_prev64[:, None] * stride_astep, mask=prev_mask, other=0.0).to(tl.float32)
            g_init = tl.where(t_loc[:, None] == 0, g_tile + a_prev_tile * lam_carry[None, :], g_tile)
            _, lam_tile = tl.associative_scan((a_prev_tile, g_init), axis=0, combine_fn=_linear_scan_combine, reverse=False)
            lam_carry = tl.sum(tl.where(t_loc[:, None] == (CHUNK_L - 1), lam_tile, zero_2d), axis=0)

            da_old = tl.load(DA_ptr + da_base + t_glob64[:, None] * stride_dastep, mask=mask_2d, other=0.0).to(tl.float32)
            db_old = tl.load(DB_ptr + db_base + t_glob64[:, None] * stride_dbstep, mask=mask_2d, other=0.0).to(tl.float32)
            tl.store(DA_ptr + da_base + t_glob64[:, None] * stride_dastep, da_old + lam_tile * h_next_tile, mask=mask_2d)
            tl.store(DB_ptr + db_base + t_glob64[:, None] * stride_dbstep, db_old + lam_tile, mask=mask_2d)

        tl.store(DG_PART_ptr + pid_b * stride_dgpb + pid_line * stride_dgpline + c_offs64, dg_acc, mask=c_mask)


def _launch_nhwc_4way_fwd(
    a: torch.Tensor,
    b: torch.Tensor,
    gh: torch.Tensor,
    gv: torch.Tensor,
    use_wrap: bool = False,
) -> torch.Tensor:
    B, H, W, C = a.shape
    out_dtype = torch.promote_types(a.dtype, b.dtype)
    a_in = a if a.stride(-1) == 1 else a.contiguous()
    b_in = b if b.stride(-1) == 1 else b.contiguous()
    gh_in = gh.reshape(B, C).contiguous()
    gv_in = gv.reshape(B, C).contiguous()

    out_f32 = torch.empty((B, H, W, C), device=a.device, dtype=torch.float32)
    block_c = 16 if C <= 16 else 32
    grid_h = (B, H, (C + block_c - 1) // block_c)
    grid_v = (B, W, (C + block_c - 1) // block_c)

    k_fwd = _wrap_triton(_nhwc_scan_axis_fwd_kernel) if (use_wrap and _wrap_triton is not None) else _nhwc_scan_axis_fwd_kernel
    k_fwd[grid_h](
        a_in,
        b_in,
        gh_in,
        out_f32,
        W,
        C,
        a_in.stride(0),
        a_in.stride(1),
        a_in.stride(2),
        b_in.stride(0),
        b_in.stride(1),
        b_in.stride(2),
        gh_in.stride(0),
        out_f32.stride(0),
        out_f32.stride(1),
        out_f32.stride(2),
        ACCUMULATE=False,
        BLOCK_C=block_c,
        num_warps=2,
    )
    k_fwd[grid_v](
        a_in,
        b_in,
        gv_in,
        out_f32,
        H,
        C,
        a_in.stride(0),
        a_in.stride(2),
        a_in.stride(1),
        b_in.stride(0),
        b_in.stride(2),
        b_in.stride(1),
        gv_in.stride(0),
        out_f32.stride(0),
        out_f32.stride(2),
        out_f32.stride(1),
        ACCUMULATE=True,
        BLOCK_C=block_c,
        num_warps=2,
    )
    return out_f32 if out_dtype == torch.float32 else out_f32.to(out_dtype)


def _launch_nhwc_4way_bwd(
    grad_out: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    gh: torch.Tensor,
    gv: torch.Tensor,
    use_wrap: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, W, C = a.shape
    go_in = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
    a_in = a if a.stride(-1) == 1 else a.contiguous()
    b_in = b if b.stride(-1) == 1 else b.contiguous()
    gh_in = gh.reshape(B, C).contiguous()
    gv_in = gv.reshape(B, C).contiguous()

    da_f32 = torch.empty((B, H, W, C), device=a.device, dtype=torch.float32)
    db_f32 = torch.empty((B, H, W, C), device=a.device, dtype=torch.float32)
    dgh_part = torch.empty((B, H, C), device=a.device, dtype=torch.float32)
    dgv_part = torch.empty((B, W, C), device=a.device, dtype=torch.float32)

    chunk_l = 32
    block_c = 16 if C <= 16 else 32
    n_chunks_h = max(1, (W + chunk_l - 1) // chunk_l)
    n_chunks_v = max(1, (H + chunk_l - 1) // chunk_l)
    chk_h = torch.empty((B, H, n_chunks_h, C), device=a.device, dtype=torch.float32)
    chk_v = torch.empty((B, W, n_chunks_v, C), device=a.device, dtype=torch.float32)

    grid_h = (B, H, (C + block_c - 1) // block_c)
    grid_v = (B, W, (C + block_c - 1) // block_c)

    k_bwd = _wrap_triton(_nhwc_scan_axis_bwd_kernel) if (use_wrap and _wrap_triton is not None) else _nhwc_scan_axis_bwd_kernel
    k_bwd[grid_h](
        go_in,
        a_in,
        b_in,
        gh_in,
        da_f32,
        db_f32,
        dgh_part,
        chk_h,
        W,
        C,
        n_chunks_h,
        go_in.stride(0),
        go_in.stride(1),
        go_in.stride(2),
        a_in.stride(0),
        a_in.stride(1),
        a_in.stride(2),
        b_in.stride(0),
        b_in.stride(1),
        b_in.stride(2),
        gh_in.stride(0),
        da_f32.stride(0),
        da_f32.stride(1),
        da_f32.stride(2),
        db_f32.stride(0),
        db_f32.stride(1),
        db_f32.stride(2),
        dgh_part.stride(0),
        dgh_part.stride(1),
        chk_h.stride(0),
        chk_h.stride(1),
        chk_h.stride(2),
        ACCUMULATE=False,
        CHUNK_L=chunk_l,
        BLOCK_C=block_c,
        num_warps=4,
    )
    k_bwd[grid_v](
        go_in,
        a_in,
        b_in,
        gv_in,
        da_f32,
        db_f32,
        dgv_part,
        chk_v,
        H,
        C,
        n_chunks_v,
        go_in.stride(0),
        go_in.stride(2),
        go_in.stride(1),
        a_in.stride(0),
        a_in.stride(2),
        a_in.stride(1),
        b_in.stride(0),
        b_in.stride(2),
        b_in.stride(1),
        gv_in.stride(0),
        da_f32.stride(0),
        da_f32.stride(2),
        da_f32.stride(1),
        db_f32.stride(0),
        db_f32.stride(2),
        db_f32.stride(1),
        dgv_part.stride(0),
        dgv_part.stride(1),
        chk_v.stride(0),
        chk_v.stride(1),
        chk_v.stride(2),
        ACCUMULATE=True,
        CHUNK_L=chunk_l,
        BLOCK_C=block_c,
        num_warps=4,
    )
    dgh = dgh_part.sum(dim=1)
    dgv = dgv_part.sum(dim=1)
    return (
        da_f32 if a.dtype == torch.float32 else da_f32.to(a.dtype),
        db_f32 if b.dtype == torch.float32 else db_f32.to(b.dtype),
        dgh if gh.dtype == torch.float32 else dgh.to(gh.dtype),
        dgv if gv.dtype == torch.float32 else dgv.to(gv.dtype),
    )


_NHWC_TRITON_OP_REGISTERED = False
_nhwc_4way_scan_fwd_op = None
_nhwc_4way_scan_bwd_op = None

if HAS_TRITON and _HAS_TRITON_OP and _HAS_TRITON_REVERSE:
    try:
        _triton_op_supports_schema = "schema" in inspect.signature(_triton_op).parameters
        _bwd_op_kwargs = (
            {"schema": "(Tensor grad_out, Tensor a, Tensor b, Tensor gh, Tensor gv) -> (Tensor, Tensor, Tensor, Tensor)"}
            if _triton_op_supports_schema
            else {}
        )
        _fwd_op_kwargs = (
            {"schema": "(Tensor a, Tensor b, Tensor gh, Tensor gv) -> Tensor"}
            if _triton_op_supports_schema
            else {}
        )

        @_triton_op("oploop_mr::nhwc_4way_scan_bwd", mutates_args={}, **_bwd_op_kwargs)
        def _nhwc_4way_scan_bwd_op(
            grad_out: torch.Tensor,
            a: torch.Tensor,
            b: torch.Tensor,
            gh: torch.Tensor,
            gv: torch.Tensor,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            return _launch_nhwc_4way_bwd(grad_out, a, b, gh, gv, use_wrap=True)

        @_triton_op("oploop_mr::nhwc_4way_scan_fwd", mutates_args={}, **_fwd_op_kwargs)
        def _nhwc_4way_scan_fwd_op(
            a: torch.Tensor,
            b: torch.Tensor,
            gh: torch.Tensor,
            gv: torch.Tensor,
        ) -> torch.Tensor:
            return _launch_nhwc_4way_fwd(a, b, gh, gv, use_wrap=True)

        def _nhwc_4way_setup_context(ctx, inputs, output):
            a, b, gh, gv = inputs
            ctx.save_for_backward(a, b, gh, gv)

        def _nhwc_4way_backward(ctx, grad_out):
            a, b, gh, gv = ctx.saved_tensors
            da, db, dgh, dgv = _nhwc_4way_scan_bwd_op(grad_out, a, b, gh, gv)
            return (
                da if ctx.needs_input_grad[0] else None,
                db if ctx.needs_input_grad[1] else None,
                dgh if ctx.needs_input_grad[2] else None,
                dgv if ctx.needs_input_grad[3] else None,
            )

        _nhwc_4way_scan_fwd_op.register_autograd(_nhwc_4way_backward, setup_context=_nhwc_4way_setup_context)
        _NHWC_TRITON_OP_REGISTERED = True
    except Exception:
        _NHWC_TRITON_OP_REGISTERED = False
        _nhwc_4way_scan_fwd_op = None
        _nhwc_4way_scan_bwd_op = None


class _TritonNHWC4WayScanFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        a: torch.Tensor,
        b: torch.Tensor,
        gh: torch.Tensor,
        gv: torch.Tensor,
    ) -> torch.Tensor:
        ctx.save_for_backward(a, b, gh, gv)
        return _launch_nhwc_4way_fwd(a, b, gh, gv, use_wrap=False)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        a, b, gh, gv = ctx.saved_tensors
        da, db, dgh, dgv = _launch_nhwc_4way_bwd(grad_out, a, b, gh, gv, use_wrap=False)
        return (
            da if ctx.needs_input_grad[0] else None,
            db if ctx.needs_input_grad[1] else None,
            dgh if ctx.needs_input_grad[2] else None,
            dgv if ctx.needs_input_grad[3] else None,
        )


def fused_nhwc_4way_scan(
    a: torch.Tensor,
    b: torch.Tensor,
    gh: Optional[torch.Tensor] = None,
    gv: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Four-way 2D linear SSM scan on `(B, H, W, C)` tensors with automatic Triton/PyTorch dispatch."""
    if a.ndim != 4 or b.ndim != 4 or a.shape != b.shape:
        raise ValueError(f"Expected 4D NHWC tensors of matching shape (B, H, W, C), got {a.shape} vs {b.shape}")
    B, H, W, C = a.shape
    if H <= 0 or W <= 0 or C <= 0 or B <= 0:
        return b
    out_dtype = torch.promote_types(a.dtype, b.dtype)
    if (
        HAS_TRITON
        and _HAS_TRITON_REVERSE
        and a.is_cuda
        and b.is_cuda
        and out_dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        gh_2d = (
            gh.reshape(B, C).to(device=a.device)
            if gh is not None
            else torch.zeros((B, C), device=a.device, dtype=a.dtype)
        )
        gv_2d = (
            gv.reshape(B, C).to(device=a.device)
            if gv is not None
            else torch.zeros((B, C), device=a.device, dtype=a.dtype)
        )
        if _NHWC_TRITON_OP_REGISTERED and _nhwc_4way_scan_fwd_op is not None:
            return _nhwc_4way_scan_fwd_op(a, b, gh_2d, gv_2d)
        return _TritonNHWC4WayScanFn.apply(a, b, gh_2d, gv_2d)
    return pytorch_nhwc_4way_scan(a, b, gh=gh, gv=gv)


class _TritonLinearScanFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        orig_shape = b.shape
        orig_dtype = b.dtype
        seq_len = int(orig_shape[-1])
        a_flat = a.contiguous().reshape(-1, seq_len)
        b_flat = b.contiguous().reshape(-1, seq_len)
        m_rows = int(b_flat.shape[0])
        h_flat = torch.empty((m_rows, seq_len), device=b.device, dtype=torch.float32)
        block_l = triton.next_power_of_2(seq_len)
        block_m = 4 if block_l <= 128 else 2
        grid = (triton.cdiv(m_rows, block_m),)
        _linear_scan_fwd_kernel[grid](a_flat, b_flat, h_flat, m_rows, L=seq_len, BLOCK_M=block_m, BLOCK_L=block_l)
        ctx.save_for_backward(a_flat, h_flat)
        ctx.orig_shape = orig_shape
        ctx.orig_dtype = orig_dtype
        return h_flat.to(orig_dtype).reshape(orig_shape)

    @staticmethod
    def backward(ctx, grad_h: torch.Tensor):
        a_flat, h_flat = ctx.saved_tensors
        seq_len = int(ctx.orig_shape[-1])
        m_rows = int(a_flat.shape[0])
        g_flat = grad_h.contiguous().reshape(m_rows, seq_len)
        da_flat = torch.empty((m_rows, seq_len), device=a_flat.device, dtype=torch.float32)
        db_flat = torch.empty((m_rows, seq_len), device=a_flat.device, dtype=torch.float32)
        block_l = triton.next_power_of_2(seq_len)
        block_m = 4 if block_l <= 128 else 2
        grid = (triton.cdiv(m_rows, block_m),)
        _linear_scan_bwd_kernel[grid](
            a_flat, h_flat, g_flat, da_flat, db_flat, m_rows, L=seq_len, BLOCK_M=block_m, BLOCK_L=block_l
        )
        grad_a = da_flat.to(a_flat.dtype).reshape(ctx.orig_shape) if ctx.needs_input_grad[0] else None
        grad_b = db_flat.to(ctx.orig_dtype).reshape(ctx.orig_shape) if ctx.needs_input_grad[1] else None
        return grad_a, grad_b


def fast_assoc_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """1D associative scan on `(..., L)` tensors using Triton on CUDA (`L <= 512`) or PyTorch elsewhere."""
    seq_len = int(a.shape[-1])
    if seq_len <= 1:
        return b
    if HAS_TRITON and a.is_cuda and b.is_cuda and seq_len <= 512 and a.shape == b.shape:
        return _TritonLinearScanFn.apply(a, b)
    return pytorch_assoc_scan(a, b)


__all__ = [
    "HAS_TRITON",
    "pytorch_assoc_scan",
    "fast_assoc_scan",
    "pytorch_nhwc_4way_scan",
    "fused_nhwc_4way_scan",
]
