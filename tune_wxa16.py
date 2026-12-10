"""WxA16 backend and CLI for actual-shape RTX 3090 offline tuning."""

from collections import Counter
from contextlib import contextmanager

import wxa16_tuning_config as policy


@contextmanager
def observe_launches(kernels, observations):
    previous = kernels._TUNING_OBSERVER

    def record(shape, rows):
        item = observations.setdefault(policy.shape_key(shape), {"shape": shape, "rows": Counter()})
        item["rows"][rows] += 1

    kernels._TUNING_OBSERVER = record
    try:
        yield
    finally:
        kernels._TUNING_OBSERVER = previous


def get_baseline_config(kernels, case):
    if case["shape"]["layout"] == "single":
        # Original nbit wrapper: jit tile defaults + NVIDIA Triton defaults.
        return (16, 64, 64, 4, 3)
    return tuple(kernels._get_fused_grouped_config(
        case["shape"]["bit_width"], case["shape"]["direction"], case["B"]))


def setup_data(torch, case, seed):
    s, b = case["shape"], case["B"]
    gs, n, k, bit = s["group_size"], s["N"], s["K"], s["bit_width"]
    if k % gs or bit not in (1, 2, 4, 8):
        raise ValueError("Unsupported group alignment/bit width")
    if any(s[name] != "torch.float16" for name in ("activation_dtype", "codebook_dtype", "norms_dtype")):
        raise ValueError("Expected the actual FP16 WxA16 kernel boundary")
    groups, packed = k // gs, gs * bit // 8
    generator = torch.Generator(device="cuda:0").manual_seed(seed)
    x = torch.randn((b, k), dtype=torch.float16, device="cuda:0", generator=generator) * .5

    def strided(shape, strides, dtype, integer=False):
        size = 1 + sum((dim - 1) * stride for dim, stride in zip(shape, strides))
        storage = (torch.randint(0, 256, (size,), dtype=dtype, device="cuda:0", generator=generator)
                   if integer else torch.rand(size, dtype=dtype, device="cuda:0", generator=generator) * .03 + .01)
        return storage.as_strided(shape, strides)

    if s["layout"] == "group_first":
        if s["indices_stride"] < n * packed or s["norms_stride"] < n:
            raise ValueError("Overlapping group-first storage")
        indices = strided((groups, n, packed), (s["indices_stride"], packed, 1), torch.uint8, True)
        norms = strided((groups, n), (s["norms_stride"], 1), torch.float16)
    else:
        if s["indices_stride"] < s["packed_col_start"] + groups * packed:
            raise ValueError("Packed row is too short")
        indices = strided((n, s["indices_stride"]), (s["indices_stride"], 1), torch.uint8, True)
        if s["layout"] == "single":
            if groups != 1:
                raise ValueError("Single-group kernel must have one group")
            norms = strided((n,), (1,), torch.float16)
        else:
            if s["norms_stride"] < s["norms_group_start"] + groups:
                raise ValueError("Norm row is too short")
            norms = strided((n, s["norms_stride"]), (s["norms_stride"], 1), torch.float16)
    cb = torch.linspace(-1, 1, 2**bit, dtype=torch.float16, device="cuda:0")
    return x, indices, cb, norms


def reference_sample(torch, tensors, case):
    """Independent unpack/FP32 math; compare with FP16-appropriate tolerance."""
    x, indices, cb, norms = tensors
    s = case["shape"]
    gs, bit = s["group_size"], s["bit_width"]
    rows = torch.linspace(0, x.shape[0] - 1, min(17, x.shape[0]), device=x.device).long().unique()
    cols = torch.linspace(0, s["N"] - 1, min(129, s["N"]), device=x.device).long().unique()
    positions = torch.arange(gs, device=x.device)
    byte_cols, shifts = positions // (8 // bit), (positions % (8 // bit)) * bit
    xr = x[rows].reshape(len(rows), -1, gs).float()
    ref = torch.zeros((len(rows), len(cols)), device=x.device)
    for group in range(xr.shape[1]):
        if s["layout"] == "group_first":
            packed = indices[group, cols, :][:, byte_cols]
            norm = norms[group, cols]
        else:
            offsets = s["packed_col_start"] + group * (gs * bit // 8) + byte_cols
            packed = indices[cols[:, None], offsets[None, :]]
            norm = norms[cols] if s["layout"] == "single" else norms[cols, s["norms_group_start"] + group]
        idx = (packed.to(torch.int32) >> shifts[None, :]) & ((1 << bit) - 1)
        weights = cb[idx.long()].float()
        ref += (xr[:, group] @ weights.T) * norm.float()[None, :]
    return rows, cols, ref.half()


def launch_kernel(kernels, tensors, out, case, cfg):
    x, indices, cb, norms = tensors
    s = case["shape"]
    bb, bn, bk, warps, stages = cfg
    grid = ((case["B"] + bb - 1) // bb, (s["N"] + bn - 1) // bn)
    common = dict(BLOCK_B=bb, BLOCK_N=bn, BLOCK_K=bk, num_warps=warps, num_stages=stages,
                  BIT_WIDTH=s["bit_width"], N_LEVELS=cb.numel())
    if s["layout"] == "single":
        kernels._turboquant_fused_matmul_kernel_nbit[grid](
            x, indices, cb, norms, out, case["B"], s["N"], s["K"],
            s["indices_stride"], s["packed_col_start"], **common)
    else:
        common.update(GROUP_SIZE=s["group_size"], NUM_GROUPS=s["K"] // s["group_size"])
        if s["layout"] == "group_first":
            kernels._turboquant_fused_matmul_kernel_grouped_gf[grid](
                x, indices, cb, norms, out, case["B"], s["N"], s["K"],
                s["indices_stride"], s["norms_stride"], **common)
        else:
            kernels._turboquant_fused_matmul_kernel_grouped[grid](
                x, indices, cb, norms, out, case["B"], s["N"], s["K"],
                s["indices_stride"], s["packed_col_start"],
                s["norms_stride"], s["norms_group_start"], **common)


if __name__ == "__main__":
    from tune_wxa8 import main
    main("wxa16")
