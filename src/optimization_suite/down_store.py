"""Down-store kernel: Down 方向输出直写模型 dtype（严格等价路径）。

kernel 移植自学生的 pipeline_experiments/kernels.py（仅 _down_store 部分）；
安装器改编自 pipeline_experiments/runtime.py 的 down_store 分支：
首次遇到某形状时与原路径对拍，逐位一致则缓存决策走新 kernel，
不一致或资源类失败则永久回退原路径。
"""

import torch
import triton
import triton.language as tl


def resource_failure(error):
    return type(error).__name__ in ('OutOfResources', 'CompilationError',
                                    'CompileTimeAssertionFailure',
                                    'UnsupportedLanguageConstruct', 'PTXASError')


@triton.jit
def _down_store(X, XS, IDX, CB, NORM, OUT, B, N, IS, NS, SS,
                G: tl.constexpr, BIT: tl.constexpr, IDENTITY: tl.constexpr,
                BB: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rb = tl.program_id(0) * BB + tl.arange(0, BB)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    result = tl.zeros((BB, BN), tl.float32)
    for g in range(G):
        scale = tl.load(XS + rb * SS + g, mask=rb < B, other=0)
        norm = tl.load(NORM + g * NS + rn, mask=rn < N, other=0)
        acc = tl.zeros((BB, BN), tl.int32)
        for k0 in range(0, 128, BK):
            rk = k0 + tl.arange(0, BK)
            x = tl.load(X + rb[:, None] * (G * 128) + g * 128 + rk[None, :],
                        mask=(rb[:, None] < B) & (rk[None, :] < 128), other=0)
            packed = tl.load(IDX + g * IS + rn[:, None] * (128 // (8 // BIT))
                             + (rk // (8 // BIT))[None, :], mask=(rn[:, None] < N) & (rk[None, :] < 128), other=0).to(tl.uint8)
            code = ((packed >> ((rk % (8 // BIT)) * BIT)[None, :]) & ((1 << BIT) - 1)).to(tl.int32)
            if IDENTITY:
                w = (code - 128).to(tl.int8)
            else:
                w = tl.load(CB + code, mask=(rn[:, None] < N) & (rk[None, :] < 128), other=0)
            acc += tl.dot(x, tl.trans(w), out_dtype=tl.int32)
        result += acc.to(tl.float32) * scale[:, None] * norm[None, :]
    # Both original rounding boundaries are intentional. Do not replace with
    # a direct FP32->BF16 store, which changes the old path's semantics.
    rounded = result.to(tl.float16).to(OUT.dtype.element_ty)
    tl.store(OUT + rb[:, None] * N + rn[None, :], rounded,
             mask=(rb[:, None] < B) & (rn[None, :] < N))


def down_store(x, scales, indices, cb, norms, groups, bit, identity, config, dtype):
    bb, bn, bk, warps, stages = config
    if x.stride(1) != 1 or x.stride(0) != x.shape[1] or x.shape[1] != groups * 128:
        raise ValueError('Down store expects the original contiguous activation')
    out = torch.empty((x.shape[0], indices.shape[1]), dtype=dtype, device=x.device)
    _down_store[(triton.cdiv(x.shape[0], bb), triton.cdiv(out.shape[1], bn))](
        x, scales, indices, cb, norms, out, x.shape[0], out.shape[1],
        indices.stride(0), norms.stride(0), scales.stride(0),
        G=groups, BIT=bit, IDENTITY=identity, BB=bb, BN=bn, BK=bk,
        num_warps=warps, num_stages=stages)
    return out


class DownStore:
    """把 triton_kernels_a8._launch 的 down 方向替换为直写 dtype 的 kernel。

    只拦截 direction=='down' 且 group_size==128 的调用；其余原样放行。
    """

    def __init__(self, model):
        self.model = model
        self.decisions = {}
        self.stats = {'down_calls': 0, 'down_fallback': 0, 'down_validated': 0, 'errors': []}
        self.undo = None

    def _error(self, kind, message, key):
        if len(self.stats['errors']) < 24:
            self.stats['errors'].append({'kind': kind, 'error': message, 'key': str(key)})

    def install(self):
        import turboquant_utils.triton_kernels_a8 as old
        from quantization.wxa8.bit_partitioned_moe import WxA8BitPartitionedGroupMoE
        original = old._launch

        # 只支持 BF16 激活模型（kernel 输出 dtype 固定 bf16），否则明确报错。
        if any(m.gate.weight.dtype != torch.bfloat16
               for m in self.model.modules() if isinstance(m, WxA8BitPartitionedGroupMoE)):
            raise ValueError('Down-store expects the current BF16 activation model')

        def launch(x, scales, indices, cb, norms, gs, groups, bit, direction,
                   identity_cb=False, cfg=None):
            if direction != 'down' or gs != 128:
                return original(x, scales, indices, cb, norms, gs, groups, bit,
                                direction, identity_cb, cfg)
            if cfg is None and old._TUNING_PATH:
                cfg = old._offline_config(x, scales, indices, norms, gs, bit, direction, identity_cb)
            cfg = cfg or old.get_wxa8_config(bit, direction, x.shape[0])
            key = (x.shape, indices.shape, indices.stride(), norms.stride(),
                   str(norms.dtype), tuple(cfg), bit, identity_cb)
            choice = self.decisions.get(key, 'new')
            if choice is False:
                self.stats['down_fallback'] += 1
                return original(x, scales, indices, cb, norms, gs, groups, bit,
                                direction, identity_cb, cfg)
            expected = (original(x, scales, indices, cb, norms, gs, groups, bit,
                                 direction, identity_cb, cfg).to(torch.bfloat16)
                        if choice == 'new' else None)
            try:
                result = down_store(x, scales, indices, cb, norms, groups, bit,
                                    identity_cb, cfg, torch.bfloat16)
                if expected is not None:
                    self.stats['down_validated'] += 1
                    if not torch.equal(result, expected):
                        self.decisions[key] = False
                        self.stats['down_fallback'] += 1
                        self._error('down_numerical',
                                    str(float((result.float() - expected.float()).abs().max())), key)
                        return expected
                self.decisions[key] = True
                self.stats['down_calls'] += 1
                return result
            except Exception as failure:
                if not resource_failure(failure):
                    raise
                self.decisions[key] = False
                self.stats['down_fallback'] += 1
                self._error('down_resource', str(failure), key)
                return (expected if expected is not None else
                        original(x, scales, indices, cb, norms, gs, groups, bit,
                                 direction, identity_cb, cfg))

        self.undo = (old, '_launch', original)
        old._launch = launch
        return self

    def restore(self):
        if self.undo is not None:
            module, name, original = self.undo
            setattr(module, name, original)
            self.undo = None
