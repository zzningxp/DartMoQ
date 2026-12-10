"""执行路径开关：在一套代码内通过配置切换"作者路径"与"学生执行优化链"。

变体定义与学生的 pipeline_experiments/policies.py 对齐（group-small 未移植，
归因结论为"不稳定、不采纳"）：

    legacy             作者路径（仓库默认实现，不做任何进程内替换）
    hot                学生热路径（step/dispatch/fast/cache）
    fusion             hot + SiLU×up/QR/激活量化融合（近似数值）
    down-store         hot + Down 直写 dtype（严格等价）
    fusion-down-store  fusion + down-store（学生 champion，近似数值）

用法：
    from optimization_suite.exec_variant import apply_exec_variant
    handle = apply_exec_variant(model, "fusion-down-store")   # 或 'legacy'
    ...                                                     # 跑推理/测速
    handle.restore()                                        # 可选：还原

也可通过环境变量 DARTMOQ_EXEC_VARIANT 在 load_quantized_model 里隐式启用。
"""

import os

from optimization_suite.patches import Optimizations

EXEC_VARIANTS = ('legacy', 'hot', 'fusion', 'down-store', 'fusion-down-store')

_BASE_FLAGS = {
    'hot': ('step', 'dispatch', 'fast', 'cache'),
    'fusion': ('step', 'dispatch', 'fast', 'cache', 'fusion'),
}


class ExecVariantHandle:
    def __init__(self, name, base=None, down_store=None, diag_undo=None):
        self.name = name
        self._base = base
        self._down_store = down_store
        self._diag_undo = diag_undo or []

    @property
    def stats(self):
        out = {'variant': self.name}
        if self._base is not None:
            out['base'] = self._base.stats
        if self._down_store is not None:
            out['down_store'] = self._down_store.stats
        return out

    def restore(self):
        if self._down_store is not None:
            self._down_store.restore()
        if self._base is not None:
            self._base.restore()
        for obj, name, value in reversed(self._diag_undo):
            setattr(obj, name, value)


def _disable_diagnostics(model, undo):
    """fast/fusion 的 AST 变换会删掉 timing/profiling 分支；Optimizations 要求
    这些诊断开关处于关闭状态才允许安装（防止静默丢诊断数据）。仓库 MoE 默认
    enable_timing=True，这里先关闭并登记，restore 时还原。学生树是在构造
    模块时关的，语义一致。"""
    from quantization.wxa16.bit_partitioned_moe import WxA16BitPartitionedGroupMoE
    for module in model.modules():
        if not isinstance(module, WxA16BitPartitionedGroupMoE):
            continue
        undo.append((module, 'enable_timing', module.enable_timing))
        module.enable_timing = False
        undo.append((module, 'enable_cuda_profile', module.enable_cuda_profile))
        module.enable_cuda_profile = False
        prof = getattr(module, '_cuda_prof', None)
        if prof is not None and (getattr(prof, 'enabled', False)
                                 or hasattr(prof, 'timeline')):
            module.set_cuda_profile(False)


def apply_exec_variant(model, variant=None):
    """按变体名安装进程内优化；返回可 restore 的句柄。

    variant 为 None/空/'legacy' 时返回空句柄（作者路径，行为不变）。
    """
    if variant is None or variant == '':
        variant = os.environ.get('DARTMOQ_EXEC_VARIANT', 'legacy')
    if variant == 'legacy':
        return ExecVariantHandle('legacy')
    if variant not in EXEC_VARIANTS:
        raise ValueError(f"unknown exec variant {variant!r}; choose from {EXEC_VARIANTS}")

    from quantization.wxa8.bit_partitioned_moe import WxA8BitPartitionedGroupMoE
    is_wxa8 = any(isinstance(m, WxA8BitPartitionedGroupMoE) for m in model.modules())
    if not is_wxa8:
        raise ValueError('exec variants require wxa8 mode (WxA8BitPartitionedGroupMoE)')

    base_name = 'fusion' if variant.startswith('fusion') else 'hot'
    diag_undo = []
    _disable_diagnostics(model, diag_undo)
    base = Optimizations(model, _BASE_FLAGS[base_name]).install()
    down = None
    if 'down-store' in variant:
        from optimization_suite.down_store import DownStore
        down = DownStore(model).install()
    return ExecVariantHandle(variant, base, down, diag_undo)
