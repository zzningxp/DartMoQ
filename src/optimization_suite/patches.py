"""Reversible process-local optimizations. Original files and weights are untouched."""

import ast
import contextlib
import functools
import inspect
import textwrap
from types import MethodType
import weakref


FEATURES=('step','dispatch','fast','cache','fusion','decode')
VARIANTS={
    'legacy':(), 'step':('step',), 'dispatch':('dispatch',), 'fast':('fast',), 'cache':('cache',),
    'hot':('step','dispatch','fast','cache'),
    'hot-fusion':('step','dispatch','fast','cache','fusion'),
    'hot-decode':('step','dispatch','fast','cache','decode'),
    'hot-all':FEATURES,
}


def decode_values(bit,indices):
    """Dependency-free exhaustive oracle for the two exact INT8 codebooks."""
    if bit not in (1,2):
        raise ValueError('Only 1/2-bit exact decoders')
    if any(not 0<=i<2**bit for i in indices):
        raise ValueError('Invalid codebook index')
    return [i*254-127 if bit==1 else ((127 if i in (0,3) else 38)*(1 if i>=2 else -1)) for i in indices]


class MemoLookup:
    def __init__(self,original):
        self.original=original
        self.tables={}

    def lookup(self,profile,shape,rows):
        # Profile instances are immutable after construction. Preserve every key
        # field (including layout/strides/dtype) and the existing row bucket.
        if rows<1:
            raise ValueError('Token rows must be positive')
        bucket=max(128,1<<(int(rows)-1).bit_length())
        key=(tuple(sorted(shape.items())),bucket)
        table=self.tables.setdefault(id(profile),{})
        if key not in table:
            table[key]=self.original(profile,shape,rows)
        return table[key]


TIME_NAMES={
    't0','t1','t2','t3','t4','t5','t_shared_start','t_shared_end','t_router_start','t_router_end',
    't_compute_start','t_compute_end','t_triton_start','t_triton_end',
    'time_dequant_total','time_gemm_total','time_triton_total','active_experts_count','active_bits_count',
}


class ForwardTransformer(ast.NodeTransformer):
    def __init__(self,fast=False,fusion=False):
        self.fast,self.fusion=fast,fusion
        self.fusions=0

    def visit_If(self,node):
        if self.fast and ast.unparse(node.test) in ('self.enable_timing','self.enable_cuda_profile'):
            return None
        return self.generic_visit(node)

    def visit_Assign(self,node):
        names={n.id for target in node.targets for n in ast.walk(target) if isinstance(n,ast.Name)}
        if self.fast and names and names.issubset(TIME_NAMES):
            return None
        if self.fusion and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='down_out':
            if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='_down_matmul':
                replacement=ast.parse('down_out = self._dq_down_quantized(ctx, bit, act_i8, act_scale, start, end, prof)').body[0]
                self.fusions+=1
                return ast.copy_location(replacement,node)
        return self.generic_visit(node)

    def visit_AugAssign(self,node):
        if self.fast and isinstance(node.target,ast.Name) and node.target.id in TIME_NAMES:
            return None
        return self.generic_visit(node)

    def visit_Expr(self,node):
        if self.fast and ast.unparse(node).startswith(('prof.begin_round(','prof.end_round(')):
            return None
        return self.generic_visit(node)

    def visit_Delete(self,node):
        if self.fusion and any(isinstance(t,ast.Name) and t.id=='act_out' for t in node.targets):
            return ast.copy_location(ast.Delete(targets=[ast.Name(id='act_i8',ctx=ast.Del()),ast.Name(id='act_scale',ctx=ast.Del())]),node)
        return node

    def visit_With(self,node):
        text=ast.unparse(node.items[0].context_expr)
        if self.fusion and text=="prof.stage('silu_mul')":
            return [ast.copy_location(n,node) for n in ast.parse(
                'act_i8, act_scale = self._dq_quantized_activation(ctx, gate_up_out, start, end, prof)\ndel gate_up_out').body]
        node=self.generic_visit(node)
        if self.fast and text.startswith('prof.stage('):
            return node.body
        return node


def compile_method(method,fast=False,fusion=False):
    function=inspect.unwrap(method)
    if function.__code__.co_freevars:
        raise ValueError('Cannot transform a closure')
    source=textwrap.dedent(inspect.getsource(function))
    tree=ast.parse(source)
    definition=next(n for n in tree.body if isinstance(n,ast.FunctionDef))
    definition.decorator_list=[]
    transform=ForwardTransformer(fast,fusion)
    tree=transform.visit(tree)
    if fusion and transform.fusions!=1:
        raise ValueError('Unsupported MoE forward source: fusion insertion point not unique')
    ast.fix_missing_locations(tree)
    namespace=dict(function.__globals__)
    exec(compile(tree,inspect.getsourcefile(function) or '<optimized>','exec'),namespace)
    return namespace[definition.name]


class Optimizations:
    def __init__(self,model,flags):
        if set(flags)-set(FEATURES):
            raise ValueError('Unknown optimization flag')
        self.model,self.flags=model,set(flags)
        self.undo=[]
        self.steps={}
        self.codebooks={}
        self.stats={'step_misses':0,'step_entries':0,'decode_registrations':0,'decode_valid_codebooks':0,'fused_modules':0,'fast_modules':0}
        self.lookup=None

    def replace(self,obj,name,value):
        original=getattr(obj,name)
        setattr(obj,name,value)
        self.undo.append((obj,name,original))

    def _install_step(self):
        import quantization.wxa8.linear as linear
        original=linear.uniform_codebook_step
        def cached(codebook):
            key=id(codebook)
            entry=self.steps.get(key)
            try:
                version=int(codebook._version)
            except RuntimeError:
                # Inference-mode tensors have no version counter. Codebooks in
                # this opt-in suite are immutable; replacement changes identity.
                version=-1
            if entry is not None and entry[0]() is codebook and entry[1]==version:
                return entry[2]
            value=original(codebook)
            self.steps[key]=(weakref.ref(codebook),version,value)
            self.stats['step_misses']+=1
            self.stats['step_entries']=len(self.steps)
            return value
        self.replace(linear,'uniform_codebook_step',cached)

    def _install_dispatch(self):
        from wxa8_tuning_config import TuningProfile
        original=TuningProfile.lookup
        self.lookup=MemoLookup(original)
        def lookup(profile,shape,rows):
            return self.lookup.lookup(profile,shape,rows)
        self.replace(TuningProfile,'lookup',lookup)

    def _register(self,context):
        for bit_string,c in context.items():
            bit=int(bit_string)
            if bit not in (1,2):
                continue
            for direction in ('gate_up','down'):
                cb=c[direction+'_cb_i8']
                entry=self.codebooks.get(id(cb))
                if entry is not None and entry[0]() is cb:
                    continue
                expected=decode_values(bit,list(range(2**bit)))
                valid=cb.detach().cpu().tolist()==expected
                self.codebooks[id(cb)]=(weakref.ref(cb),bit if valid else 0)
                self.stats['decode_registrations']+=1
                self.stats['decode_valid_codebooks']+=int(valid)

    def _install_decoder(self):
        import turboquant_utils.triton_kernels_a8 as legacy
        from optimization_suite.kernels import exact_decode_matmul
        original=legacy._launch
        def launch(x,scales,indices,codebook,norms,group_size,groups,bit,direction,identity_cb=False,cfg=None):
            entry=self.codebooks.get(id(codebook))
            exact=entry is not None and entry[0]() is codebook and entry[1]==bit
            if identity_cb or not exact or bit not in (1,2):
                return original(x,scales,indices,codebook,norms,group_size,groups,bit,direction,identity_cb,cfg)
            if cfg is None and legacy._TUNING_PATH:
                cfg=legacy._offline_config(x,scales,indices,norms,group_size,bit,direction,identity_cb)
            if cfg is None:
                cfg=legacy.get_wxa8_config(bit,direction,x.shape[0])
            return exact_decode_matmul(x,scales,indices,codebook,norms,group_size,groups,bit,cfg)
        self.replace(legacy,'_launch',launch)

    def _install_cache(self):
        from turboquant_utils import rotation
        before=(rotation._MAX_CACHE_SIZE,rotation._MAX_BATCH_CACHE_SIZE)
        after=(max(before[0],16384),max(before[1],4096))
        self.stats['rotation_caps_before']=before
        self.stats['rotation_caps_after']=after
        if before!=after:
            rotation.clear_rotation_cache()
            self.replace(rotation,'_MAX_CACHE_SIZE',after[0])
            self.replace(rotation,'_MAX_BATCH_CACHE_SIZE',after[1])
            self.cache_changed=True
        else:
            self.cache_changed=False

    def install(self):
        from quantization.wxa16.bit_partitioned_moe import WxA16BitPartitionedGroupMoE
        from quantization.wxa8.bit_partitioned_moe import WxA8BitPartitionedGroupMoE
        import torch
        if 'step' in self.flags:
            self._install_step()
        if 'dispatch' in self.flags:
            self._install_dispatch()
        if 'cache' in self.flags:
            self._install_cache()
        if 'decode' in self.flags:
            self._install_decoder()
        for module in self.model.modules():
            if not isinstance(module,WxA16BitPartitionedGroupMoE):
                continue
            if self.flags.intersection(('fast','fusion')) and (
                module.enable_timing or module.enable_cuda_profile or getattr(module._cuda_prof,'enabled',False)
                or hasattr(module._cuda_prof,'timeline')):
                raise ValueError('Install fast/fusion only with diagnostic profilers and wall timers disabled')
            is_a8=isinstance(module,WxA8BitPartitionedGroupMoE)
            fuse=is_a8 and 'fusion' in self.flags
            if 'decode' in self.flags and is_a8:
                original=module._get_bit_context
                def context(device,original=original):
                    value=original(device)
                    self._register(value)
                    return value
                self.replace(module,'_get_bit_context',context)
            if fuse:
                from optimization_suite.kernels import silu_mul_rotate_quantize
                from turboquant_utils.rotation import generate_batch_rotation_matrices
                import turboquant_utils.triton_kernels_a8 as legacy
                def quantized_activation(moe,c,gu,start,end,prof):
                    gs=c['down_group_size']
                    G=(end-start)//gs
                    rot=generate_batch_rotation_matrices(gs,c['down_seed']+start,G,gs,gu.device,torch.float16)
                    return silu_mul_rotate_quantize(gu,rot,gs,c['down_cb_step'])
                def down_quantized(moe,c,bit,qi8,scales,start,end,prof):
                    gs=c['down_group_size']
                    output=legacy.wxa8_matmul_grouped_slice_in_features_gf(qi8,scales,
                        c['down']['indices_packed_gf'],c['down_cb_i8'],c['down']['norms_gf'],
                        gs,start,end,bit,norms_prescaled=c['down_norms_prescaled'])
                    return output.to(c['act_dtype']) if output.dtype!=c['act_dtype'] else output
                # New opt-in method is removed on restore, rather than left on the module.
                for name,method in (('_dq_quantized_activation',quantized_activation),('_dq_down_quantized',down_quantized)):
                    setattr(module,name,MethodType(method,module))
                    self.undo.append((module,name,_ABSENT))
                self.stats['fused_modules']+=1
            if 'fast' in self.flags or fuse:
                transformed=compile_method(type(module).forward,fast='fast' in self.flags,fusion=fuse)
                self.replace(module,'forward',MethodType(torch.no_grad()(transformed),module))
            if 'fast' in self.flags:
                for name in ('_gate_up_matmul','_down_matmul'):
                    original=getattr(module,name)
                    transformed=compile_method(original,fast=True)
                    self.replace(module,name,MethodType(transformed,module))
                self.stats['fast_modules']+=1
        return self

    def snapshot(self):
        result=dict(self.stats)
        if self.lookup is not None:
            result['dispatch_cache_entries']=sum(len(t) for t in self.lookup.tables.values())
        return result

    def restore(self):
        for obj,name,value in reversed(self.undo):
            if value is _ABSENT:
                delattr(obj,name)
            else:
                setattr(obj,name,value)
        self.undo.clear()
        if getattr(self,'cache_changed',False):
            from turboquant_utils import rotation
            rotation.clear_rotation_cache()

    def __enter__(self):
        try:
            return self.install()
        except Exception:
            self.restore()
            raise

    def __exit__(self,*args):
        self.restore()


_ABSENT=object()
