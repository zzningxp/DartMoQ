"""Experimental kernels. No imports from this file until a CUDA test requests it.

The decoder keeps the legacy grouped INT8 arithmetic/accumulation and replaces
only exact 1/2-bit codebook loads. Legacy tile configurations are candidates,
not claimed to be retuned optima for this new implementation.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import cuda as tl_cuda


@triton.jit
def _exact_decode_matmul(x, xs, indices, cb, norms, out,
    B, N, K, INDEX_G_STRIDE, NORM_G_STRIDE, XS_STRIDE,
    GROUP_SIZE:tl.constexpr, NUM_GROUPS:tl.constexpr, BIT_WIDTH:tl.constexpr,
    BLOCK_B:tl.constexpr, BLOCK_N:tl.constexpr, BLOCK_K:tl.constexpr):
    rb=tl.program_id(0)*BLOCK_B+tl.arange(0,BLOCK_B)
    rn=tl.program_id(1)*BLOCK_N+tl.arange(0,BLOCK_N)
    mb=rb<B
    mn=rn<N
    total=tl.zeros((BLOCK_B,BLOCK_N),tl.float32)
    EPB:tl.constexpr=8//BIT_WIDTH
    PPG:tl.constexpr=GROUP_SIZE//EPB
    for g in range(NUM_GROUPS):
        nw=tl.load(norms+g*NORM_G_STRIDE+rn,mask=mn,other=0.0)
        ax=tl.load(xs+rb*XS_STRIDE+g,mask=mb,other=0.0)
        acc=tl.zeros((BLOCK_B,BLOCK_N),tl.int32)
        for k0 in range(0,GROUP_SIZE,BLOCK_K):
            rk=k0+tl.arange(0,BLOCK_K)
            mk=rk<GROUP_SIZE
            activation=tl.load(x+rb[:,None]*K+(g*GROUP_SIZE+rk)[None,:],mask=mb[:,None]&mk[None,:],other=0)
            offset=g*INDEX_G_STRIDE+rn[:,None]*PPG+(rk//EPB)[None,:]
            packed=tl.load(indices+offset,mask=mn[:,None]&mk[None,:],other=0).to(tl.uint8)
            idx=((packed>>(rk%EPB*BIT_WIDTH)[None,:])&((1<<BIT_WIDTH)-1)).to(tl.int32)
            if BIT_WIDTH==1:
                weights=(idx*254-127).to(tl.int8)
            else:
                magnitude=tl.where((idx==0)|(idx==3),127,38)
                weights=tl.where(idx>=2,magnitude,-magnitude).to(tl.int8)
            acc+=tl.dot(activation,tl.trans(weights),out_dtype=tl.int32)
        total+=acc.to(tl.float32)*ax[:,None]*nw[None,:]
    tl.store(out+rb[:,None]*N+rn[None,:],total.to(out.dtype.element_ty),mask=mb[:,None]&mn[None,:])


def exact_decode_matmul(x,x_scale,indices,codebook,norms,group_size,num_groups,bit_width,config):
    if bit_width not in (1,2):
        raise ValueError('Exact arithmetic decoder supports guarded 1/2-bit codebooks only')
    B,K=x.shape
    N=indices.shape[1]
    bb,bn,bk,warps,stages=config
    output=torch.empty((B,N),dtype=torch.float16,device=x.device)
    _exact_decode_matmul[(triton.cdiv(B,bb),triton.cdiv(N,bn))](
        x,x_scale,indices,codebook,norms,output,B,N,K,indices.stride(0),norms.stride(0),x_scale.stride(0),
        GROUP_SIZE=group_size,NUM_GROUPS=num_groups,BIT_WIDTH=bit_width,
        BLOCK_B=bb,BLOCK_N=bn,BLOCK_K=bk,num_warps=warps,num_stages=stages)
    return output


@triton.jit
def _silu_mul_rotate_quantize(gu,rot,qi8,scales,
    B,I,ROW_STRIDE,ROT_G_STRIDE,
    GROUP_SIZE:tl.constexpr,NUM_GROUPS:tl.constexpr,EXTRA_SCALE:tl.constexpr,BLOCK_B:tl.constexpr):
    group=tl.program_id(0)
    rb=tl.program_id(1)*BLOCK_B+tl.arange(0,BLOCK_B)
    rk=tl.arange(0,GROUP_SIZE)
    offset=rb[:,None]*ROW_STRIDE+group*GROUP_SIZE+rk[None,:]
    gate=tl.load(gu+offset,mask=rb[:,None]<B,other=0.0).to(tl.float32)
    up=tl.load(gu+offset+I,mask=rb[:,None]<B,other=0.0).to(tl.float32)
    # Match the two materialized FP16 rounding boundaries of PyTorch SiLU + mul.
    silu=(gate/(1.0+tl_cuda.libdevice.exp(-gate))).to(tl.float16)
    activation=(silu.to(tl.float32)*up).to(tl.float16)
    rj=tl.arange(0,GROUP_SIZE)
    p=tl.load(rot+group*ROT_G_STRIDE+rj[:,None]*GROUP_SIZE+rk[None,:])
    acc=tl.zeros((BLOCK_B,GROUP_SIZE),tl.float32)
    acc+=tl.dot(activation,tl.trans(p),out_dtype=tl.float32)
    amax=tl.max(tl.abs(acc),axis=1)
    step=tl.where(amax<1e-8*127.0,1e-8,amax/127.0)
    q=tl_cuda.libdevice.round(acc/step[:,None])
    q=tl.clamp(q,-127,127).to(tl.int8)
    output_offset=rb[:,None]*I+group*GROUP_SIZE+rk[None,:]
    tl.store(qi8+output_offset,q,mask=rb[:,None]<B)
    tl.store(scales+rb*NUM_GROUPS+group,(step*EXTRA_SCALE).to(tl.float16),mask=rb<B)


def silu_mul_rotate_quantize(gate_up,rotation,group_size,extra_scale):
    if gate_up.dtype!=torch.float16 or gate_up.ndim!=2 or gate_up.shape[1]%2 or gate_up.stride(1)!=1:
        raise ValueError('Fusion expects the contiguous-column FP16 gate/up result')
    B,width=gate_up.shape
    inter=width//2
    if group_size!=128 or inter%group_size:
        raise ValueError('This experiment supports aligned group_size=128 only')
    groups=inter//group_size
    if tuple(rotation.shape)!=(groups,group_size,group_size):
        raise ValueError('Rotation shape mismatch')
    q=torch.empty((B,inter),dtype=torch.int8,device=gate_up.device)
    scales=torch.empty((B,groups),dtype=torch.float16,device=gate_up.device)
    _silu_mul_rotate_quantize[(groups,triton.cdiv(B,32))](
        gate_up,rotation,q,scales,B,inter,gate_up.stride(0),rotation.stride(0),
        GROUP_SIZE=group_size,NUM_GROUPS=groups,EXTRA_SCALE=extra_scale,BLOCK_B=32,
        num_warps=4,num_stages=3,enable_fp_fusion=False)
    return q,scales


def smoke_test(flags):
    """Real CUDA correctness checks, including ragged rows and strided weights."""
    from turboquant_utils import triton_kernels_a8 as legacy
    from turboquant_utils.rotation import generate_batch_rotation_matrices
    result={'decode_cases':[],'fusion_cases':[]}
    generator=torch.Generator(device='cuda').manual_seed(1742)
    if 'decode' in flags:
        for bit,values in ((1,[-127,127]),(2,[-127,-38,38,127])):
            for B,N,G in ((1,17,1),(37,129,2),(129,256,4)):
                K=G*128
                x=torch.randint(-127,128,(B,K),dtype=torch.int8,device='cuda',generator=generator)
                # Slice both group and output-column dimensions: retain nontrivial strides.
                idx=torch.randint(0,256,(G+2,N+9,128//(8//bit)),dtype=torch.uint8,device='cuda',generator=generator)[1:1+G,3:3+N]
                norms=torch.rand((G+2,N+9),device='cuda',dtype=torch.float16,generator=generator)[1:1+G,3:3+N]
                scales=torch.rand((B,G),device='cuda',dtype=torch.float16,generator=generator)*0.01
                cb=torch.tensor(values,device='cuda',dtype=torch.int8)
                cfg=legacy.get_wxa8_config(bit,'gate_up',B)
                expected=legacy._launch(x,scales,idx,cb,norms,128,G,bit,'gate_up',cfg=cfg)
                actual=exact_decode_matmul(x,scales,idx,cb,norms,128,G,bit,cfg)
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
                result['decode_cases'].append({'bit':bit,'B':B,'N':N,'groups':G,'exact':True})
    if 'fusion' in flags:
        for B,I in ((1,128),(37,384),(129,896)):
            gu=torch.randn((B,2*I),device='cuda',dtype=torch.float16,generator=generator)*2
            rot=generate_batch_rotation_matrices(128,1044,I//128,128,gu.device,torch.float16)
            activation=torch.nn.functional.silu(gu[:,:I])*gu[:,I:]
            expected_q,expected_s=legacy.rotate_quantize_fused(activation,rot,128,I//128,extra_scale=0.0118956)
            actual_q,actual_s=silu_mul_rotate_quantize(gu,rot,128,0.0118956)
            delta=(actual_q.to(torch.int16)-expected_q.to(torch.int16)).abs()
            mismatch=float((delta!=0).float().mean())
            maximum=int(delta.max())
            torch.testing.assert_close(actual_s,expected_s,rtol=0.002,atol=1e-6)
            if maximum>1 or mismatch>0.002:
                raise RuntimeError(f'Fusion INT8 mismatch too large: max={maximum}, fraction={mismatch}')
            result['fusion_cases'].append({'B':B,'inter':I,'max_q_delta':maximum,'q_mismatch_fraction':mismatch})
    torch.cuda.synchronize()
    return result
