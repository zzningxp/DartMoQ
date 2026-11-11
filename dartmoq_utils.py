from collections import Counter
from urllib.parse import scheme_chars
import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib.pyplot as plt

import numpy as np

from typing import Optional, Tuple, List
import re
import time
import gc

from gptq_utils import GPTQ, Quantizer, find_layers
from turboquant_utils.dartmoq_backend import collect_expert_activation_inputs
from turboquant_utils.dartmoq_backend import turbo_fake_quant_linear
from turboquant_utils.dartmoq_backend import turboquant_outlier_activation_aware_rates
from turboquant_utils.dartmoq_backend import pruning_score_rates

QBATCH = 256
GROUPSIZE = 128
DEV = torch.device('cuda:0')

@torch.no_grad()
def analyze_experts_activation(layer, layer_idx, inps, K, modeltype, save_path=None):

    tick0 = time.time()
    batch_size, seq_len, emb_size = inps.shape
    total_samples = batch_size * seq_len

    activation_markers = torch.zeros(layer.mlp.gate.weight.shape[0]).to(inps.device)
    if modeltype == 'olmoe' or modeltype == 'qwen3_moe' or modeltype == 'qwen3':
        with torch.no_grad():
            hidden_states = inps.view(-1, emb_size)
            router_logits = layer.mlp.gate(hidden_states)
            router_logits = F.softmax(router_logits, dim=-1)
            _, top_indices = torch.topk(router_logits, K, dim=-1)
            # print(top_indices.shape)
            del router_logits, hidden_states
    else:
        if modeltype == 'deepseek_v3':
            with torch.no_grad():
                top_indices, top_values = layer.mlp.gate(inps)
        else:
            with torch.no_grad():
                top_indices, top_values, _ = layer.mlp.gate(inps)
                # print(top_indices.shape)

    for i in range(total_samples):
        activation_markers[top_indices[i]] += 1.0
    
    activation_rates = activation_markers / total_samples
    activation_rates = activation_rates.detach().cpu()

    if save_path:
        plt.figure(figsize=(10, 10))
        
        plt.subplot(1, 1, 1)
        plt.plot(range(activation_rates.shape[0]), np.sort(activation_rates.numpy()),  'b-', alpha=0.6)
        plt.title(f'Activation Rates for Layer {layer_idx}')
        plt.xlabel('Neuron Index')
        plt.ylabel('Activation Rate')
        plt.grid(True, alpha=0.3)
        
        # Add statistics for rates
        mean_rate = activation_rates.mean()
        std_rate = activation_rates.std()
        stats_text = (f'Mean rate: {mean_rate:.3f}\n'
                     f'Std rate: {std_rate:.3f}\n'
                     f'Max rate: {activation_rates.max():.3f}\n'
                     f'Min rate: {activation_rates.min():.3f}')
        
        plt.text(0.95, 0.95, stats_text,
                transform=plt.gca().transAxes,
                verticalalignment='top',
                horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        plt.savefig(save_path)
        plt.close()

    tick1 = time.time()
    print(f"analyze_experts_activation time for layer {layer_idx} is: {tick1 - tick0:.2f}")
    return activation_rates

@torch.no_grad()
def analyze_neuron_activations(act_fn, inps, gate_proj_weights, up_proj_weights, save_path: Optional[str] = None, sparsity = 0.1) -> Tuple[torch.Tensor, torch.Tensor]:
    h = act_fn(F.linear(F.normalize(inps, p=2, dim=-1), F.normalize(gate_proj_weights, p=2, dim=1)))
    scores = h * F.linear(F.normalize(inps, p=2, dim=-1), F.normalize(up_proj_weights, p=2, dim=1))

    K = max(1, math.ceil(scores.shape[-1] * sparsity))  # Top 10% neurons 
    # print("K (top neurons per sample):", scores.shape, K)

    scores = scores.detach().cpu()
    batch_size, seq_len, inter_size = scores.shape
    total_samples = batch_size * seq_len

    flat_states = scores.reshape(-1, inter_size)
    activation_markers = torch.zeros_like(flat_states)
    activation_values = torch.zeros_like(flat_states)
    
    for i in range(total_samples):
        sample_values = flat_states[i]
        abs_values = sample_values.abs().float()

        # Get indices of top-k absolute values
        top_values, top_indices = torch.topk(abs_values, k=K)
        activation_markers[i, top_indices] = 1.0
        for idx in top_indices:
            activation_values[i, idx] = abs_values[idx]

    # Sum up activations across all samples
    activation_counts = activation_markers.sum(dim=0)
    activation_values = activation_values.sum(dim=0)
    activation_rates = activation_counts / total_samples

    if save_path:
        plt.figure(figsize=(10, 10))
        
        # Plot 1: Activation rates histogram
        plt.subplot(3, 1, 1)  
        plt.hist(activation_rates.detach().to(dtype=torch.float32).numpy(), bins=500, edgecolor='black')
        plt.title('Distribution of Neuron Activation Rates')
        plt.xlabel('Activation Rate')
        plt.ylabel('Number of Neurons')
        plt.grid(True, alpha=0.3)
        
        # Add statistics for rates
        mean_rate = activation_rates.mean()
        std_rate = activation_rates.std()
        stats_text = (f'Mean rate: {mean_rate:.3f}\n'
                     f'Std rate: {std_rate:.3f}\n'
                     f'Max rate: {activation_rates.max():.3f}\n'
                     f'Min rate: {activation_rates.min():.3f}')
        
        plt.text(0.95, 0.95, stats_text,
                transform=plt.gca().transAxes,
                verticalalignment='top',
                horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        # Plot 2: Neuron indices vs Activation counts
        plt.subplot(3, 1, 2)  
        neuron_indices = np.arange(inter_size)
        stats_text = (f'Mean count: {activation_counts.mean():.3f}\n'
                     f'Std count: {activation_counts.std():.3f}\n'
                     f'Max count: {activation_counts.max():.3f}\n'
                     f'Min count: {activation_counts.min():.3f}')
        
        activation_counts = activation_counts.detach().to(dtype=torch.float32).numpy()
        activation_counts = sorted(activation_counts, reverse=True)

        plt.plot(neuron_indices, activation_counts, 'b-', alpha=0.6)
        plt.title('Activation Counts per Neuron Index')
        plt.xlabel('Neuron Index')
        plt.ylabel('Activation Count')

        plt.text(0.95, 0.95, stats_text,
                transform=plt.gca().transAxes,
                verticalalignment='top',
                horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Plot 3: Neuron indices vs Activation values
        plt.subplot(3, 1, 3)  
        neuron_indices = np.arange(inter_size)
        stats_text = (f'Mean value: {activation_values.mean():.3f}\n'
                     f'Std value: {activation_values.std():.3f}\n'
                     f'Max value: {activation_values.max():.3f}\n'
                     f'Min value: {activation_values.min():.3f}')
        
        activation_values = activation_values.detach().to(dtype=torch.float32).numpy()
        activation_values = sorted(activation_values, reverse=True)

        plt.plot(neuron_indices, activation_values, 'b-', alpha=0.6)
        plt.title('Activation Values per Neuron Index')
        plt.xlabel('Neuron Index')
        plt.ylabel('Activation Value')

        plt.text(0.95, 0.95, stats_text,
                transform=plt.gca().transAxes,
                verticalalignment='top',
                horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        plt.savefig(save_path)
        plt.close()
    
    return activation_rates
    # return activation_counts, activation_values, activation_markers

@torch.no_grad()
def construct_experts_by_rates(origin_rates, num_experts):

    # print("origin_rates:", origin_rates.shape)
    hidden_size = origin_rates.shape[0]
    neurons_per_expert = hidden_size // num_experts

    expert_groups = []
    expert_rates = []
    rates = origin_rates.float()
    # markers = activation_markers.float()

    expert_groups.append([])
    expert_rates.append(0.0)

    top_values, top_indices = torch.topk(rates, hidden_size)
    for i in range(num_experts):
        expert_indices = top_indices[i*neurons_per_expert:(i+1)*neurons_per_expert].tolist()
        rates = top_values[i*neurons_per_expert:(i+1)*neurons_per_expert].sum().item()
        expert_groups.append(expert_indices)
        expert_rates.append(rates)

    # Normalize expert rates, 1e-8 to avoid division by zero as GPTQ loss can be zero
    expert_rates = [e / (sum(expert_rates) + 1e-8) for e in expert_rates]
    return expert_groups, expert_rates

@torch.no_grad()
def lowrank_compress_svd(weight_matrix, lowrank_sparsity, save_path=None):
    U, S, Vh = torch.linalg.svd(weight_matrix.float(), full_matrices=False)

    if lowrank_sparsity is not None:
        rank = int(weight_matrix.shape[1] * (1 - lowrank_sparsity))
    else:
        S_sum = S.sum()
        cum = torch.cumsum(S, 0)
        rank = torch.searchsorted(cum, 0.99 * S_sum).item() + 1

    ratio = S[:rank].sum() / S.sum()
    # print(f"Rank: {rank}, Ratio: {ratio}")
    
    U_reduced = U[:, :]
    S_reduced = S[:]
    Vh_reduced = Vh[:, :rank]
    # print(U_reduced.shape, S_reduced.shape, Vh_reduced.shape)
    
    low_rank_matrix = torch.mm(U_reduced, torch.mm(torch.diag(S_reduced), Vh_reduced))
    # print(weight_matrix.shape, rank, low_rank_matrix.shape)

    if save_path:
        plt.figure(figsize=(12, 8))
        
        neuron_indices = np.arange(S.shape[0])
        stats_text = ()
        
        S_cpu = S.cpu().numpy()
        plt.plot(neuron_indices, S_cpu, 'b-', alpha=0.6)
        plt.title(f'SVD decomposition of weight matrix, rank={rank}')
        plt.xlabel('Neuron Index')
        plt.ylabel('Weight Value')

        plt.text(0.95, 0.95, stats_text,
                transform=plt.gca().transAxes,
                verticalalignment='top',
                horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
       
        plt.tight_layout()
        
        plt.savefig(save_path)
        plt.close()
    
    return low_rank_matrix.to(weight_matrix.dtype)

@torch.no_grad()
def analyze_gptq_quant_outlier(layer, layer_idx, hidden_states, ori_expert_num, wbits=2, quantmode='gptq', save_path=None, seed=42):
    print(f"analyze_gptq_quant_outlier layer: {layer_idx} with {wbits} bits")
    nsample = hidden_states.shape[0]

    gptq = {}
    groupsize = GROUPSIZE
    act_order = True
    static_groups = False
    filters = ['up_proj', 'gate_proj', 'down_proj']
    loss = {}
    
    for ff in filters:
        qmodule_all = find_layers(layer, filters=[ff])
        qbatch = min(QBATCH, ori_expert_num)

        for qmi in range(0, len(qmodule_all.keys()), qbatch):
            tick0 = time.time()

            qmodule = {k: qmodule_all[k] for k in list(qmodule_all.keys())[qmi: qmi + qbatch]}
            if len(qmodule.keys()) == 0:
                continue
            for name in qmodule.keys():
                split_name = name.split('.')[-1]
                gptq[name] = GPTQ(qmodule[name])
                gptq[name].quantizer = Quantizer()
                gptq[name].quantizer.configure(wbits, perchannel=True, sym=False, mse=False)

            def add_batch(name):
                def tmp(_, inp, out):
                    gptq[name].add_batch(inp[0].data.detach(), out.data.detach())
                return tmp
            handles = []
            for name in qmodule.keys():
                handles.append(qmodule[name].register_forward_hook(add_batch(name)))
            
            for isample in range(nsample):
                if split_name in filters:
                    ffn_sample = hidden_states[isample].unsqueeze(0)
                    with torch.no_grad():
                        layer.mlp(ffn_sample)
                else:
                    assert False, f"Not quantize {name}"

            for handle in handles:
                handle.remove()
            del handles

            for name in qmodule.keys():
                if quantmode == 'turboquant':
                    loss[name] = turbo_fake_quant_linear(
                        gptq[name].layer,
                        bit_width=gptq[name].quantizer.bits,
                        group_size=groupsize,
                        seed=seed+layer_idx,
                        rotation="qr",
                        update=False,
                    )
                else:
                    loss[name] = gptq[name].fasterquant(
                        name=f"layer_idx.{layer_idx}."+name, 
                        groupsize=groupsize, 
                        actorder=act_order, 
                        static_groups=static_groups, 
                        update=False)
                gptq[name].free()
                del gptq[name]
            
            tick1 = time.time()
            print(f"Simulate quant to find outliers, layer {layer_idx} {ff} {qmi}:{qmi + min(qbatch, len(qmodule.keys()))} bits: {wbits} time: {tick1 - tick0:.4f}")
            del qmodule

        del qmodule_all

    del gptq

    # print(loss)
    all_rates = []
    for expert_idx in range(ori_expert_num):
        if ori_expert_num == 1:
            u = f'mlp.up_proj'
            g = f'mlp.gate_proj'
            d = f'mlp.down_proj'
        else:
            u = f'mlp.experts.{expert_idx}.up_proj'
            g = f'mlp.experts.{expert_idx}.gate_proj'
            d = f'mlp.experts.{expert_idx}.down_proj'
        
        up_proj_loss = torch.sum(loss[u], dim=1)
        gate_proj_loss = torch.sum(loss[g], dim=1)
        down_proj_loss = torch.sum(loss[d], dim=0)
        # print(up_proj_loss.shape, gate_proj_loss.shape, down_proj_loss.shape)
        all_rates.append(up_proj_loss + gate_proj_loss + down_proj_loss)
        # rates = up_proj_loss / up_proj_loss.mean() + gate_proj_loss / gate_proj_loss.mean()
        
        del up_proj_loss, gate_proj_loss, down_proj_loss

    # print(f"Layer {layer_idx}, neural loss rates: ", all_rates)

    if save_path:
        rates = all_rates[0]
        plt.figure(figsize=(10, 10))
        
        for i, pp in enumerate([rates, up_proj_loss, gate_proj_loss]):
            plt.subplot(3, 1, i + 1)
            pps = pp.detach().cpu().to(dtype=torch.float32).numpy()
            # pps = sorted(pps, reverse=True)

            neuron_indices = np.arange(pp.shape[0])
            plt.plot(neuron_indices, pps, 'b-', alpha=0.6)
            plt.title('Distribution of Neuron Loss Rates')
            plt.xlabel('Neuron Index')
            plt.ylabel('Loss')
            plt.grid(True, alpha=0.3)
            
            mean_rate = rates.mean()
            std_rate = rates.std()
            stats_text = (f'Mean rate: {mean_rate:.3f}\n'
                        f'Std rate: {std_rate:.3f}\n'
                        f'Max rate: {rates.max():.3f}\n'
                        f'Min rate: {rates.min():.3f}')
            
            plt.text(0.95, 0.95, stats_text,
                    transform=plt.gca().transAxes,
                    verticalalignment='top',
                    horizontalalignment='right',
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        
        plt.savefig(save_path)
        plt.close()
    
    del loss
    torch.cuda.empty_cache()
    gc.collect()

    return all_rates

@torch.no_grad()
def analyze_turboquant_outlier_activation_aware(
    layer,
    layer_idx,
    hidden_states,
    ori_expert_num,
    wbits=2,
    mode="innerproduct",
    if_dense=False,
    save_path=None,
    use_activation_hooks=False,
    seed=42,
    direct_zero=False,
):
    print(f"analyze_turboquant_outlier_{mode} layer: {layer_idx} with {wbits} bits"
          + (" (direct zero reconstruction)" if direct_zero else ""))
    assert mode in ("innerproduct", "diagonal", "hessian", "qjl_sensitivity", "iipl", "mse", "activation"), f"Unknown TurboQuant outlier mode: {mode}"

    groupsize = GROUPSIZE
    flat_states = hidden_states.reshape(-1, hidden_states.shape[-1]).float()

    all_rates = []
    if if_dense:
        assert ori_expert_num == 1, "dense model n == 1"

    expert_inputs = (
        collect_expert_activation_inputs(layer, hidden_states, ori_expert_num, if_dense=if_dense)
        if use_activation_hooks
        else None
    )

    for expert_idx in range(ori_expert_num):
        tick0 = time.time()
        if ori_expert_num == 1:
            expert = layer.mlp
        else:
            expert = layer.mlp.experts[expert_idx]

        rates = turboquant_outlier_activation_aware_rates(
            expert,
            flat_states,
            bit_width=wbits,
            mode=mode,
            group_size=groupsize,
            seed=seed+layer_idx,
            rotation="qr",
            hessian_samples=hidden_states.shape[0] if mode == "hessian" else None,
            activation_inputs=expert_inputs[expert_idx] if expert_inputs is not None else None,
            activation_sample_counts=expert_inputs[expert_idx]["sample_counts"] if expert_inputs is not None else None,
            direct_zero=direct_zero,
        )

        all_rates.append(rates)
        tick1 = time.time()
        print(
            f"TurboQuant {mode} outlier, layer {layer_idx} expert {expert_idx} "
            f"bits: {wbits} time: {tick1 - tick0:.4f}",
            flush=True,
        )

    if save_path:
        rates = all_rates[0]
        plt.figure(figsize=(10, 10))
        plt.subplot(1, 1, 1)
        pps = rates.detach().cpu().to(dtype=torch.float32).numpy()
        neuron_indices = np.arange(rates.shape[0])
        plt.plot(neuron_indices, pps, 'b-', alpha=0.6)
        plt.title(f'Distribution of TurboQuant {mode} Neuron Loss Rates')
        plt.xlabel('Neuron Index')
        plt.ylabel('Loss')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()

    del flat_states, expert_inputs
    torch.cuda.empty_cache()
    gc.collect()

    return all_rates

def analyze_pruning_scores(
    layer,
    layer_idx,
    hidden_states,
    ori_expert_num,
    score="magnitude",
    if_dense=False,
    use_activation_hooks=False,
):
    """Per-neuron standard pruning scores for all experts of one layer.

    Used as the 0-bit candidate loss when --zero-bit-source is magnitude or
    activation (reviewer (d) baselines); cached as _b0{score}.pt by the caller.
    """
    assert score in ("magnitude", "activation"), f"Unknown pruning score: {score}"
    print(f"analyze_pruning_scores({score}) layer: {layer_idx}")

    flat_states = hidden_states.reshape(-1, hidden_states.shape[-1]).float()

    all_rates = []
    if if_dense:
        assert ori_expert_num == 1, "dense model n == 1"

    # magnitude is weights-only: no activation capture needed
    expert_inputs = (
        collect_expert_activation_inputs(layer, hidden_states, ori_expert_num, if_dense=if_dense)
        if use_activation_hooks and score == "activation"
        else None
    )

    for expert_idx in range(ori_expert_num):
        tick0 = time.time()
        if ori_expert_num == 1:
            expert = layer.mlp
        else:
            expert = layer.mlp.experts[expert_idx]

        rates = pruning_score_rates(
            expert,
            flat_states,
            score=score,
            activation_inputs=expert_inputs[expert_idx] if expert_inputs is not None else None,
        )

        all_rates.append(rates)
        tick1 = time.time()
        print(
            f"pruning score {score}, layer {layer_idx} expert {expert_idx} "
            f"time: {tick1 - tick0:.4f}",
            flush=True,
        )

    del flat_states, expert_inputs
    torch.cuda.empty_cache()
    gc.collect()

    return all_rates

@torch.no_grad()
def quant_layer_mix_precision(layer, layer_idx, quant_attn, n_experts, slice_expert_num,
                attn_hidden_states, ffn_hidden_states, attention_mask, position_ids, position_embeddings,
                qscheme, use_hybrid_moe, quantmode, seed=42, update_weight=True):
    print(f"Quantize layer {layer_idx}")
    nsample = attn_hidden_states.shape[0]
    assert attn_hidden_states.shape[0] == ffn_hidden_states.shape[0], f"attn_hidden_states.shape: {attn_hidden_states.shape}, ffn_hidden_states.shape: {ffn_hidden_states.shape}"

    groupsize = GROUPSIZE
    act_order = True
    static_groups = False
    sym = False
    ffn_filters = ['up_proj', 'gate_proj', 'down_proj']
    attn_filters = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'kv_a_proj_with_mqa', 'kv_b_proj']
    if quant_attn:
        filters = attn_filters + ffn_filters
    else:
        filters = ffn_filters
    
    for ff in filters:
        qmodule_all = find_layers(layer, filters=[ff])
        qbatch = QBATCH
        gptq = {}
        loss = {}
        bit_set = []

        for qmi in range(0, len(qmodule_all.keys()), qbatch):
            tick0 = time.time()

            qmodule = {k: qmodule_all[k] for k in list(qmodule_all.keys())[qmi: qmi + qbatch]}
            if len(qmodule.keys()) == 0:
                continue
            for name in qmodule.keys():
                split_name = name.split('.')[-1]
                gptq[name] = GPTQ(qmodule[name])
                gptq[name].quantizer = Quantizer()

                if split_name in attn_filters:
                    bit = qscheme['attn']
                    gptq[name].quantizer.configure(bit[0], perchannel=True, sym=sym, mse=False)
                else:
                    # Check for hybrid MoE structure: mlp.experts.expert_idx.sub_expert_idx.proj
                    if use_hybrid_moe:
                        # Hybrid MoE: mlp.experts.expert_idx.sub_expert_idx
                        # print(name)
                        hybrid_match = re.search(r'mlp\.experts\.(\d+)\.sub_expert_(\d+)\.', name)
                        if not hybrid_match: ## shared expert or standard mlp
                            if 'share' in name:
                                bit = qscheme['share']
                                gptq[name].quantizer.configure(bit[0], perchannel=True, sym=sym, mse=False)
                                print(f"share expert: {name}, bit: {bit[0]}")
                            else:
                                bit = qscheme['share'] # standard mlp, like 1st layer in deepseek model, use same bit as share expert
                                gptq[name].quantizer.configure(bit[0], perchannel=True, sym=sym, mse=False)
                                print(f"normal expert: {name}, bit: {bit[0]}")
                        else:
                            # Try to get bit from the expert object first (stored during reconstruction)
                            expert_id = int(hybrid_match.group(1))
                            sub_expert_id = int(hybrid_match.group(2))

                            # Get the parent expert module
                            parent_expert = layer.mlp.experts[expert_id]
                            if hasattr(parent_expert, 'sub_experts') and sub_expert_id < len(parent_expert.sub_experts):
                                sub_expert = parent_expert.sub_experts[sub_expert_id]
                                if hasattr(sub_expert, '_quant_bit'):
                                    bit = sub_expert._quant_bit
                                else:
                                    # Fallback to qscheme lookup
                                    bit_config = qscheme['expert'][expert_id]
                                    bit = bit_config[sub_expert_id]
                            else:
                                # Fallback to qscheme lookup
                                bit_config = qscheme['expert'][expert_id]
                                bit = bit_config[sub_expert_id]

                            gptq[name].quantizer.configure(bit, perchannel=True, sym=sym, mse=False)
                            bit_set.append(bit)
                            # print(f"hybrid expert: {name}, bit: {bit}")
                    else:
                        # Standard MoE structure
                        match = re.search(r'mlp\.experts\.(\d+)', name)
                        expert_id = int(match.group(1)) if match else -1
                        if expert_id == -1:
                            bit = qscheme['share']
                            gptq[name].quantizer.configure(bit[0], perchannel=True, sym=sym, mse=False)
                            print(f"share expert: {name}, bit: {bit[0]}")
                        else:
                            bit = qscheme['expert'][expert_id // slice_expert_num][expert_id % slice_expert_num]
                            gptq[name].quantizer.configure(bit, perchannel=True, sym=sym, mse=False)
                            bit_set.append(bit)

            def add_batch(name):
                def tmp(_, inp, out):
                    gptq[name].add_batch(inp[0].data.detach(), out.data.detach())
                return tmp
            handles = []
            # print("Registering hooks for modules: qmodule.keys():", qmodule.keys())
            for name in qmodule.keys():
                # if 'up' in name:
                #     print(f"Registering hook for {name} with bit configuration: {gptq[name].quantizer.bits} bits")
                handles.append(qmodule[name].register_forward_hook(add_batch(name)))
            
            for isample in range(nsample):
                if split_name in attn_filters:
                    attn_sample = attn_hidden_states[isample].unsqueeze(0)
                    try:
                        with torch.no_grad():
                            layer.self_attn(
                                hidden_states=attn_sample, 
                                attention_mask=attention_mask, 
                                position_ids=position_ids,
                                position_embeddings=position_embeddings)
                    except:
                        with torch.no_grad():
                            layer.self_attn(
                                hidden_states=attn_sample, 
                                attention_mask=attention_mask, 
                                position_ids=position_ids)
                elif split_name in ffn_filters:
                    ffn_sample = ffn_hidden_states[isample].unsqueeze(0)
                    with torch.no_grad():
                        layer.mlp(ffn_sample)
                else:
                    assert False, f"Not quantize {name}"

            for handle in handles:
                handle.remove()
            del handles

            tick1 = time.time()

            forward_event = torch.cuda.Event()
            forward_event.record(torch.cuda.current_stream())

            streams = []
            for name in qmodule.keys():
                ss = torch.cuda.Stream()
                streams.append(ss)
                with torch.cuda.stream(ss):
                    ss.wait_event(forward_event)
                    if gptq[name].quantizer.bits == 0:
                        if update_weight:
                            gptq[name].layer.weight = nn.Parameter(torch.zeros_like(gptq[name].layer.weight))
                        loss[name] = torch.zeros(1)
                    else:
                        if quantmode == 'turboquant':
                            loss[name] = turbo_fake_quant_linear(
                                gptq[name].layer,
                                bit_width=gptq[name].quantizer.bits,
                                group_size=groupsize,
                                seed=seed+layer_idx,
                                rotation="qr",
                                update=update_weight,
                            )
                        else:
                            loss[name] = gptq[name].fasterquant(
                                name=f"layer_idx.{layer_idx}."+name,
                                groupsize=groupsize,
                                actorder=act_order,
                                static_groups=static_groups
                            )

            for ss in streams:
                ss.synchronize()

            sum_loss = 0.0
            for name in qmodule.keys():
                if gptq[name] is not None:
                    gptq[name].free()
                    del gptq[name]
                if loss[name] is not None:
                    sum_loss += loss[name].sum().item()
                    del loss[name]

            tick2 = time.time()
            print(f"Quantize layer {layer_idx} {ff} {qmi}:{qmi + min(qbatch, len(qmodule.keys()))} {quantmode} time: {tick1 - tick0:.4f} + {tick2 - tick1:.4f}", end=" ")
            print(f"bit_set: {Counter(bit_set)} loss: {sum_loss:.6f}", flush=True)
            del qmodule

        del qmodule_all
        del loss, gptq

    torch.cuda.synchronize()

    torch.cuda.empty_cache()
    gc.collect()


@torch.no_grad()
def collect_all_linears_recursive(module, result=None):
    """Recursively collect all nn.Linear submodules, returning a list of
    (parent_module, name, linear_module) tuples.

    Handles nested structures such as the deepseek family's
    kv_a_proj_with_mqa (which contains q_a_proj / kv_a_proj), collecting by
    parent + attr name so each linear can be swapped back in place after
    quantization.
    """
    if result is None:
        result = []
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            result.append((module, name, child))
        else:
            collect_all_linears_recursive(child, result)
    return result


@torch.no_grad()
def quant_layer_mix_precision_wxa16(layer, layer_idx, quant_attn, n_experts, slice_expert_num,
                attn_hidden_states, ffn_hidden_states, attention_mask, position_ids, position_embeddings,
                qscheme, use_hybrid_moe, quantmode, seed=42, group_size=128):
    """
    WxA16 版本：真实量化，将 nn.Linear 替换为 WxA16Linear，删除原始 fp16 权重。

    流程：
        1. run the existing fake-quant flow without touching the weights
        (update_weight=False, loss computation only)
      2. quantize the original fp16 attention / shared-expert weights into
        packed format and swap them in place
    Ordering matters: this function must run after MoE reconstruction
    (reconstruct_moe_from_existing) and before
    WxA16BitPartitionedGroupMoE.from_build_block — the MoE experts' packed
    quantization is done by from_build_block; only attention and
    shared-expert linears are handled here.
    """
    print(f"Quantize layer {layer_idx} (WxA16 mode)")

    # ========== stage 0: pre-quantization memory stats ==========
    tick_stats = time.time()
    from quantization.wxa16.memory_stats import print_memory_stats_layer_before
    before_stats = print_memory_stats_layer_before(layer, layer_idx)
    print(f"  [DEBUG] print_memory_stats_layer_before time: {time.time() - tick_stats:.4f}s")

    # ========== stage 1: fake-quant analysis, weights untouched ==========
    tick_fakequant = time.time()
    quant_layer_mix_precision(
        layer, layer_idx, quant_attn, n_experts, slice_expert_num,
        attn_hidden_states, ffn_hidden_states, attention_mask, position_ids, position_embeddings,
        qscheme, use_hybrid_moe, quantmode, seed=seed, update_weight=False,
    )
    print(f"  [DEBUG] quant_layer_mix_precision (analyze only) time: {time.time() - tick_fakequant:.4f}s")

    gc.collect()
    torch.cuda.empty_cache()

    # ========== stage 2: convert original fp16 weights to packed format ==========
    print(f"  Converting to WxA16 packed format...")
    tick_convert_start = time.time()

    from quantization.wxa16.dartmoq_backend import wxa16_quantize_linear

    ffn_filters = ['up_proj', 'gate_proj', 'down_proj']

    # collect modules to quantize: (parent, name, linear, bit)
    tick_collect = time.time()
    all_modules = []

    # attention: recursively collect every nn.Linear inside self_attn
    # (including the MLA kv_a_proj_with_mqa nesting)
    if quant_attn:
        attn = getattr(layer, 'self_attn', None)
        if attn is not None:
            bit_attn = qscheme['attn'][0] if isinstance(qscheme['attn'], (list, tuple)) else qscheme['attn']
            for parent, name, linear in collect_all_linears_recursive(attn):
                all_modules.append((parent, name, linear, bit_attn))

    # shared experts: gated single expert (shared_expert, qwen3-style) and
    # ungated shared expert (shared_experts, deepseek family's single MLP with
    # n_shared-times intermediate) are both supported
    bit_share = qscheme['share'][0] if isinstance(qscheme['share'], (list, tuple)) else qscheme['share']
    for shared_attr in ('shared_expert', 'shared_experts'):
        shared_mod = getattr(layer.mlp, shared_attr, None)
        if shared_mod is None:
            continue
        for name in ffn_filters:
            if hasattr(shared_mod, name):
                linear = getattr(shared_mod, name)
                if isinstance(linear, nn.Linear):
                    all_modules.append((shared_mod, name, linear, bit_share))

    # standard MLP of non-MoE layers (deepseek family first layer) hangs off
    # layer.mlp directly; quantize at the share bitwidth (same treatment as
    # the fake-quant path in quant_layer_mix_precision)
    if hasattr(layer.mlp, 'gate_proj'):
        for name in ffn_filters:
            if hasattr(layer.mlp, name):
                linear = getattr(layer.mlp, name)
                if isinstance(linear, nn.Linear):
                    all_modules.append((layer.mlp, name, linear, bit_share))

    # MoE experts are not handled here: from_build_block takes care of them
    print(f"  [DEBUG] Collect {len(all_modules)} modules to convert: {time.time() - tick_collect:.4f}s")

    # convert the collected linears to WxA16
    tick_convert_modules = time.time()
    for i, (parent, name, linear, bit) in enumerate(all_modules):
        tick_module = time.time()
        if bit == 0:
            # 0-bit: zero the weights and keep the nn.Linear
            with torch.no_grad():
                linear.weight.zero_()
                if linear.bias is not None:
                    linear.bias.zero_()
            print(f"    [{i+1}/{len(all_modules)}] {name}: 0-bit zeroed: {time.time() - tick_module:.4f}s")
            continue

        # convert to WxA16Linear (8-bit goes through W8A16Linear with a
        # uniform codebook, which enables the A8 conversion later)
        tick_quantize = time.time()
        wxa16_linear = wxa16_quantize_linear(
            linear,
            bit_width=bit,
            group_size=group_size,
            seed=seed + layer_idx,
            rotation="qr",
            keep_on_gpu=True,
        )
        print(f"      wxa16_quantize_linear time: {time.time() - tick_quantize:.4f}s")

        # swap in place and drop the original fp16 weights
        setattr(parent, name, wxa16_linear)
        del linear
        gc.collect()
        print(f"    Done {name}: {time.time() - tick_module:.4f}s")

    print(f"  [DEBUG] All modules converted: {time.time() - tick_convert_modules:.4f}s")

    tick_convert_end = time.time()
    print(f"  Done WxA16 conversion: {tick_convert_end - tick_convert_start:.4f}s")

    torch.cuda.empty_cache()
    gc.collect()

    return before_stats
