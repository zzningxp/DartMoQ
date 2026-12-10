# DartMoQP: A Unified Framework for Mixed-Precision Quantization and Pruning of Mixture-of-Experts Models

DartMoQP is a Mixture-of-Experts (MoE)-native unified framework for mixed-precision quantization and structured pruning, operating at micro-expert granularity. It brings quantization and pruning into a single loss space for joint sensitivity modeling and globally optimal bit allocation via dynamic programming.

---

## Key Contributions

### Challenges Addressed

1. **Separation between quantization and pruning** — 0-bit loss cannot be reliably measured in the same loss space as quantization, causing methods to stubbornly assign 1-bit to trivial neurons at ultra-low bitwidths.
2. **Quantizer-dependent error geometry** — weight-space metrics lose discriminative power under vector quantizers like TurboQuant due to rotation-induced isotropization.

### Core Insights

1. **Log-Domain Quadratic Loss Law**
   - Across representative per-row and vector quantizers, quantization loss is well fit by a quadratic function in the logarithmic domain (R² > 0.99 across neurons, experts, and layers)
   - This is an **empirical high-precision approximation** valid in the practical bitwidth range, not an exact mathematical theorem (rate-distortion-theoretic motivation provided in the paper)
   - Enables extrapolation of 0-bit (pruning) loss without manual hyperparameters, unifying pruning and quantization in a single continuous loss space
   - A simple conservative clipping safeguard (α = 2.0) handles edge-case units whose extrapolation falls below measured 1-bit loss

2. **Input Manifold-Aware Sensitivity**
   - For per-row quantizers (GPTQ): Hessian-aware loss already incorporates input calibration weighting, so weight-space MSE works well
   - For vector quantizers (TurboQuant): random rotation causes geometric isotropization, making weight MSE nearly uniform across neurons; an inner-product loss measured on the calibration input manifold restores sensitivity discrimination

3. **Quantizer-Agnostic Global DP Search**
   - Micro-expert granularity: neurons within each expert sorted by sensitivity and grouped into S micro-experts
   - Global ranking: all micro-experts ranked by importance (sensitivity × expert activation rate)
   - Monotonic DP search with non-increasing bit allocation constraint finds globally optimal assignment at target bpw
   - Time complexity: O(TWK²) where T = micro-expert count, W = bit budget, K = candidate bitwidths

4. **Seed Sensitivity Stabilization (Side Benefit)**
   - TurboQuant's random rotation introduces seed-dependent PPL fluctuation on some models
   - Mixed-precision allocation mitigates this as a side effect by protecting the high-sensitivity units that drive seed-induced variation
   - On DeepSeekMoE-v1, IPE-TQ-DP reduces C4 PPL range from 16.50–33.81 to 11.42–11.52 across 6 seeds

### Framework Architecture

<img src="figs/slice-moe-arch1.png" width="100%">
<img src="figs/slice-moe-arch2.png" width="100%">
<img src="figs/slice-moe-arch3.png" width="100%">

DartMoQP adopts a modular pipeline:
1. **Input manifold-aware multi-bit loss evaluation** per neuron
2. **0-bit loss extrapolation** via log-domain quadratic fitting
3. **Global DP search** for optimal mixed-precision allocation
4. **Deployment optimization** with expert merging and Triton kernels

---

## Log-Domain Quadratic Fit & 0-Bit Extrapolation

<img src="figs/log_quadratic_fit_deepseek_v1_L1.png" width="50%" align="right">

The central empirical finding is that quantization loss follows a quadratic form in the logarithmic domain:

$$\log L_i(b) = p_i b^2 + q_i b + r_i$$

where b is bitwidth and Lᵢ(b) is the proxy loss of the i-th unit. This is not a mathematically exact identity but a **high-precision empirical approximation** — median R² values exceed 0.99 across all evaluated models and layers.

**Why it matters**: Extrapolating the quadratic curve to b = 0 gives L̂ᵢ(0) = exp(rᵢ), placing pruning loss in the same continuous loss space as quantization. No manual pruning penalty coefficients are needed.

**Robustness**: A small fraction of low-sensitivity units (<5% under TurboQuant, <0.01% under GPTQ) have unreliable extrapolations; a simple conservative clip with α = 2.0 ensures robustness. For details and validation against direct zeroing loss, see the paper.

<img src="figs/r2_comparison_all_models_all_experts.png" width="100%">
<div align="center"><em>Goodness-of-fit R² of log-domain quadratic fitting across five MoE models (median near 0.99)</em></div>

<div style="clear: both;"></div>

---

## Sensitivity Metrics for Different Quantizers

Different quantizers require different sensitivity metrics. DartMoQP provides a unified search interface with quantizer-matched loss functions.

<img src="figs/quant_compare_deepseek-v1-moe-16b_L1.png" width="100%">

- **GPTQ (per-row)**: Uses Hessian-aware L2 loss $\mathcal{L}_{\text{GPTQ}} = (e_i^b)^\top C_X e_i^b$, consistent with local output error.
- **TurboQuant (vector)**: Uses L1 inner-product loss $\mathcal{L}_{\text{TQ}} = \mathbb{E}_{x\sim\mathcal{D}_{\text{calib}}}[|x^\top e_i^b|]$, measuring the projection of quantization error onto the calibration input distribution. This restores sensitivity discrimination after random rotation.

---

## Global Dynamic Programming Search

### Allocation Morphology

<img src="figs/allocation_dsv2_turbo_L2_flat_L24_skew.png" width="100%">

Uniform allocation assigns the same bitwidth to every micro-expert; DartMoQP's skewed allocation concentrates higher bitwidths in high-sensitivity regions while pruning (0-bit) low-sensitivity units — the structural signature of budget transfer.

### How It Works

1. **Within-expert neuron sorting** by sensitivity → micro-expert reconstruction
2. **Global micro-expert ranking** by sensitivity × expert activation rate
3. **DP search** with non-increasing bit allocation constraint
4. **Backtrack** to recover the optimal per-expert bit scheme

### Global vs. Layer-Wise Allocation

<img src="figs/global_vs_nonglobal_c4_turboquant_gptq.png" width="100%">

Cross-expert global DP reduces PPL by 0.05–0.10 and raises average downstream scores by 0.03–0.08 across all bitrates, with larger gains at <2 bpw.

---

## Results

DartMoQP achieves state-of-the-art performance across the full 0.5–3.0 bpw range on five mainstream MoE models:
- DeepSeekMoE-v1 (16B-A3B)
- DeepSeekMoE-v2-Lite (16B-A3B)
- Moonlight (16B-A3B)
- OLMoE-7B (7B-A1B)
- Qwen3-30B-A3B

### Perplexity vs. BPW (C4)

<img src="figs/result1-dsv1.png" width="45%">
<img src="figs/result1-dsv2.png" width="45%">
<img src="figs/result1-moonlight.png" width="45%">
<img src="figs/result1-olmoe.png" width="45%">
<img src="figs/result1-qwen3.png" width="45%">

IPE-TQ-DP consistently outperforms all baselines, with the gap widening as bitwidth decreases.

### FP16 and Uniform 8-Bit Baselines

Reference points for the quantization results below. All attention, shared-FFN, and routed-expert linear projections are quantized; embeddings, norm layers, and LM head remain in FP16. Group size = 128.

| Model | Weight Setting | WikiText2 ↓ | C4 ↓ | Avg. ↑ | ARC-C ↑ | ARC-E ↑ | PIQA ↑ | BoolQ ↑ | WinoGrande ↑ | MNLI ↑ | HellaSwag ↑ | MMLU ↑ |
|-------|---------------|-------------|------|--------|---------|---------|-------|-------|--------------|--------|-------------|--------|
| DSMoEv1 | FP16 | 6.507 | 9.042 | 0.675 | 0.520 | 0.798 | 0.807 | 0.783 | 0.748 | 0.497 | 0.792 | 0.452 |
| DSMoEv1 | GPTQ-W8 | 6.513 | 9.050 | 0.674 | 0.528 | 0.796 | 0.804 | 0.782 | 0.748 | 0.495 | 0.793 | 0.449 |
| DSMoEv1 | TurboQuant-W8 | 6.512 | 9.051 | 0.673 | 0.520 | 0.794 | 0.807 | 0.779 | 0.744 | 0.496 | 0.794 | 0.448 |
| DSMoEv2 | FP16 | 6.307 | 8.905 | 0.705 | 0.567 | 0.837 | 0.821 | 0.790 | 0.758 | 0.487 | 0.796 | 0.582 |
| DSMoEv2 | GPTQ-W8 | 6.312 | 8.910 | 0.707 | 0.567 | 0.838 | 0.821 | 0.792 | 0.767 | 0.495 | 0.796 | 0.579 |
| DSMoEv2 | TurboQuant-W8 | 6.311 | 8.914 | 0.704 | 0.565 | 0.836 | 0.818 | 0.789 | 0.757 | 0.497 | 0.795 | 0.578 |
| Moonlight | FP16 | 7.121 | 10.361 | 0.739 | 0.632 | 0.859 | 0.822 | 0.822 | 0.751 | 0.520 | 0.808 | 0.700 |
| Moonlight | GPTQ-W8 | 7.121 | 10.362 | 0.740 | 0.636 | 0.860 | 0.824 | 0.823 | 0.747 | 0.519 | 0.809 | 0.698 |
| Moonlight | TurboQuant-W8 | 7.123 | 10.365 | 0.738 | 0.631 | 0.861 | 0.822 | 0.820 | 0.747 | 0.518 | 0.809 | 0.698 |
| OLMoE | FP16 | 9.555 | 12.763 | 0.701 | 0.572 | 0.809 | 0.813 | 0.809 | 0.700 | 0.583 | 0.799 | 0.526 |
| OLMoE | GPTQ-W8 | 9.557 | 12.764 | 0.702 | 0.572 | 0.811 | 0.810 | 0.812 | 0.697 | 0.585 | 0.801 | 0.527 |
| OLMoE | TurboQuant-W8 | 9.565 | 12.771 | 0.699 | 0.567 | 0.809 | 0.807 | 0.812 | 0.688 | 0.583 | 0.799 | 0.527 |
| Qwen3 | FP16 | 8.706 | 12.149 | 0.796 | 0.682 | 0.882 | 0.829 | 0.891 | 0.697 | 0.815 | 0.777 | 0.795 |
| Qwen3 | GPTQ-W8 | 8.718 | 12.164 | 0.796 | 0.681 | 0.883 | 0.831 | 0.893 | 0.696 | 0.815 | 0.775 | 0.795 |
| Qwen3 | TurboQuant-W8 | 8.728 | 12.170 | 0.795 | 0.675 | 0.881 | 0.831 | 0.889 | 0.699 | 0.815 | 0.776 | 0.794 |

*Downstream tasks use 5-shot evaluation. ARC-Challenge, ARC-Easy, PIQA, and HellaSwag report normalized accuracy; others report accuracy. Avg. = unweighted mean over 8 tasks.*

## Method Naming Overview

We evaluate several method combinations. To avoid confusion, here is a concise naming reference consistent with the paper:

| Method Name | Quantization Backend | Sensitivity Metric | Search Strategy | Description |
|-------------|---------------------|-------------------|-----------------|-------------|
| GPTQ-Origin | GPTQ | — | Uniform (fixed bit) | Standard per-row GPTQ, uniform precision across all experts |
| TQ-Origin | TurboQuant | — | Uniform (fixed bit) | Standard vector-quantized TurboQuant, uniform precision |
| CAMERA-GPTQ | GPTQ | Energy-based (CAMERA) | Expert-level static | CAMERA's energy ranking + GPTQ, no DP search, 2 bpw only (industrial baseline) |
| CAMERA-TQ | TurboQuant | Energy-based (CAMERA) | Expert-level static | CAMERA's energy ranking + TurboQuant, no DP search, 2 bpw only (industrial baseline) |
| GEMQ | GPTQ | GEMQ's metric | Expert-level mixed-precision | Expert-level mixed-precision baseline (ICML 2026) |
| CAMERA-TQ-DP | TurboQuant | Energy-based (CAMERA) | Global DP | CAMERA's energy ranking within our DP search framework (apples-to-apples metric ablation) |
| GPTQ-DP | GPTQ | Hessian-aware loss | Global DP | GPTQ backend with unified 0-bit modeling + global DP search |
| IPE-TQ-DP (ours) | TurboQuant | Inner-product error (input manifold-aware) | Global DP | **Full DartMoQP**: TurboQuant backend + IPE sensitivity + unified 0-bit + global DP |

**Key baseline categories**:
- *Uniform-precision baselines*: GPTQ-Origin, TQ-Origin (only integer bitwidths)
- *CAMERA static baselines*: CAMERA-GPTQ, CAMERA-TQ (2 bpw industrial reference)
- *Mixed-precision search baselines*: GEMQ, CAMERA-TQ-DP
- *Our methods*: GPTQ-DP, **IPE-TQ-DP**

---

### 1.0 bpw (raw weight bits)

| Model | Method | WikiText2 ↓ | C4 ↓ | Avg. ↑ | ARC-C ↑ | ARC-E ↑ | PIQA ↑ | BoolQ ↑ | Winogrande ↑ | MNLI ↑ | Hellaswag ↑ | MMLU ↑ |
|-------|--------|------------|-----|--------|---------|---------|-------|-------|-------------|--------|-------------|--------|
| DSMoEv1 | GPTQ-Origin | 132.710 | 566.143 | 0.351 | 0.261 | 0.257 | 0.503 | 0.378 | 0.526 | 0.355 | 0.257 | 0.269 |
| DSMoEv1 | TQ-Origin | 663.677 | 723.955 | 0.350 | 0.246 | 0.266 | 0.517 | 0.378 | 0.531 | 0.355 | 0.258 | 0.250 |
| DSMoEv1 | GEMQ | 61548916.0† | 139172736.0† | 0.380 | 0.266 | 0.248 | 0.508 | 0.621 | 0.515 | 0.355 | 0.267 | 0.263 |
| DSMoEv1 | CAMERA-TQ-DP | 278.704 | 573.556 | 0.347 | 0.245 | 0.256 | 0.519 | 0.379 | 0.506 | 0.363 | 0.271 | 0.235 |
| DSMoEv1 | GPTQ-DP | 10.878 | **18.561** | **0.523** | **0.375** | 0.650 | **0.693** | 0.629 | **0.622** | **0.400** | **0.552** | 0.266 |
| DSMoEv1 | IPE-TQ-DP | **9.962** | 20.576 | 0.521 | 0.374 | **0.677** | 0.661 | **0.691** | 0.617 | **0.400** | 0.497 | 0.253 |
| DSv2-Lite | GPTQ-Origin | 142.748 | 210.266 | 0.373 | 0.235 | 0.273 | 0.514 | 0.594 | 0.519 | 0.328 | 0.270 | 0.249 |
| DSv2-Lite | TQ-Origin | 35.779 | 49.428 | 0.386 | 0.220 | 0.341 | 0.554 | 0.570 | 0.486 | 0.347 | 0.316 | 0.252 |
| DSv2-Lite | GEMQ | 36.000 | 70.717 | 0.397 | 0.224 | 0.383 | 0.558 | **0.598** | 0.515 | 0.350 | 0.300 | 0.245 |
| DSv2-Lite | CAMERA-TQ-DP | 37.792 | 51.508 | 0.384 | 0.230 | 0.316 | 0.550 | 0.572 | 0.504 | 0.336 | 0.307 | 0.260 |
| DSv2-Lite | GPTQ-DP | 59.076 | 100.628 | 0.360 | 0.240 | 0.272 | 0.503 | 0.540 | 0.508 | 0.317 | 0.265 | 0.235 |
| DSv2-Lite | IPE-TQ-DP | **8.833** | **18.258** | **0.503** | **0.369** | **0.670** | **0.671** | 0.489 | **0.579** | **0.388** | **0.502** | **0.358** |
| Moonlight | GPTQ-Origin | 354.383 | 569.412 | 0.363 | 0.238 | 0.308 | 0.532 | 0.453 | 0.499 | 0.344 | 0.282 | 0.251 |
| Moonlight | TQ-Origin | 222.648 | 260.441 | 0.383 | 0.225 | 0.327 | 0.549 | 0.556 | 0.500 | 0.348 | 0.300 | 0.261 |
| Moonlight | GEMQ | 33.456 | 67.938 | 0.436 | 0.257 | 0.462 | 0.587 | **0.644** | 0.523 | **0.376** | 0.359 | 0.278 |
| Moonlight | CAMERA-TQ-DP | 249.477 | 333.547 | 0.384 | 0.218 | 0.340 | 0.552 | 0.556 | 0.501 | 0.354 | 0.296 | 0.254 |
| Moonlight | GPTQ-DP | 57.326 | 132.215 | 0.385 | 0.224 | 0.333 | 0.548 | 0.546 | 0.497 | 0.360 | 0.314 | 0.255 |
| Moonlight | IPE-TQ-DP | **14.871** | **36.872** | **0.480** | **0.325** | **0.608** | **0.634** | 0.638 | **0.550** | 0.335 | **0.452** | **0.296** |
| OLMoE | GPTQ-Origin | 33766.7 | 18911.7 | 0.355 | 0.250 | 0.274 | 0.516 | 0.467 | 0.496 | 0.321 | 0.263 | 0.251 |
| OLMoE | TQ-Origin | 16508.1 | 8896.2 | 0.365 | 0.249 | 0.282 | 0.522 | 0.538 | 0.506 | 0.321 | 0.260 | 0.243 |
| OLMoE | GEMQ | 193.196 | 675.897 | 0.380 | 0.212 | 0.364 | 0.552 | 0.542 | 0.505 | 0.327 | 0.277 | 0.265 |
| OLMoE | CAMERA-TQ-DP | 16753.1 | 8156.7 | 0.374 | 0.264 | 0.292 | 0.521 | 0.565 | 0.504 | 0.319 | 0.262 | 0.263 |
| OLMoE | GPTQ-DP | 162.274 | 302.431 | 0.385 | 0.216 | 0.335 | 0.536 | 0.590 | 0.523 | 0.348 | 0.298 | 0.236 |
| OLMoE | IPE-TQ-DP | **22.588** | **42.137** | **0.478** | **0.341** | **0.567** | **0.631** | **0.617** | **0.580** | **0.373** | **0.427** | **0.285** |
| Qwen3 | GPTQ-Origin | 4221.86 | 4872.95 | 0.350 | 0.249 | 0.269 | 0.517 | 0.411 | 0.507 | 0.338 | 0.264 | 0.245 |
| Qwen3 | TQ-Origin | 1514.08 | 1284.21 | 0.358 | 0.244 | 0.283 | 0.516 | 0.455 | 0.500 | 0.335 | 0.284 | 0.252 |
| Qwen3 | GEMQ | 179.958 | 221.594 | 0.397 | 0.245 | 0.370 | 0.576 | 0.554 | 0.531 | 0.348 | 0.303 | 0.251 |
| Qwen3 | CAMERA-TQ-DP | 18.771 | 29.062 | 0.608 | 0.439 | 0.702 | 0.667 | **0.824** | 0.627 | 0.559 | 0.521 | **0.521** |
| Qwen3 | GPTQ-DP | 15.819 | 26.338 | 0.527 | 0.340 | 0.588 | 0.659 | 0.731 | 0.643 | 0.386 | 0.557 | 0.312 |
| Qwen3 | IPE-TQ-DP | **10.946** | **18.727** | **0.626** | **0.466** | **0.744** | **0.688** | 0.792 | **0.676** | **0.572** | **0.597** | 0.470 |

† *The GEMQ result on DSMoEv1 exhibits numerical divergence at this bitwidth due to position-dependent error accumulation from 1-bit expert quantization. Downstream tasks remain in a reasonable range because their short input contexts do not reach the divergence threshold. This is a boundary effect of operating at exactly 1 bpw with expert-level allocation and no intra-expert pruning — it disappears at 1.125 bpw. See the paper for detailed analysis.*

### 1.5 bpw (raw weight bits)

| Model | Method | WikiText2 ↓ | C4 ↓ | Avg. ↑ | ARC-C ↑ | ARC-E ↑ | PIQA ↑ | BoolQ ↑ | Winogrande ↑ | MNLI ↑ | Hellaswag ↑ | MMLU ↑ |
|-------|--------|------------|-----|--------|---------|---------|-------|-------|-------------|--------|-------------|--------|
| DSMoEv1 | GEMQ | 10.245 | 19.996 | 0.500 | 0.336 | 0.641 | 0.664 | 0.661 | 0.598 | 0.382 | 0.465 | 0.253 |
| DSMoEv1 | CAMERA-TQ-DP | 9.556 | 15.567 | 0.559 | 0.402 | 0.687 | 0.696 | 0.715 | **0.681** | 0.413 | 0.613 | 0.267 |
| DSMoEv1 | GPTQ-DP | 8.735 | **13.669** | 0.566 | 0.404 | 0.687 | **0.739** | 0.618 | 0.680 | **0.427** | **0.660** | **0.314** |
| DSMoEv1 | IPE-TQ-DP | **8.022** | 13.774 | **0.587** | **0.442** | **0.746** | 0.735 | **0.731** | 0.680 | 0.403 | 0.643 | **0.314** |
| DSv2-Lite | GEMQ | 13.348 | 31.328 | 0.457 | 0.282 | 0.563 | 0.638 | 0.621 | 0.533 | 0.352 | 0.407 | 0.257 |
| DSv2-Lite | CAMERA-TQ-DP | 8.982 | 14.218 | 0.600 | 0.439 | 0.721 | 0.715 | **0.772** | 0.640 | 0.442 | 0.638 | 0.433 |
| DSv2-Lite | GPTQ-DP | 11.119 | 19.646 | 0.485 | 0.339 | 0.605 | 0.636 | 0.585 | 0.562 | 0.375 | 0.495 | 0.281 |
| DSv2-Lite | IPE-TQ-DP | **7.323** | **12.610** | **0.614** | **0.475** | **0.767** | **0.729** | 0.724 | **0.656** | **0.464** | **0.657** | **0.439** |
| Moonlight | GEMQ | 21.403 | 55.076 | 0.463 | 0.294 | 0.516 | 0.596 | 0.651 | 0.553 | **0.410** | 0.405 | 0.282 |
| Moonlight | CAMERA-TQ-DP | 17.359 | 31.791 | 0.518 | 0.358 | 0.640 | 0.675 | **0.672** | **0.569** | 0.379 | 0.507 | 0.341 |
| Moonlight | GPTQ-DP | 19.319 | 46.681 | 0.449 | 0.277 | 0.488 | 0.605 | 0.636 | 0.546 | 0.323 | 0.428 | 0.289 |
| Moonlight | IPE-TQ-DP | **9.989** | **23.267** | **0.553** | **0.427** | **0.714** | **0.713** | 0.650 | 0.568 | 0.351 | **0.579** | **0.425** |
| OLMoE | GEMQ | 16.760 | 31.776 | 0.471 | 0.311 | 0.617 | 0.643 | 0.625 | 0.547 | 0.334 | 0.431 | 0.257 |
| OLMoE | CAMERA-TQ-DP | 33.461 | 46.650 | 0.517 | 0.375 | 0.611 | 0.683 | 0.654 | 0.586 | 0.400 | 0.541 | 0.287 |
| OLMoE | GPTQ-DP | 23.587 | 35.777 | 0.463 | 0.289 | 0.500 | 0.607 | 0.608 | 0.552 | 0.409 | 0.466 | 0.277 |
| OLMoE | IPE-TQ-DP | **15.104** | **22.778** | **0.575** | **0.437** | **0.692** | **0.706** | **0.694** | **0.664** | **0.435** | **0.593** | **0.380** |
| Qwen3 | GEMQ | 10.906 | 19.497 | 0.620 | 0.515 | 0.807 | 0.712 | 0.819 | 0.627 | 0.435 | 0.539 | 0.504 |
| Qwen3 | CAMERA-TQ-DP | 12.284 | 18.868 | 0.675 | 0.563 | 0.807 | 0.733 | 0.851 | 0.677 | **0.660** | 0.480 | 0.626 |
| Qwen3 | GPTQ-DP | 11.238 | 16.736 | 0.490 | 0.279 | 0.439 | 0.661 | 0.695 | 0.625 | 0.404 | 0.526 | 0.293 |
| Qwen3 | IPE-TQ-DP | **9.622** | **14.977** | **0.719** | **0.600** | **0.839** | **0.775** | **0.863** | **0.695** | 0.654 | **0.700** | **0.625** |

### 2.0 bpw (raw weight bits) — Industrial Mainstream Setting

| Model | Method | WikiText2 ↓ | C4 ↓ | Avg. ↑ | ARC-C ↑ | ARC-E ↑ | PIQA ↑ | BoolQ ↑ | Winogrande ↑ | MNLI ↑ | Hellaswag ↑ | MMLU ↑ |
|-------|--------|------------|-----|--------|---------|---------|-------|-------|-------------|--------|-------------|--------|
| DSMoEv1 | GPTQ-Origin | 8.617 | 12.911 | 0.583 | 0.427 | 0.722 | 0.755 | 0.666 | 0.695 | 0.355 | 0.720 | 0.324 |
| DSMoEv1 | TQ-Origin | 11.761 | 16.495 | 0.516 | 0.336 | 0.665 | 0.702 | 0.681 | 0.585 | 0.372 | 0.528 | 0.255 |
| DSMoEv1 | CAMERA-GPTQ | 8.272 | 12.695 | 0.592 | 0.433 | 0.722 | 0.752 | 0.688 | 0.679 | 0.414 | 0.700 | 0.347 |
| DSMoEv1 | CAMERA-TQ | 7.978 | 11.792 | 0.615 | 0.464 | 0.742 | 0.751 | **0.774** | 0.693 | **0.452** | 0.690 | 0.352 |
| DSMoEv1 | GEMQ | 7.224 | 11.965 | 0.597 | 0.454 | 0.768 | 0.770 | 0.700 | 0.696 | 0.396 | 0.669 | 0.323 |
| DSMoEv1 | CAMERA-TQ-DP | 7.804 | 11.856 | 0.624 | 0.464 | 0.750 | 0.763 | 0.764 | **0.712** | 0.450 | **0.729** | 0.358 |
| DSMoEv1 | GPTQ-DP | 7.994 | 12.304 | 0.603 | 0.437 | 0.747 | **0.779** | 0.666 | 0.702 | 0.415 | 0.728 | 0.355 |
| DSMoEv1 | IPE-TQ-DP | **7.214** | **11.302** | **0.627** | **0.480** | **0.775** | 0.777 | 0.754 | 0.709 | 0.434 | 0.716 | **0.374** |
| DSv2-Lite | GPTQ-Origin | 8.884 | 13.530 | 0.579 | 0.412 | 0.708 | 0.744 | 0.672 | 0.607 | 0.407 | 0.690 | 0.398 |
| DSv2-Lite | TQ-Origin | 7.958 | 11.025 | 0.651 | 0.480 | 0.784 | **0.781** | 0.760 | 0.704 | 0.455 | 0.730 | 0.515 |
| DSv2-Lite | CAMERA-GPTQ | 8.423 | 13.084 | 0.603 | 0.456 | 0.743 | 0.738 | 0.660 | 0.684 | 0.413 | 0.690 | 0.432 |
| DSv2-Lite | CAMERA-TQ | 7.396 | 10.952 | 0.656 | 0.487 | 0.781 | 0.770 | 0.785 | **0.725** | 0.469 | 0.730 | 0.504 |
| DSv2-Lite | GEMQ | 8.466 | 14.821 | 0.572 | 0.421 | 0.737 | 0.756 | 0.657 | 0.626 | 0.403 | 0.609 | 0.370 |
| DSv2-Lite | CAMERA-TQ-DP | 7.350 | 11.267 | 0.665 | 0.504 | 0.790 | 0.774 | **0.797** | 0.707 | 0.502 | **0.742** | 0.503 |
| DSv2-Lite | GPTQ-DP | 8.106 | 12.583 | 0.608 | 0.448 | 0.757 | 0.750 | 0.692 | 0.658 | 0.404 | 0.698 | 0.456 |
| DSv2-Lite | IPE-TQ-DP | **6.778** | **10.691** | **0.667** | **0.516** | **0.806** | 0.780 | 0.781 | 0.694 | **0.514** | 0.732 | **0.516** |
| Moonlight | GPTQ-Origin | 14.142 | 31.466 | 0.473 | 0.342 | 0.598 | 0.622 | 0.546 | 0.549 | 0.366 | 0.487 | 0.271 |
| Moonlight | TQ-Origin | 15.558 | 23.361 | 0.606 | 0.457 | 0.740 | 0.724 | 0.734 | 0.588 | 0.438 | 0.612 | 0.555 |
| Moonlight | CAMERA-GPTQ | 11.292 | 26.927 | 0.486 | 0.374 | 0.642 | 0.639 | 0.518 | 0.568 | 0.365 | 0.499 | 0.286 |
| Moonlight | CAMERA-TQ | 11.606 | 20.794 | 0.615 | 0.475 | **0.757** | 0.737 | **0.738** | 0.594 | 0.425 | 0.630 | **0.565** |
| Moonlight | GEMQ | 10.632 | 31.680 | 0.529 | 0.378 | 0.664 | 0.669 | 0.699 | 0.550 | 0.390 | 0.513 | 0.371 |
| Moonlight | CAMERA-TQ-DP | 10.357 | 20.762 | 0.607 | 0.468 | 0.747 | 0.733 | 0.734 | 0.594 | 0.428 | 0.628 | 0.526 |
| Moonlight | GPTQ-DP | 10.173 | 24.141 | 0.524 | 0.381 | 0.654 | 0.660 | 0.644 | 0.542 | 0.394 | 0.530 | 0.385 |
| Moonlight | IPE-TQ-DP | **8.022** | **16.589** | **0.620** | **0.514** | 0.784 | 0.735 | 0.678 | **0.624** | **0.439** | **0.651** | 0.532 |
| OLMoE | GPTQ-Origin | 20.790 | 29.033 | 0.529 | 0.377 | 0.612 | 0.681 | 0.628 | 0.571 | 0.421 | 0.607 | 0.336 |
| OLMoE | TQ-Origin | 15.123 | 17.788 | **0.651** | 0.495 | **0.757** | **0.771** | **0.777** | 0.669 | **0.558** | 0.716 | 0.469 |
| OLMoE | CAMERA-GPTQ | 18.450 | 26.905 | 0.544 | 0.388 | 0.616 | 0.685 | 0.661 | 0.578 | 0.445 | 0.613 | 0.367 |
| OLMoE | CAMERA-TQ | 14.726 | 18.834 | 0.637 | 0.493 | 0.741 | 0.761 | 0.755 | **0.681** | 0.471 | **0.717** | **0.480** |
| OLMoE | GEMQ | **10.497** | 17.226 | 0.545 | 0.439 | 0.721 | 0.732 | 0.629 | 0.626 | 0.328 | 0.580 | 0.301 |
| OLMoE | CAMERA-TQ-DP | 17.284 | 22.748 | 0.613 | 0.468 | 0.734 | 0.721 | 0.748 | 0.648 | 0.496 | 0.682 | 0.410 |
| OLMoE | GPTQ-DP | 15.547 | 22.333 | 0.558 | 0.409 | 0.646 | 0.687 | 0.681 | 0.613 | 0.427 | 0.620 | 0.383 |
| OLMoE | IPE-TQ-DP | 12.202 | **17.190** | 0.634 | **0.497** | 0.748 | 0.762 | 0.737 | 0.667 | 0.515 | 0.700 | **0.448** |
| Qwen3 | GPTQ-Origin | 13.045 | 19.989 | 0.555 | 0.373 | 0.612 | 0.709 | 0.741 | 0.628 | 0.453 | 0.630 | 0.293 |
| Qwen3 | TQ-Origin | 15.561 | 19.571 | 0.733 | 0.619 | 0.838 | 0.768 | 0.876 | 0.676 | 0.724 | 0.650 | 0.715 |
| Qwen3 | CAMERA-GPTQ | 11.685 | 18.581 | 0.553 | 0.387 | 0.633 | 0.729 | 0.679 | 0.665 | 0.385 | 0.670 | 0.278 |
| Qwen3 | CAMERA-TQ | 10.933 | 15.288 | 0.746 | 0.619 | 0.845 | 0.783 | 0.872 | 0.696 | 0.723 | 0.690 | 0.736 |
| Qwen3 | GEMQ | 9.499 | 14.040 | 0.715 | 0.610 | 0.843 | 0.791 | 0.852 | 0.695 | 0.562 | 0.711 | 0.659 |
| Qwen3 | CAMERA-TQ-DP | 10.282 | 14.752 | 0.746 | **0.660** | 0.862 | **0.798** | 0.883 | 0.700 | **0.788** | 0.537 | 0.742 |
| Qwen3 | GPTQ-DP | 9.833 | 14.802 | 0.635 | 0.471 | 0.729 | 0.737 | 0.820 | 0.680 | 0.578 | 0.677 | 0.387 |
| Qwen3 | IPE-TQ-DP | **9.266** | **13.603** | **0.757** | 0.638 | **0.855** | 0.789 | **0.880** | 0.699 | 0.698 | **0.737** | **0.763** |

### 0.5 bpw and 0.75 bpw Results

Refer to the paper for detailed results at ultra-low bitrates (0.5 and 0.75 bpw), where DartMoQP's unified pruning-quantization framework delivers the most dramatic improvements over baselines.

---

## Ablation Studies

### Unified 0-Bit Pruning

<img src="figs/ablation_0bit_prune_vs_disable_comparison.png" width="500">

Disabling 0-bit pruning increases C4 PPL by 15–30% at 0.5–1.5 bpw. The benefit is bitrate-dependent: at ultra-low bitrates, pruning frees weight bits for critical neurons and eliminates quantization metadata for pruned units, compounding the effective budget gain.

Measured on Qwen3-30B-A3B (8 slices, `--disable-0bit-prune`): IPE-TQ-DP degrades +17.4%/+26.3% (Wiki/C4) at 1.5 bpw and +3.9%/+6.0% at 2.0 bpw; GPTQ-DP degrades +102.5%/+131.3% at 1.5 bpw and +5.4%/+11.1% at 2.0 bpw — the 0-bit channel matters most at low bitwidth, and more so for the GPTQ ranking.

### Input Manifold-Aware Loss

<img src="figs/ablation_rank_mode_c4.png" width="500">

Comparing sensitivity metrics under TurboQuant: replacing weight MSE with inner-product metric improves sensitivity distinguishability dramatically, raising average downstream scores by 0.15–0.25 at 1 bpw.

### Micro-Expert Granularity

<img src="figs/ablation_slices_num_c4_ppl.png" width="500">

Finer granularity consistently yields lower PPL, confirming neuron sensitivity non-uniformity within experts. 8 micro-experts per expert provides the best accuracy–efficiency trade-off.

### Seed Sensitivity Stabilization

<img src="figs/seed_quant_ppl_boxplot.png" width="500">

**Model**: DeepSeekMoE-v1, 2.0 raw bpw.

| Seed | Fixed-bit TQ (2 slices) | | Fixed-bit TQ (8 slices) | | IPE-TQ-DP (ours) | |
|------|------------------------|--|------------------------|--|-------------------|--|
| | WikiText2 ↓ | C4 ↓ | WikiText2 ↓ | C4 ↓ | WikiText2 ↓ | C4 ↓ |
| 0 | 24.30 | 33.81 | 23.94 | 33.59 | 7.33 | 11.44 |
| 42 | 11.76 | 16.50 | 11.62 | 16.67 | 7.28 | 11.46 |
| 84 | 13.47 | 22.13 | 13.32 | 22.09 | 7.35 | 11.47 |
| 126 | 15.61 | 23.11 | 15.65 | 23.04 | 7.30 | 11.42 |
| 168 | 21.98 | 32.43 | 21.30 | 32.16 | 7.32 | 11.45 |
| 210 | 11.72 | 18.98 | 11.61 | 18.72 | 7.32 | 11.48 |

IPE-TQ-DP reduces C4 PPL range from 16.50–33.81 to 11.42–11.52 across 6 seeds by protecting the high-sensitivity units that drive seed-induced variation. This effect is strongest on models where baseline fluctuation is large; on models with more uniform sensitivity distributions, the primary benefit is accuracy improvement.

**Cross-model seed check (OLMoE-1B-7B, rotation seeds 42/43/44, sequential eval):**

| bpw | WikiText2 ↓ | C4 ↓ | Downstream Avg. ↑ |
|-----|-------------|------|-------------------|
| 1.0 | 22.29 ± 0.28 | 39.30 ± 0.75 | 0.473 ± 0.007 |
| 2.0 | 12.29 ± 0.05 | 17.32 ± 0.08 | 0.629 ± 0.006 |

Rotation-seed spread stays below 1% relative at both bitrates, and downstream averages move by <0.01 — consistent with the allocation absorbing the perturbation.

### Calibration Robustness

Two checks on DeepSeekMoE-v2-Lite at 1.0 bpw (IPE-TQ-DP), with cold caches:

| Calibration | WikiText2 ↓ | C4 ↓ |
|-------------|-------------|------|
| WikiText2, seed 42 | 9.04 | 18.44 |
| WikiText2, seeds 42–45 (mean ± std) | 8.82 ± 0.15 | 18.64 ± 0.18 |
| C4, seed 42 | 12.08 | 14.39 |

The calibration seed moves PPL by ≈1–2% relative; switching the calibration domain moves error in the expected direction (in-domain C4 improves 18.64→14.39, out-of-domain WikiText2 degrades 8.82→12.08), i.e. the allocation follows the calibration distribution but does not collapse without it.

---

## Calibration Dataset

All experiments use the **Wikipedia** calibration dataset, which is the de facto standard in the LLM quantization literature (GPTQ, AWQ, etc.), enabling direct comparison with published baselines.

**Role of calibration data across quantizer paradigms**:
- **GPTQ**: Strong dependence — calibration activations construct the Hessian and guide per-weight quantization with error compensation
- **IPE-TQ (DartMoQP)**: Moderate dependence — quantization itself is data-agnostic, but calibration data estimates neuron sensitivity via inner-product distortion, indirectly affecting ranking and allocation
- **Pure TurboQuant**: Data-agnostic — final weights depend only on original weights, random rotation matrix, and codebook

Evaluation is performed on C4 and downstream benchmarks that do not overlap with the calibration set, avoiding validation data leakage.

---

## Industrial Deployment

### Expert Merging and Memory Layout

The DP search produces structurally regular allocations: within each expert, neurons are sorted by sensitivity with non-increasing bitwidths. Micro-experts of the same bitwidth are merged into contiguous matrix blocks — zero impact on quantization accuracy, only storage reorganization. Pruned (0-bit) units are removed entirely.

### Triton Kernel Implementation

We have implemented a production-grade mixed-precision inference kernel based on Triton. The pipeline follows: scheme retrieval → expert merging → quantization → kernel execution.

**3D parallelization strategy**:
1. Different bitwidth groups within an expert → parallel scheduling
2. Rotation groups within each bitwidth level → further parallelization
3. GEMM operations within each rotation group → fine-grained parallelism

This design maximizes hardware utilization under the mixed-bitwidth constraint. The full inference code, including Triton kernel implementations and the expert-merging dispatcher, is provided for reproducibility.

### Accelerated Inference (WxA16 / WxA8)

The quantized models run through two real-quantization inference paths, sharing the **same packed checkpoint** (safetensors + meta.json, saved by `--save-quantized`):

- **WxA16** — mixed-bit packed weights (1/2/4/8 bit per micro-expert) with FP16 activations and FP16 tensor cores. Dequantization and GEMM are fused in a single Triton kernel (group-first layout: indices-packed uint8 + codebook + norms, per-expert row/column slicing), with rotation hoisting (grouped QR rotation lifted out of the expert loop) and per-bit tile configuration tables.
- **WxA8** — same packed weights with INT8 activations and INT8 tensor cores (IMMA). Activations are quantized per-token per-group by a fused rotate+quantize kernel (measured **18.75×** over the two-stage rotate-then-quantize path at realistic scales); the FP16 codebook is converted to INT8 at load time (expert codebook values remapped onto a uniform INT8 grid, `codebook[i] ≈ cb_i8[i] · step`; the 8-bit attention/shared experts are quantized with a uniform symmetric codebook so indices map directly to INT8 weights), with zero tensor copies between A16 and A8 (`--inference-quant-mode wxa8`).

Kernel-level comparison on RTX 5090 (2 bpw, realistic eval shapes): WxA8 kernels are **1.52×** faster than WxA16 (gate_up 1.59× / down 1.40×, `test/test_wxa8_kernel.py`).

**Uniform vs non-uniform codebooks**: the A16 path keeps the non-uniform (Lloyd-Max) expert codebooks in FP16, while the A8 path goes uniform — expert codebook values are remapped to a uniform INT8 grid at load, and the 8-bit attention/shared experts are quantized with a uniform symmetric codebook. Measured end-to-end across all five models × {1, 2} bpw, the two are indistinguishable: WikiText2 within ±0.04 and C4 within ±0.10 absolute (≤0.25% relative; worst cell Moonlight 1 bpw C4 40.17 vs 40.26). In this workload the uniform codebook — the enabler for direct index→INT8 mapping and INT8 tensor cores — costs no measurable quality.

### Speed Benchmarking

End-to-end wall time and PPL are measured per model × inference mode with the same eval harness (wikitext2 + c4, sequential eval, 32-sample batches, RTX 5090):

```bash
# Shell entry points live in runs/
# 1. Quantize and save packed checkpoints (5 MoE models; target bpw is
#    configurable via MOE_BPW, e.g. MOE_BPW=2 sh runs/run.q.sh, fractional ok)
sh runs/run.q.sh
# 2. Speed comparison: fp16 baseline vs wxa16 vs wxa8
sh runs/run.e.sh
```

| Model | fp16 | WxA16 | WxA8 | WxA16 vs fp16 | WxA8 vs fp16 |
|---|---|---|---|---|---|
| OLMoE-1B-7B | 97.3s | 83.0s | 75.3s | −14.7% | −22.7% |
| DeepSeekMoE-16B | 194.2s | 151.3s | 129.7s | −22.1% | −33.2% |
| DeepSeek-V2-Lite | 254.7s | 200.6s | 168.2s | −21.3% | −34.0% |
| Moonlight-16B-A3B | 182.2s | 194.7s | 160.9s | +6.8% | −11.7% |
| Qwen3-30B-A3B | 377.1s | 261.9s | 230.7s | −30.5% | −38.8% |

Quantized PPL matches the quantization-time numbers to 3 decimals in every cell (e.g. Moonlight 8.6260 vs 8.6242, Qwen3-30B-A3B 9.2268 vs 9.2282).

- All three modes use the same sequential-eval harness and batch granularity; the fp16 baseline is streamed layer-by-layer from CPU (`--standby-cpu`), while the quantized checkpoints (1.6–9.4 GB on disk across 1/2 bpw) stream with a fraction of the transfer cost — the memory-footprint advantage is part of the measured speedup.
- The first wxa8 run per model pays a one-time Triton JIT compilation cost (per expert shape); warm up the kernel cache with any single wxa8 eval before timing.
- Moonlight's WxA16 c4 case (120s vs 90s fp16) is the one cell above baseline: c4 routing activates many more experts/bits per token than wikitext2, which is the current optimization target (see `roadmaps/ROADMAP-turboquant-wxa16-wxa8-port.md` for the per-model table and development log).

**1 bpw vs 2 bpw** (same harness; PPL shown for the WxA16 load path — WxA8 stays within ±0.04 (wiki) / ±0.10 (c4) of WxA16, see the codebook note above):

| Model | FP16 wiki / c4 | 2 bpw wiki / c4 | 1 bpw wiki / c4 | ckpt size 2 → 1 bpw |
|---|---|---|---|---|
| OLMoE-1B-7B | 9.555 / 12.763 | 12.644 / 17.966 | 23.046 / 41.234 | 2.3 → 1.6 GB |
| DeepSeekMoE-16B | 6.506 / 9.039 | 7.410 / 11.795 | 10.540 / 21.620 | 5.5 → 3.8 GB |
| DeepSeek-V2-Lite | 6.305 / 8.900 | 7.007 / 11.203 | 9.261 / 18.925 | 5.3 → 3.7 GB |
| Moonlight-16B-A3B | 7.116 / 10.354 | 8.626 / 19.600 | 17.047 / 40.170 | 5.8 → 4.1 GB |
| Qwen3-30B-A3B | 8.692 / 12.136 | 9.227 / 13.718 | 10.940 / 19.419 | 9.4 → 6.1 GB |

Wall time (wikitext2 + c4, seconds):

| Model | FP16 | 2 bpw WxA16 / WxA8 | 1 bpw WxA16 / WxA8 |
|---|---|---|---|
| OLMoE-1B-7B | 97.5 | 81.1 / 74.1 | 76.6 / 70.6 |
| DeepSeekMoE-16B | 180.2 | 147.1 / 128.0 | 141.2 / 125.1 |
| DeepSeek-V2-Lite | 257.2 | 195.2 / 163.6 | 195.5 / 173.9 |
| Moonlight-16B-A3B | 178.7 | 188.2 / 158.7 | 181.4 / 154.9 |
| Qwen3-30B-A3B | 377.5 | 256.0 / 225.2 | 244.0 / 217.6 |

- 1 bpw keeps the packed path's inference speed (0-bit pruning removes whole micro-experts from the compute path) while cutting checkpoint size by ≈30% versus 2 bpw; FP16 wall time varies a few seconds between runs.
- Quantization-time vs load-time PPL agreement to 3 decimals also holds at 1 bpw (e.g. DSv2-Lite 9.2610 vs 9.2612, Moonlight 17.0465 vs 17.0474).
- Moonlight stays the outlier at both bitrates: 1 bpw WxA16 c4 (112s) remains above the FP16 baseline (88s), consistent with its dispersed c4 routing — same optimization target as above.

### Generation Throughput, VRAM & CUDA Graph Decode

`runs/run.bench.sh` (→ `src/bench_throughput.py`) measures reviewer-grade generation metrics per checkpoint × mode with a logits-consistency guard: checkpoint size in GiB with category breakdown (MoE packed / attn+shared packed / fp16 residual), effective bpw including all quantization metadata, per-phase peak VRAM (after-load / warmup / prefill / decode), and a prefill (L∈{16,128,2048} × B∈{1,4}) + decode (128/256 tokens × B∈{1,4}) latency/throughput grid, plus a per-stage MoE timing breakdown. Progressively resumable via markers in `logs/bench_done/`. Full tables: `papers/inference_bench_1031.md`. Highlights (RTX 5090, transformers 5.20 native modeling):

| ckpt | ckpt GiB | eff. bpw (incl. metadata) | peak VRAM | decode B1 (wxa8) |
|---|---|---|---|---|
| Qwen3-30B-A3B 1 bpw | 6.03 | 1.695 | 7.89 GiB | 78.8 ms/step, 12.7 tok/s |
| Qwen3-30B-A3B 2 bpw | 9.34 | 2.626 | 11.48 GiB | 82.6 ms/step, 12.1 tok/s |
| DSv2-Lite 1 bpw | 3.58 | 1.960 | 4.77 GiB | 41.8 ms/step, 23.9 tok/s |

The eager numbers above use the default host-orchestrated dispatch. `runs/run.graph.sh` (→ `src/graph_decode.py`) additionally captures one decode step as a CUDA graph via the device-side static dispatch (`DARTMOQ_STATIC_DISPATCH=1`, WxA8 only), with closed-loop token-match and a bf16-ulp tie-flip divergence gate: DeepSeek-V2-Lite 48.6→17.4 ms (2.78×, 57.2 tok/s), Qwen3-30B-A3B 1 bpw 79.1→28.4 ms (2.79×, 35.2 tok/s). `runs/run.profile.sh` (→ `src/profile_graph_decode.py`) wraps the replay in `torch.profiler` for per-kernel attribution (kernel-efficiency vs kernel-count tuning decisions).

### End-to-End Optimization: Quantitative Results (RTX 5090)

The paper does not make quantitative speed claims; the numbers below are measured in this repository and documented in `docs/DartMoQ_optimization_attribution_20261209.md` (methodology, per-optimization attribution, and reproducibility controls). Unless noted, all cells are **OLMoE-1B-7B, 2 bpw, WxA8, `slices=1`**, single RTX 5090, and every configuration passes a FP32 numerical gate before timing. Reproduction entry points: `runs/run.quant.and.save.sh` (build the 1/2 bpw checkpoints), `runs/bench_resident.sh` and `runs/bench_decode.sh` (resident / decode sweeps across execution variants), and `runs/run.graph.sh` / `runs/run.profile.sh` (graph replay and per-kernel attribution).

**Resident large-batch forward** (fixed 524,288 tokens, full LM-head logits):

| Setting | B1 | B4 | B32 |
|---|---|---|---|
| BF16 | — | ≈36.7k tok/s | ≈41.0k tok/s |
| Mixed precision + execution optimizations | 20.6k tok/s | **40.7k tok/s** | **44.4k tok/s** |

At large batch the kernel is bandwidth-bound and packed mixed-precision weights read ≈1/3 of the BF16 bytes, so the quantized path runs **+8–11% faster than BF16** at B4/B32 while resident VRAM drops from **14.0 GiB to 5.0 GiB (−64%)**. At 1 bpw the same stack reaches ≈47.8k tok/s (B4), confirming that bitwidth is not the speed bottleneck.

**Decode** (P32 prompt → 128 generated tokens; larger is better):

| Path | tok/s | vs eager legacy |
|---|---|---|
| Eager legacy (per-expert × per-bit launches) | 36.2 | 1.00× |
| + pooled executor (bit-pooled task organization) | 71.9 | 1.99× |
| + whole-step CUDA graph replay | **168.8** | **4.66×** |

Two attribution results matter more than the headline: (i) **tensor cores account for only ±2%** of the pooled-executor gain — the speedup comes from task organization (fewer, larger launches), not from low bitwidth or TC; (ii) the pooled/graph paths are **not bit-exact** (structure and top-1 match, logits deviate), so they are reported separately from the strictly equivalent optimizations (down-store, tile autotuning, hot-path pruning).

**Offline tile autotuning** (`src/tune_wxa8.py`, 209 real shapes traced → 142 reconfigured): kernel-level median **1.060×**, mean 1.093×, max 1.521×, **zero regressions**; end-to-end resident B32 rises 37,805 → **44,412 tok/s (+17.5%)** on the champion variant. The tuned table is bound to GPU/capability/torch/CUDA/Triton versions plus kernel-file hashes, and must be searched per protocol × checkpoint granularity: it is a **net loss on decode** and a net loss when an s1 table is reused for an s8 checkpoint.

**Checkpoint granularity sensitivity** (`slices=1` vs `slices=8`, OLMoE 2 bpw):

| Config | s1 B1 | s8 B1 | s1 B4 | s8 B4 | s1 B32 | s8 B32 |
|---|---|---|---|---|---|---|
| legacy | 17,061 | 8,218 (0.48×) | 35,505 | 28,770 (0.81×) | 37,805 | 37,389 (0.99×) |
| champion | 20,661 | 10,156 (0.49×) | 38,346 | 32,751 (0.85×) | 41,427 | 41,158 (0.99×) |

Finer slicing fragments the compute (more, narrower tasks) and only converges at B32; the optimization direction and ordering are unchanged, but **any speedup ratio must be quoted with its granularity** — the s8 champion still delivers +10.1% over the s8 legacy at B32 (41,158 tok/s).

**Quality cost at the same operating points** (same eval harness, WikiText2 PPL): 2 bpw is **+5%** over BF16 (1.40 vs 1.34); at 1 bpw the cost is model-dependent (+29% OLMoE, +5% Qwen3-30B-A3B relative to its own 2 bpw). These are quantization-quality costs, independent of the execution optimizations above.

*Measurement discipline*: resident and offload protocols are never mixed into one ratio; single-case repeatability is ≈1.7% median spread, cross-run 0.7–3.2%, so differences below 2% are not treated as conclusions.


---

## Visualization and Analysis

<img src="figs/multi_expert_sens_distribution_5models_b2.png" width="100%">
<img src="figs/multi_expert_allocation_qwen3-30b-a3b_L1_3-2-1.png" width="100%">

DartMoQP includes extensive visualization modules in the `src/viz/` directory. See the [Visualization Tools](#visualization-tools) section below for details.

---

## Installation

### Prerequisites

```bash
conda env create -f environment.yml
conda activate dartmoq
```

### Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA 11.8+
- Transformers
- Datasets
- NumPy
- Matplotlib

### Hardware

- **GPU**: NVIDIA RTX 5090 (32GB VRAM) or equivalent
- Qwen3-30B-A3B quantization: ≈2.5 hours on a single RTX 5090
- Layer-wise quantization with intermediate memory release enables large models on consumer GPUs

---

## Usage

### Basic Command

```bash
python src/run_dartmoq.py \
    <model_path> \
    <dataset> \
    [--slices N] \
    [--nsamples N] \
    [--rank-mode MODE] \
    [--quant-scheme SCHEME] \
    [--quantmode {gptq,turboquant}] \
    [--eval-zero] \
    [--save-model] \
    [--standby-layer-cpu] \
    [--sequential-eval]
```

### Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `model` | Path to HuggingFace model checkpoint | **Required** |
| `dataset` | Calibration dataset: `wikitext2`, `ptb`, or `c4` | **Required** |
| `--seed` | Random seed for calibration sampling | 42 |
| `--nsamples` | Number of calibration samples | 128 |
| `--slices` | Number of micro-experts per expert (S) | 1 |
| `--rank-mode` | Neuron ranking mode for expert reordering | None |
| `--quant-scheme` | Quantization scheme (fixed or global DP) | None |
| `--quantmode` | Quantization algorithm: `gptq` or `turboquant` | `turboquant` |
| `--eval-zero` | Enable zero-shot task evaluation | False |
| `--save-model` | Save quantized model to disk | False |
| `--standby-layer-cpu` | CPU standby mode for large models (loads to CPU, moves layers to GPU one-by-one) | False |
| `--sequential-eval` | Sequential PPL evaluation (layers on CPU, moved to GPU one-by-one) | False |
| `--no-use-hybrid-moe` | Disable hybrid MoE structure, use original experts | False |
| `--disable-0bit-compensation` | Disable 0bit overhead compensation | False |
| `--disable-0bit-prune` | Disable 0bit in DP search (only 1-4 bits, no pruning) | False |

### Rank Modes (`--rank-mode`)

#### Activation-Based Modes

| Mode | Description | Best For |
|------|-------------|----------|
| `expert_activation` | Rank by activation frequency | Baseline comparison |
| `energy` | Rank by energy contribution (CAMERA metric, for comparison) | Baseline comparison |
| `random` | Random ordering | Baseline comparison |
| `neuron_index` | Original neuron index order | Baseline comparison |

#### GPTQ-Specific

| Mode | Description | Best For |
|------|-------------|----------|
| `gptq_quant_outlier` | Rank by GPTQ Hessian-aware quantization loss | **GPTQ quantization** |

#### TurboQuant-Specific

| Mode | Description | Best For |
|------|-------------|----------|
| `turboquant_innerproduct` | Inner product loss in activation space | **Recommended for TurboQuant** |
| `turboquant_mse` | Pure weight-space MSE (no activation weighting) | Ablation only — not recommended |
| `turboquant_iipl` | Input-Intermediate Product Loss | Alternative |
| `turboquant_diagonal` | Diagonal Hessian approximation | Computationally constrained |
| `turboquant_hessian` | Full Hessian computation | Highest accuracy (slower) |
| `turboquant_qjl_sensitivity` | Quantized Johnson-Lindenstrauss sensitivity | Theoretical exploration |

### Quantization Schemes (`--quant-scheme`)

#### Fixed Bit Schemes

Format: `a{A}s{S}m{BIT_STRING}` — allocation for each slice (length must equal `--slices`).

Examples:
- `a8s8m22222222`: uniform 2-bit routed experts (2.0 bpw excluding overhead)
- `a8s8m44332211`: decreasing from 4 to 1 bit (2.5 bpw average)

#### Global Dynamic Programming Schemes

Format: `global-bpw-a{A}s{S}m{BPW}` — global DP with monotonic non-increasing allocation across all experts.

- `BPW`: target average bits per weight for routed experts (can be fractional)

**Important**: bpw values refer to weight bits only, not including quantization parameter overhead:
- GPTQ: ≈0.25 bpw overhead (groupsize=128)
- TurboQuant: ≈0.252 bpw overhead

All methods use groupsize=128. Actual total bpw ≈ `target_bpw + 0.25` (GPTQ) or `target_bpw + 0.252` (TurboQuant).

#### How Global DP Works

1. Per-expert neuron sorting by sensitivity
2. Global micro-expert sorting by importance (sensitivity × expert activation rate)
3. Monotonic DP search with non-increasing bit constraint
4. Remap global allocation back to per-expert schemes

### 0-Bit Compensation (Enabled by Default)

Pruned (0-bit) weights incur no quantization overhead (no scales, zero points, or codebook entries). This frees metadata budget for higher-precision units under the same raw-weight-bit constraint — a genuine advantage of unified modeling.

- 0-bit: `0.0` effective bits (no overhead)
- 1-bit: `1.25` effective bits (1 bit + 0.25 overhead)
- 2-bit: `2.25` effective bits
- ...

Disable with `--disable-0bit-compensation` for ablation studies.

### 0-Bit Pruning Control (Enabled by Default)

- With 0-bit enabled: DP uses bit set `{0, 1, 2, 3, 4}`
- Without 0-bit: DP uses bit set `{1, 2, 3, 4}`

Disable with `--disable-0bit-prune` for pure-quantization ablation.

### Standby CPU Mode for Large Models

`--standby-layer-cpu`: Loads entire model to CPU, moves one layer at a time to GPU for quantization, then back to CPU. Enables quantization of models too large to fit in GPU memory. Automatically enables sequential PPL evaluation.

`--sequential-eval`: Standalone sequential evaluation — keeps layers on CPU, moves to GPU one-by-one for PPL computation, caches hidden states.

---

## Recommended Combinations

### Industrial 2-Bit Deployment

```bash
# TurboQuant version (recommended for best quality)
python src/run_dartmoq.py \
    $MODEL_PATH \
    wikitext2 \
    --slices 8 \
    --nsamples 64 \
    --rank-mode turboquant_innerproduct \
    --quant-scheme global-a8s8m32222221 \
    --quantmode turboquant \
    --eval-zero

# GPTQ version
python src/run_dartmoq.py \
    $MODEL_PATH \
    wikitext2 \
    --slices 8 \
    --nsamples 64 \
    --rank-mode gptq_quant_outlier \
    --quant-scheme a8s8m44222220 \
    --quantmode gptq \
    --eval-zero
```

### Global Optimal Search (Any BPW)

```bash
# TurboQuant with IPE sensitivity + global DP (full DartMoQP)
python src/run_dartmoq.py \
    $MODEL_PATH \
    wikitext2 \
    --slices 8 \
    --nsamples 64 \
    --rank-mode turboquant_innerproduct \
    --quant-scheme global-bpw-a8s8m1.5 \
    --quantmode turboquant \
    --eval-zero

# GPTQ with global DP
python src/run_dartmoq.py \
    $MODEL_PATH \
    wikitext2 \
    --slices 8 \
    --nsamples 64 \
    --rank-mode gptq_quant_outlier \
    --quant-scheme global-bpw-a8s8m1.5 \
    --quantmode gptq \
    --eval-zero
```

### BPW Sweep

See `runs/run.sh` for examples of sweeping across bpw values from 0.5 to 4.0.

---

## Supported Models

- DeepSeekMoE-v1 (16B-A3B)
- DeepSeekMoE-v2-Lite (16B-A3B)
- Moonlight-16B-A3B
- OLMoE-1B-7B (7B-A1B)
- Qwen3-30B-A3B
- Most other MoE architectures with expert FFNs

---

## Loss Caching Mechanism

To avoid redundant computation during parameter sweeps:

1. **Quantization cache**: `intermediate_result/quant_outlier_{gptq,turboquant}/{rank_mode}/{model_id}/`
   - Per-layer per-bitwidth files: `{model_id}_L{layer_idx}_b{bit}.pt`
   - Contains per-neuron quantization loss for all experts in that layer
2. **Activation cache**: `intermediate_result/expert_activate/{model_id}/`
   - Per-layer files: `{model_id}_L{layer_idx}.pt`
3. **Groupsize**: Consistent groupsize of 128 across all cache computations
4. **Reuse**: Automatically reused across different rank modes, quant schemes, and seed values

---

## Visualization Tools

DartMoQP includes visualization modules in the `src/viz/` directory. All modules follow:
```bash
PYTHONPATH=src python -m viz.<module_name> --model <model_id_or_path> [--skip <panels>]
```

### Motivation & Headroom

| File | Purpose |
|------|---------|
| `headroom.py` | Motivation panels: AM/GM ratio, top-10% loss share, activation vs sensitivity |
| `budget_transfer.py` | Budget transfer visualization: reallocate bits from low to high sensitivity |
| `diagnose_bucket.py` | LDI bound vs DP curve diagnostic |
| `dump_activation_rates.py` | Per-layer expert activation rate dump |

### Sensitivity Geometry

| File | Purpose |
|------|---------|
| `metric_geometry.py` | CDF comparison, rotation energy-flattening, rank agreement, metric validity |
| `mse_vs_ipe_sensitivity.py` | MSE vs IPE sensitivity distinction |
| `rank_correlation.py` | Rank correlation across bit widths |

### Log-Quad Fit & 0-Bit Extrapolation

| File | Purpose |
|------|---------|
| `bit_loss_fit.py` | 0-bit loss extrapolation & validation, R² computation, multi-model summary |
| `overlap_distribution.py` | GPTQ vs TQ loss overlap, per-block log-loss quadratic fit |
| `validate_extrapolation.py` | Extrapolation vs direct zeroing loss validation (Spearman, MAE) |

### Seed Stability

| File | Purpose |
|------|---------|
| `seed_stability.py` | S.1–S.5: seed sweep, error placement, alignment, homogeneity, aggregate summary |
| `seed_influence_ppl_boxplot.py` | PPL boxplot across methods and seeds |
| `mp_seed_stability.py` | Multi-scheme seed stability with IPE metric |

### Ablation Visualizations

| File | Purpose |
|------|---------|
| `ablation_disable_0bit_prune.py` | 0-bit pruning vs disabled comparison |
| `ablation_global_ablation_plots.py` | Global vs non-global DP |
| `ablation_rank_mode.py` | Rank mode comparison (MSE vs IPE) |
| `ablation_slices_num.py` | Slice count ablation |
| `allocation_case_study.py` | 3 allocation strategies: Expert-fixed, Global-fixed, Global-BPW DP |

---

## Log Parser

Parses Slurm log files into aligned benchmark rows:

```bash
# Plain text output
python src/logs_parser.py slurm-*.out

# CSV / JSON / Markdown output
python src/logs_parser.py --format csv slurm-*.out
python src/logs_parser.py --format json slurm-*.out
python src/logs_parser.py --format md slurm-*.out
```

Extracts model configuration, perplexity results, zero-shot task metrics, runtime, and error status.

---

## Dense Model Quantization

DartMoQP is designed for **Mixture-of-Experts (MoE) models** and does not support dense models. For mixed-precision quantization of dense transformers, see:

[DartMQ](https://github.com/zzningxp/DartMQ) — A unified framework for mixed-precision quantization of dense transformer models.

---

## Citation

If you use DartMoQP in your research, please cite:

```bibtex
@inproceedings{dartmoqp2027,
  title={DartMoQP: A Unified Framework for Mixed-Precision Quantization and Pruning of Mixture-of-Experts Models},
  author={Zhang, Zhaoning and Wang, Jiahui and Li, Zhongxing and Qiao, Peng and Zhang, Libo},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2027}
}
```

---

## License

This project is released under the same license as the base models it quantizes. Please refer to the original model licenses for details.

## Acknowledgments

- GPTQ for the per-row quantization baseline
- TurboQuant for the vector quantization approach
- CAMERA for energy-based importance estimation (baseline comparison)
- GEMQ (ICML 2026) for the expert-level mixed-precision baseline
- ExLlamaV3 for high-performance inference kernel reference
- All MoE model authors for their open-source contributions
