# Roadmap: TurboQuant WxA16/WxA8 真量化加速移植（Qwen3.5 fork → DartMoQ）

> 调研日期：2026-09-17
> 源仓库：`../DartMoQ-Qwen3.5/`（从本仓库 `fae0532` 2026-07-02 分叉，之后做了 100+ 提交完成 turboquant triton WxA16/WxA8 加速与真量化 checkpoint 保存）

## 目标

为 DartMoQ 支持的五个 MoE 模型（olmoe、dsv1、dsv2、moon、qwen3-30b-a3b）移植：

1. turboquant triton WxA16（混合 bit packed 权重 + fp16 激活 + fp16 tensor core）与 WxA8（int8 激活 + int8 tensor core）加速推理
2. 真实量化参数保存/加载（packed safetensors + meta.json）
3. 直接 a8/a16 推理与速度测试

## 已确认的决策（2026-09-17 与用户讨论确认）

- qwen3 范围：只做 Qwen3-30B-A3B（MoE）；dense（0.6B/4B/8B）保持现状仅 eval
- 管线接入：新 packed 真量化路径与现有 fake-quant/gptq 路径**并存**，`--save-quantized` 自动启用真量化
- 节奏：WxA16 与 WxA8 一起移植（共用 checkpoint 格式与模块继承结构）
- 不移植 qwen3.5 特有 attention（delta_rule.py、norm_kernels.py、attn_profile.py）

## 调研关键结论

- 两边 `turboquant_utils/` 只有 3 个文件有差异：triton_kernels.py（345→1350 行）、quantize.py（274→817 行）、rotation.py（158→306 行），其余一致
- 内核完全通用：只依赖张量形状和 packed 布局（indices_packed_gf uint8 + fp16 码本 + norms + seed），不感知模型结构
- WxA8 与 WxA16 共用同一份 checkpoint：A8 是运行时类切换（继承 A16 类只覆盖 gate_up/down matmul），加载期 fp16 码本转 int8，零拷贝
- checkpoint 格式：`model.safetensors`（`bit_weights.{bit}.{gate_up|down}_{indices_packed|codebook|norms}`、attn packed、fp16 未量化参数、qmeta seed 冗余）+ `meta.json`（per-layer bit/group_size/seed/rotation/codebook_type、MoE expert 结构）
- DartMoQ 微专家结构（DartMoQHybridWrapper）= intermediate 维行切片，可自然映射到 bit 分桶 grouped-gemm 布局，DP/rank-mode 逻辑无需改动
- 五模型 mlp 结构：dsv1/dsv2/moon/qwen3moe 有 shared expert，olmoe 无；替换 mlp 时复用原 gate + shared expert 子模块

## 阶段计划

### 阶段 1：内核层（turboquant_utils）
- [x] 替换 triton_kernels.py / quantize.py / rotation.py 为 Qwen3.5 版本
- [x] 新增 triton_kernels_a8.py、kernel_autotune.py、cuda_profiler.py
- [x] 移植 test_triton_mixed_precision.py、test_triton_mp_moe_e2e_bench.py（e2e 依赖阶段 2 的 quantization 包，阶段 2 后跑）
- [x] 移植内核级测试 test_wxa8_kernel.py / test_wxa8_fused_quant.py / test_wxa8_cfg_compare.py / test_wxa8_tune.py / test_group_first_layout.py / test_p53_tune.py / wxa8_common.py
- [x] 核对 module.py TurboQuantLinear 对旧内核接口的调用兼容性（triton_fused_matmul/dual 均保留；viz/ 脚本用到的 turboquant_quantize/generate_rotation_matrix/hadamard_rotate 均保留）
- 测试结果（2026-09-17，dart312 环境）：A16 内核对拍通过（vs 反量化+GEMM 参考）；A8 内核对拍通过（kernel 级 1.52x：gate_up 1.59x / down 1.40x，含 SM 填充度分析）；rotate+quantize 融合对拍通过（hoist 场景 18.77x）；group-first 布局测试通过

### 阶段 2：量化模块层（新建 quantization/ 包）
- [x] quantization/wxa16/：linear.py、src/bit_partitioned_moe.py（WxA16Weights + BitPartitionedGroupMoE）、量化入口、memory_stats.py
- [x] quantization/wxa8/：linear.py、src/bit_partitioned_moe.py（继承 A16，覆盖 matmul 两处）
- [x] 适配五模型：新增 quantization/common/adapters.py 行为约定层（router_mode: deepseek_tuple3/tuple2/qwen3_moe/softmax_topk；shared_mode: gated/sum/none），按 model_type 一行映射，写入 meta.json 自描述；deepseek 家族 gate 喂 3D 输入；根目录 src/bit_partitioned_moe.py（fp16 中间版）补 shared_experts/top_k 透传
- [x] 删除 _build_hoisted_rotations 中结果被覆盖的死循环（原版合并残留，实际生效的是第二个循环，行为不变）

### 阶段 3：管线接线 + 保存加载
- [x] src/dartmoq_layer_reconstruct.py：记录 per-expert bit_to_indices；构建 layer_metadata（num_experts/hidden/inter/bit_list/top_k/router_mode/shared_mode）；返回 (moe, layer_metadata)；hybrid 分支补 shared_expert/shared_expert_gate 复制（原版只复制 shared_experts，qwen3 系门控共享专家会丢——附带修复）
- [x] src/dartmoq_hybridmoe.py：DartMoQHybridWrapper 加 bit_to_indices 参数
- [x] src/dartmoq_utils.py：quant_layer_mix_precision 加 update_weight 参数（0-bit/turboquant 分支）；新增 collect_all_linears_recursive + quant_layer_mix_precision_wxa16（attention 递归收集含 MLA 嵌套、shared_expert/shared_experts 双结构、非 MoE 层标准 MLP 按 share 位量化）
- [x] src/dartmoq_sequential.py：construct_moe 接线（use_wxa16 = --wxa16 或 --save-quantized；quant 分派；from_build_block 重组 + 旧结构清理；packed 路径要求 hybrid 模式）
- [x] 新建 src/dartmoq_quant_io.py（save/load/restore/convert_to_wxa8/collect_metadata + qmeta 种子核对 + auto_map 自定义代码拷贝）
- [x] src/run_dartmoq.py 加 `--wxa16`/`--save-quantized`；src/eval_dartmoq.py 加 `--load-quantized` + `--inference-quant-mode {wxa16,wxa8}`（位置参数自动识别量化目录）
- [x] 验证 dsv1/dsv2/moon 自定义 modeling 的 device_map="meta" 加载兼容性（test/test_meta_skeleton.py，五模型全过）
- [x] bf16 激活全链路验证（五个模型 checkpoint 为 bf16，qwen3.5 为 fp16——已单独验证 dtype 兼容）

### 阶段 4：测速与验证
- [x] 内核对拍测试（test_wxa8_kernel 1.52x / test_triton_mixed_precision / test_wxa8_fused_quant 18.77x / test_group_first_layout / test_wxa8_linear 安全阀 / test_wxa8_moe A8 vs A16 relerr~0.010-0.014）
- [x] 端到端 bench（test_triton_mp_moe_e2e_bench，小形状跑通，数值误差 0.14%；真实形状需按五模型配置 --bits/--hidden-size 等参数）
- [x] round-trip 测试（test/test_quant_io.py：gated/sum 双 shared 模式 + tuple3 gate + A8 转换，全过；A8 MoE relerr 0.014）
- [x] 全模型量化+保存：五个模型 2bpw checkpoint 全部生成并 eval 通过（2026-09-20，run.q.sh）：
  olmoe wiki 12.6387/c4 17.9668、dsv1 7.409/11.7952、dsv2 7.0075/11.2046、
  moon 8.6242/19.5983、qwen3-30b 9.2282/13.7167（2.3G/5.5G/5.3G/5.8G/9.4G）
- [x] wxa16/wxa8 推理测速 vs fp16 baseline（2026-09-21，run.e.sh 全量完成，三模式同 sequential + 32 批量口径）：
  | 模型 | fp16 | wxa16 | wxa8 | wxa16 vs fp16 | wxa8 vs fp16 |
  |---|---|---|---|---|---|
  | olmoe | 97.3s | 83.0s | 75.3s | -14.7% | -22.7% |
  | dsv1 | 194.2s | 151.3s | 129.7s | -22.1% | -33.2% |
  | dsv2 | 254.7s | 200.6s | 168.2s | -21.3% | -34.0% |
  | moon | 182.2s | 194.7s | 160.9s | +6.8% | -11.7% |
  | qwen3-30b | 377.1s | 261.9s | 230.7s | -30.5% | -38.8% |
  ppl 全部与量化时一致（如 moon 8.6260 vs 8.6242、qwen3 9.2268 vs 9.2282）。
  moon wxa16 的 c4（120s vs fp16 90s）是唯一未过线的点，c4 路由分散场景待优化。
- [x] 1bpw 全模型量化+保存+eval（2026-09-22/24，run.q.sh 的 bpw 抽为 MOE_BPW 变量）：
  五模型 1bpw checkpoint 落盘（1.6/3.8/3.7/4.1/6.1G，2bpw 为 2.3/5.5/5.3/5.8/9.4G），
  wxa16/wxa8 双模式 eval 全过（0922.3），量化时 vs 加载时 ppl 一致（偏差 ≤0.001，
  如 dsv2 9.2610 vs 9.2612、moon 17.0465 vs 17.0474）。
  1bpw vs 2bpw ppl（wiki/c4，wxa16）：olmoe 23.046/41.234 vs 12.644/17.966、
  dsv1 10.540/21.620 vs 7.410/11.795、dsv2 9.261/18.925 vs 7.007/11.203、
  moon 17.047/40.170 vs 8.626/19.600、qwen3 10.940/19.419 vs 9.227/13.718；
  速度与 2bpw 基本持平（0bit 专家整只跳过计算路径，checkpoint 缩小约 30%），
  moon wxa16 1bpw c4（112s）仍超 fp16 基线（88s），优化目标不变。
- [x] 码本均匀性实测（2026-09-24）：A16 路径 MoE 专家码本为 fp16 非均匀（Lloyd-Max），
  A8 路径加载时重映射到均匀 int8 网格（codebook[i]≈cb_i8[i]·step，
  build_int8_codebook），attention/shared 8bit 量化即用均匀对称码本（indices 直接
  映射 int8，WxA8Linear 前置条件）。五模型 × 1/2bpw 实测 wxa8 vs wxa16 ppl 无区别：
  wiki Δ≤0.036、c4 Δ≤0.091（相对 ≤0.25%，最差 moon 1bpw c4 40.170 vs 40.262）；
  与 kernel 级 relerr 一致（1bit 0.00647 vs 0.00651，码本贡献可忽略；8bit
  Lloyd-Max 直转 int8 会塌级（等效 W8→W6），已由量化期均匀码本规避，
  见 turboquant_utils/triton_kernels_a8.build_int8_codebook 注释）。
- [ ] autotune 驱动（test/test_p53_tune.py / test_wxa8_tune.py 已就绪，按五模型真实形状跑）
- [ ] moon wxa16 c4 场景优化（活跃专家/bit 多、内核启动密集；CudaStageProfiler 定位 + 配置重调）
- [ ] 遗留：_build_hoisted_rotations 上游原版有结果被覆盖的死循环已删；packed 字典缓存跨设备移动的陈旧引用与上游同构（load 路径 cache=None 惰性重建，安全）

## 阶段 5：CUDA graph decode、rebuttal 测速与 kernel 调优（2026-10 下旬起）

> 评审要口径：checkpoint GB、含 metadata/mask 的 effective bpw、峰值推理显存、
> prefill/decode 延迟、tokens/s、不同 batch/seq 吞吐；并回应"MoE 只访问
> routed experts、不规则调度、负载不均可能抵消带宽节省"。数据记录与证据链
> 统一放 `papers/inference_bench_1031.md`（以此为准确认口径）。

### 已完成

- [x] **CUDA graph decode 移植**（src/graph_decode.py + run.graph.sh）：wxa8 静态
  派发（DARTMOQ_STATIC_DISPATCH=1，设备端定形池 + whole 单步图）；transformers
  5.20 原生 modeling + StaticCache；mask native/buffer 双模式（native 失败自动
  换 buffer）；正确性三重门：闭环 greedy token 对拍（硬判据）+ teacher-forced
  logits 对拍（软判据）+ B2 分叉诊断
- [x] graph 结果（5090）：dsv2 48.6→17.4 ms（2.78×，57.2 tok/s，token 全等）；
  qwen3-1bpw 79.1→28.4 ms（2.79×，35.2 tok/s，DIFF@42 判定为 bf16 平局翻转：
  eager top-2 gap 严格 0，graph 1 ulp=0.1875 打破，无 NaN、prefill 逐位一致）
- [x] **B2 tie-flip 判据修正**（2026-11-01）：绝对阈值 1e-2 在大幅度 logits 下
  永不可达 → 参考 top-1 幅度下 bf16 ulp 的 4 倍（div 记 eager_top1_exp，旧
  JSON 无键回落旧判据）；判定抽成 classify_b2_divergence，测试
  test/test_graph_b2_verdict.py 四组 PASS（nextafter 实测 bf16 间距锚定公式）
- [x] **rebuttal 测速 bench**（src/bench_throughput.py + run.bench.sh）：ckpt GiB
  分类分解 / eff bpw 含全部 metadata / 分相位峰值 VRAM / prefill L{16,128,2048}
  ×B{1,4} / decode 128/256 tok / MoE 分阶段耗时 / logits 一致性门；
  marker 断点续跑；已完成 8/20 格（dsv2×4、qwen3×4，全 PASS）
- [x] MoE 阶段分解回应调度质疑：dsv2 sort/scatter+router 仅占 step ~10%，
  瓶颈是 dequant-GEMM kernel 本身；p99/mean 抖动 <15%（负载不均影响有限）
- [x] **transformers 5.20 router 适配修复**：OlmoeTopKRouter 返回 3 元组
  (logits, scores, indices)（scores 已 topk+renorm 直接采用），adapters.py
  softmax_topk 分支三级兼容；测试 test/test_router_adapters.py 三项 PASS
- [x] run.bench.sh 加第三列 flags：dsv1/moon 带 --trust-remote-code
  （DeepseekForCausalLM 无 5.20 原生支持；1102 更新：moon 改走 5.20 原生
  deepseek_v3 去掉该 flag，见下）
- [x] 仓库清理：e4_alloc_baselines.py 移 src/viz/（root 路径插入 + REPO 提升，
  test/run.e4.sh 同步；selftest ALL OK）
- [x] **graph replay 逐 kernel profile**（2026-11-01，run.profile.sh）：
  qwen3 27.4ms/step（elementwise 胶水 12.08ms/49%，8521 launch/步，全步
  ~10,403 kernel）vs dsv2 16.0ms（6.47ms/46%，4729 次）；in-graph gap
  11–12%。结论：主线 kernel 数量（bit-pool 合 launch、gu/dn 融合——胶水
  是 bit-partition 实现通病，两模型同为 46–49%，五模型通吃），次线 triton
  768 维 shape 配置（qwen3 有效 162 vs dsv2 调过的 241 GFLOPS）
- [x] **bench 20/20 全 PASS**（1102 三轮修复 → 1104.1 FRESH 全量重跑，
  `FRESH=1 bash run.bench.sh` 清 marker 全量重测；src/logs_parser.py 新增 bench
  日志解析，自动识别出表/csv/json/md）。1102 修复三连：
  ① olmoe `mlp_returns_tuple` 版本门控——meta 存值是 4.57 宿主约定非
  checkpoint 属性，5.x 宿主下按安装版本重判（adapters.py
  mlp_returns_tuple / mlp_returns_tuple_from_meta，test_mlp_returns_tuple
  10 项过）；② dsv1 `_patch_legacy_rope_scaling`（5.x AutoConfig 把 None
  物化成 dict，老 remote 读 ["type"] 崩）+ `_patch_legacy_cache_api`
  （from/to_legacy_cache、get_usable_length 三方法按 5.x layers 结构补齐，
  CPU 探针 bench 同款路径验证：tuple cache 回传 + mask 增长 + no-cache
  前向）；③ moon deepseek_tuple2 长度分发（5.20 原生 DeepseekV3TopkRouter
  3 元组 vs 旧 remote 2 元组，test_router_adapters 5/5）
- [x] **fork 55tps 口径核对**（P2 关闭，2026-11-04）：55.2 tok/s =
  Qwen3.5-35B-A3B graph 18.0ms/step（40 层=30 GDN 线性+10 full、moe_inter
  512 → MoE FLOPs/token 1.34G，本项目 qwen3 2.41G 为其 1.8×）；eager 两边
  一致 ~77ms（~10⁴ kernel/步 launch 墙掩盖模型差异，port 无退化）；
  55 不作为 qwen3-30b 目标口径，同栈标尺 dsv2 graph 57.2–62.6；
  qwen3 路径量化：胶水 12.08→~4ms + triton 调优 → 18–20ms ≈ 50–55 tok/s。
  详录 papers/inference_bench_1031.md
- [x] **P0 kernel 数量优化 A+B 段**（2026-11-04）：qwen3 graph
  **35.2→50.9 tok/s**（18.66ms/step，4.0× eager）。静态派发 MoE 每层
  ~217→29 kernel：A 段 silu×mul×mask / 加权散射尾融合、池簿记/清零/散写
  三连 kernel（LUT 自计数取代层级 counts 链）、x16 每层一次 hoist；B 段
  norms 1/sqrt(gs) 入 GEMM kernel（NORM_INV，免 host cast+mul）、gate_up
  gather 内联进 GEMM（GATHER_X，免两笔 index_select 物化）。对拍
  （parity 1.3e-3）/fidelity（双路由 bitwise）/毒注 A/B/守卫全过
  （test_moe_static_dispatch：小测 kernel 247→55，replay 0.300→0.068ms）；
  GPU 主流程 1104.2 重测：胶水 12.08→4.37ms、gap 2.9→1.45ms，DIFF 均判
  tie-flip benign。工具：src/logs_parser.py 增 graph 日志解析、
  run.graph.sh/run.profile.sh 增 FRESH=1 清 marker

### 待办（调优路径，按性价比排）

- [ ] **P0-C：三池合 launch**（A+B 段已闭环，2026-11-04）：簿记/清零/
  散写每层 9→3 launch（拼接 expert_info + 常驻缓冲并段 + K3 二维 grid），
  估 gap 1.45→~1.0ms；收益递减，排在 P1 调优之后
- [ ] P1：triton 768 维 shape 配置调优（other 桶 8.19ms 主体
  _wxa8_merged_kernel_gf，qwen3 162 vs dsv2 241 GFLOPS，追平估
  +~10 tok/s；test/test_p53_tune.py、test_wxa8_tune.py 就绪）
- [ ] P1：baseline 对标格（bf16 原模型双卡 57GiB 可跑、单卡放不下本身是
  卖点；NF4 需装 bitsandbytes——5090=sm_120 要新版）；src/bench_throughput.py
  加 --baseline 加载分支（未写）
- [ ] P1：graph 数字扩展（2bpw 档；GRAPH=1 bash run.bench.sh 或
  run.graph.sh CKPTS 加行）
- [ ] 继承：autotune 驱动、moon wxa16 c4 优化（阶段 4 遗留，见上）


## 修复记录（2026-09-19/20）

1. **convert_to_group_first 单 group norms 形状 bug**（上游同源 bug，qwen3.5 模型形状下从未触发）：
   单 group 时 packed 量化的 norms 是 1-D (N,)，`norms.t()` 不变形导致 down 1-group
   回退路径 `norms_slice[0]` 取到标量 → 输出数值爆炸（inf/NaN）。已修复（unsqueeze 后转置），
   直接验证 diff 0.047（fp16 舍入级）。触发场景：某 bit 分桶总神经元数 == group_size
   （如稀有位宽 bit=1 或小模型的 bit 桶）。A8 down 同根因一并修复。
2. **drop_runtime_caches 显存滞留修复**：standby 流程 layer.to('cpu') 只搬注册 buffer，
   `_packed` 字典与 gf 布局缓存持有旧 GPU 张量引用 → 每层滞留约一份 packed 权重显存。
   WxA16BitPartitionedGroupMoE / WxA8Linear 新增 drop_runtime_caches()，
   在 dartmoq_sequential（量化侧）与 eval_dartmoq cmoe_ppl_eval_sequential（评估侧）
   的 layer.to('cpu') 后调用；forward 按当前 buffer 设备惰性重建（已验证 drop+rebuild
   数值与首次一致）。
3. 脚本：run.q.sh（五模型 2bpw 量化保存，quant_ckpt/<name>-2bpw 独立子目录）、
   run.e.sh（五模型 × fp16/wxa16/wxa8 三模式速度对比）。
4. bf16 激活全链路验证补充：五个模型 checkpoint 为 bf16（qwen3.5 为 fp16），
   已单独验证 bf16 输入下 forward 数值正常（此前仅 fp32 覆盖）。
5. **tool_utils.force_release_inactive_splits 设备切换不恢复**（既有 bug，triton 才暴露）：
   set_device(1) 后不恢复，standby 双卡初始化后进程当前设备停在 cuda:1，
   triton kernel 用 cuda:0 张量 launch → cuPointerGetAttribute INVALID_VALUE →
   报 "Pointer argument ... (cpu tensor?)"。已修（函数末尾恢复原设备）。
6. **convert_to_group_first 单 group norms**、**0-bit/3-bit 位宽**、**128 对齐自动 slices**
   修复见上（2026-09-19/20 记录）。
7. qwen3-30b 首次运行层 37 "CUDA error: unknown error" 为驱动挂死前兆（重启后
   同参数全量通过）；已加每层结束 torch.cuda.synchronize() 便于异步 kernel 错误
   当场定位。
8. cmoe_ppl_eval 的 standby 参数名修复：同时认 standby_layer_cpu / standby_cpu，
   fp16 基线 CPU standby 时强制 sequential eval。
9. **save→eval 顺序调整**（2026-09-22）：原 run_dartmoq 顺序 量化→eval→save，
   dsv2-1bpw 一次 c4 eval 原生段错误（无 Python 栈，0922.1，layer 0-4 forward 内）
   导致 20 分钟量化成果丢失；改为 量化→save→eval——dartmoq_sequential 尾部
   wikitext2/c4 eval 块抽为 run_wiki_c4_ppl()，run_dartmoq 传 test_ppl=False，
   save 后再调，eval 崩溃不再丢 checkpoint。段错误本身复跑未复现（dsv2-1bpw
   0922.3 / 0922.4 两次全流程通过），若复发带 PYTHONFAULTHANDLER=1 抓栈。
10. **save 后 eval 的 packed 缓存设备污染**（2026-09-23，0922.4 上午复现）：
    save_quantized_model 的 collect_quant_metadata 访问 gate_up_packed/down_packed
    属性，在已回 CPU 的层上物化 CPU 端 packed 缓存；eval 时 layer.to(GPU) 只搬
    注册 buffer，缓存仍是 CPU 张量 → triton 报 "Pointer argument (at 1) cannot
    be accessed from Triton (cpu tensor?)"。修复：save 末尾按 standby 惯例统一
    drop_runtime_caches()，forward 在下一设备惰性重建（0922.4 当天 16:50 重跑
    save→eval 全通过，dsv2-1bpw 3.61G 落盘 + wiki 9.2610 / c4 18.9262 验证）。
11. run.q.sh 的 bpw 抽为 MOE_BPW 变量（scheme global-bpw-a8s8m${MOE_BPW}，
    落盘 quant_ckpt/<name>-${MOE_BPW}bpw，支持小数如 1.5）。

## 风险点

1. dsv1/dsv2/moon 自定义 modeling 文件的 device_map="meta" 加载兼容性（需小测试验证）
2. 旧 TurboQuantLinear 对旧内核接口的依赖
3. hybrid 模式微专家切片 → bit 分桶的映射正确性（0-bit 专家不进桶）
4. 每层处理完及时释放 GPU/CPU 内存；首次运行 Triton JIT 编译风暴（warmup 预热）

## 手动测试（全模型主流程，2026-09-19）

建议从 olmoe（最小，1B 激活）开始验证，再逐个模型跑。主流程环境建议 cmoe311
（transformers 4.57.5，checkpoint 为 ModuleList 专家格式；dart312 的 transformers
5.x 已改为 3D 专家格式，与现有 checkpoint 不兼容）。

```bash
# 1. 量化 + 保存真实量化参数（--save-quantized 自动启用 WxA16 真量化路径）
python src/run_dartmoq.py models/OLMoE-1B-7B-0924-Instruct wikitext2 \
    --nsamples 32 --slices 4 --quant-scheme global-a8s4m2bpw \
    --rank-mode turboquant_innerproduct --quantmode turboquant \
    --save-quantized ./quant_ckpt_olmoe

# 2. 加载量化 checkpoint 直接推理（wxa16：fp16 激活）
python src/eval_dartmoq.py --load-quantized ./quant_ckpt_olmoe --inference-quant-mode wxa16

# 3. wxa8（int8 激活，同一份 checkpoint）
python src/eval_dartmoq.py --load-quantized ./quant_ckpt_olmoe --inference-quant-mode wxa8

# 4. fp16 基线对比
python src/eval_dartmoq.py models/OLMoE-1B-7B-0924-Instruct

# 5. 大模型用 sequential + standby 模式
python src/eval_dartmoq.py --load-quantized ./quant_ckpt_dsv2 --sequential-eval --standby-cpu

# 6. 端到端 bench（按目标模型形状）
python turboquant_utils/test_triton_mp_moe_e2e_bench.py \
    --num-experts 64 --top-k 6 --hidden-size 2048 --intermediate-size 1408 \
    --bits "2:704,4:704" --batch-size 1 --seq-len 2048

# 7. 离线 autotune（按真实 eval 形状网格搜索，结果需回填配置表）
python test/test_p53_tune.py          # A16
python test/test_wxa8_tune.py         # A8
```

首次运行 wxa8 会触发 Triton JIT 编译（逐 expert 形状边跑边编译），测速前先跑一次任意
wxa8 eval 捂热磁盘缓存。

## 测试约定

- 小测试自己跑：`conda run -n dart312 python test/xxx.py`；HF 数据集离线 `export HF_DATASETS_OFFLINE=1`
- 全模型主流程（src/run_dartmoq.py / src/eval_dartmoq.py）不自动跑，由本人手动测试，每次开发后提供手动命令
- git 提交均由本人手动操作
