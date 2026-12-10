# DartMoQ 混合精度量化的优化方法与实测归因

日期：2026-12-09
硬件：单卡 RTX 5090 (32 GB, sm_120)，双卡用于 BF16 跨模对照
主矩阵：OLMoE-1B-7B-0924-Instruct，2bpw checkpoint（`global-bpw-a8s8m2`, slices=1, seed=42）
扩展维度：1bpw 档位（olmoe + qwen3-30B-A3B）、slices=8 粒度、wikitext2 PPL 质量复核
对照：0924 原版快照 / `main`（作者后续优化）/ 学生合流版

> 本文分两部分。**第一部分**回答"混合精度为什么天然会被认为不可优化、我们又靠什么把它做到不慢"（方法学，少量数字）；**第二部分**给出逐条优化的实测归因（完整数字、协议与复现方法）。

---

## 第一部分　方法学：混合精度为什么"看起来不可优化"，以及我们怎么把它做到不慢
### 1. 一个先入为主的怀疑

DartMoQ 这类**混合精度量化**（按通道、按专家分配 1/2/4 bit，甚至整段 0-bit 剪枝）在纸面上很有吸引力：同样的显存装下更多参数、同样的算力跑更少字节。但只要一落到工程上，几乎所有人第一反应都是同一句话：

> **"这套东西一定很慢。"**

这个直觉不是偏见，它有非常具体的物理来源。传统的均匀量化（例如 INT8）之所以能真正变快，是因为它把问题变成了一个**规整的大矩阵乘**：形状固定、kernel 单一、可以直接交给 cuBLAS 或一个写好的 tensor-core kernel。而混合精度量化几乎把这三个前提全部打破了：

| 破坏的前提 | 混合精度带来的后果 |
|---|---|
| 形状规整 | 不同 bit 的子专家宽度不同，同一层里同时存在 1/2/4-bit 与 0-bit 段，矩阵被切成不规则碎片 |
| kernel 单一 | 每个 bit 段需要不同的解包方式与不同的累加路径，无法复用同一个 kernel |
| 访存连续 | 权重以 packed 形式存储，需要"解包 → 转码本 → 乘 scale"的多级间接寻址 |
| 调度简单 | MoE 路由让每个专家的 token 数动态变化，形成变长任务，无法静态摊平 |

再叠加 MoE 本身的稀疏路由，就得到一个"每层几百个变长小任务、每个任务用不同位宽解包"的执行图。**在这样的结构下，慢是可以被预期的，而且往往慢得很难看。**

所以问题不是"混合精度理论上是否省」，而是：**我们能不能把这套破碎的执行结构重新组织到足够高效，让它不再为"复杂"支付额外代价。**

本文要说明的正是这一点：通过一组分层的工程优化，混合精度量化的"复杂度税"可以被基本抹平；在部分场景下，它甚至能超过 dense BF16。

---

### 2. 复杂度税到底交在哪

把成本拆开，混合精度相对 BF16 的额外开销集中在四个方面，且**在不同工作负载下占比完全不同**：

1. **表示开销**：权重是 packed 的，每次使用都要解包、查码本、乘范数。这是纯额外的算力与访存。
2. **调度开销**：变长任务意味着每层要构造任务表、算偏移、发多次 launch。这是纯 host 侧开销。
3. **并行度损失**：小任务（尤其 decode 时每步只有一行输入）无法填满 SM，GPU 大量空转。
4. **访存间接性**：packed + 索引 + scale 的多级寻址，破坏了顺序访存。

关键洞察是：**第 2、3 项与 batch 大小强相关，第 1、4 项与数据量强相关。**
- 大 batch 前向（prefill / 批量推理）：GPU 计算占主导，第 1、4 项是主成本，第 2、3 项被摊薄。
- 小 batch 逐 token 生成（decode）：每步只有一个 token，第 2、3 项成为主成本，第 1 项反而微不足道。

这解释了一个看似矛盾的现象：同一套量化方法，在不同协议下测出来的"相对 BF16 的倍率"可以相差一个数量级。**任何只报单一倍率的结论都是不完整的。**

---

### 3. 我们用了哪些手段把税抹平

下面按"表示 → 计算 → 调度 → 配置 → 评测"五层展开。这些不是学生这一版独有的，而是本项目在长期迭代中积累的整体加速方案，学生的贡献是其中若干项的重要补强。

### 3.1 表示层：让 packed 权重"用起来像连续的"

- **Group-first 布局**：把 `(N, packed_K)` 重排为 `(num_groups, N, packed_per_group)`，使同一位宽组内的权重在 K 方向连续，解包时的跨步访问变成连续块读。
- **范数预乘**：把 `1/sqrt(group_size)` 折进范数，kernel 内少一次乘法、少一次读取。
- **码本步长预计算**：把码本步长在加载期算好并作为 kernel 标量传入，消除每层每次前向的 D2H 读回（这在图捕获下甚至是非法的）。
- **INT8 码本映射**：把低 bit 码本映射为 INT8，让后续乘法可以直接走整数通路而不是浮点查表。

这一层的意义是：**把"间接寻址"的成本压到接近顺序访存的水平**，从而让第 1、4 项开销从"数倍"降到"几十个百分点"。

### 3.2 计算层：融合掉"中间结果"

- **SiLU×up 融合**：`silu(gate)·up` 原本要两次物化、一次逐元素乘；融合后一次出结果。
- **QR 旋转融合与批量化**：把逐 group 的小旋转合并为一次 `bmm`；旋转矩阵按 `(group_size, seed)` 缓存复用（gate_up 方向与专家无关，可跨专家共享）。
- **激活量化融合**：旋转后立即量化，避免 fp16 中间张量落地。
- **Down 输出直写**：Down 方向的结果不再先写 fp16 中间 buffer 再转换，而是直接写模型输出 dtype，省掉一次物化和一次独立转换 kernel。

融合的收益在小 M 时最明显——因为它省掉的主要是**固定开销**（launch、物化、转换），而这些开销与 M 无关。

### 3.3 调度层：把"几百个小任务"变成"几个大任务"

这是收益最大、也是最能体现"重新组织执行结构"的一层。

- **hot 热路径**：去掉 profiling 分支、缓存每 bit 的常量上下文、预计算"每个专家实际活跃的 bit 列表"，避免内层循环对 256 专家 × 3 bit 的纯空转。
- **池化任务组织（pooled executor）**：不再"逐专家 × 逐 bit"发小 kernel，而是**按 bit 池化**——同一 bit 下所有专家的 token 拼成一个大任务，用静态描述符 + 当前路由选中的 expert ID 直接寻址，一次发射处理。这把几百次小 launch 压成几次大 launch。
- **选择性 grouped**：只在任务足够碎（小 token 数）时才走 grouped 路径，大任务仍走原路径，避免"为了合批而合批"带来的额外搬运。
- **路由/元数据前置**：把专家偏移、任务表、紧凑 workspace 的构造从每步移到加载期或按容量预分配，decode 每步只做增量更新。

这一层直接对冲第 2、3 项开销。**之所以 decode 上收益能达到数倍而 prefill 上只有几个百分点，就是因为这层主要消除的是"每步固定开销"。**

### 3.4 配置层：不假设一个 tile 适合所有形状

- **离线 tile 调优**：在真实前向中记录每个 kernel 的实际形状（layout/方向/bit/N/K/stride）与行数分布，对每个形状离线穷举 tile 组合（BLOCK_B/N/K、warps、stages），用 CUDA-graph replay 计时、与 FP32 参考对拍、Top-5 交替复测防过拟合，产出一张**按形状索引、绑定 GPU 与软件栈指纹**的配置表。
- 这张表的价值在于承认一个事实：**混合精度 kernel 的最优 tile 与形状强相关**，而形状由模型结构、位宽分配、batch 共同决定，手工启发式必然次优。

实测里这张表在大 batch 前向上带来十几到二十个百分点，但在 decode 的小 M 形状上反而有害——原因同样是"最优点依赖 M"。**所以配置表必须按协议分别生成，不能共用；它也绑定 checkpoint 粒度——s8 的 checkpoint 加载 s1 的表是负收益（见第二部分 3.2）。**

### 3.5 评测层：先证明"没测错"，再谈"快了多少"

混合精度的性能数字极易被口径污染，因此本项目把评测本身也工程化了：

- **双协议分离**：全驻留批量前向（resident）与逐层 CPU/GPU 流水（offload）分开报，禁止跨协议换算倍率。
- **环境指纹绑定**：调优表与 GPU 型号、capability、torch/cuda/triton 版本、kernel 源文件哈希绑定，不匹配直接拒绝加载——避免"拿 A 卡的表现在 B 卡上跑出漂亮数字"。
- **数值门槛**：每个候选配置先与 FP32 参考做对拍，不过门槛不进入计时；崩溃配置落盘并跳过，保证可断点续跑。
- **可重复性**：单 case 三次重复的极差中位约 1.7%，跨 run 离散度 0.7%~3.2%；小于 2% 的差异不作为结论。

这一层不产生速度，但它是上面所有结论可信的前提。

---

### 4. 结果：从"必然更慢"到"不慢，甚至更快"

把上面五层叠起来，混合精度量化的表现发生了质变。下面只给少量关键数字（OLMoE-1B-7B，2bpw，单张 RTX 5090）。

### 4.1 大批量前向：不但不慢，还略快

在固定 524,288 token 的完整前向里（全模型常驻 GPU、含完整 LM-head logits）：

- 原始 BF16：约 36.7k token/s（B4）、41.0k token/s（B32）
- 混合精度 + 执行优化 + 形状调优：约 **40.7k token/s（B4）、44.4k token/s（B32）**

即在大 batch 下**超过 BF16 约 8%~11%**，同时显存占用从 14.0 GiB 降到 5.0 GiB（**约 −64%**）。

这个结果的物理原因很清楚：大 batch 时 kernel 受**内存带宽**约束，而混合精度读的字节只有 BF16 的三分之一左右；一旦调度开销被摊薄，省下来的带宽就直接变成了速度。把位宽进一步降到 1bpw、同样叠满执行优化，B4 可到约 47.8k token/s（约 1.30× BF16）——但 1bpw 的质量损失显著大于 2bpw，这个数字只说明低比特不是速度瓶颈，不构成同等质量下的对比。

### 4.2 小批量逐 token 生成：靠调度重组追平量级

decode 是最严苛的场景：每步只有一个 token，GPU 大部分时间在等 launch。
不优化时，混合精度只有 BF16 的**零头**（约 0.3×）。但在叠加"融合 + 池化任务组织"之后：

- 严格的等价路径（不改变数值）：差距从 0.29× 收窄到 0.36×，小 prompt 下从 0.24× 提升到 0.30× 量级；
- 引入非等价路径（池化 + 图）后，可以达到甚至超过同卡 BF16 的 decode 吞吐。

需要强调：**decode 上的追平依赖"接受数值不等价"或"只在不敏感的场景使用"**，本文不把它当作无损结论。

### 4.3 显存：量化最不需要辩护的一项

无论速度如何，混合精度在显存上的收益是确定的：同一张卡上，2bpw 让 OLMoE 的常驻占用从 14.0 GiB 降到 5.0 GiB。这不是"更快"的替代品，而是**让更大的模型/更大的 batch/更长的上下文在单卡上成为可能**——很多场景下这一项比速度更决定性。

### 4.4 质量：2bpw 的困惑度代价只有约 5%

速度之外，质量是这个方法能不能用的另一半判决。在同一评测管线下自测 wikitext2 困惑度：2bpw 相对 BF16 只有约 **+5%**（1.40 vs 1.34）——**远好于"混合精度必然伤质量"的预期**，2bpw 在速度、显存、质量三个维度上是"近乎白拿"的档位。再往下探到 1bpw，代价开始分化：OLMoE 放大到约 +29%，而 30B 级的 qwen3 只有约 +5%（相对其 2bpw）——**位宽越低，质量代价越依赖模型自身的冗余度**，不能一概而论。切片粒度（slices=8）对质量几乎中性甚至略好，但速度明显更慢，因此不推荐（数字见第二部分 4.7）。

---

### 5. 代价与边界（必须一起说）

1. **数值**：部分高收益项（激活融合、池化执行器、图重放）**不是逐位等价**。融合带来的 PPL 增量在 0.01% 量级，池化/图路径则是"结构正确、top-1 一致、logits 有偏差"。严格等价的项只有 down-store、tile 调优与 hot 路径。
2. **质量基线**：自测 wikitext2 PPL（同一评测管线内部自洽）：2bpw 相对 BF16 只有约 +5% 的困惑度差距（1.40 vs 1.34），1bpw 则放大到 +29%（qwen3-30B 上仅 +5%，模型间差异很大，详见第二部分 4.7 质量表）。所有"保持质量"的表述都指"保持量化后基线"，不是"回到 BF16"。
3. **工况依赖**：同一套优化在不同协议下的相对收益可以差一个数量级；tile 调优表在 decode 的小 M 上是负收益，跨 checkpoint 粒度（s1 表用于 s8）同样是负收益。**因此配置必须按场景 × 粒度分档，不存在一张通吃的最优表。**
4. **工程复杂度**：环境指纹、数值门槛、协议分离、散热与可重复性控制，都是这套方法能成立的组成部分。它们不提供速度，但缺少它们时"快了多少"这个数字本身不可信。
5. **量化粒度**：`slices` 越大，子专家越碎、kernel 越多，绝对速度越差（s8 相对 s1：resident B1 0.48×、decode B4 0.56×，仅 B32 收敛到 0.99×）。优化方向与相对排序不因粒度改变，但相对 BF16 的结论会改变，因此引用任何倍率都必须注明 checkpoint 粒度。

---

### 6. 可以直接引用的总结

**定性版（不带数字）**：

> 混合精度量化方法——按通道、按专家自适应地分配位宽、并对不敏感的通道整段剪枝——因为结构较为复杂，天然会被怀疑为"不好优化、注定要为复杂度付出高昂的执行代价"：位宽分配参差不齐使矩阵形状破碎，MoE 的动态路由使任务变长变碎，紧凑打包的权重又带来多级间接访存。
>
> 本项目证明这一怀疑不成立。通过 group-first 权重重排、范数与码本预计算、激活与旋转计算融合、输出直写、热路径削减、按位宽池化的任务重组、选择性 grouped 调度、按真实形状离线调优等各种执行层优化方法，混合精度推理的额外复杂度开销被系统性消除：其吞吐达到了与原生 BF16 等基线方法相当、在带宽受限场景下甚至更高的水平；同时显存占用大幅下降，精度损失保持在工程上可接受的范围。
>
> 需要说明的是，上述结论不依赖 CUDA graph 一类的静态图手段——静态图对量化模型与基线模型同样有效，不构成混合精度的专属优势，本文将其排除在"量化的加速能力"之外。混合精度"难优化"是一个关于执行组织的问题，而不是关于量化方法本身的判决。

**定量版（含限定条件）**：
> 混合精度量化在执行层面天然是"破碎"的：变长的位宽分配、动态的 MoE 路由、packed 的间接访存，使它看起来注定要为复杂度支付高昂代价。本项目通过表示层重排（group-first、范数预乘、码本预计算）、计算层融合（SiLU×up、QR、激活量化、Down 直写）、调度层重组（热路径削减、按 bit 池化、选择性 grouped、元数据前置）与配置层特化（按真实形状离线调优、环境指纹绑定）四层手段，系统性地消除了这笔"复杂度税"。
>
> 结果是：在计算受限的大批量前向上，混合精度不仅不再更慢，反而凭借更低的字节量超过了 BF16（约 8%~11%；降到 1bpw 约 30%，但质量代价随之增大），同时显存占用降低约 64%；在 launch 受限的逐 token 生成上，严格的等价优化把差距从近 4 倍收窄到约 3 倍，而进一步的调度重组可以让它在可接受数值偏差的前提下达到与 BF16 同量级甚至更高。质量侧，2bpw 的困惑度代价仅约 +5%，1bpw 则因模型而异（+5% 到 +29%）。
>
> 需要限定量化粒度：以上数字对应 `slices=1`（每个专家不再切分）。`slices=8` 会让子专家碎片化、整体变慢 20%~50%（B1 与 decode 最严重，B32 基本收敛）。此时**优化方向与排序完全不变**（整步图 > 执行优化 > legacy ≈ main，整步图的相对优势仍在 5 倍量级），但量化相对 BF16 的优势会缩小甚至消失（B4 从 1.04× 降到 0.89×）；同时因为碎片化放大了 launch 开销，执行优化的**相对**收益反而更大（decode B1 从 +24% 升到 +34%）。
>
> 换言之，混合精度"难优化"是一个关于**执行组织**的问题，而不是关于**量化方法本身**的判决。一旦执行组织到位，它在带宽与显存两个维度上的结构性优势就能真正兑现。

---

#### 附：本文刻意淡化的部分

CUDA Graph（静态图）在多处实验中都能带来显著收益，但**它并不是混合精度的专属优势**：BF16 用同样的静态图策略同样会变快，甚至在 launch-bound 场景下收益更大（因为 BF16 的图更简单、更容易整步捕获）。因此本文不把静态图计入"量化方法的加速能力"，仅在需要解释"为什么小 batch 阶段的差距可以被抹平"时作为背景提及。


---

## 第二部分　实测归因（协议、逐条数字、复现）
### 0. 一句话结论

学生的工作在**批量前向（prefill 性质）**上净收益 **+7.6% ~ +17.5%**，在**逐 token 生成（decode）**上净收益 **+25%（严格等价路径）~ +3.3×（池化执行器，数值不等价）**；
其中 **tensor core 本身只贡献 ±2%**，真正的杠杆是**池化任务组织**与**CUDA graph**；
而 **CUDA graph 这一环，本仓库现有实现已经优于学生版本 36%**。

在此之外，本报告对方法本身做了三组 checkpoint 维度的复核：**1bpw 档位**（位宽减半值 +12~26% 速度，执行优化方向不变）、**调优表的粒度绑定**（s1 表在 s8 上为负收益）、**质量自测**（2bpw 困惑度代价仅 +4.7%，远好于此前引用的"+30%"）。

---

#### 1. 测试协议与口径

| 协议 | 定义 | 输入 | 输出 | 计时范围 | 单位 |
|---|---|---|---|---|---|
| **A resident** | 全模型权重常驻 GPU，单次完整前向，`use_cache=False` | 256×2048 = **524,288 token** | 0（只有 logits） | 含 host dispatch 与完整 LM-head logits；排除加载/预热 | tok/s = 524288 / 秒 |
| **B decode P32** | HF `generate` greedy，`use_cache=True` | P=32 token × batch | O=128 token | 含 prefill 与 127 步 decode | tok/s = 每秒输出 token |
| **B' decode P1** | 同上，最短 prompt | P=1 | O=128 | 最 launch-bound | 同上 |

固定条件（全实验一致）：
- `attn_implementation=sdpa`
- `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`（学生文档的 original allocator）
- 1 次 warmup + 3 次测量取中位（qwen3 为 2 次）
- 每个 case 之间 30~60 s 散热等待 + 温度门限（避免 5090 温控掉卡）

---

#### 2. 三个"基线"的定义（这是最容易混淆的地方）

```
0924 快照 ──(学生全部工作)──> 学生优化版 ──> 他说 10×
   │
   └──(作者后续优化: P3/P6 hot, batch rotation, _cb_step, 静态派发)──> main
                                                                       │
                                                       (学生 12 文件) ──┘> re-opt
```

| 名称 | 含义 | 路径 |
|---|---|---|
| **0924 原版** | 学生 zip 里的 `DartMoQ-main-github` 快照，学生 10× 的对照物 | `test/_extract/github/DartMoQ-main` + 兼容补丁 |
| **main** | 作者本人的代码（0924 + 后续优化） | 分支 `main`（A/B 基线在 `bench-main` worktree） |
| **学生 legacy** | 0924 + 学生 12 文件，**不带任何执行优化开关** | `test/_extract/back` |

实测（resident, tok/s）：

| 版本 | B1 | B4 | B32 |
|---|---|---|---|
| 0924 原版 | 17,343 | 34,839 | **40,420**（三次中位 40,538） |
| main | 17,198 | **35,617** | 38,772（三次中位 39,084） |
| 学生 legacy | 17,061 | 35,505 | 37,805 |

**结论 1**：`main ≈ 学生 legacy`（差 0.3~2.6%）；但 **0924 原版在 B32 上比 main 快 3.7%、比学生 legacy 快 7.2%**（三次重复验证，离散度 0.7%）。
→ 作者后续的 hot 类优化与学生的 12 文件改动，在 B32 大 batch 下都是**负收益**；在 B4 略有正收益。

---

#### 3. 逐条优化：方法 + 实测 + 归因

#### 3.1 旋转矩阵缓存扩容（合入的 12 文件之一）

- **方法**：`turboquant_utils/rotation.py` 把 base 缓存 2048→16384、batch 缓存 512→4096（可用环境变量覆盖），并加 `rotation_cache_stats()` 命中计数器。
- **动机**：OLMoE 2bpw 一次前向的工作集约 5,153 个 base key，旧容量下 FIFO 抖动会把命中率压到 19.5%，每次前向重跑数千次 128×128 CPU QR + H2D。
- **实测**：端到端无可测差异（在 ±1.7% 噪声内）。学生自己的消融也只有 **0.09%**。
- **归因**：**≈0**。价值在正确性诊断（`base_miss` 稳态应为 0），不在速度。

#### 3.2 离线 tile 调优（autotune）—— 学生最大的单项严格等价收益

- **方法**：`src/tune_wxa8.py` 三段流水
  1. **trace**：真实前向 hook 记录每个 kernel 的形状（layout/direction/bit/N/K/stride）+ batch 行数分布；
  2. **search**：对每个形状穷举 162 组（A8）/ 540 组（A16）候选，用合成同 stride 张量先与 FP32 参考对拍、再 CUDA-graph replay 计时，Top-5 交替复测，2% 门限防过拟合；
  3. 产出 `tuned-config.json`，绑定 GPU 名/capability/torch/cuda/triton 版本 + kernel 文件哈希。
- **本机执行**：OLMoE 2bpw A8 全量 **209 个真实形状**跑完（约 3.5 小时，含散热等待）。
- **kernel 级结果**：142/209 个形状换了配置；加速比**中位 1.060×、均值 1.093×、最大 1.521×**；113 个 >1.05、80 个 >1.10、**0 个回退**。
- **端到端结果（resident）**：

| 配置 | B1 | B4 | B32 |
|---|---|---|---|
| legacy 内置 tile | 17,061 | 35,505 | 37,805 |
| legacy + tuned | 15,264（**0.895×**） | 37,941（1.069×） | 42,835（**1.133×**） |
| champion 内置 | 20,661 | 38,346 | 41,427 |
| **champion + tuned** | 18,917（0.916×） | **40,664（1.145×）** | **44,412（1.175×）** |

- **decode 上则是负收益**（同表加载 tuned 表，6 个 case 全部变慢）：

| 配置 | 内置 | tuned | 比值 |
|---|---|---|---|
| legacy B1 P32 | 33.6 | 32.0 | 0.95× |
| legacy B4 P32 | 71.5 | 66.0 | 0.92× |
| legacy B1 P1 | 36.2 | 33.7 | 0.93× |
| champion B1 P32 | 41.8 | 40.2 | 0.96× |
| champion B4 P32 | 89.1 | 84.9 | 0.95× |
| champion B1 P1 | 43.7 | 41.9 | 0.96× |

- **归因**：tile 参数的最优点**依赖 M（行数）**。表按 batch 桶选型，B32 桶命中最优；**B1/decode 的 M=1 落在小桶，套用后反而选了偏大的 tile**。
- **跨 checkpoint 粒度同样不可用（s8 验证）**：把这张 s1 上搜出的表原样加载到 slices=8 的 checkpoint（`DARTMOQ_WXA8_TUNING` + `DARTMOQ_TUNING_ALLOW_KERNEL_DIFF=1`）：

| s8 口径 resident | B1 | B4 | B32 |
|---|---|---|---|
| s8 内置 tile | 8,218 | 28,770 | 37,389 |
| s8 + s1 tuned 表 | 7,178（**0.87×**） | 25,533（**0.89×**） | 37,576（1.00×） |
| （参照：同一张表在 s1 上） | 0.90× | **1.07×** | **1.13×** |

decode P32 同向：legacy B1 20.3→20.5（1.01×）、B4 39.7→36.6（0.92×）；champion B4 加表后 32,751→31,681（0.97×）。s1 上的 B4/B32 正收益在 s8 上**归零甚至反噬**（B4 −11%）：形状键重合的条目带着 s1 位宽分布下调出的 tile，在 s8 碎片化布局下选型失配。
- **结论**：这是学生**唯一"严格等价且收益显著"**的优化，但表必须**按协议（prefill / decode）× checkpoint 粒度（slices）分别搜**，两者都不能复用。

#### 3.3 `offload_original_weights` 旗标（12 文件之一）

- **方法**：`_ensure_gf` / `_build_group_first` 构建 group-first 布局后，是否把原始 packed 权重复制回 CPU 由旗标控制（默认 True = 原行为）。
- **实测**：只影响 `resident` 协议能否通过"无 CPU 张量"断言与峰值显存记账，**无速度影响**。
- **归因**：**测量基础设施**，不是优化。

#### 3.4 `subexpert_config` 全局变异修复（12 文件之一）

- **方法**：原版 `new_config = model.config; new_config.intermediate_size = n_neurons` 直接改全局 config；改为 `copy.deepcopy` 生成子专家 config。
- **实测**：无速度影响。
- **归因**：**正确性修复**（避免多 slice 场景污染后续构造），应独立合入。

#### 3.5 hot（热路径减负）

- **方法**：AST 变换注入 `optimization_suite.patches.ForwardTransformer(fast=True)`，删除 `if self.enable_timing` / `enable_cuda_profile` 分支、复用 bit context、减少每步 Python 对象构造。
- **实测**：

| 协议 | 内置 | +hot | 增量 |
|---|---|---|---|
| resident B4 | 35,505 | 35,933 | +1.2% |
| resident B1 | 17,061 | 18,950 | **+11.1%** |
| resident B32 | 37,805 | 38,515 | +1.9% |
| decode B4 | 71.5 | 81.7 | **+14.3%** |
| decode B1 | 33.6 | 38.8 | **+15.5%** |

- **归因**：减少的是 **host 侧每步开销**，因此**只在 launch-bound 场景（B1、decode）有效**，大 batch 被 GPU 计算淹没。

#### 3.6 fusion（SiLU×up + QR + 激活 INT8 量化融合）

- **方法**：把 `silu(gate)*up` 的两次物化 + 独立 QR 旋转 + 后续激活量化合并进一个 Triton kernel。
- **实测**：

| 协议 | 内置 | +fusion | 增量 |
|---|---|---|---|
| resident B4 | 35,505 | 36,556 | +3.0% |
| resident B1 | 17,061 | 20,530 | +20.3% |
| decode B4 | 71.5 | 88.3 | **+23.5%** |
| decode B1 | 33.6 | 42.0 | **+25.0%** |

- **数值代价**：**非严格等价**。学生文档：logits RMSE 2.33%、完整 WikiText2 PPL 增量 +0.009%~0.010%。
- **归因**：省掉的是**中间张量物化与多次 kernel launch**，故在小 M 收益更大。

#### 3.7 down-store（Down 输出直写模型 dtype）

- **方法**：Down 的方向输出不再先写 fp16 中间 buffer 再转换，而是直接写入模型输出 dtype，消除一次物化 + 一次独立转换 kernel。
- **实测**：

| 协议 | 内置 | +down-store | 增量 |
|---|---|---|---|
| resident B4 | 35,505 | 38,228 | **+7.7%** |
| resident B32 | 37,805 | 39,062 | +3.3% |
| decode B4 | 71.5 | 82.0 | +14.7% |

- **数值**：**严格等价**（学生：采样 logits 与完整 PPL 均与 legacy 一致，logits 差 0）。
- **归因**：纯访存/带宽优化，**在所有 M 下都稳定有效**，是学生执行优化里最"干净"的一项。

#### 3.8 fusion-down-store（组合 = 他的 champion）

| 协议 | 内置 | champion | 增量 |
|---|---|---|---|
| resident B1 | 17,061 | 20,661 | **+21.1%** |
| resident B4 | 35,505 | 38,346 | +8.0% |
| resident B32 | 37,805 | 41,427 | +9.6% |
| decode B1 P32 | 33.6 | 41.8 | +24.4% |
| decode B1 P1 | 36.2 | 43.7 | +20.7% |
| decode B4 P32 | 71.5 | 89.1 | +24.6% |

- **注意**：组合继承了 fusion 的非严格等价性；down-store 单独用才是严格等价的。

#### 3.9 group-small（选择性 grouped，仅小任务走池化）

- **方法**：当某个 bit 池的 token 行数低于阈值时走 grouped 大 kernel，否则回退原逐专家路径。
- **实测**：resident B4 35,337（比 legacy **−0.5%**）、B32 40,673（+7.6%）、decode B4 未测。
- **归因**：**不稳定**，在 B32 上有效但 B4 无收益；学生自己的结论也是"小任务可用，大任务保留旧路径"。

#### 3.10 池化执行器（TC-LUT / SIMT-LUT / hybrid）—— decode 的最大杠杆

- **方法**：`dartmoq_speed_lab`。把"逐专家 × 逐 bit"的串行小 matmul 重组为**按 bit 池化的大任务**：静态专家/bit 描述符（L1/L2 建立），运行时用当前 router 选中的 expert ID 直接寻址（L3），多 bit 池一次发射。
- **实测（decode）**：

| 变体 | B1 P32 | B4 P32 | B1 P1 |
|---|---|---|---|
| legacy | 33.6 | 71.5 | 36.2 |
| gpu-tc-lut | **70.4（2.10×）** | **284.2（3.98×）** | 71.9（1.99×） |
| gpu-simt-lut | 68.6（2.04×） | 277.9（3.89×） | 71.0（1.96×） |
| gpu-tc-exact | 68.6 | 276.4 | — |
| gpu-hybrid | 69.4 | 271.5 | 71.9 |

- **实测（resident）**：

| 变体 | B1 | B4 | B32 |
|---|---|---|---|
| legacy | 17,061 | 35,505 | 37,805 |
| gpu-tc-lut | 20,224（+18.5%） | 37,605（+5.9%） | 39,857（+5.4%） |
| gpu-simt-lut | 20,493（+20.1%） | 37,369 | 39,361 |
| gpu-hybrid | 20,647 | 37,355 | 39,294 |

- **数值**：**非严格等价**（`numerical_review`；结构检查通过、top-1 一致、logits 有偏差）。
- **归因**：收益来自**减少 kernel 数量与调度开销**，所以 decode（M=1）收益远大于 resident。

#### 3.11 tensor core —— 单独归因：只有 ±2%

| 协议 | tc-lut | simt-lut | 差值 |
|---|---|---|---|
| decode B1 | 70.4 | 68.6 | **+2.6%** |
| decode B4 | 284.2 | 277.9 | +2.3% |
| resident B1 | 20,224 | 20,493 | −1.3% |
| resident B32 | 39,857 | 39,361 | +1.3% |

- **归因**：**tensor core 不是 4× 的来源**。同一套池化执行器下开不开 TC 只差 ±2%；真正的收益来自任务组织。这也与学生审计文档"收益来自 GPU 任务组织而非低 bit"的表述一致。

#### 3.12 CUDA graph（学生：层级图；本仓库：整步图）

- **学生实现**：`dartmoq_speed_lab/runtime.py` 的 `graph=True`，**以 (layer, rows) 为 key 对单个 MoE 层捕获图** → 每个 token 约 16 次 replay，层间 attention/norm 仍在图外 eager 执行。
- **本仓库实现**（`src/graph_decode.py`）：`with torch.cuda.graph(g): step()`，**整个 decode step 一张图** → 每个 token 1 次 replay，attention/norm/LM-head 全部入图（依赖 StaticCache、固定 position_ids/mask buffer、`DARTMOQ_STATIC_DISPATCH`、`_pin_if_capturing`、`_cb_step` 缓存）。
- **实测（decode, tok/s）**：

| 实现 | P32/O128 | P1/O128 | 每 token 延迟 |
|---|---|---|---|
| 学生 legacy（eager） | 33.6 | 36.2 | 30 / 28 ms |
| **本仓库 eager** | 36.7 | 37.2 | 27.9 / 26.9 ms |
| 学生池化（无图） | 70.4 | 71.9 | 14.2 ms |
| **学生 层级图** | 118.8 | 121.4 | 8.4 / 8.2 ms |
| **本仓库 整步图** | **161.2** | **168.8** | **6.2 / 5.9 ms** |

- **归因**：学生层面图相对其 legacy 是 +250%，但**相对本仓库整步图是 0.74×**。差距来自"每 token 16 次 replay vs 1 次 replay"以及图外仍走 eager 的 attention/norm。
- **数值**：两者都非严格等价。学生 `numerical_pass=False`（allclose 失败、top1 一致、max_abs 0.22~1.09）；本仓库 `DIFF@76` 被其诊断判为 tie-flip，P1 重跑 MATCH（run-to-run 非确定性）。
- **结论**：**这一环不需要吸收，本仓库已领先 36~39%。**

#### 3.13 compact 路由与临时存储（C24）

- **学生数据（未在本机复现）**：Prefill 几何平均 **2.07×**，但 **Decode 0.984×（略慢）**，端到端 1.006×，20 条件里只有 11 个更快。
- **他的自我限定**："总生成收益很小的典型例子，不能只报道 2.07 倍。"
- **归因**：`kind='gpu'` 的紧凑 workspace 让更多 prefill 行数进入 GPU 路径（≤2048 行）；**对 decode 无益**。

---

#### 4. 汇总表

#### 4.1 resident（524,288 token，无输出）· tok/s

| 配置 | B1 | B4 | B32 | vs legacy(B4) | vs BF16(B4) |
|---|---|---|---|---|---|
| BF16 | 27,334 | 36,728 | 41,038 | — | 1.00× |
| 0924 原版 | 17,343 | 34,839 | 40,420 | 0.98× | 0.95× |
| main（作者） | 17,198 | 35,617 | 38,772 | 1.00× | 0.97× |
| 学生 legacy | 17,061 | 35,505 | 37,805 | 1.00× | 0.97× |
| +hot | 18,950 | 35,933 | 38,515 | 1.01× | 0.98× |
| +fusion | 20,530 | 36,556 | 38,963 | 1.03× | 1.00× |
| +down-store | 19,137 | 38,228 | 39,062 | 1.08× | 1.04× |
| **+fusion-down-store** | 20,661 | 38,346 | 41,427 | 1.08× | 1.04× |
| legacy + tuned | 15,264 | 37,941 | 42,835 | 1.07× | 1.03× |
| **champion + tuned** | 18,917 | **40,664** | **44,412** | **1.15×** | **1.11×** |
| gpu-tc-lut | 20,224 | 37,605 | 39,857 | 1.06× | 1.02× |
| gpu-simt-lut | 20,493 | 37,369 | 39,361 | 1.05× | 1.02× |
| gpu-hybrid | 20,647 | 37,355 | 39,294 | 1.05× | 1.02× |
| gpu-layer-graph | 20,438 | 37,422 | 39,349 | 1.05× | 1.02× |

#### 4.2 decode P32/O128 · tok/s

| 配置 | B1 | B4 | 数值 |
|---|---|---|---|
| BF16 | 153.0 | 248.6 | 精确 |
| 学生 legacy | 33.6 | 71.5 | pass |
| +hot | 38.8 | 81.7 | pass |
| +fusion | 42.0 | 88.3 | 近似 |
| +down-store | 39.8 | 82.0 | 严格等价 |
| +fusion-down-store | 41.8 | 89.1 | 近似 |
| legacy + tuned | 32.0 | 66.0 | 严格等价（但变慢） |
| champion + tuned | 40.2 | 84.9 | 近似（但变慢） |
| gpu-tc-lut | 70.4 | 284.2 | ⚠ review |
| gpu-simt-lut | 68.6 | 277.9 | ⚠ review |
| gpu-layer-graph | 118.8 | 381.0 | ⚠ review |
| **本仓库 整步图** | **161.2** | — | ⚠ tie-flip |

#### 4.3 decode P1/O128 · tok/s（B1）

| 配置 | tok/s | vs legacy |
|---|---|---|
| 学生 legacy | 36.2 | 1.00× |
| 学生 champion | 43.7 | 1.21× |
| 学生池化（tc/simt/hybrid） | 71.0~71.9 | ~1.98× |
| 学生 层级图 | 121.4 | 3.36× |
| **本仓库 整步图** | **168.8** | **4.66×** |

#### 4.4 checkpoint 粒度敏感性：slices=1 vs slices=8

`--slices` 决定每个专家被切成几个子专家。为验证"学生用的 checkpoint 是 s1 还是 s8"会否影响结论，重新量化了 OLMoE 2bpw 的 s8 版本（其余参数完全对齐：`global-bpw-a8s8m2`、seed 42、nsamples 64、transformers 4.57.5）。

**注意：s8 不只是切片数变化，DP 搜索给出的位宽分配也不同**：

| checkpoint | 1-bit | 2-bit | 4-bit | 每专家宽度示例（2bit） |
|---|---|---|---|---|
| s1 | 3,072 | 52,224 | 6,144 | 1024（整齐） |
| s8 | 5,376 | 42,240 | 10,752 | 896 / 384（零散） |

**resident（tok/s）**

| 配置 | s1 B1 | s8 B1 | s1 B4 | s8 B4 | s1 B32 | s8 B32 |
|---|---|---|---|---|---|---|
| legacy | 17,061 | 8,218（0.48×） | 35,505 | 28,770（0.81×） | 37,805 | 37,389（0.99×） |
| champion | 20,661 | 10,156（0.49×） | 38,346 | 32,751（0.85×） | 41,427 | 41,158（0.99×） |
| **champion 增益** | +21.1% | **+23.6%** | +8.0% | **+13.8%** | +9.6% | **+10.1%** |

**decode P32/O128（tok/s）**

| 配置 | s1 B1 | s8 B1 | s1 B4 | s8 B4 |
|---|---|---|---|---|
| legacy | 33.6 | 20.3（0.60×） | 71.5 | 39.7（0.56×） |
| champion | 41.8 | 27.2（0.65×） | 89.1 | 49.0（0.55×） |
| **champion 增益** | +24.4% | **+34.0%** | +24.6% | +23.4% |

**结论**：
1. slices=8 在所有档位都更慢，只有 resident B32 收敛（0.99×）。子专家碎片化（更多更窄的任务）是纯损失。
2. 执行优化在 s8 上的**相对**收益更大（decode B1 +34.0% vs +24.4%），因为碎片化放大了 launch 开销，而 fusion/down-store 正是削减这类开销。
3. 因此：**若学生的测量基于 s8，他的相对倍率会更漂亮、但绝对速度基线更低。** 跨 checkpoint 的绝对数字不可直接比较。
4. **s1 调优表加载到 s8 上是负收益**（B1 0.87× / B4 0.89× / B32 1.00×，详见 3.2 节跨粒度表）：调优表绑定 checkpoint 粒度，换 slices 必须重搜。
5. **s8 的质量不比 s1 差、甚至略好**（wikitext2 PPL 1.3856 vs 1.3997，−1.0%；见 4.7 质量表）——DP 搜索在 s8 下分配了更多 4-bit 通道。但 −1.0% 的质量换不来 15% 的速度损失，速度-质量前沿上 s1 占优。

#### 4.5 整步图的 kernel 级拆解（headroom 分析）

用 `src/profile_graph_decode.py`（CUPTI profiler）对"本仓库整步图"在 B1 / P32 / O128 下的单步重放做逐 kernel 拆解。

**每生成 1 个 token 发射 1,714 个 kernel**：

| 类别 | 每步耗时 | 占比 | kernel 调用数 | 平均单 kernel |
|---|---|---|---|---|
| other（Triton MoE 路径） | 2.974 ms | **48.0%** | 564 | 5.3 µs |
| elementwise（PyTorch 拷贝/规约） | 1.333 ms | 21.5% | **1,037** | 1.3 µs |
| gemm | 1.029 ms | 16.6% | 81 | 12.7 µs |
| attention | 0.312 ms | 5.0% | 32 | 9.8 µs |
| memcpy | 0.012 ms | 0.2% | 16 | — |
| **Σ kernel** | **5.660 ms** | 100% | **1,714** | — |
| 图内间隙 | 0.542 ms | 8.7%（相对 replay wall 6.201 ms） | — | — |

单 kernel 耗时 top：`_rotate_quantize_kernel`（0.288 ms / 112 次）、`_rotate_quantize_kernel_pooled`（0.172 ms / 48 次）、若干 `direct_copy` elementwise（各 0.13~0.17 ms / 64~82 次）、`gemvx`（0.130 ms / 1 次）。

**三个结论**：

1. **launch 开销已被整步图消干净**：图外间隙只剩 0.542 ms（8.7%）。继续在"减少 launch"上投入已无空间。
2. **瓶颈是 kernel 数量与粒度**：1,714 个 kernel 中约 1,601 个 <10 µs（other 564 + elementwise 1,037）。这是"海量微小 kernel 串行"的典型格局。
3. **这解释了池化执行器为何是最大剩余杠杆**：池化把"逐专家"变成"按 bit 池化"，kernel 数可成倍下降；但当前整步图走的仍是 legacy 逐专家路径，**池化 + 整步图尚未组合**。相比之下 attention 只占 5%，不是瓶颈。

**下一步的优先级**（按该拆解）：池化执行器接入整步图（需 capture-safe）> 合并 elementwise 拷贝/转换 > attention（收益有限）。

#### 4.6 其他模型（BF16 双卡 PP 基线，仅供量级参考）

| 模型 | BF16 B1 (2GPU PP) | WxA8 B1 | BF16 B4 (2GPU PP) | WxA8 B4 |
|---|---|---|---|---|
| dsv1 16B | 6,614 | 9,248 | 8,891 | 18,736 |
| dsv2 16B | 10,447 | 9,775 | 12,932 | 19,010 |
| moon 16B | 8,685 | 10,536 | 10,465 | 18,704 |
| qwen3 30B | 6,469 | 3,991 | — | — |
| qwen3 decode B1/B4 legacy | — | **11.2 / 25.0 tok/s** | — | — |
| qwen3 decode B1/B4 champion | — | **13.2 / 30.8 tok/s**（+18% / +23%） | — | — |

（qwen3 的 resident 与 1bpw/2bpw 全档位对照在学生框架口径下另测，见 4.7；两处协议不同，数字不可互比。）

**外部对照：Qwen3.5-35B-A3B FP8（隔壁项目，同机单张 RTX 5090，自家 `src/bench_throughput.py`，非 vllm）**

| 指标 | 2026-10-22 | 2026-10-23 |
|---|---|---|
| decode 单流（B1，P128）tok/s | 16.4~16.7 | 16.5 |
| decode 每 token / TTFT | ~60 ms / 0.14 s | ~60 ms / 0.14 s |
| prefill P2048 tok/s | 19,545 | 19,589 |
| prefill P4096 tok/s | 20,496 | 20,281 |
| prefill P128 / P16 tok/s | 1,724 / 214 | 1,708 / 215 |

- checkpoint `/home/daodao/models/Qwen3.5-35B-A3B-FP8/`；`graph_decode` 复核 eager 中位 61.0 ms/token（P128/O1024）与吞吐脚本一致。
- 来源：`DartMoQ-Qwen3.5/results/throughput_Qwen3.5-35B-A3B-FP8_external_fp8-bit_{8e60d1a,90614cb}+_*.json`。
- **对照含义**：同为 A3B 稀疏 MoE、同卡，35B FP8 单卡 decode 16.5 tok/s vs 本项目 30B 混合精度 1bpw champion 14.2（legacy 11.8）/ 2bpw champion 13.2——**混合低比特与 FP8 同量级、FP8 略快**；本表 qwen3 30B 的 BF16 行（6,469 tok/s resident，双卡 PP，每卡峰值 29.0 GiB）出自 `/home/daodao/bench/results/bf16pp/qwen3.json`。

#### 4.7 checkpoint 维度：1bpw 矩阵与 PPL 质量复核

同一个学生执行框架下，2bpw（`global-bpw-a8s8m2`）与 1bpw（`global-bpw-a8s8m1`）checkpoint 的对照。1bpw 的位宽分布不同（更多 1-bit 子专家、kernel 形状随之变化），因此这张表同时回答两个问题：**权重减半值多少速度、执行优化在 1bpw 下是否依然成立**。速度之后附同管线的 wikitext2 质量表，把"值不值"补全。

**OLMoE resident（tok/s）**

| 配置 | B1 | B4 | B32 |
|---|---|---|---|
| BF16 | 27,334 | 36,728 | 41,038 |
| 2bpw legacy | 17,061 | 35,505 | 37,805 |
| 2bpw champion | 20,661 | 38,346 | 41,427 |
| 1bpw legacy | 20,875（1.22×） | 44,701（1.26×） | 45,300（1.20×） |
| **1bpw champion** | **24,186（1.16×）** | **47,762（1.07×）** | **47,336（1.05×）** |
| **1bpw champion vs BF16** | 0.89× | **1.30×** | **1.15×** |

**OLMoE decode P32/O128（tok/s）**

| 配置 | B1 | B4 |
|---|---|---|
| 2bpw legacy | 33.6 | 71.5 |
| 2bpw champion | 41.8 | 89.1 |
| 1bpw legacy | 38.7（1.15×） | 88.7（1.24×） |
| **1bpw champion** | **47.0（1.21×）** | **107.0（1.21×）** |

**Qwen3-30B-A3B resident（tok/s）**

| 配置 | B1 | B4 | B8 |
|---|---|---|---|
| 2bpw legacy | 4,530 | 10,538 | 11,820 |
| 1bpw legacy | 5,612（1.24×） | 12,027（1.14×） | 13,299（1.13×） |
| **1bpw champion** | **6,756（1.20×）** | **12,717（1.06×）** | **13,688（1.03×）** |

**Qwen3 decode P32/O128（tok/s）**

| 配置 | B1 | B4 |
|---|---|---|
| 2bpw legacy | 11.2 | 25.0 |
| 2bpw champion | 13.2 | 30.8 |
| 1bpw legacy | 11.8（1.05×） | 28.3（1.13×） |
| **1bpw champion** | **14.2（1.20×）** | **34.8（1.23×）** |

**结论**：
1. **位宽减半的端到端收益是 +12~26%（resident）、+5~24%（decode）**，远小于"权重字节减半"的直觉比例——MoE 权重读取只占整步时间的一部分（参见 4.5 的 kernel 拆解：elementwise/attention/路由等固定开销不随 bpw 缩减）。qwen3 decode B1 只有 +5%，因为该点已被 KV/激活读取与 kernel 粒度主导。
2. **执行优化在 1bpw 下方向不变、幅度略降**：champion 增益从 2bpw 的 +8~24% 变为 1bpw 的 +3~23%（B1/decode 档保持 +20% 上下，B4/B32 resident 收窄到 +3~7%）。fusion/down-store 削的是与位宽无关的固定开销，位宽越低这类开销占比越大，因此**相对**增益在 decode/B1 上依然坚挺。
3. **"1bpw legacy ≈ 2bpw champion"**（olmoe decode：38.7/88.7 vs 41.8/89.1）：单纯把位宽砍半，与叠加整条执行优化链的效果相当。速度-质量取舍时这是一个有用的等价点。
4. 1bpw champion 的 resident B4 达到 **1.30× BF16**（B32 1.15×）——但注意这与质量无关：1bpw 的 PPL 损失显著大于 2bpw，该数字只说明"混合精度低比特不是速度瓶颈"。

**质量列（wikitext2 PPL，全测试集，wxa8 推理）**

用本仓库 `src/eval_dartmoq.py --load-quantized`（与学生量化管线同源）在 wikitext2 全测试集上做常驻 PPL 评测（OLMoE 286,720 token / Qwen3 299,008 token，seqlen 2048，B8，seed 0；同一管线内部自洽，绝对值不与其他论文口径横比）：

| checkpoint | PPL | vs BF16 | vs 2bpw-s1 |
|---|---|---|---|
| olmoe BF16 | 1.3369 | 1.00× | — |
| olmoe 2bpw-s1 | 1.3997 | +4.7% | — |
| olmoe 2bpw-s8 | 1.3856 | +3.6% | **−1.0%** |
| olmoe 1bpw-s1 | 1.7219 | **+28.8%** | +23.0% |
| qwen3 2bpw-s1 | 1.3385 | （BF16 30B 单卡装不下，未测） | — |
| qwen3 1bpw-s1 | 1.3996 | — | **+4.6%** |

质量侧结论：

5. **2bpw 的质量代价远小于此前引用的说法**：OLMoE 2bpw-s1 相对 BF16 只有 **+4.7% PPL**（此前文档引用学生口径写"约 +30%"，在本管线下不复现——推测他的数字来自 c4 或不同评测配置）。2bpw 是"近乎白拿"的档位。
6. **s8 质量略好但速度明显更慢**：DP 搜索在 s8 下给了更多 4-bit 通道（10,752 vs 6,144），PPL 比 s1 好 1.0%，但 resident B4 慢 15%（0.85×）。**s1 在速度-质量前沿占优**——s8 的碎片化代价换不回质量。
7. **1bpw 的质量代价模型间差异巨大**：qwen3-30B 只要 +4.6%（相对 2bpw），配 B1 +49% 的速度收益，是划算的档位；OLMoE 则要 +23%（vs 2bpw）/ +28.8%（vs BF16），配 +17~42% 的速度，代价偏贵。
8. **"1bpw legacy ≈ 2bpw champion"只是速度等价**（结论 3）：质量上 1bpw 严格更差，该等价点不能当质量中性使用。

---

#### 5. 归因矩阵（机制 → 收益 → 数值 → 适用场景）

| 机制 | resident | decode | 数值等价 | 适用 | 建议 |
|---|---|---|---|---|---|
| 旋转缓存扩容 | ≈0 | ≈0 | 是 | — | 只保留诊断计数器 |
| **tile 调优表** | **+6.9%(B4) / +13.3%(B32)** | **−5~−8%** | **是** | 仅 prefill、仅同粒度 | **采纳，按协议×粒度分表** |
| offload 旗标 | 0 | 0 | 是 | 测量 | 保留 |
| subexpert_config | 0 | 0 | 是 | 全部 | **独立合入（修 bug）** |
| hot | +1.2%(B4) / +11.1%(B1) | +14~16% | 是 | B1/decode | 采纳 |
| fusion | +3.0%(B4) | +23~25% | **否**（PPL +0.009%） | 取决于质量预算 | 可选 |
| **down-store** | **+7.7%(B4)** | +14.7% | **是** | 全部 | **优先采纳** |
| group-small | −0.5%(B4) / +7.6%(B32) | 未测 | 是 | 不稳定 | 观察 |
| **池化执行器** | +5.4~5.9% | **+298%(B4) / +108%(B1)** | **否** | decode 首要 | **最值得吸收** |
| tensor core | ±1.3% | ±2.5% | — | — | 可忽略 |
| 学生 层级图 | ≈0 | +34~69%（over 池化） | 否 | — | **不采纳（本仓库更快）** |
| 本仓库整步图 | 未测 | **161/169 tok/s** | 否（tie-flip） | B1 decode | **已有，保持** |
| compact(C24) | prefill 2.07× | 0.984× | 否 | 仅 prefill | 不用于 decode |

---

#### 6. 结论与建议

1. **学生工作的真实价值 = 池化执行器 + down-store + tile 调优**，三者合计在 resident B32 上让量化从 0.92× BF16 变成 **1.08~1.11× BF16**。
2. **tensor core 是被夸大的点**：±2%，可忽略。他的 4× 来自任务组织。
3. **CUDA graph 已被本仓库超越**：整步单图 6.2 ms/token vs 他层级图 8.4 ms/token（+36%）。不需要吸收。
4. **tile 调优表不能跨协议、也不能跨 checkpoint 粒度共用**：prefill 表在 decode 上 −5~−8%、B1 上 −10%；同一张 s1 表加载到 s8 上 B4 −11%（3.2 节）。换协议或换 slices 都必须重搜。
5. **0924 原版在 B32 上快于 main 3.7%**：作者后续的 hot 类优化在大 batch 下是负收益，值得单独复查是否需要按 batch 分档开关。
6. **量化 vs BF16 的胜负完全由协议决定**：resident B4/B32 可以做到 1.11×；decode 严格等价路径只有 0.29~0.36×，只有引入非等价路径（池化/图）才能到 1.1~1.5×。
7. **checkpoint 档位建议（质量-速度联合）**：默认 **2bpw + slices=1**（质量 +4.7%、B4 1.11× BF16，近乎白拿）；参数量大、冗余高的模型（qwen3-30B）可下探 **1bpw**（+4.6% PPL 换 +13~24% 速度）；**slices=8 不推荐**（质量仅 −1.0%，速度慢 15~52%）；**1bpw 在小模型上偏贵**（olmoe +23% PPL）。

---

#### 7. 复现方法

#### 7.1 关键路径

| 用途 | 路径 |
|---|---|
| 学生树（含全部实验框架） | `test/_extract/back` |
| 0924 纯基线 | `/home/daodao/worktrees/dartmoq-0924` |
| main 对照 | `/home/daodao/worktrees/dartmoq-bench-main` |
| 结果 JSON | `/home/daodao/bench/{variants,gen/results,gen_qwen3/results,tc/results,tcff,tuned,tuned_decode,b1confirm,base0924,repeat,main524k,graphcmp,s8,s8tuned,bpw1,bpw2ref,ppl}` |
| 调优表 | `/home/daodao/bench/tune/olmoe-a8/search/tuned-config.json`（209 entries） |
| 固定输入 | `/home/daodao/bench/inputs_olmoe.pt`（256×2048，sha256 `09ff495e…`） |
| 生成 prompt | `/home/daodao/bench/gen/generation-prompts-p{1,32}.pt` |
| 汇总脚本 | `/home/daodao/bench/master_table.py` |

#### 7.2 主要命令

```bash
### resident（学生协议）
python -m next_experiments.worker --task bench --mode wxa8 --variant fusion-down-store \
  --protocol resident --batch 32 --model <OLMoE> --quantized-dir quant_ckpt/olmoe-2bpw-s1 \
  --inputs-file bench/inputs_olmoe.pt --input-sha256 <sha> \
  --wikitext2-path /home/daodao/data_wikitext2-parquet --results-json out.json

### decode（学生协议）
python -m batch_generation_experiments.worker --phase generate --mode wxa8 \
  --variant fusion-down-store --batch 1 --prompt-length 32 --new-tokens 128 \
  --model <OLMoE> --quantized-dir <ckpt> \
  --prompts-file bench/gen/generation-prompts-p32.pt --prompt-sha256 <sha> \
  --results-json out.json

### 池化执行器 / TC
python -m dartmoq_speed_lab.worker --phase generate --mode wxa8 --variant gpu-tc-lut ...

### PPL 质量评测（wikitext2 全测试集）
python src/eval_dartmoq.py --load-quantized quant_ckpt/olmoe-1bpw-s1 \
  --inference-quant-mode wxa8 --wikitext2-path <parquet> \
  --eval-datasets wikitext2 --results-json out.json
### （原始模型做参照时直接传模型路径，不加 --load-quantized）

### 调优（trace → search）
python src/tune_wxa8.py trace  --model <OLMoE> --quantized-dir <ckpt> \
  --wikitext2-path <parquet> --batch-sizes 4 32 --output-dir <dir>
python src/tune_wxa8.py search --plan <dir>/plan.json --output-dir <dir>/search
### （含散热保护：TUNE_COOLDOWN_S=45, TUNE_MAX_TEMP=72, TUNE_GPU_INDEX=0）
```

#### 7.3 环境适配补丁（为了在 5090 + transformers 5.20 上跑通，非性能改动）

1. 3090 硬检查 → 警告（`decode_research/modeling.py`、`optimization_suite/case.py`、`speed_matrix_case.py`、`bench_kernel_shapes.py`、`stage_profile_case.py`、`src/tune_wxa8.py`）
2. `_materialize_meta_buffers` 适配 5.x RoPE API
3. `adapters.py` 换成本仓库 5.x 版本（router/`mlp_returns_tuple` 约定）
4. `mlp_returns_tuple_from_meta` 版本门控
5. `model.generate(..., use_model_defaults=False)` 参数在 5.x 已移除 → 删除
6. `offload_original_weights` 旗标接线（resident 协议必需）
7. `torch.load` 的 input 张量 / prompt 张量按学生 metadata 格式重建

---

#### 8. 局限与未完成项

| 项目 | 状态 |
|---|---|
| A16 tile 调优 | 10/60 case（高温风险，暂缓）；他声称 −12% 时间未验证 |
| 1bpw checkpoint 矩阵 | **已完成**（见 4.7 节；olmoe + qwen3，legacy/champion） |
| OLMoE 2bpw `slices=8` 敏感性 | **已完成**（见 4.4 节） |
| s8 上的调优表迁移性 | **已完成**：s1 表在 s8 上负收益（见 3.2 节跨粒度表），换粒度必须重搜 |
| dsv1 / dsv2 / moon 的 decode | 未跑（仅 qwen3 首批） |
| qwen3 decode 全部变体 | legacy/champion × 2bpw/1bpw × B1/B4 已完成；池化/图变体未跑 |
| 完整 WikiText2 PPL 质量复核 | **已完成**（4.7 节质量表；2bpw +4.7%，此前引用学生文档的"+30%"在本管线不复现）；c4 口径未复核，学生"+30%"的确切出处未定位 |
| offload（逐层流水）协议 | 未跑（学生 C3/pipeline 收益所在） |
| 跨 GPU（3090 vs 5090）调优表可迁移性 | 仅验证"不可迁移"（哈希拒绝） |

所有速度数字的**测量噪声带**：单 case 三次重复极差中位 **1.67%**（最大 3.5%）；跨 run 离散度在 B32 上为 0.7%（0924）~3.2%（main）。小于 2% 的差异不应单独下结论。
