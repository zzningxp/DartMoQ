# qwen3 全格重跑规格（Phase 0 先回执，确认后再开 GPU）

目标：把六月 qwen3 战役的全部格子在当前 main 上同旗标复刻。六月 qwen3 数字因重建层
shared expert 缺陷整体作废，当前代码已含修复。产出刷新：主图 qwen3 面板、Table 1
qwen3 列（PPL 与下游）、消融图的 qwen 行。

## 总原则

1. 旗标的唯一权威来源是六月日志的运行头，不凭记忆、不从 Excel 反推：逐个日志提取实际
   头部字段，同字段复刻。需要提取的字段：模型路径、dataset、nsamples、slices、
   quant-scheme、rank-mode、zero-bit-source、quantmode、standby/sequential、seed、
   是否 eval-zero。
2. 全部伪量化口径：一律不带 --save-quantized（六月本来就没带）。
3. standby 与评估路径照抄六月头，六月怎么跑就怎么跑，不自行优化。
4. 每个 cell 一次运行同时出 wiki 与 c4 两个数，不分开跑两遍。
5. 同一 cell 出现多次六月运行时（重跑/重记），以与 Excel 工作簿
   moe2__qwen3-30ba3b.csv（及 moe2_gemq2 本同名表）数值逐位吻合的运行为锚，取其旗标；
   对不上任何 Excel 值的运行单独列出待裁决，不直接扔。

## Phase 0：枚举与锚定（不占 GPU，产出先回传对眼）

- 范围：logs/ 下六月与七月的日志；排除 logs/old/、1024.* 十月 E1 批、1104.* 今日批。
  若某方法的 qwen3 格在 logs/ 找不到，去 logs/slurm/ 找。
- 筛头部含 qwen3-30b-a3b 的文件，逐个提取头部字段与终值（"ppl on wikitext2:" 与
  "ppl on c4:"，带 sequential 后缀的照抄）。
- 产出 manifest，一行一个 cell：
  cell key（方法、rank-mode、zero-bit-source、quantmode、bpw、slices、nsamples、
  seed、standby）→ 六月锚日志文件名 → 六月终值 wiki/c4 → 计划输出日志名。
- 日志命名建议 logs/qwen3rr/<phase>.<method>.<rank>.<m>.log，结构化到 logs_parser
  能解析即可。
- 回报：总 cell 数、按方法分组的数量、任何字段缺失或对不上 Excel 的可疑运行。

## Phase 1：主图 PPL 格（GPU 主力）

- 对 manifest 每个 cell 在当前 main 生成同旗标命令；模型路径用六月头里的路径，
  路径已不存在则映射到服务器上现存的 qwen3 checkpoint 实际位置并记录。
- 跑完一格回传一格的终值，不等全批。
- 判读预期（只记录、不筛选）：多数格应好于六月 10--15\%（shared expert 修复）；
  CAMERA-DP@1.0 六月 1887 那格很可能不崩（dsv2 同格 37.79 → 9.97）。
- 1104.7 里 incomplete 的 energy@1.0 qwen3 格就是本批 cell 之一，随批重跑，不单跑。

## Phase 2：下游任务格（--eval-zero）

- 同法枚举六月 qwen3 的 eval-zero 运行（对应 Excel "zero eval acc" 系表的 qwen 行），
  同旗标复刻，任务清单照抄六月，不增删。
- 产出按任务列 acc，回传。

## Phase 3：消融格（默认包含，要砍提前说）

- moe2 消融四表（disable 0bit、diffrank、no-global、diff slice）均含 qwen 行；
  按同一"日志头锚定"法枚举这些 qwen cell 复刻，约十几到二十格。
- seed 箱线图不涉及 qwen（已核仅 dsv1/dsv2），勿跑。

## 验收与纪律

- 每条新日志头部与六月锚头部逐字段比对（代码版本行除外），不一致先停回报。
- 大量 "Loading cached _b0.pt" 属正常，不删缓存。
- 出现六月没有的崩溃/OOM：记录并回报，不自行改旗标绕过；确需改动（如显存不够）
  回报改了什么、为什么。
- 最终回传 manifest 加三列：新 wiki、新 c4、运行时长。
