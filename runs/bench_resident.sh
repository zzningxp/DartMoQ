#!/usr/bin/env bash
# resident(批量前向)基准入口 —— 通过 --variant 切换两条执行路径:
#   legacy             作者路径(仓库默认实现)
#   hot/fusion/down-store/fusion-down-store  学生执行优化链
# 示例:
#   ./bench_resident.sh --model /mnt/new1t/models/OLMoE-1B-7B-0924-Instruct \
#       --ckpt quant_ckpt/olmoe-2bpw-s1 --variant fusion-down-store --batch 4 \
#       --out /tmp/res_b4.json
# 其余参数(如 --samples/--repeats)原样透传给 src/benchmark_resident_gpu.py。
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
MODEL=; CKPT=; VARIANT=legacy; BATCH=4; OUT=; MODE=wxa8
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --model)  MODEL=$2;  shift 2 ;;
    --ckpt)   CKPT=$2;   shift 2 ;;
    --variant) VARIANT=$2; shift 2 ;;
    --batch)  BATCH=$2;  shift 2 ;;
    --mode)   MODE=$2;   shift 2 ;;
    --out)    OUT=$2;    shift 2 ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done
[ -n "$MODEL" ] && [ -n "$CKPT" ] && [ -n "$OUT" ] || { echo "需要 --model --ckpt --out"; exit 1; }

INPUTS=${INPUTS:-/home/daodao/bench/inputs_olmoe.pt}
WIKI=${WIKI:-/home/daodao/data_wikitext2-parquet}

export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}
exec $PY src/benchmark_resident_gpu.py run \
  --model "$MODEL" --quantized-dir "$CKPT" --mode "$MODE" --variant "$VARIANT" \
  --batch-size "$BATCH" --wikitext2-path "$WIKI" \
  --inputs-file "$INPUTS" \
  --results-json "$OUT" "${EXTRA[@]}"
