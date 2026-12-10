#!/usr/bin/env bash
# decode 基准入口 —— 通过 --variant/--path 切换两条执行路径:
#   学生路径(默认): HF greedy generate + 执行优化链
#       ./bench_decode.sh --model <M> --ckpt <D> --variant fusion-down-store --batch 1
#   作者路径(整步图): 加 --path graph
#       ./bench_decode.sh --path graph --model <M> --ckpt <D>
# 其余参数原样透传给底层脚本。
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
PATH_SEL=student; MODEL=; CKPT=; VARIANT=legacy; BATCH=1; PLEN=32; OUT=; MODE=wxa8
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --path)   PATH_SEL=$2; shift 2 ;;
    --model)  MODEL=$2;  shift 2 ;;
    --ckpt)   CKPT=$2;   shift 2 ;;
    --variant) VARIANT=$2; shift 2 ;;
    --batch)  BATCH=$2;  shift 2 ;;
    --plen)   PLEN=$2;   shift 2 ;;
    --mode)   MODE=$2;   shift 2 ;;
    --out)    OUT=$2;    shift 2 ;;
    *) EXTRA+=("$1"); shift ;;
  esac
done
[ -n "$MODEL" ] && [ -n "$CKPT" ] || { echo "需要 --model --ckpt"; exit 1; }

export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:128}

if [ "$PATH_SEL" = graph ]; then
  # 作者路径: 整步 CUDA graph decode(src/graph_decode.py, B1, 忽略 --variant/--batch)
  OUT=${OUT:-/tmp/graph_decode_p${PLEN}.json}
  exec $PY src/graph_decode.py --base-model "$MODEL" --quant-dir "$CKPT" --mode "$MODE" \
    --prompt-len "$PLEN" --out "$OUT" "${EXTRA[@]}"
fi

# 学生路径: HF generate + 执行优化链
PROMPTS=${PROMPTS:-/home/daodao/bench/gen/generation-prompts-p${PLEN}.pt}
SHA=$(python - "$PROMPTS" <<'PYEOF'
import json, sys
from pathlib import Path
print(json.loads(Path(sys.argv[1]).with_suffix('.json').read_text())['token_sha256'])
PYEOF
)
OUT=${OUT:-/tmp/decode_${VARIANT}_b${BATCH}_p${PLEN}.json}
exec $PY src/bench_decode.py --model "$MODEL" --quantized-dir "$CKPT" --mode "$MODE" \
  --variant "$VARIANT" --batch "$BATCH" --prompt-length "$PLEN" \
  --prompts-file "$PROMPTS" --prompt-sha256 "$SHA" --results-json "$OUT" "${EXTRA[@]}"
