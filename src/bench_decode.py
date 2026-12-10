#!/usr/bin/env python3
"""Decode 侧基准（学生路径：HF greedy generate, use_cache=True）。

计时协议与学生 batch_generation_experiments/generation.py 对齐：
CUDA event 三点计时（start / 首 token / end），decode tok/s 按
batch × (new_tokens-1) / decode_ms 计算；prefill 单独报。

作者路径（整步图 decode）走 graph_decode.py，不经本脚本。

用法示例：
  python bench_decode.py --model <OLMoE> --quantized-dir quant_ckpt/olmoe-2bpw-s1 \
      --mode wxa8 --variant fusion-down-store --batch 1 --prompt-length 32 \
      --new-tokens 128 --prompts-file bench/gen/generation-prompts-p32.pt \
      --prompt-sha256 <sha> --results-json out.json
"""
import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path


def tensor_sha256(t):
    import torch
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def generate_round(model, tokenizer, prompt, new_tokens):
    import torch
    from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList

    batch, length = prompt.shape
    attention_mask = torch.ones_like(prompt)
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id
    if isinstance(pad, (list, tuple)):
        pad = pad[0]
    if pad is None:
        pad = 0
    config = GenerationConfig(do_sample=False, num_beams=1, num_return_sequences=1,
        max_new_tokens=new_tokens, min_new_tokens=new_tokens, use_cache=True,
        cache_implementation='dynamic', eos_token_id=None, forced_eos_token_id=None,
        forced_bos_token_id=None, pad_token_id=pad, bos_token_id=tokenizer.bos_token_id,
        return_dict_in_generate=True, output_scores=False)
    start = torch.cuda.Event(enable_timing=True)
    first = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    state = dict(first_seen=False)

    class FirstToken(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            if not state['first_seen']:
                first.record()
                state['first_seen'] = True
            return False  # 固定输出长度，由 MaxLengthCriteria 停止

    torch.cuda.synchronize()
    with torch.inference_mode():
        start.record()
        output = model.generate(input_ids=prompt, attention_mask=attention_mask,
                                generation_config=config,
                                stopping_criteria=StoppingCriteriaList([FirstToken()]),
                                past_key_values=None,
                                eos_token_id=None, forced_eos_token_id=None,
                                forced_bos_token_id=None)
        end.record()
        end.synchronize()
    if not state['first_seen'] or tuple(output.sequences.shape) != (batch, length + new_tokens):
        raise RuntimeError('generation ended early or boundary mismatch')
    prefill_ms, decode_ms = start.elapsed_time(first), first.elapsed_time(end)
    return dict(prefill_ms=prefill_ms, decode_ms=decode_ms,
                decode_steps=new_tokens - 1,
                tpot_ms=decode_ms / (new_tokens - 1),
                decode_tokens_per_second=batch * (new_tokens - 1) / (decode_ms / 1000),
                generated_token_sha256=tensor_sha256(output.sequences[:, length:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--quantized-dir", required=True)
    ap.add_argument("--mode", choices=("wxa8", "wxa16"), default="wxa8")
    ap.add_argument("--variant", choices=("legacy", "hot", "fusion", "down-store", "fusion-down-store"),
                    default="legacy")
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--prompt-length", type=int, required=True)
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--prompts-file", required=True)
    ap.add_argument("--prompt-sha256", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--trust-remote-code", choices=("auto", "true", "false"), default="auto")
    ap.add_argument("--results-json", required=True)
    args = ap.parse_args()

    import torch
    from dartmoq_quant_io import load_quantized_model

    trust = args.trust_remote_code != "false"
    model, tokenizer = load_quantized_model(
        args.model, args.quantized_dir, inference_quant_mode=args.mode,
        trust_remote_code=trust, exec_variant=args.variant)

    saved = torch.load(args.prompts_file, map_location="cpu", weights_only=True)
    ids, meta = saved["input_ids"], saved["metadata"]
    if tensor_sha256(ids) != meta["token_sha256"] or meta["token_sha256"] != args.prompt_sha256:
        raise ValueError("Generation prompts changed")
    if args.batch > ids.shape[0] or args.prompt_length > ids.shape[1]:
        raise ValueError("Frozen prompts do not cover this case")
    prompt = ids[:args.batch, :args.prompt_length].contiguous().cuda()

    measurements = []
    for _ in range(max(1, args.repeats)):
        measurements.append(generate_round(model, tokenizer, prompt, args.new_tokens))
        torch.cuda.synchronize()

    report = {
        "schema_version": 1, "status": "ok",
        "model_path": args.model, "checkpoint": args.quantized_dir,
        "mode": args.mode, "variant": args.variant,
        "batch_size": args.batch, "prompt_length": args.prompt_length,
        "new_tokens": args.new_tokens, "repeats": args.repeats,
        "prompt_sha256": args.prompt_sha256,
        "measurements": measurements,
        "median_decode_tokens_per_second": statistics.median(
            m["decode_tokens_per_second"] for m in measurements),
        "median_tpot_ms": statistics.median(m["tpot_ms"] for m in measurements),
        "median_prefill_ms": statistics.median(m["prefill_ms"] for m in measurements),
        "protocol": "HF greedy generate, use_cache=True; CUDA-event timing "
                    "(start/first-token/end); decode tok/s = batch*(new-1)/decode_ms",
    }
    path = Path(args.results_json)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"variant={args.variant} B{args.batch} P{args.prompt_length}: "
          f"{report['median_decode_tokens_per_second']:.1f} tok/s "
          f"(tpot {report['median_tpot_ms']:.2f} ms)")
    if getattr(model, "_exec_variant_handle", None) is not None:
        print("exec stats:", json.dumps(model._exec_variant_handle.stats)[:400])


if __name__ == "__main__":
    main()
