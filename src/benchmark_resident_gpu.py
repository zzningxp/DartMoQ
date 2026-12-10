"""Full-model forward benchmark with all weights and input tokens on one GPU.

Each (mode, batch size) runs in a separate process. Within that process,
warmup and measurements reuse the same loaded model and GPU input tensor.
There is no layer offload, batch subdivision, PPL loss, or decode loop.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import statistics
import sys
import time
import traceback

from offline_experiment import MODES, check_model_directory, resolve_wikitext2_files


TIMING_SCOPE = (
    "GPU-resident full-model forward including full LM-head logits and host dispatch; "
    "excludes model loading, tokenization, input H2D, warmup, and PPL loss; use_cache=False"
)


def validate_shape_settings(batch_sizes, samples, seqlen, warmups, repeats):
    if min(samples, seqlen, warmups, repeats) < 1 or not batch_sizes:
        raise ValueError("samples, seqlen, warmup-runs, repeats and batch sizes must be positive")
    if len(set(batch_sizes)) != len(batch_sizes):
        raise ValueError("batch sizes must be distinct")
    for batch in batch_sizes:
        if batch < 1 or samples % batch:
            raise ValueError(f"samples={samples} must be divisible by batch size {batch}; no partial/micro-batches")


def assert_gpu_residency(model, device):
    """Check parameters AND packed-weight buffers; CPU/disk offload is forbidden."""
    bad = []
    count = byte_count = 0
    for kind, tensors in (("parameter", model.named_parameters()), ("buffer", model.named_buffers())):
        for name, tensor in tensors:
            count += 1
            byte_count += tensor.numel() * tensor.element_size()
            if tensor.device != device:
                bad.append(f"{kind} {name}: {tensor.device}")
    for name, location in getattr(model, "hf_device_map", {}).items():
        if str(location) in ("cpu", "disk", "meta"):
            bad.append(f"hf_device_map[{name!r}]={location}")
    if bad:
        raise RuntimeError("Full GPU residency required; found offloaded tensors: " + "; ".join(bad[:12]))
    return {"registered_tensor_count": count, "registered_tensor_bytes": byte_count,
            "all_parameters_and_buffers_on_gpu": True}


def configure_resident_modules(model):
    """Keep original packed buffers on GPU when runtime GF layouts are built."""
    for module in model.modules():
        module.offload_original_weights = False
        if hasattr(module, "enable_timing"):
            module.enable_timing = False
        if hasattr(module, "set_cuda_profile"):
            module.set_cuda_profile(False)


def forward_round(torch, model, inputs, batch_size, device):
    """Time complete full-sized forwards, without allocations/cleanup on CPU per batch."""
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    wall_start = time.perf_counter()
    start.record()
    with torch.inference_mode():
        for offset in range(0, inputs.shape[0], batch_size):
            batch = inputs[offset:offset + batch_size]
            # This is the complete causal-LM forward, including all logits.
            # Do not split the backbone or LM head into smaller batches.
            outputs = model(input_ids=batch, use_cache=False, return_dict=True,
                            output_attentions=False, output_hidden_states=False)
            del outputs, batch  # release logits before the next full forward
    end.record()
    end.synchronize()
    seconds = time.perf_counter() - wall_start
    return {
        "seconds": seconds, "cuda_event_seconds": start.elapsed_time(end) / 1000.0,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }


def run_benchmark(args, report):
    # Import only after the JSON report skeleton exists, so dependency failures
    # also leave a diagnostic record on this offline cluster.
    report["stage"] = "imports"
    from wxa8_tuning_config import tuning_identity
    report["wxa8_tuning"] = tuning_identity(
        os.environ.get("DARTMOQ_WXA8_TUNING") if args.mode == "wxa8" else None)
    report["wxa16_tuning"] = tuning_identity(
        os.environ.get("DARTMOQ_WXA16_TUNING") if args.mode in ("wxa16", "wxa8") else None)
    import torch
    import transformers
    import triton
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    read_json_config = json.loads((Path(args.model) / "config.json").read_text(encoding="utf-8"))
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    report["environment"] = {
        "hostname": socket.gethostname(), "python_executable": sys.executable,
        "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda,
        "transformers_version": transformers.__version__, "triton_version": triton.__version__,
        "gpu_name": torch.cuda.get_device_name(device),
        "gpu_total_bytes": torch.cuda.get_device_properties(device).total_memory,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    if "3090" not in report["environment"]["gpu_name"]:
        # 原为硬失败（学生集群上防误用）。调优表/tile 本就按 GPU 重搜，
        # 任何 GPU 都能测，这里降级为警告：GPU 名仍记录进报告供核对。
        print(f"[WARN] 非目标卡 RTX 3090: {report['environment']['gpu_name']}；"
              f"结果只在该卡型号内自洽，勿跨卡比较", flush=True)
    if transformers.__version__.split(".")[0] != "4":
        # 学生环境用 4.57.5；本仓库已有 transformers 5.x 兼容层
        # （dartmoq_quant_io._patch_legacy_rope_scaling/_patch_legacy_cache_api，
        # 5.20 实测通过），降级为警告而非硬失败。
        print(f"[WARN] transformers {transformers.__version__}（学生环境为 4.57.5）；"
              f"本仓库含 5.x 兼容层，如遇 expert 布局异常再降级 4.x 复测", flush=True)

    report["stage"] = "load_model_to_gpu"
    # transformers 原生实现的 model_type：优先原生（5.20 下旧 remote code 的
    # Cache API 不兼容）；没有原生实现的（如 deepseek v1）回退 remote code。
    NATIVE_MOE_TYPES = {"olmoe", "qwen3_moe", "deepseek_v2", "deepseek_v3",
                        "qwen2_moe", "mixtral", "dbrx"}
    model_type = read_json_config.get("model_type", "unknown")
    if args.trust_remote_code == "auto":
        trust_remote = model_type not in NATIVE_MOE_TYPES
    else:
        trust_remote = args.trust_remote_code == "true"
    report["trust_remote_code"] = trust_remote
    report["model_type"] = model_type
    if args.mode == "original":
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True,
                                                  trust_remote_code=trust_remote)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
            device_map={"": str(device)}, local_files_only=True,
            trust_remote_code=trust_remote,
            attn_implementation=args.attn_implementation,
        )
    else:
        from dartmoq_quant_io import load_quantized_model
        meta_path = Path(args.quantized_dir) / "meta.json"
        report["checkpoint_metadata_sha256"] = hashlib.sha256(meta_path.read_bytes()).hexdigest()
        report["quantization"] = json.loads(meta_path.read_text(encoding="utf-8")).get("quant_args", {})
        model, tokenizer = load_quantized_model(
            args.model, args.quantized_dir, standby_cpu=False, seqlen=args.seqlen,
            inference_quant_mode=args.mode, attn_implementation=args.attn_implementation,
            exec_variant=args.variant,
            trust_remote_code=trust_remote,
        )
    model.eval()
    model.config.use_cache = False
    model.config.output_router_logits = False
    configure_resident_modules(model)
    report.update(assert_gpu_residency(model, device))
    report["attn_implementation"] = model.config._attn_implementation
    if report["attn_implementation"] != args.attn_implementation:
        raise RuntimeError("The loaded attention implementation differs from the requested one")
    report["loaded_model_allocated_bytes"] = torch.cuda.memory_allocated(device)

    report["stage"] = "preload_inputs_to_gpu"
    wanted = args.samples * args.seqlen
    if args.inputs_file:
        saved = torch.load(args.inputs_file, map_location="cpu", weights_only=True)
        selected = saved["input_ids"].contiguous()
        if tuple(selected.shape) != (args.samples, args.seqlen):
            raise ValueError(f"inputs file shape {tuple(selected.shape)} != "
                             f"({args.samples}, {args.seqlen})")
        report["inputs_source"] = str(Path(args.inputs_file).resolve())
    else:
        files = resolve_wikitext2_files(args.wikitext2_path)
        test = load_dataset("parquet", data_files={"test": files["test"]}, split="test")
        if "text" not in test.column_names:
            raise ValueError("WikiText2 test parquet must contain a text column")
        encoded = tokenizer("\n\n".join(test["text"]), return_tensors="pt").input_ids
        if encoded.numel() < wanted:
            raise ValueError(f"Need {wanted} test tokens, only {encoded.numel()} available")
        selected = encoded[0, :wanted].reshape(args.samples, args.seqlen).contiguous()
        report["inputs_source"] = "wikitext2 parquet (contiguous prefix)"
    report["input_sha256"] = hashlib.sha256(selected.numpy().tobytes()).hexdigest()
    inputs = selected.to(device)
    del selected
    # Only bound on the dataset path; the inputs-file path skips them.
    try:
        del encoded
    except UnboundLocalError:
        pass
    try:
        del test
    except UnboundLocalError:
        pass
    torch.cuda.synchronize(device)
    report["inputs_on_gpu"] = inputs.device == device
    if not report["inputs_on_gpu"]:
        raise RuntimeError("Benchmark input tokens must be resident on the GPU")

    report["warmups"] = []
    report["measurements"] = []
    for index in range(args.warmup_runs):
        report["stage"] = f"warmup-{index + 1}"
        measurement = forward_round(torch, model, inputs, args.batch_size, device)
        report["warmups"].append(measurement)
        report.update(assert_gpu_residency(model, device))
        print(f"Warmup {index + 1}: {measurement['seconds']:.4f}s (excluded)", flush=True)
    for index in range(args.repeats):
        report["stage"] = f"measured-{index + 1}"
        measurement = forward_round(torch, model, inputs, args.batch_size, device)
        report["measurements"].append(measurement)
        report.update(assert_gpu_residency(model, device))
        print(f"Measured {index + 1}: {measurement['seconds']:.4f}s, "
              f"{wanted / measurement['seconds']:.2f} tokens/s, "
              f"peak={measurement['peak_allocated_bytes'] / 1024**3:.3f} GiB", flush=True)
    report["stage"] = "complete"
    report["status"] = "ok"


def summarize_resident(directory, batch_sizes):
    root = Path(directory)
    rows, reports = [], []
    reference = checkpoint_identity = None
    signature_keys = ("model_path", "samples", "seqlen", "input_sha256", "dtype",
                      "attn_implementation", "use_cache", "seed", "warmup_runs", "repeats", "timing_scope")
    environment_keys = ("hostname", "python_executable", "torch_version", "torch_cuda_version",
                        "transformers_version", "triton_version", "gpu_name")
    for batch in batch_sizes:
        for mode in MODES:
            path = root / f"resident-b{batch}-{mode}.json"
            row = {"batch_size": batch, "mode": mode, "status": "missing", "median_seconds": None,
                   "min_seconds": None, "max_seconds": None, "tokens_per_second": None,
                   "median_cuda_event_seconds": None, "measured_peak_allocated_gib": None,
                   "warmup_and_measured_peak_allocated_gib": None,
                   "speedup_vs_original": None, "error": "Report missing; inspect case log"}
            if path.is_file():
                report = json.loads(path.read_text(encoding="utf-8"))
                if report["mode"] != mode or report["batch_size"] != batch:
                    raise ValueError(f"Mismatched mode/batch in {path}")
                reports.append(report)
                row["status"] = report["status"]
                row["error"] = report.get("error", "")
                if report["status"] == "ok":
                    validate_shape_settings([batch], report["samples"], report["seqlen"],
                                            report["warmup_runs"], report["repeats"])
                    if report.get("cpu_weight_offload", True):
                        raise ValueError(f"CPU weight offload is forbidden in {path}")
                    if not report.get("all_parameters_and_buffers_on_gpu") or not report.get("inputs_on_gpu"):
                        raise ValueError(f"CPU offload/non-GPU inputs detected in {path}")
                    if report["execution_mode"] != "resident_gpu_forward":
                        raise ValueError(f"Wrong timing mode in {path}")
                    signature = {key: report[key] for key in signature_keys}
                    signature["environment"] = {key: report["environment"][key] for key in environment_keys}
                    if reference is None:
                        reference = signature
                    if signature != reference:
                        raise ValueError(f"Different inputs/model/environment/timing settings in {path}")
                    if mode != "original":
                        identity = (report["checkpoint"], report["checkpoint_metadata_sha256"])
                        if checkpoint_identity is None:
                            checkpoint_identity = identity
                        if checkpoint_identity != identity:
                            raise ValueError(f"Different quantized checkpoints in {path}")
                    measurements = report["measurements"]
                    if len(measurements) != report["repeats"]:
                        raise ValueError(f"Incomplete measured runs in {path}")
                    times = [r["seconds"] for r in measurements]
                    if any(not math.isfinite(t) or t <= 0 for t in times):
                        raise ValueError(f"Invalid timing in {path}")
                    tokens = report["samples"] * report["seqlen"]
                    row.update({
                        "median_seconds": statistics.median(times), "min_seconds": min(times),
                        "max_seconds": max(times),
                        "tokens_per_second": tokens / statistics.median(times),
                        "median_cuda_event_seconds": statistics.median(r["cuda_event_seconds"] for r in measurements),
                        "measured_peak_allocated_gib": max(r["peak_allocated_bytes"] for r in measurements) / 1024**3,
                        "warmup_and_measured_peak_allocated_gib": max(
                            r["peak_allocated_bytes"] for r in report["warmups"] + measurements) / 1024**3,
                    })
            rows.append(row)
    for row in rows:
        baseline = next(r for r in rows if r["batch_size"] == row["batch_size"] and r["mode"] == "original")
        if row["status"] == baseline["status"] == "ok":
            row["speedup_vs_original"] = baseline["median_seconds"] / row["median_seconds"]
    return {"execution_mode": "resident_gpu_forward", "timing_scope": TIMING_SCOPE,
            "settings": reference, "results": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--model", required=True)
    run.add_argument("--quantized-dir")
    run.add_argument("--mode", choices=MODES, required=True)
    run.add_argument("--wikitext2-path", required=True)
    run.add_argument("--inputs-file", default=None,
                     help="prebuilt {'input_ids': [samples, seqlen]} tensor; overrides "
                          "dataset sampling so protocols with cycled rows can be matched")
    run.add_argument("--batch-size", type=int, required=True)
    run.add_argument("--samples", type=int, default=128)
    run.add_argument("--seqlen", type=int, default=2048)
    run.add_argument("--warmup-runs", type=int, default=1)
    run.add_argument("--repeats", type=int, default=3)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--variant", choices=("legacy", "hot", "fusion", "down-store", "fusion-down-store"),
                     default="legacy", help="exec path: legacy = repo default (author); "
                     "others = student execution chain (env DARTMOQ_EXEC_VARIANT also honored at load)")
    run.add_argument("--attn-implementation", choices=("sdpa", "eager"), default="sdpa")
    run.add_argument("--trust-remote-code", choices=("auto", "true", "false"), default="auto",
                     help="auto: native modeling when transformers supports the model_type, "
                          "remote code otherwise (e.g. DeepSeek-MoE v1)")
    run.add_argument("--results-json", required=True)
    summary = commands.add_parser("summarize")
    summary.add_argument("--reports-dir", required=True)
    summary.add_argument("--batch-sizes", nargs="+", type=int, default=[4, 32])
    summary.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    if args.command == "summarize":
        result = summarize_resident(args.reports_dir, args.batch_sizes)
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        with (out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(result["results"][0]))
            writer.writeheader()
            writer.writerows(result["results"])
        for row in result["results"]:
            print(f"B={row['batch_size']:2d} {row['mode']:8s} {row['status']:7s} "
                  f"seconds={row['median_seconds']} tokens/s={row['tokens_per_second']} "
                  f"speedup={row['speedup_vs_original']}")
        return 0

    validate_shape_settings([args.batch_size], args.samples, args.seqlen, args.warmup_runs, args.repeats)
    if args.mode != "original" and not args.quantized_dir:
        parser.error("--quantized-dir is required for wxa16/wxa8")
    report = {
        "schema_version": 1, "status": "error", "execution_mode": "resident_gpu_forward",
        "model_path": str(Path(args.model).resolve()),
        "checkpoint": str(Path(args.quantized_dir).resolve()) if args.mode != "original" else None,
        "mode": args.mode, "variant": args.variant, "batch_size": args.batch_size, "samples": args.samples,
        "batches_per_round": args.samples // args.batch_size,
        "tokens_per_round": args.samples * args.seqlen,
        "seqlen": args.seqlen, "warmup_runs": args.warmup_runs, "repeats": args.repeats,
        "seed": args.seed, "dtype": "bfloat16", "use_cache": False,
        "attn_implementation": args.attn_implementation, "timing_scope": TIMING_SCOPE,
        "stage": "input_checks", "cpu_weight_offload": False,
    }
    code = 0
    try:
        check_model_directory(args.model)
        resolve_wikitext2_files(args.wikitext2_path)
        run_benchmark(args, report)
    except Exception as error:
        oom = type(error).__name__ in ("OutOfMemoryError", "CudaOutOfMemoryError") or "CUDA out of memory" in str(error)
        report["status"] = "oom" if oom else "error"
        report["error"] = f"{type(error).__name__}: {error}"
        report["traceback"] = traceback.format_exc()
        print(report["traceback"], file=sys.stderr, flush=True)
        code = 42 if oom else 1
    path = Path(args.results_json)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Case status={report['status']}; report={path}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
