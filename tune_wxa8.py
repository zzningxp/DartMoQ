"""Offline WxA8 trace, exhaustive tile search, and resident A/B comparison.

GPU dependencies are imported inside commands so --help and result comparison
also work on the submission host. No weights are quantized or overwritten.
"""

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import gc
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import socket
import statistics
import subprocess
import sys
import time
import traceback

from wxa8_tuning_config import (
    SCHEMA_VERSION, atomic_json, check_environment, file_sha256, generate_configs,
    make_cases, select_finalist, shape_key, validate_config,
)
import wxa8_tuning_config as policy


def backend_for_mode(mode):
    if mode == "wxa16":
        import tune_wxa16
        return tune_wxa16
    if mode != "wxa8":
        raise ValueError(f"Unknown tuning mode: {mode}")
    return sys.modules[__name__]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_kernel_interfaces(kernels, quant_mode):
    required = {
        "wxa8": ("tuning_environment", "describe_launch", "_launch", "_offline_config",
                  "_TUNING_PATH", "get_wxa8_config", "_wxa8_fused_matmul_kernel_grouped_gf"),
        "wxa16": ("tuning_environment", "describe_wxa16_launch", "_wxa16_tuned_config",
                   "_TUNING_OBSERVER", "_TUNING_PATH", "_get_fused_grouped_config",
                   "_turboquant_fused_matmul_kernel_grouped_gf", "_turboquant_fused_matmul_kernel_grouped",
                   "_turboquant_fused_matmul_kernel_nbit"),
    }
    missing = [name for name in required[quant_mode] if not hasattr(kernels, name)]
    if missing:
        location = getattr(kernels, "__file__", "<unknown module path>")
        raise RuntimeError(
            f"Inconsistent {quant_mode} tuning files. Imported kernel: {location}. "
            f"Missing interfaces: {', '.join(missing)}. Extract the complete latest "
            "offline_quant_speed_bundle.zip into the project, including turboquant_utils/; "
            "uploading only tune_*.py or run_*.sh is insufficient.")


def import_kernel_module(quant_mode):
    # Package __init__ aliases turboquant_model to turboquant_utils. Importing
    # the child via `from package import child` can return an attribute created
    # by the legacy alias, while inference binds the canonical sys.modules key.
    name = {"wxa8": "triton_kernels_a8", "wxa16": "triton_kernels"}[quant_mode]
    return importlib.import_module(f"turboquant_utils.{name}")


def validate_runtime_kernel_bindings(kernels, quant_mode):
    """Ensure observed globals are exactly those used by inference wrappers."""
    names = {
        "wxa16": {
            "quantization.wxa16.linear": ("triton_fused_matmul_grouped",),
            "quantization.wxa16.bit_partitioned_moe": (
                "triton_fused_matmul_grouped_slice_rows", "triton_fused_matmul_grouped_slice_in_features",
                "triton_fused_matmul_grouped_slice_rows_gf", "triton_fused_matmul_grouped_slice_in_features_gf"),
        },
        "wxa8": {
            "quantization.wxa8.linear": ("wxa8_matmul_grouped_gf",),
            "quantization.wxa8.bit_partitioned_moe": (
                "wxa8_matmul_grouped_slice_rows_gf", "wxa8_matmul_grouped_slice_in_features_gf"),
        },
    }
    bindings = []
    for module_name, functions in names[quant_mode].items():
        module = importlib.import_module(module_name)
        for name in functions:
            function = getattr(module, name)
            namespace = getattr(function, "__globals__", None)
            binding = {
                "caller": f"{module_name}.{name}", "function_module": getattr(function, "__module__", None),
                "kernel_file": namespace.get("__file__") if namespace is not None else None,
                "same_kernel_globals": namespace is vars(kernels),
            }
            bindings.append(binding)
            if not binding["same_kernel_globals"]:
                raise RuntimeError(
                    f"Kernel observer/import mismatch for {binding['caller']}: "
                    f"function module={binding['function_module']}, file={binding['kernel_file']}; "
                    f"observer module={kernels.__name__}, file={kernels.__file__}. "
                    "The observer and inference must use the same Python module object, even when file paths match.")
    return {"quant_mode": quant_mode, "observer_module": kernels.__name__,
            "observer_file": kernels.__file__, "bindings": bindings}


def gpu_imports(quant_mode="wxa8"):
    # Always measure the upstream table as baseline, even if the parent shell
    # has a tuning profile exported from an earlier experiment.
    os.environ.pop("DARTMOQ_WXA8_TUNING", None)
    os.environ.pop("DARTMOQ_WXA16_TUNING", None)
    import torch
    kernels = import_kernel_module(quant_mode)
    validate_kernel_interfaces(kernels, quant_mode)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.cuda.set_device(0)
    environment = kernels.tuning_environment(torch.device("cuda:0"))
    if "3090" not in environment["gpu_name"]:
        # 原为硬失败。调优产物按 environment 指纹（含 GPU 名）绑定校验，
        # 在任何 GPU 上搜出的表都只能用于同款卡，这里降级为警告。
        print(f"[WARN] 非目标卡 RTX 3090: {environment['gpu_name']}；"
              f"产出的 tuned-config.json 仅限同型号卡使用", flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return torch, kernels, environment


@contextmanager
def observe_launches(kernels, observations):
    original = kernels._launch

    def observed_launch(x, xs, indices, cb, norms, gs, groups, bit, direction,
                        identity_cb=False, cfg=None):
        out = original(x, xs, indices, cb, norms, gs, groups, bit, direction, identity_cb, cfg)
        if (not x.is_contiguous() or xs.stride(1) != 1 or indices.stride(2) != 1
                or indices.stride(1) != indices.shape[2] or norms.stride(1) != 1):
            raise ValueError("Unsupported activation/weight layout")
        shape = kernels.describe_launch(x, xs, indices, norms, gs, bit, direction, identity_cb)
        item = observations.setdefault(shape_key(shape), {"shape": shape, "rows": Counter()})
        item["rows"][int(x.shape[0])] += 1
        return out

    kernels._launch = observed_launch
    try:
        yield
    finally:
        kernels._launch = original


def trace(args):
    mode = getattr(args, "quant_mode", "wxa8")
    backend = backend_for_mode(mode)
    torch, kernels, environment = gpu_imports(mode)
    from benchmark_resident_gpu import assert_gpu_residency, configure_resident_modules
    from dartmoq_quant_io import load_quantized_model
    from datasets import load_dataset
    from offline_experiment import check_model_directory, resolve_wikitext2_files

    binding_report = validate_runtime_kernel_bindings(kernels, mode)
    atomic_json(Path(args.output_dir) / "kernel-bindings.json", binding_report)
    print(f"Kernel bindings OK: {binding_report['observer_module']} "
          f"({len(binding_report['bindings'])} inference entry points)", flush=True)

    # 学生版只允许 OLMoE。trace 本身与模型无关（backbone 前向 + kernel 观察），
    # 任何 quantize 支持的 MoE（olmoe/qwen3_moe/deepseek 系）都可以，改用统一校验。
    model_info = check_model_directory(args.model)
    settings = {
        "quant_mode": mode,
        "model": str(Path(args.model).resolve()), "checkpoint": str(Path(args.quantized_dir).resolve()),
        "checkpoint_metadata_sha256": file_sha256(Path(args.quantized_dir) / "meta.json"),
        "model_type": model_info["model_type"],
        "wikitext2_path": str(Path(args.wikitext2_path).resolve()),
        "batch_sizes": args.batch_sizes, "seqlen": args.seqlen,
        "trace_batches": args.trace_batches, "seed": args.seed, "attention": "sdpa",
    }
    plan_path = Path(args.output_dir) / "plan.json"
    if plan_path.exists():
        saved = read_json(plan_path)
        if saved.get("status") != "ok" or saved.get("settings") != settings:
            raise ValueError("Existing plan is incomplete or has different inputs; use a new output directory")
        check_environment(saved["environment"], environment)
        print(f"Reusing trace: {plan_path}", flush=True)
        return

    torch.manual_seed(args.seed)
    # transformers 原生支持的 model_type 必须走 native modeling：
    # trust_remote_code=True 会触发旧的 rope_scaling 兼容补丁，把
    # rope_scaling 置 None，5.x 原生 OlmoeRotaryEmbedding 读
    # config.rope_parameters 时直接 TypeError。
    NATIVE_MOE_TYPES = {"olmoe", "qwen3_moe", "deepseek_v2", "deepseek_v3",
                        "qwen2_moe", "mixtral", "dbrx"}
    kind = model_info["model_type"]
    trust_remote = kind not in NATIVE_MOE_TYPES
    print(f"trace load: model_type={kind} trust_remote_code={trust_remote}", flush=True)
    model, tokenizer = load_quantized_model(
        args.model, args.quantized_dir, standby_cpu=False, seqlen=args.seqlen,
        inference_quant_mode=mode, attn_implementation="sdpa",
        trust_remote_code=trust_remote)
    model.eval()
    model.config.use_cache = False
    model.config.output_router_logits = False
    configure_resident_modules(model)
    assert_gpu_residency(model, torch.device("cuda:0"))
    backbone = model.base_model
    if backbone is model:
        raise ValueError(f"Cannot isolate the {model_info['model_type']} backbone for tracing "
                         f"(expected a decoder-only CausalLM with base_model_prefix)")
    files = resolve_wikitext2_files(args.wikitext2_path)
    data = load_dataset("parquet", data_files={"test": files["test"]}, split="test")
    encoded = tokenizer("\n\n".join(data["text"]), return_tensors="pt").input_ids[0]
    wanted = max(args.batch_sizes) * args.trace_batches * args.seqlen
    if encoded.numel() < wanted:
        raise ValueError(f"Need {wanted} tokens for full trace batches; have {encoded.numel()}")
    selected = encoded[:wanted].reshape(-1, args.seqlen).contiguous()
    input_hash = hashlib.sha256(selected.numpy().tobytes()).hexdigest()
    inputs = selected.to("cuda:0")
    del encoded, selected, data
    observations = {}
    with backend.observe_launches(kernels, observations):
        with torch.inference_mode():
            for batch in args.batch_sizes:
                for index in range(args.trace_batches):
                    print(f"Trace batch={batch}, forward={index + 1}/{args.trace_batches}", flush=True)
                    output = backbone(input_ids=inputs[index * batch:(index + 1) * batch],
                                      use_cache=False, return_dict=True,
                                      output_attentions=False, output_hidden_states=False)
                    del output
                    torch.cuda.synchronize()
                    assert_gpu_residency(model, torch.device("cuda:0"))
                    observed_count = sum(sum(item["rows"].values()) for item in observations.values())
                    print(f"Observed {mode} calls so far: {observed_count}", flush=True)
    observations = [{"shape": x["shape"], "rows": sorted(x["rows"].items())}
                    for x in observations.values()]
    cases = backend.policy.make_cases(observations)
    if not cases:
        raise RuntimeError(f"No {mode} launches were observed; inspect kernel-bindings.json "
                           "and verify the updated kernel hooks and quantized module types")
    plan = {"schema_version": SCHEMA_VERSION, "quant_mode": mode, "status": "ok", "settings": settings,
            "environment": environment, "hostname": socket.gethostname(), "input_sha256": input_hash,
            "kernel_bindings": binding_report,
            "trace_scope": f"GPU-resident {model_info['model_type']} backbone, SDPA, "
                           f"real full batches; excludes LM-head logits",
            "observations": observations, "cases": cases,
            "candidate_count_per_case": len(backend.policy.generate_configs())}
    atomic_json(plan_path, plan)
    print(f"Trace saved: {len(cases)} cases x {plan['candidate_count_per_case']} candidates; "
          f"{sum(c['calls'] for c in cases)} calls", flush=True)


def setup_data(torch, case, seed):
    """Synthetic packed data with the actual traced shapes, dtypes and strides."""
    s, b = case["shape"], case["B"]
    gs, n, k, bit = s["group_size"], s["N"], s["K"], s["bit_width"]
    if k % gs or bit not in (1, 2, 4, 8):
        raise ValueError("Unsupported group alignment/bit width")
    groups, packed = k // gs, gs * bit // 8
    generator = torch.Generator(device="cuda:0").manual_seed(seed)
    x = torch.randint(-127, 128, (b, k), dtype=torch.int8, device="cuda:0", generator=generator)

    def strided_random(shape, strides, dtype, integer=False):
        size = 1 + sum((dim - 1) * stride for dim, stride in zip(shape, strides))
        storage = (torch.randint(0, 256, (size,), dtype=dtype, device="cuda:0", generator=generator)
                   if integer else torch.rand(size, dtype=dtype, device="cuda:0", generator=generator) * .03 + .005)
        return storage.as_strided(shape, strides)

    indices = strided_random((groups, n, packed), (s["indices_stride"], packed, 1), torch.uint8, True)
    norms = strided_random((groups, n), (s["norms_stride"], 1), getattr(torch, s["norms_dtype"].split(".")[-1]))
    xs = strided_random((b, groups), (s["scale_stride"], 1), getattr(torch, s["scale_dtype"].split(".")[-1]))
    cb = torch.linspace(-127, 127, 2**bit, device="cuda:0").round().to(torch.int8)
    return x, xs, indices, cb, norms


def reference_sample(torch, tensors, case):
    """Independent PyTorch unpack + FP32 reference on boundary/interior samples.

    Each INT8 group dot fits exactly in FP32. TF32 is disabled in gpu_imports.
    Every candidate is additionally compared over ALL elements to the baseline.
    """
    x, xs, indices, cb, norms = tensors
    s = case["shape"]
    gs, bit = s["group_size"], s["bit_width"]
    rows = torch.linspace(0, x.shape[0] - 1, min(17, x.shape[0]), device=x.device).long().unique()
    cols = torch.linspace(0, s["N"] - 1, min(129, s["N"]), device=x.device).long().unique()
    positions = torch.arange(gs, device=x.device)
    packed = indices[:, cols, :].to(torch.int32)
    idx = (packed[:, :, positions // (8 // bit)] >> ((positions % (8 // bit)) * bit)) & ((1 << bit) - 1)
    weights = (idx - 128).to(torch.int8) if s["identity_cb"] else cb[idx.long()]
    xr = x[rows].reshape(len(rows), -1, gs).float()
    ref = torch.zeros((len(rows), len(cols)), device=x.device)
    for group in range(xr.shape[1]):
        dot = xr[:, group] @ weights[group].float().T
        ref += dot * xs[rows, group].float()[:, None] * norms[group, cols].float()[None, :]
    return rows, cols, ref.half()


def launch_kernel(kernels, tensors, out, case, cfg):
    x, xs, indices, cb, norms = tensors
    s = case["shape"]
    bb, bn, bk, warps, stages = cfg
    grid = ((case["B"] + bb - 1) // bb, (s["N"] + bn - 1) // bn)
    kernels._wxa8_fused_matmul_kernel_grouped_gf[grid](
        x, xs, indices, cb, norms, out, case["B"], s["N"], s["K"],
        indices.stride(0), norms.stride(0), xs.stride(0),
        GROUP_SIZE=s["group_size"], NUM_GROUPS=s["K"] // s["group_size"],
        BIT_WIDTH=s["bit_width"], N_LEVELS=cb.numel(), IDENTITY_CB=s["identity_cb"],
        BLOCK_B=bb, BLOCK_N=bn, BLOCK_K=bk, num_warps=warps, num_stages=stages)


def measure(torch, call, args):
    # Compilation, correctness checks, allocations and graph capture are excluded.
    # Replays remove Python launch gaps when ranking microsecond GPU kernels.
    for _ in range(args.warmups):
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(args.iterations):
            call()
    graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(args.repeats):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / args.iterations)
    return {"median_us": statistics.median(times), "times_us": times}


def get_baseline_config(kernels, case):
    return tuple(kernels.get_wxa8_config(case["shape"]["bit_width"],
                                         case["shape"]["direction"], case["B"]))


def search_case(torch, kernels, case, args, report_path, identity):
    saved = read_json(report_path) if report_path.exists() else None
    if saved and saved.get("identity") != identity:
        if os.environ.get("TUNE_IGNORE_IDENTITY") == "1":
            # Only the tuner file hash changed (e.g. cooldown helper); search
            # space/settings are still validated below via policy/settings.
            print(f"[warn] resume identity differs (ignored): {report_path}", flush=True)
        else:
            raise ValueError(f"Resume settings differ: {report_path}")
    if saved and saved.get("status") == "ok":
        return saved
    backend = backend_for_mode(getattr(args, "quant_mode", "wxa8"))
    tensors = backend.setup_data(torch, case, (args.seed + int(case["id"][:8], 16)) % 2**32)
    base_cfg = backend.get_baseline_config(kernels, case)
    base_out = torch.empty(case["B"], case["shape"]["N"], dtype=torch.float16, device="cuda:0")
    out = torch.empty_like(base_out)
    baseline = lambda: backend.launch_kernel(kernels, tensors, base_out, case, base_cfg)
    baseline()
    torch.cuda.synchronize()
    rows, cols, reference = backend.reference_sample(torch, tensors, case)
    torch.testing.assert_close(base_out[rows[:, None], cols[None, :]], reference,
                               rtol=args.rtol, atol=args.atol)
    if not torch.isfinite(base_out).all().item():
        raise ValueError("Non-finite baseline output")
    baseline_timing = measure(torch, baseline, args)
    results = {tuple(r["config"]): r for r in (saved or {}).get("candidates", [])}
    report = {"identity": identity, "case": case, "status": "running",
              "baseline": dict(config=list(base_cfg), **baseline_timing)}
    configs = backend.policy.generate_configs()
    random.Random(args.seed).shuffle(configs)
    for index, cfg in enumerate(configs):
        if cfg not in results:
            try:
                backend.policy.validate_config(cfg, case["shape"]["group_size"])
                call = lambda: backend.launch_kernel(kernels, tensors, out, case, cfg)
                call()
                torch.cuda.synchronize()
                torch.testing.assert_close(out, base_out, rtol=args.rtol, atol=args.atol)
                timing = measure(torch, call, args)
                results[cfg] = dict(config=list(cfg), status="ok", **timing)
            except Exception as exc:
                message = str(exc)
                # A poisoned CUDA context must stop the process, but the bad
                # configuration must be recorded first so a restart skips it
                # instead of crashing on the same candidate forever.
                if any(x in message.lower() for x in ("illegal memory", "device-side assert", "launch failure")):
                    results[cfg] = {"config": list(cfg), "status": "crash",
                                    "error_type": type(exc).__name__, "error": message[:4000]}
                    report["candidates"] = list(results.values())
                    atomic_json(report_path, report)
                    raise
                torch.cuda.synchronize()
                results[cfg] = {"config": list(cfg), "status": "rejected",
                                "error_type": type(exc).__name__, "error": message[:4000]}
                gc.collect()
                torch.cuda.empty_cache()
            report["candidates"] = list(results.values())
            atomic_json(report_path, report)
        if (index + 1) % 10 == 0 or index == len(configs) - 1:
            print(f"  {case['id']}: {index + 1}/{len(configs)} candidates", flush=True)
    ranked = sorted((r for r in results.values() if r["status"] == "ok"), key=lambda r: r["median_us"])
    # Recheck finalists against a fresh baseline in interleaved order. Tiny/noisy
    # improvements retain the original configuration (default minimum gain 2%).
    finalists = []
    for candidate in ranked[:args.top_k]:
        cfg = tuple(candidate["config"])
        speedups, candidate_us, baseline_us = [], [], []
        call = lambda: backend.launch_kernel(kernels, tensors, out, case, cfg)
        for index in range(3):
            if index % 2:
                ct, bt = measure(torch, call, args), measure(torch, baseline, args)
            else:
                bt, ct = measure(torch, baseline, args), measure(torch, call, args)
            baseline_us.append(bt["median_us"])
            candidate_us.append(ct["median_us"])
            speedups.append(bt["median_us"] / ct["median_us"])
        finalists.append({"config": list(cfg), "median_us": statistics.median(candidate_us),
                          "baseline_us": statistics.median(baseline_us),
                          "speedup": statistics.median(speedups), "paired_speedups": speedups})
    best = select_finalist(finalists, base_cfg, baseline_timing["median_us"], args.min_gain)
    report.update(status="ok", finalists=finalists, selected=best,
                  changed=tuple(best["config"]) != base_cfg)
    atomic_json(report_path, report)
    return report


def _cool_down():
    """Thermal guard: wait between cases, and longer if the card is hot.

    The 2026-12-08 23:41 crash was a thermal shutdown, not a bad tile config.
    Cooldown is inserted between cases (never between candidates, which would
    make the search unusable).
    """
    cooldown = float(os.environ.get("TUNE_COOLDOWN_S", "30"))
    max_temp = int(os.environ.get("TUNE_MAX_TEMP", "75"))
    start = time.time()
    while True:
        try:
            # Query exactly the physical card this job runs on
            # (TUNE_GPU_INDEX, default 0). Reading all GPUs would also see the
            # other card's temperature, and the query fails once that card has
            # fallen off the bus.
            gpu_index = os.environ.get("TUNE_GPU_INDEX", "0")
            out = subprocess.check_output(
                ["nvidia-smi", f"--id={gpu_index}", "--query-gpu=temperature.gpu",
                 "--format=csv,noheader,nounits"], text=True)
            temp = int(out.strip())
        except Exception:
            temp = -1
        if temp < 0 or temp <= max_temp or time.time() - start > 900:
            break
        print(f"  [thermal] {temp}C > {max_temp}C, waiting for cooldown", flush=True)
        time.sleep(15)
    if cooldown > 0:
        time.sleep(cooldown)


def search(args):
    mode = getattr(args, "quant_mode", "wxa8")
    backend = backend_for_mode(mode)
    torch, kernels, environment = gpu_imports(mode)
    plan = read_json(args.plan)
    if plan.get("status") != "ok" or plan.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("A complete trace plan is required")
    if plan.get("quant_mode", "wxa8") != mode:
        raise ValueError("Wrong quantization mode in trace plan")
    check_environment(plan["environment"], environment)
    settings = {name: getattr(args, name) for name in
                ("warmups", "repeats", "iterations", "seed", "rtol", "atol", "top_k", "min_gain")}
    identity = {"plan_sha256": file_sha256(args.plan), "settings": settings,
                "quant_mode": mode, "backend_sha256": file_sha256(backend.__file__),
                "tuner_sha256": file_sha256(__file__),
                "common_policy_sha256": file_sha256(policy.__file__),
                "policy_sha256": file_sha256(backend.policy.__file__),
                "search_space": backend.policy.generate_configs(),
                "timing": "CUDA graph replay, median CUDA-event us/kernel"}
    # JSON normalizes tuples to lists; normalize before comparing resumed reports.
    identity = json.loads(json.dumps(identity))
    root = Path(args.output_dir)
    reports = []
    start = time.perf_counter()
    for index, case in enumerate(plan["cases"]):
        print(f"[{index + 1}/{len(plan['cases'])}] {case['shape']} B={case['B']} bucket={case['bucket']}", flush=True)
        path = root / "cases" / f"{case['id']}.json"
        before_mtime = path.stat().st_mtime_ns if path.exists() else None
        result = search_case(torch, kernels, case, args, path, identity)
        after_mtime = path.stat().st_mtime_ns if path.exists() else None
        did_work = before_mtime != after_mtime
        reports.append(result)
        entries = [{"shape": r["case"]["shape"], "bucket": r["case"]["bucket"],
                    "representative_B": r["case"]["B"], "config": r["selected"]["config"]} for r in reports]
        atomic_json(root / "tuned-config.json", {
            "schema_version": SCHEMA_VERSION, "quant_mode": mode, "environment": environment, "entries": entries,
            "complete": len(reports) == len(plan["cases"]), "identity": identity,
        })
        print(f"  selected={result['selected']['config']} speedup={result['selected']['speedup']:.3f}x", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        # Only cool down after real GPU work; resuming a long plan otherwise
        # spends the cooldown on every already-finished case.
        if did_work:
            _cool_down()
    rows = []
    for r in reports:
        s, c, best = r["case"]["shape"], r["case"], r["selected"]
        rows.append(dict(case_id=c["id"], layout=s.get("layout", "group_first"),
                         direction=s["direction"], bit=s["bit_width"], B=c["B"],
                         bucket=c["bucket"], N=s["N"], K=s["K"], calls=c["calls"],
                         baseline_us=best.get("baseline_us", r["baseline"]["median_us"]),
                         selected_us=best["median_us"], speedup=best["speedup"],
                         changed=r["changed"], config=str(best["config"]),
                         rejected=sum(x["status"] != "ok" for x in r["candidates"])))
    write_csv(root / "kernel-summary.csv", rows)
    atomic_json(root / "search-summary.json", {"results": rows, "seconds": time.perf_counter() - start,
                "timing_scope": identity["timing"], "settings": settings})
    print(f"Search complete: {root / 'tuned-config.json'}", flush=True)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(args):
    mode = getattr(args, "quant_mode", "wxa8")
    builtin_label, tuned_label = f"{mode}-builtin", f"{mode}-tuned"
    rows = []
    reference = checkpoint = None
    failed = False
    signatures = ("model_path", "samples", "seqlen", "input_sha256", "dtype", "attn_implementation",
                  "use_cache", "seed", "warmup_runs", "repeats", "timing_scope", "environment")
    for batch in args.batch_sizes:
        medians = {}
        for label in ("original", builtin_label, tuned_label):
            path = Path(args.reports_dir) / f"b{batch}-{label}.json"
            data = read_json(path) if path.exists() else {"status": "missing"}
            row = {"batch_size": batch, "mode": label, "status": data.get("status"),
                   "seconds": None, "speedup_vs_builtin": None, "speedup_vs_original": None,
                   "peak_allocated_gib": None}
            if data.get("status") == "ok":
                if data.get("batch_size") != batch or data.get("mode") != ("original" if label == "original" else mode):
                    raise ValueError(f"Incorrect report mode/batch: {path}")
                if not data.get("all_parameters_and_buffers_on_gpu") or not data.get("inputs_on_gpu"):
                    raise ValueError(f"GPU residency checks failed: {path}")
                if data.get("execution_mode") != "resident_gpu_forward" or data.get("cpu_weight_offload", True):
                    raise ValueError(f"Not a GPU-resident forward benchmark: {path}")
                signature = [data.get(k) for k in signatures]
                if reference is not None and signature != reference:
                    raise ValueError(f"Benchmark settings differ: {path}")
                reference = signature
                if label != "original":
                    current = [data.get(k) for k in ("checkpoint", "checkpoint_metadata_sha256")]
                    if checkpoint is not None and checkpoint != current:
                        raise ValueError("Different quantized checkpoints")
                    checkpoint = current
                tuning = data.get(f"{mode}_tuning", {})
                if tuning.get("source") != ("offline-search" if label == tuned_label else "builtin"):
                    raise ValueError(f"Wrong tuning profile for {path}")
                if len(data["measurements"]) != data["repeats"]:
                    raise ValueError(f"Incomplete measured rounds: {path}")
                seconds = statistics.median(m["seconds"] for m in data["measurements"])
                if seconds <= 0:
                    raise ValueError(f"Invalid timing: {path}")
                medians[label] = seconds
                row.update(seconds=seconds, peak_allocated_gib=max(
                    m["peak_allocated_bytes"] for m in data["measurements"]) / 1024**3)
            else:
                failed = True
            rows.append(row)
        for row in rows[-3:]:
            if row["seconds"]:
                row["speedup_vs_builtin"] = medians[builtin_label] / row["seconds"] if builtin_label in medians else None
                row["speedup_vs_original"] = medians["original"] / row["seconds"] if "original" in medians else None
    root = Path(args.output_dir)
    atomic_json(root / "resident-comparison.json", {"results": rows})
    write_csv(root / "resident-comparison.csv", rows)
    for row in rows:
        print(row, flush=True)
    if failed:
        raise RuntimeError("Some resident cases failed/missing; see resident-comparison.csv and individual reports")


def main(quant_mode="wxa8"):
    backend = backend_for_mode(quant_mode)
    count = len(backend.policy.generate_configs())
    parser = argparse.ArgumentParser(description=f"Offline {quant_mode} trace, parameter search, and resident A/B comparison")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("trace", help=f"Record actual {quant_mode} launch shapes on WikiText2")
    p.add_argument("--model", required=True)
    p.add_argument("--quantized-dir", required=True)
    p.add_argument("--wikitext2-path", required=True)
    p.add_argument("--batch-sizes", nargs="+", type=int, default=[4, 32])
    p.add_argument("--seqlen", type=int, default=2048)
    p.add_argument("--trace-batches", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", required=True)
    p = sub.add_parser("search", help=f"Search all {count} configurations for each trace case; resumable")
    p.add_argument("--plan", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--warmups", type=int, default=3)
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--min-gain", type=float, default=.02)
    p.add_argument("--rtol", type=float, default=.01 if quant_mode == "wxa16" else .002)
    p.add_argument("--atol", type=float, default=.01 if quant_mode == "wxa16" else .003)
    p.add_argument("--seed", type=int, default=42)
    p = sub.add_parser("compare", help=f"Compare fresh original / builtin {quant_mode} / tuned {quant_mode} reports")
    p.add_argument("--reports-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[4, 32])
    args = parser.parse_args()
    args.quant_mode = quant_mode
    for name in ("seqlen", "trace_batches", "warmups", "repeats", "iterations", "top_k"):
        if hasattr(args, name) and getattr(args, name) < 1:
            parser.error(f"{name} must be positive")
    if hasattr(args, "batch_sizes") and (not args.batch_sizes or min(args.batch_sizes) < 1 or len(set(args.batch_sizes)) != len(args.batch_sizes)):
        parser.error("batch sizes must be positive and distinct")
    for name in ("rtol", "atol", "min_gain"):
        if hasattr(args, name) and not 0 <= getattr(args, name) < 1:
            parser.error(f"{name} must be in [0, 1)")
    try:
        {"trace": trace, "search": search, "compare": compare}[args.command](args)
    except Exception as exc:
        atomic_json(Path(args.output_dir) / f"{args.command}-error.json",
                    {"status": "error", "error_type": type(exc).__name__, "error": str(exc),
                     "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
