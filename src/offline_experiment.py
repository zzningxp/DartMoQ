"""Offline input checks and aggregation for the Slurm quantization benchmark.

The input checks use only the Python standard library, so an incompatible
checkpoint is rejected before importing CUDA libraries or loading weights.
"""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path


SUPPORTED_MOE_TYPES = {"olmoe", "deepseek", "deepseek_v2", "deepseek_v3", "qwen3_moe"}
MODES = ("original", "wxa16", "wxa8")


def resolve_wikitext2_files(directory):
    root = Path(directory).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"WikiText2 directory does not exist: {root}")
    files = {}
    for split in ("train", "test"):
        paths = sorted(root.glob(f"{split}-*.parquet"))
        if not paths and (root / f"{split}.parquet").is_file():
            paths = [root / f"{split}.parquet"]
        if not paths:
            raise ValueError(f"Missing local {split} parquet files in {root}")
        files[split] = [str(p) for p in paths]
    return files


def check_model_directory(directory):
    root = Path(directory).expanduser().resolve()
    config_path = root / "config.json"
    if not config_path.is_file():
        raise ValueError(f"Missing local model config: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    model_type = config.get("model_type", "unknown")
    if model_type not in SUPPORTED_MOE_TYPES:
        nested_type = (config.get("llm_config") or {}).get("model_type", "unknown")
        raise ValueError(
            f"Unsupported DartMoQ model: {root}\n"
            f"model_type={model_type}, llm_config.model_type={nested_type}.\n"
            "InternVL2/InternLM2 is a dense multimodal model; this pipeline requires "
            "a supported MoE checkpoint. Supply the actual OLMoE directory with "
            "MODEL_PATH=/absolute/path/to/OLMoE. A dense-model port is a separate task."
        )
    indexes = list(root.glob("*.index.json"))
    shards = set()
    for index in indexes:
        metadata = json.loads(index.read_text(encoding="utf-8"))
        shards.update(metadata.get("weight_map", {}).values())
    if shards:
        missing = [name for name in sorted(shards) if not (root / name).is_file()]
        if missing:
            raise ValueError(f"Missing checkpoint shards in {root}: {missing}")
    elif not any(root.glob("*.safetensors")) and not any(root.glob("pytorch_model*.bin")):
        raise ValueError(f"No local model weights found in {root}")
    if not (root / "tokenizer_config.json").is_file():
        raise ValueError(f"Missing local tokenizer_config.json in {root}")
    return {"model_path": str(root), "model_type": model_type}


def summarize_reports(directory, repeats, modes=MODES):
    if repeats < 1:
        raise ValueError("repeats must be positive")
    root = Path(directory)
    reports = {}
    reference = None
    quantized_checkpoint = None
    settings = ("model_path", "datasets", "seqlen", "eval_batch_size", "lm_head_batch_size", "seed", "sequential")
    if not modes or any(mode not in MODES for mode in modes):
        raise ValueError("Unknown or empty inference modes")
    for mode in modes:
        reports[mode] = []
        for repeat in range(1, repeats + 1):
            path = root / f"{mode}.run-{repeat}.json"
            report = json.loads(path.read_text(encoding="utf-8"))
            if report["mode"] != mode:
                raise ValueError(f"Wrong mode in {path}: {report['mode']}")
            if not report["sequential"]:
                raise ValueError(f"Expected sequential evaluation in {path}")
            if mode != "original":
                if not report.get("checkpoint"):
                    raise ValueError(f"Missing quantized checkpoint identity in {path}")
                if quantized_checkpoint is None:
                    quantized_checkpoint = report["checkpoint"]
                if report["checkpoint"] != quantized_checkpoint:
                    raise ValueError(f"Different quantized checkpoints in {path}")
            signature = {key: report[key] for key in settings}
            counts = [(r["dataset"], r["tokens"]) for r in report["evaluations"]]
            signature["token_counts"] = counts
            if reference is None:
                reference = signature
            if signature != reference:
                raise ValueError(f"Incomparable input/settings in {path}")
            for row in report["evaluations"]:
                if not math.isfinite(row["seconds"]) or row["seconds"] <= 0:
                    raise ValueError(f"Invalid duration in {path}")
                if not math.isfinite(row["ppl"]):
                    raise ValueError(f"Non-finite PPL in {path}")
            if [r["dataset"] for r in report["evaluations"]] != report["datasets"]:
                raise ValueError(f"Missing or duplicate evaluation results in {path}")
            reports[mode].append(report)
    rows = []
    for dataset in list(reference["datasets"]) + ["TOTAL"]:
        for mode in modes:
            seconds, ppls, tokens = [], [], None
            for report in reports[mode]:
                selected = [r for r in report["evaluations"] if dataset == "TOTAL" or r["dataset"] == dataset]
                seconds.append(sum(r["seconds"] for r in selected))
                tokens = sum(r["tokens"] for r in selected)
                if dataset != "TOTAL":
                    ppls.append(selected[0]["ppl"])
            median_seconds = statistics.median(seconds)
            rows.append({
                "dataset": dataset, "mode": mode, "repeats": repeats,
                "median_seconds": median_seconds, "min_seconds": min(seconds),
                "max_seconds": max(seconds), "ppl": statistics.median(ppls) if ppls else None,
                "tokens": tokens, "eval_tokens_per_second": tokens / median_seconds,
            })
    for row in rows:
        baseline = next((r for r in rows if r["dataset"] == row["dataset"] and r["mode"] == "original"), None)
        row["speedup_vs_original"] = baseline["median_seconds"] / row["median_seconds"] if baseline else None
    return {"settings": reference, "quantized_checkpoint": quantized_checkpoint,
            "timing_scope": "sequential PPL evaluation, including CPU/GPU transfers; not generation", "results": rows}


def summarize_sequential_matrix(directory, batch_sizes, repeats, datasets):
    """Compare B4/B32 under the original sequential PPL harness, including failures."""
    root = Path(directory)
    rows, reference, checkpoint = [], None, None
    for batch in batch_sizes:
        for mode in MODES:
            reports = root / "reports" / f"batch-{batch}"
            failure = reports / f"{mode}.failure.json"
            if failure.is_file():
                problem = json.loads(failure.read_text(encoding="utf-8"))
            elif not all((reports / f"{mode}.run-{i}.json").is_file() for i in range(1, repeats + 1)):
                problem = {"status": "missing", "error": "Incomplete measured reports; inspect case logs"}
            else:
                problem = None
            if problem:
                for dataset in list(datasets) + ["TOTAL"]:
                    rows.append({"batch_size": batch, "dataset": dataset, "mode": mode,
                                 "status": problem["status"], "repeats": repeats,
                                 "median_seconds": None, "min_seconds": None, "max_seconds": None,
                                 "ppl": None, "tokens": None, "eval_tokens_per_second": None,
                                 "speedup_vs_original": None, "speedup_vs_batch4": None,
                                 "error": problem.get("error", "Evaluation failed")})
                continue
            result = summarize_reports(reports, repeats, modes=(mode,))
            settings = result["settings"]
            if settings["eval_batch_size"] != batch or settings["datasets"] != list(datasets):
                raise ValueError(f"Wrong batch/datasets in {reports}")
            comparable = {k: v for k, v in settings.items() if k != "eval_batch_size"}
            if reference is None:
                reference = comparable
            if comparable != reference:
                raise ValueError(f"Different model/data/LM-head batch settings in {reports}")
            if result["quantized_checkpoint"]:
                if checkpoint is None:
                    checkpoint = result["quantized_checkpoint"]
                if checkpoint != result["quantized_checkpoint"]:
                    raise ValueError("Different quantized checkpoints in sequential matrix")
            for row in result["results"]:
                row.update(batch_size=batch, status="ok", speedup_vs_batch4=None, error="")
                rows.append(row)
    for row in rows:
        original = next((r for r in rows if r["batch_size"] == row["batch_size"]
                         and r["dataset"] == row["dataset"] and r["mode"] == "original"
                         and r["status"] == "ok"), None)
        batch4 = next((r for r in rows if r["batch_size"] == 4 and r["dataset"] == row["dataset"]
                       and r["mode"] == row["mode"] and r["status"] == "ok"), None)
        if row["status"] == "ok":
            row["speedup_vs_original"] = original["median_seconds"] / row["median_seconds"] if original else None
            row["speedup_vs_batch4"] = batch4["median_seconds"] / row["median_seconds"] if batch4 else None
    return {"execution_mode": "sequential_ppl", "settings": reference,
            "quantized_checkpoint": checkpoint, "batch_sizes": list(batch_sizes),
            "timing_scope": "Same sequential PPL harness as README; includes transfers and PPL loss",
            "readme_total_requires_wikitext2_and_c4": True, "results": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="Validate local model and parquet inputs")
    check.add_argument("--model", required=True)
    check.add_argument("--wikitext2-path", required=True)
    summary = commands.add_parser("summarize", help="Aggregate measured runs, excluding warmup reports")
    summary.add_argument("--reports-dir", required=True)
    summary.add_argument("--repeats", type=int, required=True)
    summary.add_argument("--output-dir", required=True)
    matrix = commands.add_parser("summarize-sequential", help="Compare sequential PPL at several batch sizes")
    matrix.add_argument("--run-dir", required=True)
    matrix.add_argument("--batch-sizes", nargs='+', type=int, default=[4, 32])
    matrix.add_argument("--datasets", nargs='+', choices=['wikitext2', 'c4'], default=['wikitext2'])
    matrix.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    try:
        if args.command == "check":
            result = check_model_directory(args.model)
            result["wikitext2_files"] = resolve_wikitext2_files(args.wikitext2_path)
            print(json.dumps(result, indent=2))
        else:
            if args.command == "summarize-sequential":
                report = summarize_sequential_matrix(args.run_dir, args.batch_sizes, args.repeats, args.datasets)
                out = Path(args.run_dir)
            else:
                report = summarize_reports(args.reports_dir, args.repeats)
                out = Path(args.output_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            with (out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(report["results"][0]))
                writer.writeheader()
                writer.writerows(report["results"])
            for row in report["results"]:
                print(f"B={row.get('batch_size', report['settings'].get('eval_batch_size') if report['settings'] else '?')} "
                      f"{row['dataset']:12s} {row['mode']:8s} {row.get('status', 'ok')} "
                      f"seconds={row['median_seconds']} speedup={row['speedup_vs_original']} ppl={row['ppl']}")
            print(f"Results: {out / 'summary.csv'}")
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, f"ERROR: {error}\n")


if __name__ == "__main__":
    main()
