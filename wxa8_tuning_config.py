"""Dependency-free keys and validation for offline WxA8 tuning profiles."""

import hashlib
import itertools
import json
import os
from pathlib import Path

SCHEMA_VERSION = 1
CONFIG_NAMES = ("BLOCK_B", "BLOCK_N", "BLOCK_K", "num_warps", "num_stages")
SEARCH_VALUES = ((64, 128, 256), (32, 64, 128), (32, 64, 128), (4, 8), (2, 3, 4))
SHAPE_FIELDS = ("direction", "bit_width", "N", "K", "group_size", "indices_stride",
                "norms_stride", "scale_stride", "scale_dtype", "norms_dtype", "identity_cb")
ENV_FIELDS = ("gpu_name", "capability", "torch_version", "cuda_version", "triton_version",
              "kernel_sha256")


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def row_bucket(rows):
    if rows < 1:
        raise ValueError("Token rows must be positive")
    return max(128, 1 << (int(rows) - 1).bit_length())


def shape_key(shape):
    return json.dumps([shape[k] for k in SHAPE_FIELDS], separators=(",", ":"))


def case_id(shape, bucket, key_function=shape_key):
    return hashlib.sha256(f"{key_function(shape)}:{bucket}".encode()).hexdigest()[:20]


def generate_configs():
    return list(itertools.product(*SEARCH_VALUES))


def validate_config(config, group_size):
    if len(config) != 5 or any(type(x) is not int or x < 1 for x in config):
        raise ValueError("A configuration must contain five positive integers")
    bb, bn, bk, warps, stages = config
    if any(x & (x - 1) for x in (bb, bn, bk, warps)):
        raise ValueError("Tile sizes and warps must be powers of two")
    if bb < 16 or bn < 16 or bk < 32 or bk > group_size or warps not in (4, 8):
        raise ValueError("Invalid INT8 tile/warp configuration")
    if stages not in (2, 3, 4):
        raise ValueError("num_stages must be 2, 3, or 4")
    return tuple(config)


def make_cases(observations, key_function=shape_key):
    """Pick an observed (weighted median) B in each power-of-two bucket."""
    cases = []
    for item in observations:
        by_bucket = {}
        for rows, count in item["rows"]:
            by_bucket.setdefault(row_bucket(rows), []).append((rows, count))
        for bucket, histogram in sorted(by_bucket.items()):
            histogram.sort()
            total = sum(count for _, count in histogram)
            cumulative = 0
            for rows, count in histogram:
                cumulative += count
                if cumulative * 2 >= total:
                    break
            cases.append({"id": case_id(item["shape"], bucket, key_function), "shape": item["shape"],
                          "bucket": bucket, "B": rows, "calls": total,
                          "observed_min_B": histogram[0][0], "observed_max_B": histogram[-1][0]})
    return sorted(cases, key=lambda c: (-c["calls"], c["id"]))


def check_environment(saved, current):
    fields = ENV_FIELDS
    if os.environ.get("DARTMOQ_TUNING_ALLOW_KERNEL_DIFF") == "1":
        # Opt-in for cross-tree experiments: the eager launch path is the same
        # code, only the file hash differs (e.g. a tree that additionally
        # carries unrelated graph/static-dispatch kernels). GPU and software
        # stack must still match exactly.
        fields = tuple(k for k in ENV_FIELDS if k != "kernel_sha256")
    mismatches = [f"{k}: saved={saved.get(k)!r}, current={current.get(k)!r}"
                  for k in fields if saved.get(k) != current.get(k)]
    if mismatches:
        raise ValueError("Tuning environment mismatch; rerun tuning. " + "; ".join(mismatches))


class TuningProfile:
    def __init__(self, data, environment, *, quant_mode="wxa8", key_function=shape_key,
                 config_validator=validate_config):
        if data.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported tuning profile schema")
        if data.get("quant_mode", "wxa8") != quant_mode:
            raise ValueError(f"Wrong quantization mode for {quant_mode} tuning profile")
        check_environment(data["environment"], environment)
        self.key_function = key_function
        self.entries = {}
        for entry in data["entries"]:
            shape, bucket = entry["shape"], entry["bucket"]
            if bucket != row_bucket(bucket):
                raise ValueError("Invalid row bucket")
            key = (key_function(shape), bucket)
            if key in self.entries:
                raise ValueError("Duplicate tuning entry")
            self.entries[key] = config_validator(entry["config"], shape["group_size"])

    def lookup(self, shape, rows):
        # An unobserved shape/bucket always retains the upstream configuration.
        return self.entries.get((self.key_function(shape), row_bucket(rows)))


def tuning_identity(path):
    if not path:
        return {"source": "builtin"}
    path = Path(path).resolve()
    return {"source": "offline-search", "path": str(path), "sha256": file_sha256(path)}


def select_finalist(finalists, baseline_config, baseline_us, min_gain):
    eligible = [r for r in finalists if r["speedup"] >= 1 + min_gain
                and min(r["paired_speedups"]) >= 1.0 and tuple(r["config"]) != tuple(baseline_config)]
    if eligible:
        return max(eligible, key=lambda r: r["speedup"])
    return {"config": list(baseline_config), "median_us": baseline_us, "speedup": 1.0}
