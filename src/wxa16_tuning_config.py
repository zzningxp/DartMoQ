"""WxA16-specific search space, layout keys, and runtime profile validation."""

import itertools
import json

import wxa8_tuning_config as common
from wxa8_tuning_config import SCHEMA_VERSION, check_environment

SEARCH_VALUES = ((16, 32, 64, 128, 256), (16, 32, 64, 128), (32, 64, 128), (2, 4, 8), (2, 3, 4))
SHAPE_FIELDS = ("layout", "direction", "bit_width", "N", "K", "group_size", "indices_stride",
                "norms_stride", "packed_col_start", "norms_group_start", "activation_dtype",
                "codebook_dtype", "norms_dtype")


def shape_key(shape):
    return json.dumps([shape[k] for k in SHAPE_FIELDS], separators=(",", ":"))


def make_cases(observations):
    return common.make_cases(observations, shape_key)


def generate_configs():
    return list(itertools.product(*SEARCH_VALUES))


def validate_config(config, group_size):
    if len(config) != 5 or any(type(x) is not int or x < 1 for x in config):
        raise ValueError("A configuration must contain five positive integers")
    bb, bn, bk, warps, stages = config
    if any(x & (x - 1) for x in (bb, bn, bk, warps)):
        raise ValueError("Tile sizes and warps must be powers of two")
    if bb < 16 or bn < 16 or bk < 32 or bk > group_size or warps not in (2, 4, 8):
        raise ValueError("Invalid WxA16 tile/warp configuration")
    if stages not in (2, 3, 4):
        raise ValueError("num_stages must be 2, 3, or 4")
    return tuple(config)


class TuningProfile(common.TuningProfile):
    def __init__(self, data, environment):
        for entry in data.get("entries", []):
            if entry["shape"]["layout"] not in ("group_first", "row_major", "single"):
                raise ValueError("Unsupported WxA16 layout")
        super().__init__(data, environment, quant_mode="wxa16", key_function=shape_key,
                         config_validator=validate_config)
