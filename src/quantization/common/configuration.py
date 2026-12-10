"""Construct sub-expert configs without mutating the original model config."""
import copy


def subexpert_config(config,neurons):
    if int(neurons)<=0:raise ValueError('A retained sub-expert must have positive width')
    result=copy.deepcopy(config)
    result.intermediate_size=int(neurons)
    if hasattr(result,'moe_intermediate_size'):result.moe_intermediate_size=int(neurons)
    return result
