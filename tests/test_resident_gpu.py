import ast
import contextlib
import json
import math
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import Mock

from benchmark_resident_gpu import (
    TIMING_SCOPE, assert_gpu_residency, configure_resident_modules,
    forward_round, summarize_resident, validate_shape_settings,
)


class FakeTensor:
    def __init__(self, device="cuda:0", shape=(128, 2048)):
        self.device, self.shape = device, shape
        self.cpu = Mock(side_effect=lambda: FakeTensor("cpu", self.shape))

    def numel(self):
        return math.prod(self.shape)

    def element_size(self):
        return 2

    def __getitem__(self, item):
        return FakeTensor(self.device, (item.stop - item.start, self.shape[1]))

    def __truediv__(self, value):
        return FakeTensor(self.device, self.shape)

    def to(self, device):
        return FakeTensor(device, self.shape)

    def contiguous(self):
        return self

    def half(self):
        return self


def extract_method(filename, class_name, method_name, namespace):
    source = Path(__file__).resolve().parents[1] / filename
    tree = ast.parse(source.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method_name)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    return namespace[method_name]


class ResidentGpuTests(unittest.TestCase):
    def test_partial_batch_is_rejected_instead_of_microbatching(self):
        validate_shape_settings([4, 32], 128, 2048, 1, 3)
        with self.assertRaisesRegex(ValueError, "no partial/micro-batches"):
            validate_shape_settings([4, 32], 140, 2048, 1, 3)

    def test_cpu_packed_weight_buffer_is_rejected(self):
        model = types.SimpleNamespace(
            named_parameters=lambda: [("embedding", FakeTensor())],
            named_buffers=lambda: [("packed_indices", FakeTensor("cpu"))],
        )
        with self.assertRaisesRegex(RuntimeError, "buffer packed_indices: cpu"):
            assert_gpu_residency(model, "cuda:0")

    def test_resident_model_passes_parameter_and_buffer_check(self):
        model = types.SimpleNamespace(
            named_parameters=lambda: [("embedding", FakeTensor())],
            named_buffers=lambda: [("packed_indices", FakeTensor())],
            hf_device_map={"": "cuda:0"},
        )
        self.assertTrue(assert_gpu_residency(model, "cuda:0")["all_parameters_and_buffers_on_gpu"])

    def test_forward_uses_actual_batch_4_to_256_with_full_model(self):
        event = types.SimpleNamespace(record=Mock(), synchronize=Mock(), elapsed_time=lambda end: 1000)
        cuda = types.SimpleNamespace(synchronize=Mock(), reset_peak_memory_stats=Mock(),
                                     Event=lambda **kwargs: event, max_memory_allocated=lambda d: 100,
                                     max_memory_reserved=lambda d: 200)
        torch = types.SimpleNamespace(cuda=cuda, inference_mode=contextlib.nullcontext)
        for batch_size, calls in ((4, 64), (32, 8), (64, 4), (128, 2), (256, 1)):
            model = Mock(return_value=types.SimpleNamespace(logits="full logits"))
            forward_round(torch, model, FakeTensor(shape=(256, 2048)), batch_size, "cuda:0")
            self.assertEqual(model.call_count, calls)
            for call in model.call_args_list:
                self.assertEqual(call.kwargs["input_ids"].shape, (batch_size, 2048))
                self.assertFalse(call.kwargs["use_cache"])

    def test_configuration_disables_original_weight_offload_and_debug_profiling(self):
        module = types.SimpleNamespace(enable_timing=True, set_cuda_profile=Mock())
        configure_resident_modules(types.SimpleNamespace(modules=lambda: [module]))
        self.assertFalse(module.offload_original_weights)
        self.assertFalse(module.enable_timing)
        module.set_cuda_profile.assert_called_once_with(False)

    def test_moe_group_first_keeps_original_buffers_on_gpu_when_requested(self):
        method = extract_method("src/quantization/wxa16/bit_partitioned_moe.py", "WxA16Weights",
                                "_build_group_first", {"math": math,
                                "convert_to_group_first": lambda *a: (FakeTensor(), FakeTensor())})
        for offload, expected_device in ((False, "cuda:0"), (True, "cpu")):
            gu_i, gu_n, dn_i, dn_n = [FakeTensor() for _ in range(4)]
            module = types.SimpleNamespace(
                gate_up_indices_packed=gu_i, gate_up_norms=gu_n,
                down_indices_packed=dn_i, down_norms=dn_n,
                gate_up_packed={"indices_packed": gu_i, "norms": gu_n, "group_size": 128, "bit_width": 2},
                down_packed={"indices_packed": dn_i, "norms": dn_n, "group_size": 128, "bit_width": 2})
            method(module, offload_original_to_cpu=offload)
            self.assertEqual(module.gate_up_indices_packed.device, expected_device)
            self.assertEqual(module.down_norms.device, expected_device)
            self.assertEqual(module.gate_up_packed["indices_packed_gf"].device, "cuda:0")

    def test_a8_attention_keeps_original_buffers_on_gpu_when_requested(self):
        # 本仓库的 _ensure_gf 在学生版基础上多了 _cb_step 缓存（码本步长，
        # 加载期常量），故命名空间需补 uniform_codebook_step 与 codebook。
        method = extract_method("src/quantization/wxa8/linear.py", "WxA8Linear", "_ensure_gf",
                                {"math": math, "convert_to_group_first": lambda *a: (FakeTensor(), FakeTensor()),
                                 "uniform_codebook_step": lambda *a: 1.0})
        for offload, expected_device in ((False, "cuda:0"), (True, "cpu")):
            module = types.SimpleNamespace(in_features=2048, group_size=128, bit_width=8,
                                           packed_indices=FakeTensor(), norms=FakeTensor(),
                                           codebook=FakeTensor(),
                                           offload_original_weights=offload)
            method(module, "cuda:0")
            self.assertEqual(module.packed_indices.device, expected_device)
            self.assertEqual(module._indices_gf.device, "cuda:0")


class ResidentSummaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for batch in (4, 32):
            for mode, seconds in (("original", 100), ("wxa16", 50), ("wxa8", 40)):
                measured = [{"seconds": t, "cuda_event_seconds": t - 1, "peak_allocated_bytes": 1024**3}
                            for t in (seconds, seconds + 1, seconds - 1)]
                report = {
                    "status": "ok", "execution_mode": "resident_gpu_forward", "cpu_weight_offload": False,
                    "model_path": "/models/olmoe", "mode": mode, "batch_size": batch, "samples": 128,
                    "seqlen": 2048, "seed": 42, "warmup_runs": 1, "repeats": 3,
                    "dtype": "bfloat16", "attn_implementation": "sdpa", "use_cache": False,
                    "timing_scope": TIMING_SCOPE, "input_sha256": "same-inputs",
                    "all_parameters_and_buffers_on_gpu": True, "inputs_on_gpu": True,
                    "checkpoint": None if mode == "original" else "/checkpoint/2bpw",
                    "checkpoint_metadata_sha256": "same-checkpoint",
                    "environment": {key: "same" for key in (
                        "hostname", "python_executable", "torch_version", "torch_cuda_version",
                        "transformers_version", "triton_version", "gpu_name")},
                    "measurements": measured,
                    "warmups": [{"seconds": 99999, "peak_allocated_bytes": 2 * 1024**3}],
                }
                self.write(batch, mode, report)

    def write(self, batch, mode, report):
        (self.root / f"resident-b{batch}-{mode}.json").write_text(json.dumps(report))

    def read(self, batch, mode):
        return json.loads((self.root / f"resident-b{batch}-{mode}.json").read_text())

    def test_warmup_excluded_and_speedup_compares_same_batch_size(self):
        summary = summarize_resident(self.root, [4, 32])
        self.assertEqual(len(summary["results"]), 6)
        row = next(r for r in summary["results"] if r["mode"] == "wxa16" and r["batch_size"] == 32)
        self.assertEqual(row["median_seconds"], 50)
        self.assertEqual(row["speedup_vs_original"], 2)
        self.assertEqual(row["warmup_and_measured_peak_allocated_gib"], 2)

    def test_b32_baseline_oom_does_not_drop_quantized_results(self):
        self.write(32, "original", {"status": "oom", "mode": "original", "batch_size": 32, "error": "CUDA OOM"})
        results = summarize_resident(self.root, [4, 32])["results"]
        quantized = next(r for r in results if r["batch_size"] == 32 and r["mode"] == "wxa8")
        self.assertEqual(quantized["status"], "ok")
        self.assertGreater(quantized["tokens_per_second"], 0)
        self.assertIsNone(quantized["speedup_vs_original"])

    def test_offloaded_result_cannot_be_presented_as_resident(self):
        report = self.read(4, "wxa8")
        report["all_parameters_and_buffers_on_gpu"] = False
        self.write(4, "wxa8", report)
        with self.assertRaisesRegex(ValueError, "CPU offload"):
            summarize_resident(self.root, [4, 32])

    def test_changed_inputs_cannot_be_compared(self):
        report = self.read(32, "wxa8")
        report["input_sha256"] = "different-text"
        self.write(32, "wxa8", report)
        with self.assertRaisesRegex(ValueError, "Different inputs"):
            summarize_resident(self.root, [4, 32])

    def test_sequential_result_cannot_be_compared(self):
        report = self.read(4, "wxa8")
        report["execution_mode"] = "sequential"
        self.write(4, "wxa8", report)
        with self.assertRaisesRegex(ValueError, "Wrong timing mode"):
            summarize_resident(self.root, [4, 32])


if __name__ == "__main__":
    unittest.main()
