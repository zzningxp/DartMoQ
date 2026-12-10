import ast
import contextlib
import io
import importlib.util
from pathlib import Path
import tempfile
import types
import sys
import unittest
from unittest.mock import Mock, patch

from tune_wxa8 import compare, read_json, import_kernel_module, validate_runtime_kernel_bindings
import tune_wxa16 as backend
import wxa16_tuning_config as policy
from wxa8_tuning_config import ENV_FIELDS, TuningProfile as A8Profile, atomic_json


def shape(layout="group_first", **updates):
    data = dict(layout=layout, direction="gate_up", bit_width=2, N=32, K=256, group_size=128,
                indices_stride=2048, norms_stride=128, packed_col_start=0, norms_group_start=0,
                activation_dtype="torch.float16", codebook_dtype="torch.float16", norms_dtype="torch.float16")
    data.update(updates)
    return data


def environment():
    return {k: f"test-{k}" for k in ENV_FIELDS}


class WxA16PolicyTests(unittest.TestCase):
    def test_540_candidates_include_small_large_tiles_and_two_warps(self):
        configs = policy.generate_configs()
        self.assertEqual((len(configs), len(set(configs))), (540, 540))
        self.assertIn((16, 16, 32, 2, 2), configs)
        self.assertIn((256, 128, 128, 8, 4), configs)
        for cfg in configs:
            policy.validate_config(cfg, 128)
        for invalid in ([16, 16, 256, 4, 2], [16, 16, 32, 3, 2]):
            with self.assertRaises(ValueError):
                policy.validate_config(invalid, 128)

    def test_modes_layouts_and_offsets_cannot_be_mixed(self):
        data = dict(schema_version=1, quant_mode="wxa16", environment=environment(),
                    entries=[dict(shape=shape(), bucket=1024, config=[64, 32, 128, 2, 3])])
        profile = policy.TuningProfile(data, environment())
        self.assertEqual(profile.lookup(shape(), 800), (64, 32, 128, 2, 3))
        for key, value in (("layout", "row_major"), ("indices_stride", 4096), ("norms_stride", 256),
                           ("packed_col_start", 8), ("norms_group_start", 1), ("activation_dtype", "torch.bfloat16")):
            self.assertIsNone(profile.lookup(shape(**{key: value}), 800))
        with self.assertRaisesRegex(ValueError, "Wrong quantization mode"):
            A8Profile(data, environment())
        data["quant_mode"] = "wxa8"
        with self.assertRaisesRegex(ValueError, "Wrong quantization mode"):
            policy.TuningProfile(data, environment())

    def test_observer_restores_hook_and_separates_all_three_layouts(self):
        previous = Mock()
        kernels = types.SimpleNamespace(_TUNING_OBSERVER=previous)
        observations = {}
        with self.assertRaisesRegex(RuntimeError, "intentional"):
            with backend.observe_launches(kernels, observations):
                for layout in ("group_first", "row_major", "single"):
                    kernels._TUNING_OBSERVER(shape(layout), 800)
                    kernels._TUNING_OBSERVER(shape(layout), 900)
                raise RuntimeError("intentional")
        self.assertIs(kernels._TUNING_OBSERVER, previous)
        cases = policy.make_cases(
            [{"shape": item["shape"], "rows": sorted(item["rows"].items())} for item in observations.values()])
        self.assertEqual(len(cases), 3)
        self.assertEqual(len({c["id"] for c in cases}), 3)
        self.assertTrue(all(c["B"] == 800 and c["calls"] == 2 for c in cases))


class WxA16KernelDispatchTests(unittest.TestCase):
    def test_package_alias_can_hide_actual_module_and_canonical_import_records_runtime_calls(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix="kernel-binding-test-", dir=root) as tmp:
            directory = Path(tmp).resolve()
            self.assertTrue(directory.is_relative_to(root))
            path = directory / "triton_kernels.py"
            path.write_text(
                "_TUNING_OBSERVER = None\n"
                f"SHAPE = {shape()!r}\n"
                "def entry():\n"
                "    if _TUNING_OBSERVER is not None:\n"
                "        _TUNING_OBSERVER(SHAPE, 800)\n", encoding="utf-8")
            package = types.ModuleType("turboquant_utils")
            package.__path__ = [str(directory)]
            spec = importlib.util.spec_from_file_location("turboquant_model.triton_kernels", path)
            legacy = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(legacy)
            package.triton_kernels = legacy
            with patch.dict(sys.modules, {"turboquant_utils": package, "turboquant_model": package,
                                          "turboquant_model.triton_kernels": legacy}):
                sys.modules.pop("turboquant_utils.triton_kernels", None)
                # This is the old import expression, before inference imports
                # the same source under the canonical submodule name.
                from turboquant_utils import triton_kernels as incorrectly_watched
                self.assertIs(incorrectly_watched, legacy)
                canonical = import_kernel_module("wxa16")
                self.assertIsNot(canonical, legacy)
                self.assertEqual(canonical.__file__, legacy.__file__)
                linear = types.ModuleType("quantization.wxa16.linear")
                linear.triton_fused_matmul_grouped = canonical.entry
                moe = types.ModuleType("quantization.wxa16.bit_partitioned_moe")
                for name in ("triton_fused_matmul_grouped_slice_rows", "triton_fused_matmul_grouped_slice_in_features",
                             "triton_fused_matmul_grouped_slice_rows_gf", "triton_fused_matmul_grouped_slice_in_features_gf"):
                    setattr(moe, name, canonical.entry)
                with patch.dict(sys.modules, {linear.__name__: linear, moe.__name__: moe}):
                    old_observations = {}
                    with backend.observe_launches(incorrectly_watched, old_observations):
                        linear.triton_fused_matmul_grouped()
                    self.assertEqual(old_observations, {})
                    with self.assertRaisesRegex(RuntimeError, "observer/import mismatch"):
                        validate_runtime_kernel_bindings(incorrectly_watched, "wxa16")
                    bindings = validate_runtime_kernel_bindings(canonical, "wxa16")
                    self.assertEqual(len(bindings["bindings"]), 5)
                    observations = {}
                    with backend.observe_launches(canonical, observations):
                        linear.triton_fused_matmul_grouped()
                        moe.triton_fused_matmul_grouped_slice_rows_gf()
                    self.assertEqual(sum(sum(v["rows"].values()) for v in observations.values()), 2)

    def test_backend_launches_correct_kernel_with_real_stride_and_offset_arguments(self):
        class Kernel:
            def __init__(self):
                self.calls = []
            def __getitem__(self, grid):
                def call(*args, **kwargs):
                    self.calls.append((grid, args, kwargs))
                return call

        names = {"group_first": "_turboquant_fused_matmul_kernel_grouped_gf",
                 "row_major": "_turboquant_fused_matmul_kernel_grouped", "single": "_turboquant_fused_matmul_kernel_nbit"}
        for layout, selected in names.items():
            kernels = types.SimpleNamespace(**{name: Kernel() for name in names.values()})
            s = shape(layout, K=128 if layout == "single" else 256, packed_col_start=8, norms_group_start=2)
            case = {"B": 513, "shape": s}
            cb = types.SimpleNamespace(numel=lambda: 4)
            backend.launch_kernel(kernels, ("x", "indices", cb, "norms"), "out", case, (128, 32, 64, 2, 3))
            grid, args, kwargs = getattr(kernels, selected).calls[0]
            self.assertEqual(grid, (5, 1))
            self.assertEqual(args[:5], ("x", "indices", cb, "norms", "out"))
            self.assertEqual((kwargs["num_warps"], kwargs["BLOCK_K"], kwargs["BIT_WIDTH"]), (2, 64, 2))
            if layout == "row_major":
                self.assertEqual(args[8:], (2048, 8, 128, 2))
            elif layout == "single":
                self.assertEqual(args[8:], (2048, 8))
                self.assertNotIn("NUM_GROUPS", kwargs)
            else:
                self.assertEqual(args[8:], (2048, 128))
            self.assertEqual(sum(len(getattr(kernels, name).calls) for name in names.values()), 1)

    def runtime_call(self, layout, profile=True, override=(128, 32, 64, 2, 3)):
        source = Path(__file__).resolve().parents[1] / "src/turboquant_utils/triton_kernels.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        name = {"group_first": "_triton_fused_matmul_grouped_gf", "row_major": "_triton_fused_matmul_grouped_fused",
                "single": "triton_fused_matmul"}[layout]
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        calls = []

        class Tensor:
            dtype, device = "fp16", "cuda:0"
            def __init__(self, shape):
                self.shape = shape
            def stride(self, axis):
                return 2048
            def __truediv__(self, value):
                return self

        class Kernel:
            def __getitem__(self, grid):
                def call(*args, **kwargs):
                    calls.append((grid, args, kwargs))
                return call

        tuning = Mock(return_value=override)
        namespace = dict(torch=types.SimpleNamespace(Tensor=Tensor, float16="fp16", empty=lambda *a, **kw: "output"),
                         math=types.SimpleNamespace(sqrt=lambda x: x**.5),
                         triton=types.SimpleNamespace(cdiv=lambda n, d: (n + d - 1) // d),
                         _TUNING_PATH="profile.json" if profile else None, _TUNING_OBSERVER=None,
                         _wxa16_tuned_config=tuning,
                         _get_fused_grouped_config=lambda *a, **kw: (64, 128, 32, 4, 4),
                         _turboquant_fused_matmul_kernel_grouped_gf=Kernel(),
                         _turboquant_fused_matmul_kernel_grouped=Kernel(), _turboquant_fused_matmul_kernel_nbit=Kernel())
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
        x, cb = Tensor((513, 256)), Tensor((4,))
        if layout == "group_first":
            namespace[name](x, Tensor((2, 32, 32)), cb, Tensor((2, 32)), 128, 2, 2)
        elif layout == "row_major":
            namespace[name](x, Tensor((32, 64)), cb, Tensor((32, 2)), 128, 2, 2)
        else:
            namespace[name](x, Tensor((32, 64)), cb, Tensor((32,)), 256, 2)
        return calls[0], tuning

    def test_all_runtime_paths_load_profile_and_keep_builtin_fallback(self):
        for layout in ("group_first", "row_major", "single"):
            with self.subTest(layout=layout):
                (grid, args, kwargs), tuning = self.runtime_call(layout)
                self.assertEqual(grid, (5, 1))
                self.assertEqual((kwargs["BLOCK_B"], kwargs["num_warps"]), (128, 2))
                tuning.assert_called_once()
                (grid, args, kwargs), tuning = self.runtime_call(layout, profile=False)
                tuning.assert_not_called()
                self.assertEqual(grid[0], (513 + (16 if layout == "single" else 64) - 1) // (16 if layout == "single" else 64))
                if layout == "single":
                    self.assertNotIn("BLOCK_B", kwargs)
                else:
                    self.assertEqual(kwargs["BLOCK_B"], 64)
                (grid, args, kwargs), _ = self.runtime_call(layout, override=None)
                if layout == "single":
                    self.assertNotIn("BLOCK_B", kwargs)
                else:
                    self.assertEqual(kwargs["BLOCK_B"], 64)


class WxA16ComparisonTests(unittest.TestCase):
    def test_comparison_uses_A16_reports_and_rejects_missing_or_wrong_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = types.SimpleNamespace(quant_mode="wxa16", batch_sizes=[4, 32], reports_dir=root, output_dir=root)
            for batch in (4, 32):
                for label, seconds in (("original", 20), ("wxa16-builtin", 32), ("wxa16-tuned", 28)):
                    report = dict(status="ok", mode="original" if label == "original" else "wxa16", batch_size=batch,
                                  execution_mode="resident_gpu_forward", cpu_weight_offload=False,
                                  all_parameters_and_buffers_on_gpu=True, inputs_on_gpu=True,
                                  model_path="same", samples=128, seqlen=2048, input_sha256="same", dtype="bfloat16",
                                  attn_implementation="sdpa", use_cache=False, seed=42, warmup_runs=1, repeats=3,
                                  timing_scope="resident", environment={"gpu_name": "3090"},
                                  checkpoint="same", checkpoint_metadata_sha256="same",
                                  wxa16_tuning={"source": "offline-search" if label.endswith("-tuned") else "builtin"},
                                  measurements=[dict(seconds=s, peak_allocated_bytes=5*1024**3) for s in (seconds+1, seconds, seconds-1)])
                    atomic_json(root / f"b{batch}-{label}.json", report)
            with contextlib.redirect_stdout(io.StringIO()):
                compare(args)
            row = read_json(root / "resident-comparison.json")["results"][-1]
            self.assertAlmostEqual(row["speedup_vs_builtin"], 32/28)
            self.assertAlmostEqual(row["speedup_vs_original"], 20/28)
            path = root / "b32-wxa16-tuned.json"
            report = read_json(path)
            report["mode"] = "wxa8"
            atomic_json(path, report)
            with self.assertRaisesRegex(ValueError, "Incorrect report mode"):
                compare(args)
            report.update(mode="wxa16", status="oom")
            atomic_json(path, report)
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "failed/missing"):
                compare(args)
            self.assertIsNone(read_json(root / "resident-comparison.json")["results"][-1]["seconds"])


if __name__ == "__main__":
    unittest.main()
