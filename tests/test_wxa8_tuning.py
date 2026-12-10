import ast
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import Mock

from tune_wxa8 import compare, search_case, validate_kernel_interfaces
from wxa8_tuning_config import (
    ENV_FIELDS, TuningProfile, atomic_json, case_id, generate_configs,
    make_cases, row_bucket, select_finalist, validate_config,
)


def shape(**updates):
    value = dict(direction="gate_up", bit_width=2, N=1024, K=2048, group_size=128,
                 indices_stride=65536, norms_stride=2048, scale_stride=16,
                 scale_dtype="torch.float16", norms_dtype="torch.float16", identity_cb=False)
    value.update(updates)
    return value


def environment():
    return {k: f"test-{k}" for k in ENV_FIELDS}


class ProfileTests(unittest.TestCase):
    def test_original_kernel_reports_missing_interfaces_and_actual_import_path(self):
        old = types.SimpleNamespace(__file__="/project/turboquant_utils/triton_kernels_a8.py",
                                    _launch=Mock(), get_wxa8_config=Mock())
        with self.assertRaisesRegex(RuntimeError, "Imported kernel: /project/turboquant_utils/triton_kernels_a8.py") as error:
            validate_kernel_interfaces(old, "wxa8")
        self.assertIn("tuning_environment", str(error.exception))
        self.assertIn("including turboquant_utils/", str(error.exception))

    def test_both_updated_kernels_expose_the_required_interfaces_in_source(self):
        root = Path(__file__).resolve().parents[1]
        for mode, filename in (("wxa8", "triton_kernels_a8.py"), ("wxa16", "triton_kernels.py")):
            tree = ast.parse((root / "src" / "turboquant_utils" / filename).read_text(encoding="utf-8"))
            names = {}
            for node in tree.body:
                if isinstance(node, ast.FunctionDef):
                    names[node.name] = Mock()
                elif isinstance(node, ast.Assign):
                    names.update({n.id: None for n in node.targets if isinstance(n, ast.Name)})
            validate_kernel_interfaces(types.SimpleNamespace(**names), mode)

    def profile(self, **entry_updates):
        entry = dict(shape=shape(), bucket=2048, config=[256, 32, 128, 4, 2])
        entry.update(entry_updates)
        return dict(schema_version=1, environment=environment(), entries=[entry])

    def test_all_162_combinations_are_present_including_padding_for_small_B(self):
        configs = generate_configs()
        self.assertEqual(len(configs), 162)
        self.assertEqual(len(set(configs)), 162)
        for cfg in configs:
            validate_config(cfg, 128)
        self.assertIn((256, 32, 128, 4, 2), configs)
        # B smaller than BB must NOT discard all candidates.
        self.assertEqual(row_bucket(7), 128)

    def test_shape_stride_dtype_identity_and_bucket_must_match(self):
        profile = TuningProfile(self.profile(), environment())
        self.assertEqual(profile.lookup(shape(), 1500), (256, 32, 128, 4, 2))
        self.assertIsNone(profile.lookup(shape(), 1024))
        self.assertIsNone(profile.lookup(shape(), 2049))
        for key, value in (("N", 512), ("K", 1024), ("indices_stride", 32768),
                           ("norms_stride", 1024), ("scale_dtype", "torch.float32"),
                           ("identity_cb", True), ("direction", "down"), ("bit_width", 4)):
            self.assertIsNone(profile.lookup(shape(**{key: value}), 1500), key)

    def test_gpu_software_and_kernel_changes_reject_the_profile(self):
        for field in ENV_FIELDS:
            current = environment()
            current[field] = "different"
            with self.assertRaisesRegex(ValueError, field):
                TuningProfile(self.profile(), current)

    def test_duplicate_or_unsafe_configuration_is_rejected(self):
        data = self.profile()
        data["entries"] *= 2
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            TuningProfile(data, environment())
        for config in ([64, 32, 256, 4, 2], [64, 32, 128, 3, 2], [64, 32, 128, 4, 0]):
            with self.assertRaises(ValueError):
                TuningProfile(self.profile(config=config), environment())

    def test_trace_selects_observed_weighted_median_and_separates_layouts(self):
        cases = make_cases([
            {"shape": shape(), "rows": [(1000, 1), (1300, 5), (1800, 1), (2000, 1)]},
            {"shape": shape(indices_stride=131072), "rows": [(1300, 2)]},
        ])
        self.assertEqual(len(cases), 3)
        selected = next(c for c in cases if c["shape"] == shape() and c["bucket"] == 2048)
        self.assertEqual((selected["B"], selected["calls"]), (1300, 7))
        self.assertEqual(len({c["id"] for c in cases}), 3)
        self.assertEqual(selected["id"], case_id(shape(), 2048))

    def test_resume_does_not_rerun_complete_cases_and_rejects_changed_settings(self):
        from tune_wxa8 import read_json
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "case.json"
            saved = {"identity": {"seed": 42}, "status": "ok", "selected": {"config": [64, 32, 128, 4, 2]}}
            atomic_json(path, saved)
            self.assertEqual(search_case(None, None, None, None, path, {"seed": 42}), saved)
            self.assertEqual(read_json(path), saved)
            with self.assertRaisesRegex(ValueError, "Resume settings differ"):
                search_case(None, None, None, None, path, {"seed": 43})

    def test_small_or_unstable_improvements_keep_baseline(self):
        baseline = [256, 32, 128, 4, 2]
        candidate = {"config": [128, 32, 128, 4, 2], "median_us": 9.9,
                     "speedup": 1.01, "paired_speedups": [1.01] * 3}
        self.assertEqual(select_finalist([candidate], baseline, 10, .02)["config"], baseline)
        candidate.update(speedup=1.1, paired_speedups=[.9, 1.1, 1.2])
        self.assertEqual(select_finalist([candidate], baseline, 10, .02)["config"], baseline)
        candidate.update(paired_speedups=[1.09, 1.1, 1.11])
        self.assertEqual(select_finalist([candidate], baseline, 10, .02), candidate)


class RuntimeDispatchTests(unittest.TestCase):
    def launch(self, path, explicit=None):
        source = Path(__file__).resolve().parents[1] / "src/turboquant_utils/triton_kernels_a8.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_launch")
        recorded = []

        class Kernel:
            def __getitem__(self, grid):
                def invoke(*args, **kwargs):
                    recorded.append((grid, args, kwargs))
                return invoke

        class Tensor:
            shape = (1500, 2048)
            device = "cuda:0"
            def stride(self, axis):
                return 65536

        fallback = Mock(return_value=(64, 32, 128, 8, 3))
        offline = Mock(return_value=(128, 64, 64, 4, 2))
        namespace = {"torch": types.SimpleNamespace(empty=lambda *a, **kw: "output", float16="fp16"),
                     "triton": types.SimpleNamespace(cdiv=lambda n, d: (n + d - 1) // d),
                     "_TUNING_PATH": path, "_offline_config": offline,
                     "get_wxa8_config": fallback, "_wxa8_fused_matmul_kernel_grouped_gf": Kernel()}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
        tensor = Tensor()
        namespace["_launch"](tensor, tensor, tensor, tensor, tensor, 128, 16, 2, "gate_up", cfg=explicit)
        return recorded[0][2], offline, fallback

    def test_profile_changes_only_launch_parameters(self):
        kwargs, offline, fallback = self.launch("tuned.json")
        self.assertEqual([kwargs[k] for k in ("BLOCK_B", "BLOCK_N", "BLOCK_K", "num_warps", "num_stages")],
                         [128, 64, 64, 4, 2])
        self.assertEqual((kwargs["GROUP_SIZE"], kwargs["NUM_GROUPS"], kwargs["BIT_WIDTH"]), (128, 16, 2))
        offline.assert_called_once()
        fallback.assert_not_called()

    def test_unset_profile_and_explicit_config_preserve_their_paths(self):
        kwargs, offline, fallback = self.launch(None)
        self.assertEqual(kwargs["num_warps"], 8)
        offline.assert_not_called()
        fallback.assert_called_once()
        kwargs, offline, fallback = self.launch("tuned.json", (256, 32, 128, 4, 2))
        self.assertEqual(kwargs["BLOCK_B"], 256)
        offline.assert_not_called()
        fallback.assert_not_called()


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.args = types.SimpleNamespace(reports_dir=self.root, output_dir=self.root, batch_sizes=[4, 32])
        for batch in self.args.batch_sizes:
            for label, seconds in (("original", 20), ("wxa8-builtin", 30), ("wxa8-tuned", 25)):
                value = dict(status="ok", batch_size=batch, mode="original" if label == "original" else "wxa8",
                             execution_mode="resident_gpu_forward", cpu_weight_offload=False,
                             model_path="/model", samples=128, seqlen=2048, input_sha256="same", dtype="bfloat16",
                             attn_implementation="sdpa", use_cache=False, seed=42, warmup_runs=1, repeats=3,
                             timing_scope="resident forward", environment={"gpu_name": "3090"},
                             all_parameters_and_buffers_on_gpu=True, inputs_on_gpu=True,
                             checkpoint="/quant", checkpoint_metadata_sha256="same-checkpoint",
                             wxa8_tuning={"source": "offline-search" if label == "wxa8-tuned" else "builtin"},
                             warmups=[{"seconds": 100}],
                             measurements=[{"seconds": s, "peak_allocated_bytes": 5 * 1024**3}
                                           for s in (seconds, seconds - 1, seconds + 1)])
                atomic_json(self.root / f"b{batch}-{label}.json", value)

    def change(self, batch, label, **updates):
        from tune_wxa8 import read_json
        path = self.root / f"b{batch}-{label}.json"
        value = read_json(path)
        value.update(updates)
        atomic_json(path, value)

    def test_compares_same_batch_and_excludes_warmup(self):
        from tune_wxa8 import read_json
        compare(self.args)
        rows = read_json(self.root / "resident-comparison.json")["results"]
        self.assertEqual(len(rows), 6)
        tuned = next(r for r in rows if r["batch_size"] == 32 and r["mode"] == "wxa8-tuned")
        self.assertEqual(tuned["seconds"], 25)
        self.assertAlmostEqual(tuned["speedup_vs_builtin"], 1.2)
        self.assertAlmostEqual(tuned["speedup_vs_original"], .8)

    def test_wrong_inputs_checkpoint_or_tuning_are_rejected(self):
        for changes, expected in (({"input_sha256": "different"}, "settings differ"),
                                  ({"checkpoint": "/different"}, "Different quantized"),
                                  ({"wxa8_tuning": {"source": "builtin"}}, "Wrong tuning")):
            with self.subTest(changes=changes):
                path = self.root / "b32-wxa8-tuned.json"
                original = path.read_bytes()
                self.change(32, "wxa8-tuned", **changes)
                with self.assertRaisesRegex(ValueError, expected):
                    compare(self.args)
                path.write_bytes(original)

    def test_oom_is_retained_and_never_reported_as_a_speedup(self):
        from tune_wxa8 import read_json
        self.change(32, "wxa8-tuned", status="oom")
        with self.assertRaisesRegex(RuntimeError, "failed/missing"):
            compare(self.args)
        rows = read_json(self.root / "resident-comparison.json")["results"]
        row = next(r for r in rows if r["batch_size"] == 32 and r["mode"] == "wxa8-tuned")
        self.assertEqual(row["status"], "oom")
        self.assertIsNone(row["seconds"])
        self.assertIsNone(row["speedup_vs_builtin"])


if __name__ == "__main__":
    unittest.main()
