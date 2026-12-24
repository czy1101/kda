"""S5000 routing, device guards and offline workflow tests."""
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import jsonschema
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "skills/musa-kernel-optimizer/scripts"
sys.path.insert(0, str(ROOT / "scripts"))
import kernelpilot as kp

spec = importlib.util.spec_from_file_location("musa_probe", SCRIPTS / "probe_environment.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def task():
    return {"target": {"backend": "musa", "arch": "mp_31", "device": "MTT S5000",
                       "language": "triton"},
            "profile": {"tools": {name: {"command": "fixture"} for name in ("mcu", "msys")}}}


class MusaTests(unittest.TestCase):
    def test_profile(self):
        t = task()
        profile = kp._backend_profile(t)
        self.assertEqual(profile["id"], "mthreads-s5000")
        self.assertEqual(kp.validate_backend_profile(t), [])
        schema = yaml.safe_load((ROOT / "schemas/backend.schema.yaml").read_text(encoding="utf-8"))
        jsonschema.validate(profile, schema)
        for field, invalid in (("device", "MTT S4000"), ("arch", "mp_22"), ("language", "cuda")):
            other = task()
            other["target"][field] = invalid
            self.assertFalse(kp._backend_profile(other))

    def test_fallback(self):
        t = task()
        tools = [{"id": name, "available": True} for name in ("mcu", "msys", "mcc")]
        discovery = {"tools": tools}
        for index, name in enumerate(("mcu", "msys")):
            strategy = kp.select_analysis_strategy(t, discovery)
            self.assertEqual(strategy["selected_profiler"], name)
            self.assertEqual(strategy["analysis_level"], 3)
            tools[index]["functional_status"] = "verified"
            self.assertEqual(kp.select_analysis_strategy(t, discovery)["analysis_level"], index + 1)
            tools[index]["functional_status"] = "failed"
        self.assertEqual(kp.select_analysis_strategy(t, discovery)["route"], "benchmark_only")

    def test_device_identity(self):
        api = Mock()
        api.current_device.return_value = 2
        api.get_device_name.return_value = "MTT S5000"
        self.assertEqual(probe.check_device(SimpleNamespace(musa=api))["index"], 2)
        api.get_device_properties.assert_called_once_with(2)
        for name in ("MTT S4000", "S50000"):
            api.get_device_name.return_value = name
            with self.assertRaises(RuntimeError):
                probe.check_device(SimpleNamespace(musa=api))
        probe.check_target(SimpleNamespace(backend="musa", arch="mp_31"))
        for backend, arch in (("cuda", 31), ("musa", "mp_22")):
            with self.assertRaises(RuntimeError):
                probe.check_target(SimpleNamespace(backend=backend, arch=arch))

    def test_offline_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "plan"
            subprocess.run([sys.executable, str(SCRIPTS / "run_microbenchmarks.py"),
                            "--output", str(out), "--sizes", "64", "--modes", "copy", "gemm",
                            "--blocks", "32"], check=True)
            plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
            self.assertEqual(plan["backend"], "musa")
            self.assertEqual([r["status"] for r in plan["results"]], ["planned", "planned"])
            self.assertFalse(list(out.glob("*.result.json")))

    def test_knowledge_paths(self):
        for path in ("ppu-kernel-optimizer/references/zw810e-knowledge.md",
                     "tle-optimization/references/tle-backends.md",
                     "musa-kernel-optimizer/references/s5000.md"):
            self.assertTrue((ROOT / "skills" / path).is_file())
