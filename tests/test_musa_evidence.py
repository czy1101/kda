"""Offline checks for MUSA admission and compiler evidence."""
import importlib.util
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import pytest

SKILLS = Path(__file__).resolve().parents[1] / "skills"
sys.path.insert(0, str(SKILLS.parent / "scripts"))
from kda_evidence.analyze_compiler_artifacts import analyze
from kda_evidence.collect_compiler_artifacts import collect
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location("idle_guard", SKILLS / "musa-kernel-optimizer/scripts/idle_guard.py")
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


def test_guard():
    idle = "0 MTT S5000 |00000000:4c:00.0 |0%    71MiB(81920MiB)"
    assert guard.reason_to_skip(idle) is None
    for invalid in ("", idle + "\n" + idle, idle.replace("0%", "100%"),
                    idle.replace("71MiB", "69907MiB"), idle.replace("S5000", "S4000")):
        assert guard.reason_to_skip(invalid)
    with patch.object(guard.subprocess, "run", side_effect=FileNotFoundError()):
        assert guard.before_run()


def test_compiler_evidence(tmp_path):
    provenance = dict.fromkeys(("source_sha256", "signature", "shape", "dtype", "stride",
                                "grid", "config", "target", "versions", "candidate"), "fixture")
    provenance["backend"] = "musa"
    asm = {"ttir": "", "ttgir": "#ttg.musa_sqmma\n%a = mtgpu.sqmma %x\n%b = mtgpu.sqmma_wait %a",
           "llir": "declare i32 @llvm.musa.sqmma.fmma.m32n32k32.mma()\n"
                   "%a = tail call i32 @llvm.musa.sqmma.fmma.m32n32k32.mma()",
           "mubin": b"fixture"}
    root = tmp_path / "compiler"
    manifest = collect(SimpleNamespace(asm=asm), root, provenance)
    assert manifest["missing"] == []
    features = analyze(root / "manifest.json")["static_features"]
    assert features["ttgir"]["sqmma_op"] == features["ttgir"]["sqmma_wait"] == 1
    assert features["llir"]["sqmma_llvm_call"] == 1
    (root / manifest["artifacts"]["mubin"]["path"]).write_bytes(b"changed")
    with pytest.raises(ValueError):
        analyze(root / "manifest.json")
