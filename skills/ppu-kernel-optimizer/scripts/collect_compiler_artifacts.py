"""Preserve the PPU command line for the shared evidence tool."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from kda_evidence.common import cli
from kda_evidence.collect_compiler_artifacts import main

if __name__ == "__main__":
    raise SystemExit(cli(main))
