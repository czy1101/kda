"""Validate a task-contracted MUSA capture and normalized export."""
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
    from kda_evidence.probe_capabilities import main
    from kda_evidence.common import cli
    raise SystemExit(cli(lambda: main(tools=("mcu", "msys", "torch-musa"))))
