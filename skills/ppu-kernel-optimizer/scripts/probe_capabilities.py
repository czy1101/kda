import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from kda_evidence.common import cli
from kda_evidence.probe_capabilities import main

if __name__ == "__main__":
    raise SystemExit(cli(lambda: main(tools=("acu", "asys"))))
