import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from kda_evidence.common import cli
from kda_evidence.run_microbenchmarks import main
from microbench_adapter import build

if __name__ == "__main__":
    raise SystemExit(cli(lambda: main(backend="ppu", adapter_factory=build)))
