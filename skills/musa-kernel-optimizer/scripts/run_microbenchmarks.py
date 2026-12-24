"""Plan by default. Check load before each MUSA worker."""
import sys
from pathlib import Path

if __name__ == "__main__":
    from musa_adapter import build_musa
    from idle_guard import before_run
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
    from kda_evidence.run_microbenchmarks import main
    from kda_evidence.common import cli
    raise SystemExit(cli(lambda: main(backend="musa", adapter_factory=build_musa,
                                     before_run=before_run)))
