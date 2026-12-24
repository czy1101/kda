"""Verify archived MUSA microbenchmark artifacts and summarize diagnostic evidence."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from kda_evidence.analyze_compiler_artifacts import analyze
from kda_evidence.common import cli, read_json, summarize, write_json


def summarize_run(root):
    plan = read_json(root / "plan.json")
    if plan["backend"] != "musa":
        raise ValueError("Expected a MUSA plan")
    rows = []
    for i, entry in enumerate(plan["results"]):
        row = {key: entry[key] for key in ("status", "config", "reason") if key in entry}
        rows.append(row)
        if entry["status"] != "measured":
            continue
        result = read_json(root / f"{i:03}.result.json")
        analysis = analyze(root / f"{i:03}.result.compiler/manifest.json")
        prov, protocol = analysis["provenance"], result["protocol"]
        if (prov["backend"] != "musa" or protocol["execution_kind"] != "musa"
                or prov["config"] != entry["config"] or protocol["config"] != entry["config"]
                or result["correctness"] != "pass" or result["config_changed"]
                or result["repeat"] != len(result["samples_us"])):
            raise ValueError(f"Unmatched or invalid experiment {i}")
        stats = summarize(result["samples_us"])
        features = analysis["static_features"]
        row.update(median_us=stats["median_us"], cv=stats["cv"], noisy=stats["cv"] > .05,
                   resources=analysis["resources"], target=protocol["versions"]["runtime_target"],
                   sqmma_ops=features.get("ttgir", {}).get("sqmma_op"),
                   sqmma_waits=features.get("ttgir", {}).get("sqmma_wait"),
                   sqmma_calls=features.get("llir", {}).get("sqmma_llvm_call"))
    return {"diagnostic_only": True, "status": plan["status"], "results": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, summarize_run(args.run))


if __name__ == "__main__":
    raise SystemExit(cli(main))
