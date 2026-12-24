"""Offline S5000 diagnostics regression tests."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
sys.path.insert(0, str(ROOT/"skills/musa-kernel-optimizer/scripts"))
import kernelpilot as kp
from torch_trace import kernels
from study import matrix


def test_trace_ignores_cpu_and_invalid_records():
    event = dict(name="gemm",ts=3,ph="X",cat="kernel",dur=4,args={"stream":1,"device":0})
    invalid = [dict(event,cat="cpu_op"),dict(event,ph="i"),dict(event,dur=0),dict(event,dur=float("nan"))]
    with pytest.raises(ValueError):
        kernels({"traceEvents":invalid})
    rows = kernels({"traceEvents":invalid+[event]})
    assert rows == [dict(name="gemm",start_us=3,duration_us=4,stream=1,device=0)]


def test_matrix():
    rows = matrix()
    assert len(rows) == len({str(r) for r in rows}) == 42
    assert {r["op"] for r in rows} == {"copy","transfer","gemm","softmax"}


def test_torch_profile_route():
    task = {"target":{"backend":"musa","arch":"mp_31","device":"MTT S5000","language":"triton"},
            "profile":{"tools":{"torch-musa":{"command":"capture","export_command":"export"}}}}
    tool = {"id":"torch-musa","available":True,"functional_status":"verified"}
    strategy = kp.select_analysis_strategy(task,{"tools":[tool]})
    assert strategy["analysis_level"] == 2
    assert strategy["route"] == "profile_candidate"
    assert strategy["structured_profile_export"]
    tool["functional_status"] = "failed"
    assert kp.select_analysis_strategy(task,{"tools":[tool]})["route"] == "benchmark_only"
