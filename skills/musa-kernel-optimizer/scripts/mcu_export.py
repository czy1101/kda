"""Validate one MCU 1.3.1 capture and export actual counters from the CLI log."""
import argparse
import json
import math
import re
import sqlite3
from pathlib import Path


def export(report, log, kernel):
    with sqlite3.connect(report.resolve().as_uri()+"?mode=ro&immutable=1", uri=True) as db:
        counts = {t: db.execute("SELECT count(*) FROM "+t).fetchone()[0]
                  for t in ("kernel_info", "counter_datas", "device_attrs")}
    if counts["kernel_info"] != 1 or min(counts.values()) < 1:
        raise ValueError("Expected one kernel and nonempty counters/device data")
    text = log.read_text(encoding="utf-8",errors="replace")
    if "==ERROR==" in text or "No kernels were profiled" in text:
        raise ValueError("MCU reported a capture error")
    paths = re.findall(r'Capture finished\. Path is "([^"]+)"', text)
    if len(paths) != 1 or Path(paths[0]).resolve() != report.resolve():
        raise ValueError("Capture path mismatch")
    match = re.search(r"(?m)^\s*\d+ - "+re.escape(kernel)+r"\s+\(",text)
    if not match:
        raise ValueError("Kernel name mismatch")
    metrics = {}
    for line in text[match.end():].splitlines():
        fields = line.split()
        if len(fields) in (2,3) and "__" in fields[0]:
            try:
                value = float(fields[-1])
            except ValueError:
                continue
            if math.isfinite(value):
                metrics[fields[0]] = {"value":value,"unit":fields[1] if len(fields)==3 else ""}
    time = metrics["gpu__time_duration.max"]
    us = time["value"] * {"ns":0.001,"us":1,"ms":1000}[time["unit"]]
    if us <= 0 or metrics["mp__cycles_elapsed.max"]["value"] <= 0:
        raise ValueError("No valid timing and cycle data")
    return {"kernels":[{"name":kernel,"duration_us":us,"metrics":metrics}],
            "report_rows":counts,"diagnostic_only":True}


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("log",type=Path)
    p.add_argument("kernel")
    args=p.parse_args()
    print(json.dumps(export(args.report,args.log,args.kernel),allow_nan=False))
