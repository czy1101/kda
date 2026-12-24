import sqlite3
import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"skills/musa-kernel-optimizer/scripts"))
from mcu_export import export


def test_mcu_export(tmp_path):
    report = tmp_path/"test.mcu-rep"
    log = tmp_path/"test.log"
    log.write_text(f'==PROF== Capture finished. Path is "{report.resolve()}"\n'
                   '   12 - copy_kernel (1024, 1, 1)\n'
                   'gpu__time_duration.max ns 12000\nmp__cycles_elapsed.max cycle 16000\n'
                   'ddr__read_bytes.sum bytes 0\n')
    tables = ("kernel_info", "device_attrs", "counter_datas")
    with sqlite3.connect(report) as db:
        for name in tables:
            db.execute("CREATE TABLE "+name+"(n INTEGER)")
    with pytest.raises(ValueError):
        export(report,log,"copy_kernel")
    with sqlite3.connect(report) as db:
        for name in tables:
            db.execute("INSERT INTO "+name+" VALUES (1)")
    assert export(report,log,"copy_kernel")["kernels"][0]["duration_us"] == 12
    with pytest.raises(ValueError):
        export(report,log,"other")
    log.write_text(log.read_text().replace("16000","0"))
    with pytest.raises(ValueError):
        export(report,log,"copy_kernel")
