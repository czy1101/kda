"""Check discovery and launcher isolation without importing a GPU runtime."""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / "skills"
EXTERNAL = {"KernelWiki", "ncu-report-skill"}


def test_skill_catalog():
    catalog = (SKILLS / "README.md").read_text(encoding="utf-8")
    for folder in SKILLS.iterdir():
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        assert f"({folder.name}/SKILL.md)" in catalog
        if folder.name in EXTERNAL:
            continue
        entry = folder / "SKILL.md"
        header = entry.read_text(encoding="utf-8").split("---", 2)[1]
        assert yaml.safe_load(header)["name"] == folder.name
        for doc in folder.rglob("*.md"):
            links = re.findall(r"\]\(([^ )#]+\.md)(?:#[^ )]*)?\)", doc.read_text(encoding="utf-8"))
            for link in links:
                if ":" not in link:
                    assert (doc.parent / link).is_file(), (doc, link)


@pytest.mark.parametrize("backend", ["ppu", "musa"])
def test_backend_launchers(tmp_path, backend):
    scripts = SKILLS / f"{backend}-kernel-optimizer" / "scripts"
    output = tmp_path / "plan"
    subprocess.run(
        [sys.executable, "-B", scripts / "run_microbenchmarks.py", "--output", output],
        cwd=tmp_path, check=True,
    )
    plan = json.loads((output / "plan.json").read_text(encoding="utf-8"))
    assert plan["backend"] == backend
    assert plan["status"] == "planned"
    assert all(row["status"] == "planned" for row in plan["results"])
    probe = subprocess.run(
        [sys.executable, "-B", scripts / "probe_capabilities.py", "--help"],
        cwd=tmp_path, check=True, capture_output=True,
    )
    assert (b"mcu" if backend == "musa" else b"acu") in probe.stdout
