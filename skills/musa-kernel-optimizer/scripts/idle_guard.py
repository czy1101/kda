"""Conservative admission check for small diagnostics on one shared S5000."""
import re
import subprocess


def reason_to_skip(text):
    devices = [line for line in text.splitlines() if re.search(r"\bMTT\s+S\d+", line)]
    if len(devices) != 1 or not re.search(r"\bS5000\b", devices[0]):
        return "Cannot identify exactly one visible MTT S5000"
    row = re.search(r"(\d+)%\s+(\d+)MiB\((\d+)MiB\)", devices[0])
    if not row:
        return "Unrecognized mthreads-gmi usage fields"
    utilization, used, total = map(int, row.groups())
    if utilization or used > 512 or total <= used:
        return f"GPU busy or reserved: {utilization}% utilization, {used}/{total} MiB used"
    return None


def before_run():
    try:
        result = subprocess.run(["mthreads-gmi"], capture_output=True, text=True,
                                timeout=5, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"Cannot check GPU availability: {exc}"
    return reason_to_skip(result.stdout)
