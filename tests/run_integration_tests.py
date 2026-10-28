#!/usr/bin/env python3
"""Run the maintained integration tests and propagate their exit status."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT / 'scripts'}"
    commands = [
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_regressions.py", "-v"],
        [sys.executable, str(ROOT / "tests" / "test_tools_working.py")],
    ]
    failures = 0
    for command in commands:
        print(f"RUN {' '.join(command)}")
        completed = subprocess.run(command, cwd=ROOT, env=env)
        if completed.returncode != 0:
            failures += 1
    print(f"RESULT: {'PASS' if failures == 0 else 'FAIL'} ({failures} failing commands)")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
