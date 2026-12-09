"""One loop step in its own process, run by revolve_common.wrapper (which keeps status.json / result.json and cancels on SIGTERM):

  python -m revolve_common.wrapper --job-dir <step dir> --no-http -- python -m manager.steps <step dir>

job.json params (plan.step_params): `specs` ({path: document}, written as yaml first, also under the stub) and `commands` (argv lists run in order,
the first failure ends the step with its exit code). Their PROGRESS lines feed the wrapper's status. SIGTERM reaches the
running command (the whole group gets it), which removes what it started (the components stop their sims, containers and jobs on it).
REVOLVE_STUB=<script.json>: tests/integration/stub_steps.py instead of the commands.
"""
from __future__ import annotations

import importlib.util
import os
import signal
import subprocess
import sys
from pathlib import Path

import yaml

from revolve_common import job as J

REPO = Path(__file__).resolve().parents[4]


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = sys.modules.setdefault(name, importlib.util.module_from_spec(s))
    s.loader.exec_module(m)
    return m


def run_commands(commands) -> int:
    """The commands in order, each in the repo; -> the first non-zero exit code, else 0. The wrapper's cancel signals the whole
    process group, so the running command has it: here it only stops the next one from starting."""
    cancelled = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda signum, _: cancelled.append(signum))
    for argv in commands:
        if cancelled:
            return 128 + cancelled[0]
        print("step: " + " ".join(argv), flush=True)
        if rc := subprocess.call(argv, cwd=REPO, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"}):
            return 128 - rc if rc < 0 else rc
    return 0


def main(argv=None):
    job_dir = Path((argv or sys.argv[1:])[0])
    p = J.read_job(job_dir).params
    for path, doc in p.get("specs", {}).items():
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(yaml.safe_dump(doc, sort_keys=False))
    if os.environ.get("REVOLVE_STUB"):
        return load("stub_steps", REPO / "tests" / "integration" / "stub_steps.py").run(p, job_dir)
    return run_commands(p["commands"])


if __name__ == "__main__":
    sys.exit(main())
