"""manager.steps run for real, as the wrapper runs it (`python -m manager.steps <step dir>`): the specs it writes, the commands in
order, the exit codes, the cancel signal, and the environment the commands get."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import yaml

from revolve_common import job as J

REPO = Path(__file__).resolve().parents[3]
ENV = {**os.environ, "PYTHONPATH": str(REPO / "common") + os.pathsep + str(REPO / "components" / "manager" / "src")}


def py(code, *args):
    return [sys.executable, "-c", code, *map(str, args)]


def start(tmp_path, commands, specs=None, env=None):
    jd = tmp_path / "step"
    J.write_model(jd / J.JOB, J.Job(id="s", component="manager", command=["x"], params=dict(commands=commands, specs=specs or {})))
    return subprocess.Popen([sys.executable, "-m", "manager.steps", str(jd)], cwd=REPO, env=env or ENV,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def test_specs_are_written_then_the_commands_run_in_order(tmp_path):
    spec = tmp_path / "a" / "b" / "spec.yaml"
    log = tmp_path / "log"
    p = start(tmp_path, [py("import sys; open(sys.argv[1], 'a').write('1')", log), py("import sys; open(sys.argv[1], 'a').write('2')", log)],
              {str(spec): {"out": "runs/x", "n": 3}})
    out, _ = p.communicate(timeout=60)
    assert p.returncode == 0 and log.read_text() == "12" and yaml.safe_load(spec.read_text()) == {"out": "runs/x", "n": 3}
    assert out.count("step: ") == 2                                  # each command is announced


def test_the_first_failing_command_ends_the_step_with_its_exit_code(tmp_path):
    log = tmp_path / "log"
    p = start(tmp_path, [py("import sys; open(sys.argv[1], 'a').write('1')", log), py("import sys; sys.exit(3)"),
                         py("import sys; open(sys.argv[1], 'a').write('3')", log)])
    p.communicate(timeout=60)
    assert p.returncode == 3 and log.read_text() == "1"              # the third never ran


def test_a_command_killed_by_a_signal_is_128_plus_it(tmp_path):
    p = start(tmp_path, [py("import os, signal; os.kill(os.getpid(), signal.SIGKILL)")])
    p.communicate(timeout=60)
    assert p.returncode == 128 + 9


def test_commands_do_not_get_the_pythonpath_of_the_step(tmp_path):
    seen = tmp_path / "seen"
    p = start(tmp_path, [py("import os, sys; open(sys.argv[1], 'w').write(repr(os.environ.get('PYTHONPATH')) + os.environ['KEPT'])", seen)],
              env={**ENV, "KEPT": "yes"})
    p.communicate(timeout=60)
    assert p.returncode == 0 and seen.read_text() == "Noneyes"      # ./revolve drops the host's PYTHONPATH too; the rest stays


def test_a_cancel_lets_the_running_command_end_and_starts_no_other(tmp_path):
    """The wrapper signals the whole group, so the command has its own copy; the step only stops what comes next."""
    log, up = tmp_path / "log", tmp_path / "up"
    p = start(tmp_path, [py("import sys, time; open(sys.argv[1], 'w').write('up'); time.sleep(1.5); open(sys.argv[2], 'a').write('1')", up, log),
                         py("import sys; open(sys.argv[1], 'a').write('2')", log)])
    while not up.is_file():
        time.sleep(0.05)
    p.send_signal(signal.SIGTERM)
    p.communicate(timeout=60)
    assert p.returncode == 128 + signal.SIGTERM and log.read_text() == "1"
