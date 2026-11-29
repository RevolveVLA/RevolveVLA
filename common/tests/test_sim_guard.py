"""sim_guard: a simulator install is used only when it was built from the source that is mounted (hash of
components/simulator/ros recorded next to the install by build.sh), `./revolve sim` and SimSession.start refuse
otherwise, REVOLVE_ALLOW_STALE_SIM=1 overrides. No docker, no sim."""
import importlib.machinery
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from revolve_common import sim_guard as G
from revolve_common.sim_session import SimInfraError, SimSession

REPO = Path(__file__).resolve().parents[2]


def fake_repo(tmp_path, stamp="fresh"):
    """A repo with a revolve_sim package source and an install; stamp: 'fresh' (the source's hash), None (none), or text."""
    src = tmp_path / G.SOURCE / "revolve_sim"
    src.mkdir(parents=True)
    (src / "evaluator.py").write_text("print('v1')\n")
    install = tmp_path / G.INSTALL
    install.mkdir(parents=True)
    (install / "setup.bash").write_text("")
    if stamp == "fresh":
        stamp = G.hash_tree(tmp_path / G.SOURCE)
    if stamp is not None:
        (install / G.STAMP).write_text(stamp + "\n")
    return tmp_path


@pytest.fixture(autouse=True)
def no_override(monkeypatch):
    monkeypatch.delenv(G.OVERRIDE, raising=False)


# ------------------------------------------------------------------ the hash

def test_hash_is_stable_and_follows_content(tmp_path):
    repo = fake_repo(tmp_path)
    src = repo / G.SOURCE
    h = G.hash_tree(src)
    assert h == G.hash_tree(src) and len(h) == 64
    (src / "revolve_sim" / "evaluator.py").write_text("print('v2')\n")
    assert G.hash_tree(src) != h


def test_hash_follows_a_new_or_renamed_file(tmp_path):
    src = fake_repo(tmp_path) / G.SOURCE
    h = G.hash_tree(src)
    (src / "revolve_sim" / "extra.py").write_text("")
    h2 = G.hash_tree(src)
    assert h2 != h
    (src / "revolve_sim" / "extra.py").rename(src / "revolve_sim" / "other.py")
    assert G.hash_tree(src) != h2


def test_hash_ignores_bytecode(tmp_path):
    src = fake_repo(tmp_path) / G.SOURCE
    h = G.hash_tree(src)
    (src / "revolve_sim" / "__pycache__").mkdir()
    (src / "revolve_sim" / "__pycache__" / "evaluator.cpython-310.pyc").write_bytes(b"\0\1")
    (src / "revolve_sim" / "stray.pyc").write_bytes(b"\0")
    assert G.hash_tree(src) == h


def test_cli_prints_the_same_hash(tmp_path):
    src = fake_repo(tmp_path) / G.SOURCE
    out = subprocess.run([sys.executable, str(Path(G.__file__)), "hash", str(src)], capture_output=True, text=True,
                         check=True).stdout.strip()
    assert out == G.hash_tree(src)


def test_build_sh_writes_the_stamp_this_module_reads():
    text = (REPO / "components" / "simulator" / "build.sh").read_text()
    assert G.STAMP in text and "sim_guard.py" in text and "--stamp" in text
    assert text.index("src_hash=$(") < text.index("colcon build --base-paths /opt/third_party")   # hash before the build
    assert text.index("colcon build --base-paths /opt/third_party") < text.index('echo "$src_hash"')


# ------------------------------------------------------------------ what counts as source

@pytest.mark.parametrize("path", [".pytest_cache/v/cache/lastfailed", "test/test_x.py", "revolve_sim.egg-info/PKG-INFO",
                                  "revolve_sim/.hidden", "revolve_sim/__pycache__/x.cpython-310.pyc", "notes.md"])
def test_files_colcon_does_not_install_do_not_change_the_hash(tmp_path, path):
    pkg = fake_repo(tmp_path) / G.SOURCE
    h = G.hash_tree(pkg)
    f = pkg / path
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("anything")
    assert G.hash_tree(pkg) == h


@pytest.mark.parametrize("path", ["revolve_sim/evaluator.py", "config/x.yaml", "launch/sim.launch.py", "resource/revolve_sim",
                                  "setup.py", "package.xml", "setup.cfg"])
def test_installed_files_change_the_hash(tmp_path, path):
    pkg = fake_repo(tmp_path) / G.SOURCE
    f = pkg / path
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("one")
    h = G.hash_tree(pkg)
    f.write_text("two")
    assert G.hash_tree(pkg) != h


def test_running_the_tests_does_not_make_the_install_look_stale(tmp_path):
    repo = fake_repo(tmp_path)
    (repo / G.SOURCE / ".pytest_cache").mkdir()
    (repo / G.SOURCE / ".pytest_cache" / "README.md").write_text("pytest")
    assert G.problem(repo) is None


# ------------------------------------------------------------------ restamping a hand-built install

def test_stamp_records_the_source_and_makes_a_stale_install_pass(tmp_path):
    repo = fake_repo(tmp_path, stamp="0" * 64)
    assert G.problem(repo)
    digest = G.stamp(repo)
    assert digest == G.hash_tree(repo / G.SOURCE) and G.problem(repo) is None


def test_stamp_without_an_install_says_so(tmp_path):
    with pytest.raises(SystemExit, match="no simulator install"):
        G.stamp(tmp_path)


def test_cli_stamp(tmp_path):
    repo = fake_repo(tmp_path, stamp=None)
    subprocess.run([sys.executable, str(Path(G.__file__)), "stamp", str(repo)], check=True, capture_output=True)
    assert G.problem(repo) is None


# ------------------------------------------------------------------ the check

def test_matching_install_is_accepted(tmp_path):
    assert G.problem(fake_repo(tmp_path)) is None


def test_changed_source_is_refused_with_the_fix(tmp_path):
    repo = fake_repo(tmp_path)
    (repo / G.SOURCE / "revolve_sim" / "evaluator.py").write_text("print('v2')\n")
    msg = G.problem(repo)
    assert msg and "./revolve build simulator" in msg and G.OVERRIDE in msg


def test_install_without_a_stamp_is_refused(tmp_path):
    msg = G.problem(fake_repo(tmp_path, stamp=None))
    assert msg and "stamp" in msg and "./revolve build simulator" in msg


def test_no_install_is_not_this_checks_business(tmp_path):
    assert G.problem(tmp_path) is None       # "not built" is reported by the launcher


def test_override_allows_a_stale_install(tmp_path, monkeypatch):
    repo = fake_repo(tmp_path, stamp="0" * 64)
    assert G.problem(repo)
    monkeypatch.setenv(G.OVERRIDE, "1")
    assert G.problem(repo) is None


def test_override_must_be_exactly_one(tmp_path, monkeypatch):
    monkeypatch.setenv(G.OVERRIDE, "0")
    assert G.problem(fake_repo(tmp_path, stamp="0" * 64))


# ------------------------------------------------------------------ the launchers

def revolve_cli():
    loader = importlib.machinery.SourceFileLoader("revolve_cli_guard", str(REPO / "revolve"))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    return module


def test_revolve_sim_refuses_a_stale_install(tmp_path, monkeypatch):
    cli = revolve_cli()
    repo = fake_repo(tmp_path, stamp="0" * 64)
    (repo / "ThirdParty" / "gz_kura" / "install").mkdir(parents=True)
    (repo / "ThirdParty" / "gz_kura" / "install" / "setup.bash").write_text("")
    monkeypatch.setattr(cli, "REPO", repo)
    with pytest.raises(SystemExit) as e:
        cli.sim_docker_args("n", False, 1)
    assert "does not match the source" in str(e.value) and e.value.code not in (0, None)


def test_revolve_sim_builds_the_command_for_a_fresh_install(tmp_path, monkeypatch):
    cli = revolve_cli()
    repo = fake_repo(tmp_path)
    (repo / "ThirdParty" / "gz_kura" / "install").mkdir(parents=True)
    (repo / "ThirdParty" / "gz_kura" / "install" / "setup.bash").write_text("")
    monkeypatch.setattr(cli, "REPO", repo)
    assert cli.sim_docker_args("n", False, 1)[:2] == ["docker", "run"]


def test_session_start_refuses_a_stale_install_and_launches_nothing(tmp_path):
    repo = fake_repo(tmp_path, stamp="0" * 64)
    launched = []
    s = SimSession("scene.yaml", "mobile_so101", "open_drawer", tmp_path / "out", "n", 5, repo=repo,
                   popen=lambda *a, **k: launched.append(a), docker=type("D", (), {"rm": lambda self, n: None})())
    with pytest.raises(SimInfraError, match="does not match the source"):
        s.start()
    assert launched == []


def test_check_install_raises_the_stale_kind_of_infra_error(tmp_path):
    from revolve_common.sim_session import StaleSimulator, check_install
    with pytest.raises(StaleSimulator, match="does not match the source") as e:
        check_install(fake_repo(tmp_path, stamp="0" * 64))
    assert isinstance(e.value, SimInfraError)
    check_install(fake_repo(tmp_path / "ok"))
