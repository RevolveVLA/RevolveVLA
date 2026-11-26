"""Refuse to run a simulator install that was built from other source than the one mounted at /repo.

The simulator container runs the installed `revolve_sim` (ThirdParty/ros_gz_ws/install), not the source under
components/simulator/ros. An install built from older source runs old code without any sign of it (a stale evaluator
once wrote a passed result that pointed at an unclosed bag). `./revolve build simulator` records the hash of that source
tree next to the install (STAMP); every launch compares it with the source on disk.

  hash_tree(dir) -> sha256 hex of what colcon installs from the package dir (INSTALLED: the python package, config/,
                    launch/, resource/, setup.py, package.xml, setup.cfg), path and bytes, in path order. Tests, caches,
                    dot-directories and egg-info never count: running the tests must not make an install look stale.
  problem(repo)  -> None when the install matches (or is absent: "not built" is reported elsewhere, or the check is
                    overridden with REVOLVE_ALLOW_STALE_SIM=1), else one line saying what to do
  stamp(repo)    -> record the source's hash as the install's (a hand-built install; build.sh does this after a build)
  python3 sim_guard.py hash DIR      prints hash_tree(DIR)
  python3 sim_guard.py stamp REPO    stamp(REPO)

Pure standard library: build.sh runs it with the host's python3."""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

STAMP = "revolve_sim.source.sha256"
SOURCE = Path("components") / "simulator" / "ros" / "revolve_sim"       # the colcon package
INSTALLED = ("revolve_sim", "config", "launch", "resource", "setup.py", "package.xml", "setup.cfg")
INSTALL = Path("ThirdParty") / "ros_gz_ws" / "install"
OVERRIDE = "REVOLVE_ALLOW_STALE_SIM"


def _skipped(rel: Path) -> bool:
    return (any(part.startswith(".") or part == "__pycache__" or part.endswith(".egg-info") for part in rel.parts)
            or rel.suffix == ".pyc")


def hash_tree(root) -> str:
    root = Path(root)
    h = hashlib.sha256()
    files = set()
    for name in INSTALLED:
        p = root / name
        files |= {p} if p.is_file() else {q for q in p.rglob("*") if q.is_file()}      # rglob of a missing dir: nothing
    for p in sorted(files):
        rel = p.relative_to(root)
        if not _skipped(rel):
            h.update(rel.as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()


def stamp(repo) -> str:
    """Write the hash of the source as the install's stamp -> the hash. SystemExit when there is no install."""
    repo = Path(repo)
    if not (repo / INSTALL).is_dir():
        raise SystemExit(f"no simulator install at {repo / INSTALL}: ./revolve build simulator")
    digest = hash_tree(repo / SOURCE)
    (repo / INSTALL / STAMP).write_text(digest + "\n")
    return digest


def problem(repo) -> str | None:
    repo = Path(repo)
    install = repo / INSTALL
    if not install.is_dir() or os.environ.get(OVERRIDE) == "1":
        return None
    fix = f"rebuild with ./revolve build simulator (or set {OVERRIDE}=1 to run it anyway)"
    stamp = install / STAMP
    if not stamp.is_file():
        return f"the simulator install {install} has no source stamp ({STAMP}): it predates the check or is incomplete; {fix}"
    built, now = stamp.read_text().strip(), hash_tree(repo / SOURCE)
    if built != now:
        return (f"the installed revolve_sim does not match the source in {repo / SOURCE} (built from {built[:12]}, "
                f"source is {now[:12]}): the container would run old code; {fix}")
    return None


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("hash", "stamp"):
        sys.exit("usage: sim_guard.py hash DIR | stamp REPO")
    print(hash_tree(sys.argv[2]) if sys.argv[1] == "hash" else stamp(sys.argv[2]))
