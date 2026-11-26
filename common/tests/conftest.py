from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SPECS = REPO / "specs"


@pytest.fixture(autouse=True)
def _sim_guard_off(request, monkeypatch):
    """CPU tests drive fake sims: the simulator install on this machine (stale or not) must not decide them."""
    if "gpu" not in request.keywords:
        monkeypatch.setenv("REVOLVE_ALLOW_STALE_SIM", "1")
