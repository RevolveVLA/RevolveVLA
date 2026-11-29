"""docker SDK helpers for the host-side launchers, and the one definition of the container labels.

Every launcher labels what it starts so a sweep can find it again. The keys live here so there is one spelling of each:
`COMPONENT` says which component owns the container, `JOB` carries the job id inside that component, and `LAUNCH` is a
per-call tag `run()` uses to clean up a container docker created but could not start. The dataset launcher drives the
docker CLI instead of this SDK and writes `COMPONENT`'s key inline; keep the two in step.
"""
from __future__ import annotations

import uuid

COMPONENT = "revolve.component"     # which component owns the container
JOB = "revolve.job"                 # the job id within that component
LAUNCH = "revolve.launch"           # per-call tag, for cleaning up a container that could not start


def run(dk, image, command=None, **kw):
    """dk.containers.run(detach=True) that removes the container when docker created it but could not start it
    (containers.run = create + start: e.g. "nvml error: gpu requires reset" left a created container behind)."""
    import docker
    tag = uuid.uuid4().hex
    kw["labels"] = {**(kw.get("labels") or {}), LAUNCH: tag}
    kw.setdefault("detach", True)
    try:
        return dk.containers.run(image, command, **kw)
    except docker.errors.APIError:
        for c in dk.containers.list(all=True, filters={"label": f"{LAUNCH}={tag}"}):
            try:
                c.remove(force=True)
            except docker.errors.APIError:
                pass
        raise
