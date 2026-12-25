"""Test policies of the evaluation registry (policy plugins `frozen`, `noisy_expert`, `fumble`, `loose_grip`): bad policies that force the live recorder's
triggers. They replay the oracle's bag with the actions altered, so they run only under a live recorder (core/live.py)."""
from . import frozen, fumble, loose_grip, noisy_expert  # noqa: F401  (registers them)
