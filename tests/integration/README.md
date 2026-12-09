# tests/integration
The manager loop against stub components: `./revolve test manager` (with the manager's unit tests) or
`./revolve test integration`. stub_revolve.py stands in for ./revolve (REVOLVE_CLI; REVOLVE_STUB=<script.json> scripts it), so the commands of each step fake their work; the manager, the step
processes, the wrapper's status files, stall kill, retry, stop and kill + resume are real. Needs no Docker, GPU or simulator.
Runs under runs/mt_*/ and runs/manager_tests/ (git-ignored).
