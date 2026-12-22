# SwarmLab

**When a shared mistake is found and fixed, how much of the work built on it stays broken?**

SwarmLab runs a real swarm of open-weight agents on a multi-module coding task, plants a silent fault in a module they all depend on, and measures who notices, who works around it, and what survives the repair. It also compares one agent with four at the same planned token budget, and measures how often agreeing reviewers are wrong together.

Results: [`docs/research_report.md`](docs/research_report.md), with a one-page summary at the top. Generated table: [`results/table.md`](results/table.md).
Read [`docs/limitations.md`](docs/limitations.md) before quoting a number. This is a small study on one 20B model, one custom benchmark (PolyConf) and one planted fault. It is not a Swarmbench, ProgramBench or Agensh result, and it is not affiliated with Acyclic Labs.

## Start
```bash
make setup
```
| Command | Does | Needs a model |
|---|---|---|
| `make inspect` | Shows what this machine can run | no |
| `make test` | Mock-model tests and checks on recorded traces | no |
| `make report` | Rebuilds every number and the dashboard from traces | no |
| `python3 scripts/replay.py TRACE` | Replays a recorded run | no |
| `make serve` | Starts the local model server | yes, 13 GB RAM |
| `make solo` / `make swarm` | One run with one / four agents | yes |
| `make matched` | One agent against four, equal budget | yes |
| `make patient-zero` | Fault-injection matrix | yes |
| `make all` | Everything in the pre-registered order, six-hour cap, resumes | yes |

`make report`, then open `dashboard/index.html`.

## How it works
- Workers claim modules from a dependency-aware board, each in its own git worktree, and call tools in a sandbox with no network, credentials or hidden tests.
- A deterministic controller merges. Models only propose.
- All agents in a run draw on **one** token budget. Four agents never get four times the compute.
- Traces hold every accepted version, so the repository and all metrics can be rebuilt without a model.
- Default spending limit is $0. Remote endpoints are refused unless you give their prices and a limit.

| Where | What |
|---|---|
| `benchmarks/polyconf/` | Seven module specs, 22 visible tests, 318 hidden tests, faults |
| `src/swarmlab/` | Engine, board, sandbox, budget, metrics, statistics |
| `experiments/` | Runners, consensus study, analyses derived from traces |
| `docs/` | Protocol (written before the runs), metrics, literature, architecture, comparison, reproduction |
| `EXPERIMENT_LOG.md`, `DECISIONS.md`, `PROGRESS.md`, `NEXT_SESSION.md` | Working records |
