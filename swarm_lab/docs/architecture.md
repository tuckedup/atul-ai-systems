# Architecture and decision record

```text
            +----------------------- controller (deterministic) ------------------------+
 board      | dependency-aware claims, leases | merge gate | quarantine | event log       |
   ^        +-----------------------------------------------------------------------------+
   | claim / notes / defects        | proposed module            | every call, tool, merge
 worker 1..N: own context, own git worktree, own tool loop --> bubblewrap sandbox
                                    |
             OpenAI-compatible endpoint (llama.cpp here; vLLM or hosted works unchanged)
```

- The model proposes, the controller decides. A worker can only ever change the module it claimed.
- One `Budget` object is shared by all workers of a run. Planning, review, retries and communication all draw on it.
- `n_agents=1` is the solo baseline. It is the same program, so a difference comes from coordination and not from scaffolding. Agensh makes the same choice.
- Agent code runs in bubblewrap with no network, no environment variables and no host paths. Hidden tests and the reference are never mounted.
- `traces/*.jsonl` contains the source of every merge. `metrics.py` rebuilds the repository from the log and fails if the result differs from the recorded final state.

## Decision: a small purpose-built engine instead of an existing framework
| Option | Finding | Verdict |
|---|---|---|
| Agensh | Needs systemd with cgroup v2 (this container has cgroup v1), Gitea, Mattermost and several containers per worker, and a Responses-style gateway. The 12.5 GB model leaves about 1 GB free. | Not runnable here. Its design (peer claims, team-of-one control) was followed. |
| Acyclic SDK | Pre-release Rust/Bazel fork-join harness. Contains no Swarmbench tasks or graders. | Not needed for this question |
| LangGraph (already used by ForgeCode), OpenHands, CORAL | Would hide the merge and claim events that are the object of study. OpenHands and CORAL were not evaluated hands-on. | Not used |

Consequence: results describe this engine. They do not describe Agensh or Acyclic's product.

## Decision: reuse from this repository
`aisys-core` was reviewed. Its modules import psycopg, LangGraph, OpenTelemetry exporters and scikit-learn, and its audit log targets a Postgres DSN. SwarmLab needs a runtime that works offline inside the sandbox host with no services, so it keeps to the standard library and does not import `aisys-core`. The ideas carried over are the append-only audit trail and the approve-before-merge gate. Nothing outside `swarm_lab/` is modified.

## Decision: benchmark
Swarmbench's tasks and graders could not be located. ProgramBench images are reachable on Docker Hub, but its test archives are on huggingface.co (blocked), and its tasks are run with frontier models for many agent-hours. PolyConf keeps the property that matters here, a shared base module that six others depend on, at a size a 20B model on four CPU cores can attempt.
