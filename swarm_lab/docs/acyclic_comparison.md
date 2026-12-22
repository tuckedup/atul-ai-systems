# How this relates to Acyclic Labs

**Unaffiliated.** Nothing here is an official Acyclic or Swarmbench result, and no score below is comparable to a leaderboard entry.

## What was and was not checked
- Read: the public [`acyclic-labs/sdk`](https://github.com/acyclic-labs/sdk) repository at `b9fab6c` (18 November 2026). It was read, not built or run.
- Not read: acyclic.dev (blocked here), the hosted Managed Agents product, and the Swarmbench task set or graders. They are not in the SDK repository. Search extracts of one example task are summarised in `literature_review.md`; they show hidden tests kept private, so the official benchmark could not be run.

## What the public code already does well
| Topic | Public SDK | SwarmLab |
|---|---|---|
| Unit of parallelism | Copy-on-write forks of a workspace, joined back | Git worktrees and a one-module merge gate |
| Solo control | `--topology single` (`docs/orchestrator-role.md`) | `n_agents=1` in the same engine |
| Stated goal | "Quality first, then latency; cost is not a goal" (`seed/delegation.md`) | Quality at a fixed **total** token budget |
| Join conflicts | Typed conflicts on file regions, names, metadata and renames. Dependencies recorded as observed, mutated or both (`kernel/rebase/mod.rs`) | Visible tests decide; every worker's dependency revisions are logged |
| Replay | Evaluation cases computed from settled turns (`docs/evals.md`) | Repository rebuilt from the event log |
| Published evals | Arena, 12 small tasks: cheap single model 11/12 at $0.36, raced 11/12 at $0.78 (`arena/evals/published/`). Their own report calls the first routed setup "not useful as shipped" | See `research_report.md` |

The arena table is a fair warning in Acyclic's own data: on easy tasks with tests, racing cost twice as much and landed the same 11 of 12. It is one run of 12 tasks, so it shows no more than that.

## Where Patient Zero fits
`delegation.md` tells an orchestrator it may use a **speculative fork**: "state a guess and start dependent work ... then keep, repair or discard work when results arrive."

Patient Zero measures the keep, repair or discard step when the guess was wrong and nobody noticed at the time. Three questions follow from the public design:

1. The rebase kernel records what a fork *observed*. That can show that a base changed after it was read. It cannot by itself show that the base was already wrong when it was read. Is that observed set used to find dependents when an accepted artifact is later rejected?
2. A child that compensated for a wrong base joins without any file conflict, because it touched a different file. Repairing the base then breaks it. What catches that?
3. Re-running all dependents after a repair is safe and expensive. Re-running those whose observed regions changed is cheaper. Is it sufficient?

These are questions. No defect in Acyclic's product was found or tested for.

## What would make a real comparison
Run the same PolyConf snapshots through the SDK's harness with `--topology single` and with forks, on one model, and report fault survival after join. That needs a Responses-compatible model endpoint and a Bazel build, neither attempted here.
