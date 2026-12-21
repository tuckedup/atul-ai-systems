# Decisions

Architecture decisions with their alternatives are in `docs/architecture.md`. Protocol changes are in `docs/experiment_protocol.md` under *Deviations*. This is the short log.

| # | Decision | Why | Cost of being wrong |
|---|---|---|---|
| 1 | Branch `claude/beautiful-allen-dttyin`, not `research/swarm-lab` | The session is only allowed to push to its assigned branch | None; rename at will |
| 2 | Local gpt-oss-20b on CPU | No credentials, hosted endpoints blocked, $0 limit. The brief forbids swapping in a proprietary model | Small n and a weak worker. Findings may not hold for stronger models |
| 3 | Own small engine, not Agensh | Agensh needs systemd with cgroup v2 and several containers per worker, and memory is already full of model weights | Results say nothing about Agensh |
| 4 | Own benchmark (PolyConf), not ProgramBench or Swarmbench | ProgramBench test archives are on a blocked host. Swarmbench tasks could not be found | No external comparability |
| 5 | Patient Zero first, consensus second | Asked for in the brief, and the strongest question at this budget | Less data on solo versus swarm |
| 6 | Fix total output tokens, not time | Prior work shows most swarm gains appear when only time is fixed | Says nothing about latency, a swarm's best argument |
| 7 | Inject the fault into an accepted base module | Every branch starts from the same state, so the only difference is one file | Synthetic. Says nothing about how often such faults occur |
| 8 | FRANK labels for the consensus study | The original RouteBench records are private and local to the owner, and an adjudicator is not ground truth | Different task from RouteBench |
| 9 | Refuse remote endpoints that have no price configured | Otherwise a paid endpoint would silently count as free | One extra flag |
| 10 | Publish traces without raw model reasoning | The repository is public. Metrics do not use it; its hash and length are kept | A reader cannot check paraphrased reasoning without the raw file |
| 11 | One hard cap of six model hours, counted from 21:43 UTC and including the pilot | The protocol says "in total". The first queue script did not enforce it | Later Patient Zero blocks may be incomplete |
