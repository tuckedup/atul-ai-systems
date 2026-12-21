# Literature review

**How far this was checked.** arxiv.org, acyclic.dev, cursor.com and zefancai.com are blocked in this environment. Only the two Anthropic posts and the Agensh, ProgramBench, Acyclic SDK and FRANK repositories were actually read. Every other claim below comes from web-search extracts of the paper and is marked *(search)*. Methodology sections were not read, so re-check numbers before quoting them. Per-item status is in `references.json`.

## Does a swarm beat one agent?
| Source | Status | Claim |
|---|---|---|
| Agensh README | vendor claim; code read | Mean of the five hardest ProgramBench tasks: 19.31% with 1 agent, 28.78% with 128, same six-hour deadline. That comparison equalizes **time, not compute**. Version 1.5 equalizes agent-hours (1 x 96 h versus 16 x 6 h) and still reports a better frontier. |
| Anthropic research system | vendor claim; read | +90.2% on an internal breadth-first research eval. Uses about 15x the tokens of chat, and token use alone explains 80% of BrowseComp variance. Says most coding tasks are less parallelizable. |
| Anthropic C compiler | vendor case study; read | 16 agents, about $20,000, no single-agent control. All agents hit the same kernel bug and overwrote each other until a GCC oracle split the work. |
| Tran and Kiela, 2604.02460 | preprint *(search)* | At equal thinking tokens a single agent matches or beats multi-agent on multi-hop QA. |
| CooperBench | ICLR 2026 *(search)* | Two cooperating agents succeed about 30% less often than one agent doing both tasks. |
| Vals Swarm Speed | third party *(search)* | At equal time a team of four scores about the same as one agent, faster, for 3.2x the tokens. |
| Kimi K2.5 | vendor report *(search)* | Up to 4.5x lower latency on wide search. |

The pattern: gains appear when time is fixed and compute is not. They shrink or reverse when tokens are fixed. That is why this project fixes total tokens.

## Do errors spread?
- *Towards a Science of Scaling Agent Systems* (preprint, *search*): error amplification of 17.2x for independent agents and 4.4x under central coordination (figures from v1).
- STALE, 2609.25396 *(search)*: patches that pass alone and fail together, because one agent changed something another relied on.
- MAST (NeurIPS 2025, *search*): 14 failure modes; one of its three categories is task verification.
- *Nine Judges, Two Effective Votes* (NeurIPS 2026 listing, *search*): nine judges carry about 2.18 independent votes. *Agreement Overstates Evidence* *(search)*: ten judges, about 3.51.

## What is already covered, and what is left
Patient Zero is **not** a new idea as a whole:

| Ingredient | Already done by |
|---|---|
| Matched clean and changed continuations from one saved state | SWE-Shift (single agents, legitimate workspace updates) |
| Injected faults and how far they spread ("cascade radius") | OrchestraBench, MAS-FIRE |
| Selective containment using a provenance graph | Airlock |
| Models of error cascades | From Spark to Fire, REPA |
| Correlated reviewers, effective votes | Nine Judges, Agreement Overstates Evidence |

What I did not find in these searches is a measurement of what happens to downstream work **after the original error is fixed**. When a worker silently compensates for a faulty dependency, repairing the dependency breaks the worker's module. SwarmLab measures this by regrading each finished module against both the faulty and the corrected base. Not finding it in a limited search is weak evidence of novelty. Check Airlock and OrchestraBench in full before claiming it.
