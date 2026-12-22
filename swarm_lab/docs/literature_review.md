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

### Closest work, found after the first run
| Paper | What it already shows *(search)* | What it leaves open |
|---|---|---|
| *Seeing the Facts Is Not Enough*, [2609.32802](https://arxiv.org/abs/2609.32802) | Pre-registered fault injection in a four-agent pipeline on math problems, four open-weight models. One planted false step cut one model from 0.444 to 0.231. Giving the next agent the original problem recovers most of the loss | A linear message pipeline. No persistent shared artifact, no tests, no merge |
| *Dependency Fabrication in Repository Deployment Agents*, [2611.23305](https://arxiv.org/abs/2611.23305) | Agents facing a dependency they cannot obtain usually build a stand-in. Rules against it reduce this but do not stop it, and harnesses mostly count the run as a success | The dependency is missing, not wrong. Single agents |
| *Update from Hell*, [2608.30300](https://arxiv.org/abs/2608.30300) | Agents fix the first site of a breaking change and miss downstream ones | A known upgrade, not a silent fault |
| *Do Coding Agents Catch Their Own Bugs?*, [2611.01181](https://arxiv.org/abs/2611.01181) | Title and listing only | Not read |
| Airlock, [2611.06727](https://arxiv.org/abs/2611.06727) | On an alert, follows a provenance graph forward to isolate tainted actions. Contrasts itself with offline repair | What happens to work that was adapted to the fault, once the source is repaired |

So these parts are **not** new: planting an upstream fault in a chain of agents, agents preferring a workaround to a report, and containment by provenance. The behaviour is also old in human software, where it is called bug-for-bug compatibility.

### What may be left
The unanswered question is narrower: in a shared code base with a merge gate, how much accepted downstream work was *changed to fit* a faulty dependency, and what does that work do after the dependency is repaired? SwarmLab measures it by regrading the same code on the faulty and the corrected base, and by regrading each edit before and after.

Not finding this in a limited search is weak evidence that it is new. Read Airlock, OrchestraBench and 2609.32802 in full before claiming anything.

## Acyclic's Swarmbench, as far as it can be seen from here
Search extracts of an [example page](https://acyclic.dev/evals/examples/oscar-hundreds-of-agents) describe one task: 236 agents move django-oscar from Django 1.11 to 4.2. It is graded by 935 hidden tests behind a static gate, and 795 passed (85%). The page says hidden test names are private. The search summaries describe the benchmark as measuring delegation and how early agents start on work they expect to need. No public dataset, grader or single-agent control for that example was found. Two unrelated papers also use the name SwarmBench (2505.04364 and 2608.30661).
