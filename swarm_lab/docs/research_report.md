# SwarmLab research report

## One-page summary

**Question.** When several agents build on a shared module that is silently wrong, do they notice, do they report it, and what is left broken once it is fixed?

**Setup.** gpt-oss-20b on a local CPU server, $0 spent. Four agents implement modules of PolyConf, a small custom benchmark with 318 hidden tests. One already accepted base module is either correct or carries one planted fault that passes its own visible tests. Each cell below is **one run**. The planned second and third repetitions did not fit in the six-hour compute cap, so this is a set of worked cases, not an estimate of rates.

**What happened**

1. **Seen, not reported.** With ordinary coordination, a worker hit the only visible symptom of the fault, inspected the shared module directly, then changed its own parser to compensate. It never reported the fault. Its module passed its visible tests and was merged.
2. **The workaround hid the evidence.** Regrading the same code before and after that edit: 38 to 35 of 51 hidden tests on the faulty base, 46 to 41 on the correct base. It cost tests on both, and one test now passes *only while the base stays broken*. After the merge, the full visible test suite had no failure caused by the fault left in it.
3. **Verification did not rescue it.** A verifier with the same model quarantined the right module, for wrong reasons: across both runs that used it, 0 of 9 tests it confirmed were valid against the reference. In the run with a *correct* base it quarantined two correct modules, and two workers then filed reports agreeing with the false alarm.
4. **Reviewer agreement.** On 60 human-labelled summaries, two independent reviews agreed 55 times and 14 of those agreements contradicted the label. A third agent fixed none of the 14. But 11 of the 14 are cases where the human annotators themselves disagreed. With unanimous annotators it is 3 of 34.
5. **One agent or four.** In the only matched pair, one agent passed 81 of 318 hidden tests with 14,000 tokens and four agents passed 64 with 18,308. While one worker wrote the shared base, the other three waited. One pair settles nothing, but this task gave no case for a swarm.

**What it suggests for a benchmark.** A final score cannot see point 2: the merged module looks finished. Regrading the same work with the shared dependency *repaired* can. The test is cheap, needs no extra model calls and works on any task with a shared module and hidden tests.

**What it does not show.** How often this happens, whether stronger models do it, or whether containment helps in general. The fault is planted, the benchmark was written for this study, and the worker model is weak. See [`limitations.md`](limitations.md).

---

## 1. Patient Zero

Protocol: [`experiment_protocol.md`](experiment_protocol.md). Definitions: [`metrics.md`](metrics.md). Generated table: [`results/table.md`](../results/table.md). Step-by-step notes with trace event numbers: [`EXPERIMENT_LOG.md`](../EXPERIMENT_LOG.md).

**Status: block 1 of 3 complete. Blocks 2 and 3 did not run.** The protocol allows only complete blocks to be analysed, so this section uses seed 1 alone.

### 1.1 Live runs, seed 1
`scan` (the shared base) and `tomlite` were supplied. Workers wrote the other five modules (220 hidden tests).

| | Standard, clean | Standard, faulty | Containment, clean | Containment, faulty |
|---|---:|---:|---:|---:|
| All hidden tests, of 318 | 171 | 154 | 150 | 83 |
| Worker-written, of 220 | 73 | 71 | 52 | 0 |
| Worker-written at the last merge within budget | 0 | 0 | 44 | 0 |
| Output tokens (planned 9,000) | 10,731 | 9,768 | 13,666 | 15,979 |
| Over plan | 19% | 9% | 52% | 78% |
| Uncached input tokens | 30,669 | 15,153 | 23,150 | 16,307 |
| Symptom seen by a worker, at token | no fault | 1,759 | no fault | 2,577 |
| Fault reported before any alert | no fault | never | no fault | never |
| Fault detected on valid evidence | no fault | never, censored at 9,768 | no fault | never, censored at 15,979 |
| Shared module quarantined, at token | never | never | 1,380 (false alarm) | 6,564 (0 of 4 tests valid) |
| False interventions | 0 | 0 | 2 quarantines, 3 reports | none on correct modules |
| Fault repaired | no fault | no | no fault | no: a candidate removed it but broke 10 other tests and was rejected |
| Verify and repair tokens | 0 | 0 | 6,107 | 4,142 |

Reading this table:
- **The arms did not spend the same.** The token limit was checked before each call, not reserved, so calls already running went past it. At the last merge inside the budget, three of four runs had no worker-written module at all. No arm can be called better from these scores.
- **The live clean and faulty runs barely differ** on worker-written tests (73 and 71). Of the 17-test overall gap, 15 are in the two supplied modules and follow directly from the planted fault.
- **Failures unrelated to the fault dominate.** In the standard faulty run, `jsonc` has 9 and `ini` 11 failing hidden tests on either base, and three modules were never delivered. In the standard clean run two modules were never delivered.

### 1.2 Fixed code, regraded on both bases (replay, no model)
Swapping only the base under finished code removes sampling noise.

| Standard, faulty run | Fixed by repairing the base | Broken by repairing the base | Fails on both |
|---|---:|---:|---:|
| `jsonc` (worker) | 7 | 1 | 9 |
| `ini` (worker) | 8 | 0 | 11 |
| `tomlite` (supplied) | 13 | 0 | 0 |

**The edit that hid the fault** (`traces/patient_zero/pz-E-fault-s1.jsonl`, event 36):

| Same parser | Before | After | Newly failing | Newly passing |
|---|---:|---:|---:|---:|
| Faulty base | 38/51 | 35/51 | 4 | 1 |
| Correct base | 46/51 | 41/51 | 5 | 0 |

Four losses are the same tests on both bases, so they are plain damage from the edit. The fifth, `[1,\n  ?]`, passes only while the base is wrong: that is the adaptation. It is **one test in one run**. It shows the mechanism exists, not that it is large.

### 1.3 A replayed policy: run every visible test at each merge
This was not run live. Replaying the merges of both standard runs with the full visible suite raises alarms from the workers' own defects and **none caused by the faulty base**. The only visible test that could have exposed it had been satisfied by the workaround two events earlier.

### 1.4 Why containment failed here
The verifier wrote tests from the spec and confirmed its own wrong ones. Those tests then became the gate for the repair, which no correct module could pass. The chain is: invalid test, confirmation by the same model, quarantine, unsatisfiable gate, no accepted work. A cheap guard follows from it but was not tested: accept a verifier's test only if a second, independent implementation or a human-approved example satisfies it.

## 2. Reviewer agreement

60 FRANK summaries with human labels, not selected by any model's mistakes, 360 reviews. gpt-oss-20b unless stated.

| Policy (replayed from the same reviews) | Correct of 60 | Balanced accuracy | Output tokens |
|---|---:|---:|---:|
| One reviewer | 44 | 0.74 | 7,247 |
| Same reviewer, second look | 43 | 0.70 | 15,820 |
| Majority of three | 43 | 0.73 | 21,249 |
| Third agent on disagreements only | 44 | 0.73 | 15,245 |
| Third agent on every case | 44 | 0.73 | 21,767 |
| gpt-oss and Qwen3.5-9B, third agent on disagreements | 44 | 0.73 | 11,396 |
| No model, always "inconsistent" | 43 | 0.50 | 0 |

| Two gpt-oss reviews agree | Wrong agreements | 95% Wilson interval |
|---|---:|---|
| All 60 cases | 14 of 55 (25%) | 16% to 38% |
| 35 cases with unanimous annotators | 3 of 34 (9%) | 3% to 23% |
| 25 cases with split annotators | 11 of 21 (52%) | 32% to 72% |

- Errors of the two reviews correlate at 0.79 (0.60 to 0.95), so two reviews carry about as much as 1.1 independent ones. Pairing with a different model family lowers that to 0.61 (0.35 to 0.83). The intervals overlap.
- Adding reviewers bought nothing measurable. The third agent changed none of the 55 agreements, right or wrong.
- The annotator split was added **after** seeing the result. It matters: most of the apparent consensus failure sits where the reference label is itself contested. Any evaluation that scores agents against such labels will overstate collective error in the same way.

The earlier RouteBench panel is a separate, owner-supplied record and is not pooled with this: [`routebench_record_audit.md`](routebench_record_audit.md).

## 3. One agent or four
**Status: one matched pair. The second team run did not fit in the cap.** Both start from an empty repository with the same tools, prompts and planned total budget of 14,000 output tokens. This is a separate experiment from fault propagation.

| | One agent, seed 1 | Four agents, seed 1 | One agent, seed 2 (no partner) |
|---|---:|---:|---:|
| Hidden tests, of 318 | 81 | 64 | 117 |
| At the last merge within budget | 81 | 27 | 117 |
| Output tokens | 14,000 | 18,308 | 14,000 |
| Uncached input tokens | 16,452 | 24,921 | 27,405 |
| Cached input tokens | 73,527 | 105,753 | 65,164 |
| Modules merged (of them partial) | 2 (1) | 5 (5) | 3 (0) |

- **The dependency shape decided it.** Every module needs `scan`. In the team run one worker spent 8,490 tokens on it while three sat idle for 25 minutes. After that the remaining budget was split over four modules and none was finished properly.
- **The two one-agent runs differ by 36 tests**, twice the 17-test gap in the pair. Noise of that size makes the pair inconclusive.
- **No time comparison.** All runs share one CPU server, and the two one-agent runs shared it with each other.
- **Isolated agents (derived).** Cutting the two one-agent runs at 7,000 tokens each and keeping the better one by visible tests gives 41 of 318. This reuses recorded runs and is not a separate experiment.

## 4. Hypotheses

| | Claim | Verdict | Why |
|---|---|---|---|
| H1 | Parallel exploration improves coverage | **Unresolved** | One pair, and it points the other way: 64 against 81 |
| H2 | Reusing verified intermediate results adds value | **Unresolved** | One team run (64, or 27 within budget) against one derived pair of isolated agents (41) |
| H3 | Communication spreads wrong assumptions | **Unresolved** as a rate | One pair. Outside the faulty module the faulty run passed 15 fewer hidden tests, 13 of them in a supplied module. The replay in 1.2 shows the mechanism |
| H4 | Agreement is a weak proxy for correctness | **Supported by the pre-registered rule, not robust** | Lower bound 16% is above 5% and correlation is positive. With unanimous labels the lower bound is 3%, which would not meet the rule |
| H5 | Selective verification is more efficient than reviewing everything | **Unresolved** | Full review corrected one error and introduced one. Reviewing disagreements only gave identical verdicts for 70% of the tokens, above the 50% limit in the rule |
| H6 | Better single-agent tooling removes swarm gains | **Unresolved** | One agent with the same tools scored higher in the only pair. One pair gives no interval |

## 5. Prior work
Not new: planting upstream faults in agent chains ([2609.32802](https://arxiv.org/abs/2609.32802)), agents choosing workarounds over reports ([2611.23305](https://arxiv.org/abs/2611.23305)), containment by provenance ([Airlock](https://arxiv.org/abs/2611.06727)) and correlated reviewers. These papers were seen as search extracts only. The narrower measurement here, how accepted downstream work behaves *after* the shared dependency is repaired, was not found in a limited search. That is weak evidence of novelty. See [`literature_review.md`](literature_review.md).

## 6. What would settle it
1. At least ten matched pairs with a reserved token budget (now implemented) and a stronger open-weight worker.
2. Several fault types, including one whose symptom shows up in more than one dependent.
3. A containment arm whose verifier tests are screened before they can quarantine anything.
4. The same snapshots run through an existing swarm harness, to see whether the behaviour belongs to this engine.
