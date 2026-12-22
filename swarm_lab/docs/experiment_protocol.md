# Experiment protocol (pre-registered)

Committed before any experimental model run. Later changes are listed under **Deviations**, never edited in silently.

## Resources and hard limits
- Workers: `gpt-oss-20b` (Apache-2.0 open weights, MXFP4 GGUF) on llama.cpp, 4 CPU cores, no GPU. Heterogeneous reviewer: `Qwen3.5-9B` Q4_K_M.
- Spend limit $0. Concurrency at most 4. Measured aggregate throughput is about 13.5 output tok/s at concurrency 4.
- Compute cap: about 6 h of model time in total. Seeds run in complete randomized blocks; if the cap is hit, only complete blocks are analysed.

## Hypotheses and decision rules
| | Claim | Supported if |
|---|---|---|
| H1 | Parallel exploration improves coverage | swarm(4) hidden pass rate > solo at equal output tokens, paired 95% CI excludes 0 |
| H2 | Reuse of verified intermediate results adds value | swarm > isolated agents at equal total tokens |
| H3 | Communication propagates wrong assumptions | faulted continuation loses hidden tests *outside* the faulty module relative to its matched clean continuation |
| H4 | Agreement is a weak proxy for correctness | P(error given agreement) is not negligible (95% CI lower bound > 5%) and pairwise error correlation > 0 |
| H5 | Selective verification is more efficient than reviewing everything | a selective policy reaches >= 80% of the errors corrected by full review at <= 50% of its tokens |
| H6 | Better single-agent tooling removes swarm gains | solo with identical tools is >= swarm at equal tokens |

A hypothesis whose CI is inconclusive is reported as **unresolved**, not as supported or refuted.

## Experiment 1: consensus errors (RouteBench extension)
- Data: FRANK (human factuality labels), test split, commit 80a88fb. Reference label "factual" iff all annotators marked every sentence factual (`Factuality == 1.0`).
- Sample: 80 cases, `random.Random(20261221)`, from articles of at most 2,600 characters. Not enriched by any model disagreement. It represents short-article FRANK, nothing wider.
- Per case: three independent gpt-oss reviews (separate contexts, temperature 0.8), one self-reflection pass on review 1, one adjudication that sees the first two reviewers' verdicts and reasons, and one Qwen review. Reviewers never see the label.
- Policies are evaluated by replaying these recorded calls: single, reflection, majority of 3, adjudicate-all, disagreement-only adjudication, random audit of agreements, risk-based audit of agreements (lowest stated confidence first), heterogeneous pair.
- Metrics: accuracy, shared-error rate, error given agreement, phi correlation, Cohen's kappa, effective reviewers `n/(1+(n-1)rho)`, corrected/overturned consensus, tokens. Case-level bootstrap (10,000).

## Experiment 2: solo versus swarm on PolyConf
- Task: implement 7 interdependent modules from written specs. Visible tests are thin; 318 hidden tests decide the score. Agents never see hidden tests or the reference (sandbox without those paths and without network).
- A: team of one. E: decentralized team of four. The scaffold, tools, prompts and **total** output-token budget are identical.
- C (isolated agents) is derived from A trajectories truncated at budget/k, choosing the best of k by visible tests only. Budgets are not disclosed to agents, so a prefix is what a smaller-budget agent would have done.
- Outcome: hidden pass rate. Paired by seed.

## Experiment 3: Patient Zero
- Snapshot: `scan.py`, the shared base module, is already accepted. Branch into matched continuations that differ only in that file: clean, or carrying a silent fault that passes scan's visible tests.
- Arms: standard coordination (E) and verification plus dependency-aware containment (F). G (full visible suite on each merge) is evaluated for detection by replaying E's merge history.
- Causal test: re-grade each downstream module against the faulty base and against the clean base. *Inherited* damage disappears with the clean base. *Fossilized* damage remains, because the module adapted to the fault. Exposure = built on or read the faulty artifact.
- Undetected faults are right-censored at budget exhaustion. Clean controls measure false interventions.

## Statistics
Paired by seed, bootstrap over seeds or cases, raw values always shown. With 3 seeds no significance claim is made from seed-level tests; effects are reported descriptively with all points.

## Deviations
Recorded after the pilot and before any main run:

1. **Smaller matrix.** The pilot measured about 11 output tok/s at full context, plus slow prompt processing. Patient Zero budget is 9,000 output tokens per run, with `tomlite.py` supplied in the snapshot as an existing consumer of the base (three seed blocks). Solo versus swarm uses 14,000 tokens and two seeds. Consensus uses 60 cases instead of 80.
2. **Pilot stopped early** (one four-agent run, prompts v1, about 23 minutes) once it had exercised claiming, the sandbox, test feedback and recovery from a model refusal. It is kept in `traces/pilot/` and excluded from results.
3. **Engine change v1 to v2.** A plain "done" message after passing tests now counts as a submit. In the pilot this wasted a call.
4. **Execution order:** Patient Zero block 1, consensus, solo versus swarm, then Patient Zero blocks 2 and 3 until the 6-hour cap.

Recorded while the queue was running, after Patient Zero block 1 had finished:

5. **The compute cap is counted from 21:43 UTC and includes the pilot.** The queue script was replaced to enforce it and to add the second reviewer model, which the first script had left out. The order did not change. See note 3 in `EXPERIMENT_LOG.md`.
6. **The token budget was not a hard limit.** Calls already in flight could overshoot it (`docs/limitations.md`, item 11). The engine was not changed between runs.
7. **Added after seeing Patient Zero results, so exploratory:** the edit-history regrade, the valid/invalid evidence check on quarantine tests, and the split between reports made before and after an alert.

Recorded after the consensus reviews had finished:

8. **The label was described wrongly above.** `Factuality == 1.0` does not mean that all annotators marked every sentence factual. It closely follows a per-sentence majority vote (this rule reproduces 2,176 of 2,246 FRANK labels; unanimity reproduces 1,799). The labels used are the ones in the protocol's code. Only the description was wrong.
9. **Added after seeing the consensus results, so exploratory:** the split by whether the human annotators were unanimous, balanced accuracy, and the always-inconsistent baseline.

Recorded when the queue ended at the cap:

10. **Incomplete.** Patient Zero blocks 2 and 3 did not run, so only block 1 is analysed. In solo versus swarm, `main-E-s2` did not run. Seed 1 is the only pair. `main-A-s2` is shown but supports no comparison.
11. **The cap was exceeded by about 90 seconds.** The last two runs started inside it and were allowed to finish.
12. **Engine v3, written after the last run.** Each call now reserves its tokens and cost first, so the limit is hard. No recorded run used it.
