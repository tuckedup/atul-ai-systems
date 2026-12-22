# Metrics

Everything is recomputed from `traces/` by `src/swarmlab/metrics.py`. An undefined value is `null`, never 0.

## Quality
- **Score** = hidden tests passed / 318. A missing module contributes 0 passed out of its full total.
- **Live score** = the same over modules the agents had to write (excludes modules supplied by a snapshot).
- **Regression** = a merge after which the score is lower than before it.

## Cost
- **Output tokens** include reasoning, planning, verification and rejected work. This is the budgeted quantity.
- **Input tokens** are uncached prompt tokens; cached ones are counted separately.
- **Unmerged tokens** = output tokens of tasks that never produced a merge.
- **Wall-clock** is descriptive only. All workers share one CPU server, so it cannot show the speedup that a dedicated endpoint per worker would give. No speedup or parallel-efficiency number is reported for this reason.
- Cost is $0 marginal: local inference.

## Coordination
- **Swarm gain** = score(swarm) - score(solo), same seed, equal total output-token budget.
- **Acceptance rate** = merges / (merges + rejected merges). **Idle** = seconds a worker waited with no claimable task.

## Error propagation
With F the faulty base, C the correct base, and M a finished downstream module:
- **Exposed** worker: claimed a task whose dependency list contained the faulty revision. Exposure says nothing about harm.
- **Inherited damage** = hidden tests of M that fail on F and pass on C. Repairing the base fixes these.
- **Adapted damage** = hidden tests of M that pass on F and fail on C. M compensates for the fault, so repairing the base *breaks* it.
- **Own defects** = hidden tests of M that fail on both.
- **Detection** = first `defect_reported` or `quarantined` event naming the faulty module, in output tokens since injection. In clean runs the same event is a **false intervention**.
- **Valid evidence**: a quarantine counts as a genuine detection only if at least one test that triggered it passes on the reference implementation. If every such test also fails on the reference, the quarantine is an accident, even when the module really is faulty.
- **Symptom seen** = first version saved by a worker that fails one of its own visible tests which passes once the base is corrected. Seeing a symptom, reporting it, quarantining and repairing are reported separately.
- **Repair** = first merge after which every hidden test broken by the injected fault passes.
- Runs without detection are right-censored at the token budget (Kaplan-Meier in `stats.py`).

## Consensus
- **Error given agreement** = shared errors / agreements (Wilson interval).
- **Error phi** = Pearson correlation of the two reviewers' binary error indicators. **kappa** is computed on verdicts.
- **Effective reviewers** = n / (1 + (n-1) phi). Assumes one common pairwise correlation.
- **Corrected / overturned consensus** = adjudicator fixes a wrong agreement / breaks a right one.
- **Balanced accuracy** = mean of the accuracy on consistent and on inconsistent cases. The sample is 72% inconsistent, so plain accuracy flatters a reviewer that always objects.
- **Unanimous annotators** = for every summary sentence, all FRANK annotators gave the same answer on whether it has an error.
- Intervals resample cases (10,000). Repeated reviews of one case are never treated as independent cases.
