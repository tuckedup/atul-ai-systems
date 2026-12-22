# Limitations

Read this before quoting any number.

## What the setup cannot show
1. **One weak worker model.** gpt-oss-20b, quantized, low reasoning effort, on four CPU cores. A stronger model may notice faults this one builds on, or make subtler ones.
2. **One small custom task family.** PolyConf is seven modules written for this study. Its shape (one base module, six dependents) was chosen because it lets errors spread. It is not a sample of real software work.
3. **The fault is planted.** Results describe what happens *given* a silent fault in an accepted base. They say nothing about how often that happens. One fault type was used in the main runs.
4. **One seed per comparison.** Patient Zero has one complete block of three planned, and one agent versus four has one pair of two planned. Seed-level comparisons are descriptive, and no significance is claimed for them.
5. **Wall-clock time is not evidence of speed.** All workers share one CPU server, so parallel workers slow each other down. No speedup is reported. Development checks also ran on the same machine during some runs, which affects time but not token counts.
6. **Seeds do not make runs repeatable.** Matched runs start from identical repositories, but the model's sampling differs between arms from the first token. A difference between one clean and one faulty run mixes the fault's effect with sampling noise.

## What the measurements miss
7. **Hidden tests are written by the same author as the spec.** They were checked against a reference implementation, but not by a second person.
8. **The base-swap test only sees behaviour that hidden tests cover.** Damage in untested behaviour is invisible.
9. **The containment arm changes several things at once:** verification, quarantine, repair and rechecks. Its net effect cannot be split between them.
10. **The verifier uses the same model as the workers.** It can share their blind spots.
11. **The token limit was not hard in the main runs.** It is checked before each call, and calls already in flight can each spend up to what was left when they started. Overshoot differs by run (9% in `pz-E-fault-s1`, 78% in `pz-F-fault-s1`), so arms did not consume equal compute. A single agent cannot overshoot this way, so in the solo comparison only the team went over. Engine v3 fixes this and was not used for any result here. `results/table.md` shows actual use, and the score at the last merge inside the plan as a sensitivity check.

## Not executed
- Configuration B (one agent with parallel tool calls) and D (planner plus workers).
- 8 and 16 workers. The server has four slots.
- Equal wall-clock and equal monetary-cost comparisons.
- Any run of ProgramBench, Swarmbench, FrontierSWE or Agensh.
- Any hosted or proprietary model.
- A replication by someone else.

## Literature
Most papers were seen only as search extracts, because arxiv.org is blocked here. See `literature_review.md`.
