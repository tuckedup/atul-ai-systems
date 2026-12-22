# Evidence for Ram's three questions

**Draft. Not sent.** Everything in the note is backed by a committed trace or result file. It makes no claim about anyone's past work with swarms: add your own experience where you have it. Links are pinned to one commit, so they keep working.

## Short note

> Hi Ram,
>
> I ran a small fault-injection study instead of answering from opinion. Local gpt-oss-20b, one custom coding benchmark, mostly one run per condition, so treat these as worked cases and not rates.
>
> **1. Where was a swarm necessary?** I don't have a case where it was. In my one matched pair, a single agent passed 81 of 318 hidden tests on 14,000 tokens; four agents passed 64 on 18,300. Every module needed the same base, so three agents waited while one built it. I'd expect a swarm to earn its cost on wide, independent work or under a deadline, but I didn't test either.
>
> **2. Hardest problem, and what fell short?** A shared mistake that looks finished. I planted a silent fault in a module the others build on. One agent hit the symptom, looked straight at the shared module, then bent its own code to fit and never reported it. Its tests went green and it merged. That edit also hid the only visible symptom, so rerunning the full visible suite found nothing caused by the fault. A verifier using the same model didn't help: none of the 9 tests it confirmed were valid, and it quarantined two correct modules.
>
> **3. What should a swarm benchmark test?** What happens to accepted work after the thing it was built on gets repaired. Take the finished repository, swap in the corrected dependency, and regrade. Some failures disappear; code that adapted to the fault newly breaks. A final score shows neither. In my run it was 15 inherited failures and 1 adapted one in the agents' own code, so the effect is real but I can't say how large it usually is.
>
> One question: your SDK's delegation notes let an orchestrator guess, start dependent work, then keep, repair or discard it. When the guess was wrong and a child compensated for it without a file conflict, what catches that?
>
> Report: https://github.com/tuckedup/atul-ai-systems/blob/185e3693e84eb3a0744ea1b7bc13063a3584dd2c/swarm_lab/docs/research_report.md

## Results table

| Finding | Number | Kind | Evidence |
|---|---|---|---|
| Fault seen, never reported, worked around, merged | 1 of 1 standard faulty run | Live run | [Trace](https://github.com/tuckedup/atul-ai-systems/blob/185e3693e84eb3a0744ea1b7bc13063a3584dd2c/swarm_lab/traces/patient_zero/pz-E-fault-s1.jsonl), events 18 to 38; [log note 1](https://github.com/tuckedup/atul-ai-systems/blob/185e3693e84eb3a0744ea1b7bc13063a3584dd2c/swarm_lab/EXPERIMENT_LOG.md) |
| Effect of the workaround on the same parser | Faulty base 38 to 35 of 51; correct base 46 to 41 | Replay | [derived.json](https://github.com/tuckedup/atul-ai-systems/blob/185e3693e84eb3a0744ea1b7bc13063a3584dd2c/swarm_lab/results/derived.json), `edit_history` |
| Worker-written failures fixed / newly broken by repairing the base | 15 / 1 | Replay | [Report 1.2](https://github.com/tuckedup/atul-ai-systems/blob/185e3693e84eb3a0744ea1b7bc13063a3584dd2c/swarm_lab/docs/research_report.md) |
| Fault-caused alarms from the full visible suite at each merge | 0 | Replay | [derived.json](https://github.com/tuckedup/atul-ai-systems/blob/185e3693e84eb3a0744ea1b7bc13063a3584dd2c/swarm_lab/results/derived.json), `policy_replay` |
| Verifier tests that were valid | 0 of 9, two runs | Live run, checked against the reference | [Clean](https://github.com/tuckedup/atul-ai-systems/blob/185e3693e84eb3a0744ea1b7bc13063a3584dd2c/swarm_lab/traces/patient_zero/pz-F-clean-s1.jsonl) and [faulty](https://github.com/tuckedup/atul-ai-systems/blob/185e3693e84eb3a0744ea1b7bc13063a3584dd2c/swarm_lab/traces/patient_zero/pz-F-fault-s1.jsonl) traces |
| Correct modules quarantined on a correct base | 2 | Live run | [Log note 5](https://github.com/tuckedup/atul-ai-systems/blob/185e3693e84eb3a0744ea1b7bc13063a3584dd2c/swarm_lab/EXPERIMENT_LOG.md) |
| One agent against four, planned equal budget | 81 against 64 of 318; 81 against 27 within budget | One live pair | [Table](https://github.com/tuckedup/atul-ai-systems/blob/185e3693e84eb3a0744ea1b7bc13063a3584dd2c/swarm_lab/results/table.md) |
| Two agreeing reviewers wrong against the label | 14 of 55; 3 of 34 where annotators were unanimous | 60 public cases | [summary.json](https://github.com/tuckedup/atul-ai-systems/blob/185e3693e84eb3a0744ea1b7bc13063a3584dd2c/swarm_lab/results/consensus/summary.json) |

## Before you send it
- The study was built and run by an AI coding agent under your direction. Say so if asked, or up front if you prefer.
- Read event 23 to 38 of the first trace yourself. It is the whole argument and takes two minutes: `python3 scripts/replay.py traces/patient_zero/pz-E-fault-s1.jsonl`.
- Do not say "swarms are worse", "agents usually hide faults" or "nobody has measured this". The evidence supports none of these. The nearest prior work is in [literature_review.md](literature_review.md).
- The claim about Acyclic's SDK comes from `delegation.md` in their public repository at `b9fab6c`. It is a question. No defect in their product was tested for or found.
- Your private RouteBench panel is left out. Its summary is in [routebench_record_audit.md](routebench_record_audit.md), as owner-supplied figures.
