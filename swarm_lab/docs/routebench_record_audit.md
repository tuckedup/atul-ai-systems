# RouteBench consensus: record audit

**Correction.** The first version of this page said the records did not exist in the repository, and that is still true of Git. They exist on the owner's machine, in the RouteBench worktree under `.local/ai-panel-20261001-v1/`. The search from the cloud session could not see private local files.

## Status of the numbers below
**Owner-supplied, checked locally by the owner. The cloud session that built SwarmLab has not seen the underlying records.** According to the owner, the local check compared SHA-256 digests for all 60 blind packets and three review files, checked that case IDs were unique, matched saved verdicts to the reference mapping, and checked that quoted text appears in the source text. A quote being present does not show that it supports the claim.

Source documents, individual reviews, mappings and unpublished labels stay out of Git.

| Historical panel, 1 October 2026 | Count |
|---|---:|
| Distinct cases, from a previously inspected set of 240 | 60 |
| Selected because the baseline mismatched the reference | 42 |
| Selected as controls (baseline matched the reference) | 18 |
| First reads plus adjudications | 120 + 60 = 180 |
| First two readers agreed / disagreed | 47 / 13 |
| Agreements upheld / reversed / left uncertain | 42 / 4 / 1 |
| Upheld agreements matching / differing from the reference | 22 / 20 |
| Reversals that matched the reference | 4 of 4 (all from unsupported to supported) |

## What follows from it
- Of the 47 agreements, 25 differed from the reference: 20 upheld, 4 reversed, 1 left uncertain. (4 + 1 + 20 = 25.)
- **A policy that only escalates disagreements would have inspected none of those 25.**
- Adjudicating every case still left 20 of the 25 in place. In those 20, all three agents agreed with each other and not with the reference.

## What does not follow
- **Not an accuracy estimate.** 42 of 60 cases were picked because a baseline judge had already disagreed with the reference. The rate of shared error in ordinary data could be far lower.
- **Not proof of 25 agent mistakes.** A mismatch can also be a wrong or debatable reference label.
- **Model identity is as requested, not attested.** First readers GPT-6 Sol and GPT-6 Luna, adjudicator GPT-6 Astra, all requested at high effort. The records do not confirm what actually ran.
- **No solo comparison at equal budget** was run on this panel, and its costs were not supplied.

The new experiment in `experiments/consensus/` is separate: different task data (FRANK, public human labels), different models, and a sample not selected by any model's mistakes. The two must not be pooled.

## Also missing from this repository
The root README mentions `incident_commander/`, ForgeBench, `routebench/tests` and RouteBench inference results. None are committed.
