# RouteBench consensus: what could be verified

The brief describes an earlier experiment: 60 cases, 180 reviews, and 42 agreements upheld by an adjudicator. **None of those records are in this repository**, in the working tree or in git history. They were not reconstructed.

| Item | Found? |
|---|---|
| The 60 cases and their reference labels | No |
| The 180 reviews, reviewer model names, prompts, temperatures | No |
| Adjudications and the 42 upheld agreements | No |
| Token counts or cost | No |
| `routebench/gateway/router.py` | Yes. Routing code, unrelated to the consensus records |
| `routebench/tests`, RouteBench results, `incident_commander/`, ForgeBench | Mentioned in the root README, not committed |

How it was searched: `git log --all` for deleted paths, and content searches for *adjudicat*, *kappa*, *reversal*, *upheld*, *consensus* and *reviewer*. Matches were limited to prompts, an evaluation-calibration helper and planning documents.

**Consequence.** "42 of 42 agreements upheld" cannot be used as evidence. Even if the records turn up, an adjudicator agreeing with two reviewers does not show that the reviewers were right, unless the adjudicator was scored against an independent label. The replacement experiment in `experiments/consensus/` uses public human labels (FRANK) so that error given agreement can be measured directly.

If you have the original files, put them in `results/consensus/historical/` with the reviewer names and labels. `analyze.py` needs one JSON row per case and role.
