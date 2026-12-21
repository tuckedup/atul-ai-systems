# Reproduction

## Check the numbers without a model (about a minute)
```bash
cd swarm_lab && make setup
```
```bash
make test
```
```bash
make report
```
`make report` rebuilds every metric, `results/*.json`, `results/runs.csv` and `dashboard/index.html` from the committed traces. Delete `results/grade_cache.json` first to regrade every snapshot from scratch.

Requirements: Linux, Python 3.11+, uv, git, bubblewrap, and `pytest` importable by the system `python3` (the sandbox uses it).

## Watch one run
```bash
python3 scripts/replay.py traces/patient_zero/pz-E-fault-s1.jsonl
```
Add `--at 3 --export DIR` to get the repository as it was after the third merge, and `--grade` to run the hidden tests on it.

## Rerun the experiments (hours, about 13 GB RAM)
| Item | Version |
|---|---|
| llama.cpp | tag v1.2.0, commit 7b923e6, CPU build, set `LLAMA_SERVER` to the binary |
| Workers | `gpt-oss-20B-MXFP4.gguf`, 12.1 GB, from Docker Hub `ai/gpt-oss` |
| Second reviewer | `qwen3.5-9b-q4_K_M.gguf`, 5.7 GB |
| Labels | [FRANK](https://github.com/artidoro/frank) at 80a88fb |

```bash
python3 scripts/fetch_model.py --help
```
```bash
make serve
```
Then, in another terminal:
```bash
FRANK=/path/to/frank make all
```
Everything resumes. Finished runs are skipped, and a partial trace from a crash is renamed to `.aborted-*` instead of being overwritten.

Runs are **not** bit-reproducible. Seeds are sent to the server, but four workers share one batch, so arrival order changes the sampled text. Expect the same kind of result, not the same trace.

## Use a hosted open-weight model instead
Set `SWARMLAB_BASE_URL` and `SWARMLAB_API_KEY`, and pass `--model`. If you configure token prices, the client refuses to start until you also raise the spending limit from $0.
