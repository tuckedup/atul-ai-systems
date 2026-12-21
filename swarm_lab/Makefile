# Every target is safe to rerun. Nothing here spends money: the default endpoint is a local model.
MODEL ?= $(HOME)/.cache/swarmlab/models/gpt-oss-20B-MXFP4.gguf
QWEN  ?= $(HOME)/.cache/swarmlab/models/qwen3.5-9b-q4_K_M.gguf
FRANK ?= $(HOME)/.cache/swarmlab/frank
RUN = uv run --quiet python

.PHONY: setup inspect test lint serve solo swarm matched patient-zero consensus consensus-qwen all report dashboard
setup:            ## install dev dependencies (the runtime itself has none); bubblewrap must be installed separately
	uv sync
inspect:          ## what this machine can run
	$(RUN) scripts/inspect_env.py
test:             ## mock-model tests; no inference
	uv run pytest -q
lint:
	uv run ruff check .
serve:            ## local OpenAI-compatible model server on :8099
	scripts/serve.sh $(MODEL)
solo:             ## one single-agent run
	$(RUN) experiments/run.py single --run-id demo-solo --agents 1
swarm:            ## one four-agent run, same total budget
	$(RUN) experiments/run.py single --run-id demo-swarm --agents 4
matched:          ## equal-budget solo versus swarm matrix (resumes)
	$(RUN) experiments/run.py matrix configs/solo_vs_swarm.json --hours 3
patient-zero:     ## fault-injection matrix (resumes)
	$(RUN) experiments/run.py matrix configs/patient_zero.json --hours 3
consensus:        ## gpt-oss reviews (resumes)
	$(RUN) experiments/consensus/run.py --frank $(FRANK) --n 60 --out results/consensus/reviews.jsonl
all:              ## the pre-registered order (resumes)
	scripts/run_all.sh
report:           ## recompute every metric from traces, then build the dashboard
	$(RUN) experiments/consensus/analyze.py
	$(RUN) experiments/derive.py
	$(RUN) scripts/report.py
dashboard: report
	cd dashboard && python3 -m http.server 8080
