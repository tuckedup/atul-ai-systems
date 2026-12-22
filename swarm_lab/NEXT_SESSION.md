# Next session

## Decide first
Running more needs a new compute cap, which is the owner's decision. Eight Patient Zero runs take about four hours and `main-E-s2` about 45 minutes on this hardware.

**Do not simply resume the old matrix.** Block 1 used engine v2, which let runs overshoot their token budget by 9% to 78%. Mixing v2 and v3 runs in one comparison would be wrong. Either:
1. rerun all three blocks on v3 under a new run prefix and report block 1 as a pilot (recommended), or
2. check out the last commit with engine v2 (`a1b69c7`) and finish the old matrix with its known flaw.

Write the choice into `docs/experiment_protocol.md` before the first run.

## Then, in order of value
1. Screen verifier tests before they can quarantine anything. In both containment runs none of the confirmed tests was valid, so more seeds of the same arm would mostly measure that.
2. Use a stronger open-weight worker. gpt-oss-20b at low effort left most modules unfinished and refused ordinary tasks. This needs a GPU or an approved budget; the client works with any OpenAI-compatible endpoint.
3. Read Airlock, OrchestraBench and 2609.32802 in full before claiming anything is new. arxiv.org was blocked here.
4. Add a fault whose symptom appears in more than one dependent.

## Restart commands
```bash
make setup
```
```bash
make test
```
```bash
FRANK=/path/to/frank CAP_HOURS=6 make all
```
`docs/reproduction.md` lists model files and versions. Traces contain raw model reasoning until `scripts/redact_traces.py` has run: never commit before that.
