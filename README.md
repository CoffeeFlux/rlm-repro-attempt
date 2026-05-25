# RLM reproduction attempt

Source dump for an RLM reproduction. Not a polished repro guide.

## Layout

- `run_oolong_*.py` — runners (one single-row, one RLM batch, one base-model batch)
- `make_charts.py` — chart generation from `runs/*/summary.jsonl`
- `oolong_gen/` — vendored from [abertsch72/oolong](https://github.com/abertsch72/oolong) (MIT). Required because `trec_coarse` isn't on HuggingFace. One small patch to `EvalContextWindow.py` for Python 3.11 f-string compatibility.
- `runs/` — 8 conditions × 25 rows each. `summary.jsonl` per-row results, `config.json` for the args used.
- `charts/` — generated PNGs.

## Setup

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
export OPENAI_API_KEY=sk-...
```

The rlm library is pinned to commit `97bbe97` (last commit before the May 13 2026 breaking prompt change; paper v3 was May 11 2026). Later commits use a different final-answer convention and won't terminate correctly with the paper-era prompt.

## The 8 commands

```bash
.venv/bin/python run_oolong_baseline.py --model gpt-5-mini --task-group counting --task-offset 0
.venv/bin/python run_oolong_baseline.py --model gpt-5-mini --task-group timeline --task-offset -1
.venv/bin/python run_oolong_baseline.py --model gpt-5      --task-group counting --task-offset 0
.venv/bin/python run_oolong_baseline.py --model gpt-5      --task-group timeline --task-offset -1
.venv/bin/python run_oolong_batch.py    --model gpt-5-mini --task-group counting --task-offset 0
.venv/bin/python run_oolong_batch.py    --model gpt-5-mini --task-group timeline --task-offset -1
.venv/bin/python run_oolong_batch.py    --root-model gpt-5 --sub-model gpt-5-mini --task-group counting --task-offset 0
.venv/bin/python run_oolong_batch.py    --root-model gpt-5 --sub-model gpt-5-mini --task-group timeline --task-offset -1
.venv/bin/python make_charts.py
```

All default to `--seeds 1..25 --context-len 131072 --max-budget 5.0`. Our run cost ~$43, ~11 hours serial (~3 hours in 4 parallel terminals).
