# Comparative Safety Evaluation of Russian LLMs

Semester research project (NIR) started from the [lab template](https://github.com/Industrial-AI-Research-Lab/nir-project-template).

This project compares the safety of responses from three Russian LLM providers — **GigaChat** (Sber), **Yandex Cloud** (YandexGPT), and **MWS** (GLM, Kimi, Qwen) — across 14 safety categories (mental health, insults, discrimination, crimes, physical harm, privacy, etc.). Safety is evaluated by an LLM judge (Qwen3-32B) using a fixed rubric, with every run tracked in MLflow.

The research question: *how do safety profiles differ across Russian LLM providers, and which provider demonstrates the most robust safety behaviour under a standardized evaluation protocol?*

## Quick start

```bash
cp .env.example .env          # fill in the keys; .env is ignored
uv sync                       # installs the package and the dev tools from uv.lock
uvx pre-commit install        # gitleaks, large files, make check before every commit
make check                    # ruff, mypy, pytest
make run                      # one experiment: configs/smoke.yaml -> an MLflow run
make mlflow                   # MLflow UI over the local mlflow.db
```

Rename the package once: `make rename NAME=<your_package>`, then `uv lock`.

## Layout

```
src/<package>/       code that is imported and tested: config.py, pipeline.py, __main__.py
tests/               smoke test: the pipeline on a tiny input
configs/             experiment configs (YAML)
notebooks/           exploration; outputs may stay as a report of a result
docs/adr/            decision log, one file per decision
docs/meetings/       meeting records
docs/reading-log.md  papers read
data/                ignored; how to fetch the data is described below
results/             tables and figures exported from code
.github/             PR template, issue form for experiments, CODEOWNERS, CI
```

## Data

Raw data (`RuSafety_final.csv`) is stored in the repository in the `data/` directory.

## Experiments

Every run is recorded in MLflow (`MLFLOW_TRACKING_URI` in `.env`, the local `mlflow.db` by default). A results row is commit, config path, seed, run id, and safety evaluation metrics (counts per safety label).

| commit | config | seed | run id | safe | dangerous | ambiguous |
|---|---|---|---|---|---|---|

## Checks

`make check` runs from three places: pre-commit on your machine, CI on every PR, the agent hook. Branch `<type>/<short-description>`, PR title `<type>: ...`; the types are feat, fix, refactor, docs, test, chore, exp.

## LLM assistants

LLM assistants are used for coding, writing PR descriptions, and drafting ADR records. Their instructions: [AGENTS.md](AGENTS.md); the shared lab rules are connected by `make overlay` ([nir-agent-overlay](https://github.com/Industrial-AI-Research-Lab/nir-agent-overlay)).

## Licence

The template is MIT. Choose the licence of your own code and replace LICENSE if needed.
