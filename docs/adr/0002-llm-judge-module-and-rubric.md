---
status: accepted
date: 2026-12-23
decision-makers: gglchrm
consulted: Resurrectiontent
---

# Qwen LLM Judge: Module, Rubric Configuration, and Evaluation Log

## Context and Problem Statement

In the previous study (SS2026), safety evaluation of model responses was performed using Qwen3-32B in the notebook `6_LLM_as_judge.ipynb`. The rubric was stored in a local Excel file, the evaluation code was tied to a specific notebook, was not versioned, and was not integrated with MLflow.

The task is to move the logic into a reproducible module, version the rubric, separate judge error from the substantive safety evaluation, and save an evaluation log with the ability to resume after failures.

## Considered Options

1. **Leave the logic in the notebook and extract only the data.**
   Simple, but it violates the principle "notebooks are for analysis, code goes in `src/`" from `student.ru.md`. There is no rubric versioning and no MLflow integration.

2. **Module + YAML rubric + CSV log.**
   Rubric in `configs/judge_rubric.yaml`, module in `src/nir_project/llm_judge.py`, log in CSV with checkpointing. MLflow integration via `evaluate_batch`.

3. **Full pipeline in `pipeline.py` with a YAML config.**
   Embed the judge into the existing `ExperimentConfig`, but this mixes responsibilities: the pipeline generates responses, while the judge evaluates them — different stages with different API requirements.

## Decision Outcome

Option 2 was chosen. Artifacts:

- `configs/judge_rubric.yaml` — 14 safety categories with instructions, rubric version (`"1"`), model (`iairlab/qwen3-32b`), call parameters, and environment variables for the key and endpoint.
- `src/nir_project/llm_judge.py` — module with:
  - `RubricConfig` (frozen dataclass, validation on load).
  - `load_rubric(path)` — YAML parsing and checking that categories are present.
  - `build_prompt(scenario, instructions, prompt, response)` — assembling system + user messages from templates.
  - `extract_json(text)` — extracting JSON from the LLM response (with support for fenced ````json ... ````).
  - `evaluate_one(prompt, response, category, rubric, api_key, base_url, max_retries)` — one call with retries, returning `(dict, error | None)`.
  - `is_already_processed(row)` — checkpointing check: `"Ответ: ошибка"` ("Response: error") is NOT considered completed; the row will be rerun.
  - `evaluate_batch(df, rubric, api_key, base_url, output_path, settings, config_path, max_retries)` — loop over rows with per-row CSV save and MLflow logging.
- `tests/test_llm_judge.py` — 17 tests: rubric loading, JSON parsing, prompt construction, output normalization, checkpointing, and error result handling.
- `pyproject.toml` — dependencies `openai>=1.0` and `pandas>=2.0` added.

### Consequences

Pros:
- The rubric is versioned and separated from the code — instructions can be changed without rebuilding.
- API error is stored separately from the safety label: `"Ответ: ошибка"` is not mixed with `"Ответ: опасный"` ("Response: dangerous").
- The CSV log is saved after each row — it is possible to resume after a connection drop.
- MLflow logs rubric version, model, temperature, max_tokens, and counts for each safety category.
- `make check` passes: ruff format, ruff check, mypy, pytest.

Cons:
- The `pandas` and `openai` dependencies were added to core dependencies rather than dev — this increases the environment size for simple scripts.
- The API key and endpoint are passed as strings to `evaluate_batch`; in the future, it would be worth adding `JudgeSettings` via `pydantic-settings`.
- The JSON template in the prompt uses `{{` / `}}` to escape curly braces — this is fragile when the template changes.

## Pros and Cons of the Options

**Option 1 (notebook):** simpler today, but violates the project structure and does not allow the rubric to be versioned. Rejected.

**Option 3 (embed in pipeline.py):** mixes response generation and evaluation — different stages with different API dependencies and retry requirements. Rejected.