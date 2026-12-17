# llm-eval-harness

Regression testing for LLM applications: golden datasets, pluggable scorers, and a CI gate.

> Work in progress.

## Overview
Prompt and model changes can quietly make an LLM app worse. This harness runs an app against a golden dataset, scores every answer with deterministic checks and an LLM judge, compares the run to a saved baseline, and fails CI when quality drops.

## Roadmap
- [ ] Golden dataset format (JSONL) + loader
- [ ] Scorers: exact/regex, semantic similarity, LLM-as-judge with rubric, JSON-schema validity
- [ ] Run report (markdown + JSON), baseline compare, CI gate (GitHub Actions)

## Tech stack
Python, pytest, pydantic, Claude/OpenAI API, GitHub Actions

## Getting started
```bash
uv sync
cp .env.example .env   # add your API key
uv run pytest
```

## Project layout
```
src/llm_eval_harness/   package code
tests/       unit tests
evals/       eval datasets and scripts
data/        data download notes (raw data is not committed)
```

## Evaluation
Results will be added here as the eval suite comes together.

## License
MIT
