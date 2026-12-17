# llm-eval-harness

Regression testing for LLM applications: golden datasets, pluggable scorers, and a CI gate.

> Work in progress.

## Overview
Prompt and model changes can quietly make an LLM app worse. This harness runs an app against a golden dataset, scores every answer with deterministic checks and an LLM judge, compares the run to a saved baseline, and fails CI when quality drops.

## Roadmap
- [x] Golden dataset format (JSONL) + loader
- [ ] Scorers: exact/regex, semantic similarity, LLM-as-judge with rubric, JSON-schema validity
- [ ] Run report (markdown + JSON), baseline compare, CI gate (GitHub Actions)

## Tech stack
Python, pytest, pydantic, Claude/OpenAI API, GitHub Actions

## Getting started
```bash
uv sync
cp .env.example .env   # add your API key
uv run pytest
uv run llm-eval validate evals/datasets/sample_qa.jsonl
```

## Golden dataset format
One JSON object per line. Each case needs an `id`, an `input`, and at least one expectation.

| Field | Required | Purpose |
|---|---|---|
| `id` | yes | Stable lowercase id (`a-z0-9._-`), used to compare runs case by case |
| `input` | yes | Prompt or question sent to the app under test |
| `context` | no | Grounding text for RAG-style cases |
| `reference` | one of these | Gold answer, for similarity and judge scoring |
| `must_contain` / `must_not_contain` | one of these | Cheap deterministic string checks |
| `rubric` | one of these | Grading instructions for an LLM judge |
| `tags` | no | Slice results and run subsets (e.g. `smoke` in PRs) |
| `metadata` | no | Free-form extra data |

```json
{"id": "rag-refund-window", "input": "How many days do I have to request a refund?", "context": "Refunds are available within 30 days of purchase.", "must_contain": ["30"], "tags": ["smoke", "rag"]}
```

Unknown fields are rejected (so a typo like `refrence` can't silently drop a check), and the loader reports every problem with its line number in one pass. Each dataset gets a content fingerprint, which is stored with run results so a score change can be traced to the app or to the dataset.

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
