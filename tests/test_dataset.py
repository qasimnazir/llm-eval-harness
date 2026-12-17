import json
from pathlib import Path

import pytest

from llm_eval_harness import DatasetError, EvalCase, load_dataset
from llm_eval_harness.cli import main

SAMPLE = Path(__file__).parent.parent / "evals" / "datasets" / "sample_qa.jsonl"


def write_jsonl(tmp_path: Path, rows: list, name: str = "ds.jsonl") -> Path:
    path = tmp_path / name
    lines = [r if isinstance(r, str) else json.dumps(r) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_sample_dataset_loads():
    ds = load_dataset(SAMPLE)
    assert ds.name == "sample_qa"
    assert len(ds) == 8
    assert ds["rag-refund-window"].context is not None


def test_blank_lines_are_skipped(tmp_path):
    path = write_jsonl(tmp_path, [{"id": "a", "input": "q", "reference": "r"}, "", "   "])
    assert len(load_dataset(path)) == 1


def test_case_without_expectation_is_rejected():
    with pytest.raises(ValueError, match="at least one expectation"):
        EvalCase(id="a", input="q")


def test_unknown_field_is_rejected(tmp_path):
    # Catches typos like "refrence" that would otherwise silently drop the expectation.
    path = write_jsonl(tmp_path, [{"id": "a", "input": "q", "refrence": "r", "rubric": "x"}])
    with pytest.raises(DatasetError, match="refrence"):
        load_dataset(path)


def test_all_problems_reported_with_line_numbers(tmp_path):
    path = write_jsonl(
        tmp_path,
        [
            {"id": "ok", "input": "q", "reference": "r"},
            "{not json",
            {"id": "Bad Id", "input": "q", "reference": "r"},
            {"id": "ok", "input": "q2", "reference": "r2"},
        ],
    )
    with pytest.raises(DatasetError) as info:
        load_dataset(path)
    problems = info.value.problems
    assert len(problems) == 3
    assert problems[0].startswith("line 2: invalid JSON")
    assert problems[1].startswith("line 3: id:")
    assert "duplicate id 'ok' (first on line 1)" in problems[2]


def test_empty_file_is_an_error(tmp_path):
    path = write_jsonl(tmp_path, [""])
    with pytest.raises(DatasetError, match="empty"):
        load_dataset(path)


def test_filter_by_tag():
    ds = load_dataset(SAMPLE)
    smoke = ds.filter(["smoke"])
    assert {c.id for c in smoke} == {"fact-capital-france", "rag-refund-window", "math-percent"}


def test_fingerprint_changes_only_when_content_changes(tmp_path):
    rows = [{"id": "a", "input": "q", "reference": "r"}]
    fp1 = load_dataset(write_jsonl(tmp_path, rows, "one.jsonl")).fingerprint
    fp2 = load_dataset(write_jsonl(tmp_path, rows, "two.jsonl")).fingerprint
    rows[0]["reference"] = "changed"
    fp3 = load_dataset(write_jsonl(tmp_path, rows, "three.jsonl")).fingerprint
    assert fp1 == fp2
    assert fp1 != fp3


def test_cli_validate(capsys, tmp_path):
    assert main(["validate", str(SAMPLE)]) == 0
    assert "8 cases" in capsys.readouterr().out
    bad = write_jsonl(tmp_path, ["{oops"])
    assert main(["validate", str(bad)]) == 1
