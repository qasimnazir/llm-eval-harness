"""Golden dataset format and loader.

A golden dataset is a JSONL file: one JSON object per line, one test case per object.
JSONL keeps diffs readable in code review (one changed case = one changed line) and
lets large datasets stream instead of loading one giant JSON document.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

CASE_ID_PATTERN = r"^[a-z0-9][a-z0-9._-]*$"


class EvalCase(BaseModel):
    """One test case: an input for the app under test plus what a good answer looks like."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=CASE_ID_PATTERN, description="Stable id, used to compare runs.")
    input: str = Field(min_length=1, description="Prompt or question sent to the app.")
    context: str | None = Field(default=None, description="Optional grounding text (RAG cases).")
    reference: str | None = Field(default=None, description="Gold answer for similarity/judge.")
    must_contain: list[str] = Field(default_factory=list)
    must_not_contain: list[str] = Field(default_factory=list)
    rubric: str | None = Field(default=None, description="Grading instructions for an LLM judge.")
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _has_an_expectation(self) -> EvalCase:
        # A case nothing can score is a silent gap in coverage, so reject it at load time.
        if not (self.reference or self.must_contain or self.must_not_contain or self.rubric):
            raise ValueError(
                "case needs at least one expectation: reference, must_contain, "
                "must_not_contain or rubric"
            )
        return self


class DatasetError(Exception):
    """Raised when a dataset file has problems. Lists every problem, not just the first."""

    def __init__(self, path: Path, problems: list[str]):
        self.path = path
        self.problems = problems
        details = "\n".join(f"  - {p}" for p in problems)
        super().__init__(f"{path}: {len(problems)} problem(s)\n{details}")


class GoldenDataset:
    """An ordered, immutable collection of eval cases with a content fingerprint."""

    def __init__(self, name: str, cases: Iterable[EvalCase]):
        self.name = name
        self.cases: tuple[EvalCase, ...] = tuple(cases)

    def __len__(self) -> int:
        return len(self.cases)

    def __iter__(self) -> Iterator[EvalCase]:
        return iter(self.cases)

    def __getitem__(self, case_id: str) -> EvalCase:
        for case in self.cases:
            if case.id == case_id:
                return case
        raise KeyError(case_id)

    @property
    def fingerprint(self) -> str:
        """Short hash of the cases' content.

        Stored with every run, so a score change can be traced to either the app
        changing or the dataset changing, never confused between the two.
        """
        payload = json.dumps(
            [c.model_dump(mode="json") for c in self.cases], sort_keys=True
        ).encode()
        return hashlib.sha256(payload).hexdigest()[:12]

    def filter(self, tags: Iterable[str]) -> GoldenDataset:
        """Cases that have any of the given tags (e.g. run only 'smoke' cases in a PR)."""
        wanted = set(tags)
        return GoldenDataset(self.name, (c for c in self.cases if wanted & set(c.tags)))

    def tag_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for case in self.cases:
            for tag in case.tags:
                counts[tag] = counts.get(tag, 0) + 1
        return dict(sorted(counts.items()))


def load_dataset(path: str | Path) -> GoldenDataset:
    """Load and validate a JSONL golden dataset.

    Blank lines are skipped. All problems (bad JSON, schema errors, duplicate ids)
    are collected and raised together, so one run shows everything to fix.
    """
    path = Path(path)
    problems: list[str] = []
    cases: list[EvalCase] = []
    first_seen: dict[str, int] = {}

    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                problems.append(f"line {lineno}: invalid JSON ({exc.msg})")
                continue
            try:
                case = EvalCase.model_validate(raw)
            except ValidationError as exc:
                for err in exc.errors():
                    loc = ".".join(str(p) for p in err["loc"]) or "case"
                    problems.append(f"line {lineno}: {loc}: {err['msg']}")
                continue
            if case.id in first_seen:
                problems.append(
                    f"line {lineno}: duplicate id '{case.id}' (first on line {first_seen[case.id]})"
                )
                continue
            first_seen[case.id] = lineno
            cases.append(case)

    if not cases and not problems:
        problems.append("dataset is empty")
    if problems:
        raise DatasetError(path, problems)
    return GoldenDataset(path.stem, cases)
