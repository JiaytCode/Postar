from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .types import ArchiveRecord, CandidateConfig


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump_json(data: Any, path: str | Path | None = None) -> str:
    text = json.dumps(data, ensure_ascii=False, indent=2)
    if path is not None:
        Path(path).write_text(text + "\n", encoding="utf-8")
    return text


def load_candidates(path: str | Path) -> list[CandidateConfig]:
    data = load_json(path)
    rows = data.get("candidates", data) if isinstance(data, dict) else data
    return [CandidateConfig.from_mapping(row) for row in rows]


def load_archive(path: str | Path | None) -> list[ArchiveRecord]:
    if path is None:
        return []
    data = load_json(path)
    rows = data.get("archive", data.get("records", data)) if isinstance(data, dict) else data
    return [ArchiveRecord.from_mapping(row) for row in rows]
