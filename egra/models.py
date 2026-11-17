from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Chunk:
    id: str
    document: str
    page: int
    text: str


@dataclass(frozen=True)
class Source:
    chunk_id: str
    document: str
    page: int
    text: str
    score: float = 0.0


@dataclass(frozen=True)
class Claim:
    text: str
    source_ids: tuple[str, ...]
    supported: bool
    explanation: str = ""


@dataclass
class Answer:
    text: str
    claims: list[Claim] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)
    refused: bool = False
    warning: str = ""

