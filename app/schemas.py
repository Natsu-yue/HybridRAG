"""内部数据结构与 HTTP 接口模型。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field


@dataclass
class Document:
    doc_id: str
    filename: str
    source: str
    text: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    source: str
    heading_path: str = ""
    page: int | None = None
    parent_id: str | None = None
    parent_text: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def citation_label(self) -> str:
        loc = f"，第 {self.page} 页" if self.page else ""
        head = f" / {self.heading_path}" if self.heading_path else ""
        return f"{self.source}{loc}{head}"


@dataclass
class Hit:
    chunk: Chunk
    score: float = 0.0
    dense_rank: int | None = None
    sparse_rank: int | None = None
    dense_score: float = 0.0
    sparse_score: float = 0.0
    rerank_score: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk.chunk_id,
            "source": self.chunk.source,
            "heading_path": self.chunk.heading_path,
            "page": self.chunk.page,
            "text": self.chunk.text[:300],
            "score": round(self.score, 6),
            "dense_rank": self.dense_rank,
            "sparse_rank": self.sparse_rank,
            "rerank_score": None if self.rerank_score is None else round(self.rerank_score, 6),
        }


@dataclass
class RetrievalResult:
    query: str
    rewritten_queries: list[str]
    hits: list[Hit]
    stages_ms: dict[str, float] = field(default_factory=dict)
    dense_count: int = 0
    sparse_count: int = 0
    abstained: bool = False


@dataclass
class Trace:
    question: str
    rewritten_queries: list[str] = field(default_factory=list)
    hits: list[dict[str, Any]] = field(default_factory=list)
    stages_ms: dict[str, float] = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_ms: float = 0.0
    mode: str = "mock"
    abstained: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "rewritten_queries": self.rewritten_queries,
            "hits": self.hits,
            "stages_ms": {k: round(v, 2) for k, v in self.stages_ms.items()},
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_ms": round(self.total_ms, 2),
            "mode": self.mode,
            "abstained": self.abstained,
        }


# ---------------- HTTP ----------------
class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = None
    stream: bool | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)


class Citation(BaseModel):
    index: int
    chunk_id: str
    source: str
    heading_path: str = ""
    page: int | None = None
    text: str
    score: float = 0.0


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    trace: dict[str, Any] = Field(default_factory=dict)
    session_id: str = ""


class IngestResponse(BaseModel):
    documents: int
    chunks: int
    elapsed_ms: float
    dimension: int
    backend: str


class IndexStatus(BaseModel):
    documents: int
    chunks: int
    dimension: int
    backend: str
    embed_provider: str
    llm_provider: str
    rerank_provider: str
    config: dict[str, Any] = Field(default_factory=dict)
