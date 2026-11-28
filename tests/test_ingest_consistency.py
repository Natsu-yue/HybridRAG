"""建库一致性回归测试。

覆盖三件曾经真实踩过（或差点踩到）的事：
1. Embedding 失败时不能留下「SQLite 有 chunk、向量索引没有」的半写入状态；
2. 中途失败后 BM25 必须与 SQLite 对齐，不能指向已被删除的 chunk_id；
3. IngestPipeline 必须复用调用方持有的索引实例，否则 Web 端上传完文档后
   检索器仍用旧索引，必须重启服务才能看到新内容。
"""
from __future__ import annotations

import pytest

from app.config import Settings
from app.index.bm25 import BM25Index
from app.index.store import MetadataStore, VectorIndex
from app.ingestion.pipeline import IngestPipeline
from app.providers import MockEmbedder, NullLLM, Providers

DIM = 8


def cfg(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=str(tmp_path),
        embed_provider="mock",
        embed_dim=DIM,
        llm_provider="mock",
        enable_parent_chunk=False,
    )


def providers(embedder) -> Providers:
    return Providers(embedder, NullLLM(), None)


class _FailingEmbedder(MockEmbedder):
    def __init__(self) -> None:
        super().__init__(DIM)

    def embed(self, texts):
        raise RuntimeError("embedding service down")


class _FlakyEmbedder(MockEmbedder):
    """第一次调用成功、第二次失败，模拟「第一个文档已入库、第二个文档挂了」。"""

    def __init__(self) -> None:
        super().__init__(DIM)
        self.calls = 0

    def embed(self, texts):
        self.calls += 1
        if self.calls == 2:
            raise RuntimeError("embedding service down on second document")
        return super().embed(texts)


def _open_indices(s: Settings):
    store = MetadataStore(s)
    bm25 = BM25Index(s)
    bm25.load()
    return store, VectorIndex(s, DIM), bm25


def test_embedding_failure_leaves_all_storages_untouched(tmp_path):
    s = cfg(tmp_path)
    pipe = IngestPipeline(s, providers(_FailingEmbedder()))

    with pytest.raises(RuntimeError, match="embedding service down"):
        pipe.ingest_path(s.resolve(s.sample_dir))

    store, vectors, bm25 = _open_indices(s)
    assert store.counts() == (0, 0), "Embedding 失败前不应写入任何文档/chunk"
    assert vectors.count == 0, "Embedding 失败时向量索引必须保持为空"
    assert bm25.ids == [], "BM25 必须与 SQLite 对齐（此处都为空）"


def test_partial_failure_keeps_sqlite_vectors_and_bm25_aligned(tmp_path):
    s = cfg(tmp_path)
    pipe = IngestPipeline(s, providers(_FlakyEmbedder()))

    with pytest.raises(RuntimeError):
        pipe.ingest_path(s.resolve(s.sample_dir))

    store, vectors, bm25 = _open_indices(s)
    docs, chunks = store.counts()
    assert docs == 1 and chunks > 0, "第一个文档应已完整入库"
    assert vectors.count == chunks, "向量条数必须等于已落库 chunk 数"
    assert len(bm25.ids) == chunks, "BM25 必须在失败后重建并与 SQLite 对齐"
    assert set(bm25.ids) == {c.chunk_id for c in store.all_chunks()}


def test_ingest_updates_shared_index_instances(tmp_path):
    """Web 服务复用同一份 store/vectors/bm25，建库后检索必须立即可见。"""
    s = cfg(tmp_path)
    store, vectors, bm25 = _open_indices(s)
    pipe = IngestPipeline(s, providers(MockEmbedder(DIM)), store, vectors, bm25)

    docs, chunks, _ = pipe.ingest_path(s.resolve(s.sample_dir))

    assert docs == 3 and chunks > 0
    assert store.counts()[1] == chunks
    assert vectors.count == chunks, "共享的向量索引实例必须被原地更新"
    assert len(bm25.ids) == chunks, "共享的 BM25 实例必须被原地重建"
