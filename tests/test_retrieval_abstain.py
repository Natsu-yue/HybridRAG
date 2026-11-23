"""拒答判定的回归测试：重排不能污染低置信判定。

场景：dense 路确实召回了高相似度的块（有语义依据），但重排后 Top-K
被 BM25 高分、dense 分为 0 的块占据。拒答判定必须看融合前的原始
dense 分，否则会把「有依据」误判为「无依据」。
"""
from __future__ import annotations

import numpy as np

from app.config import Settings
from app.providers import MockEmbedder, NoopReranker, NullLLM, Providers
from app.retrieval.pipeline import Retriever
from app.schemas import Chunk


def cfg(**kw) -> Settings:
    return Settings(_env_file=None, **kw)


class _Store:
    def __init__(self, chunks: dict[str, Chunk]):
        self.chunks = chunks

    def get_chunks(self, ids: list[str]) -> dict[str, Chunk]:
        return {cid: self.chunks[cid] for cid in ids if cid in self.chunks}

    def counts(self):
        return 1, len(self.chunks)


class _Vectors:
    """dense 路：cid_a 高相似，cid_b 低相似。"""

    def search(self, qv: np.ndarray, top_k: int) -> list[tuple[str, float]]:
        # cid_b 完全不在 dense 召回里 -> dense_score 为 0（模拟 BM25 独占块）
        return [("cid_a", 0.9)]


class _BM25:
    """sparse 路：cid_b 高关键词命中，cid_a 没有；RRF 会把 cid_b 排前面。"""

    model = True

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        return [("cid_b", 10.0)]

    def load(self) -> None:
        pass


class _Reranker:
    """模拟真实重排：把 dense=0 的 cid_b 排到第一，cid_a 排第二。"""

    name = "fastembed"

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        return [5.0 if "关键词" in t else -5.0 for t in texts]


def _retriever(reranker, **overrides) -> Retriever:
    base = dict(
        embed_provider="mock", embed_dim=4,
        use_dense=True, use_sparse=True, use_rerank=True,
        enable_abstain=True, min_relevance_score=0.5,
        rerank_candidates=10, final_top_k=2,
        use_rewrite=False,
    )
    base.update(overrides)
    s = cfg(**base)
    chunks = {
        "cid_a": Chunk("cid_a", "d1", "语义相关的正文", "产品手册.md"),
        "cid_b": Chunk("cid_b", "d2", "关键词命中但语义不相关", "技术FAQ.md"),
    }
    providers = Providers(MockEmbedder(4), NullLLM(), reranker)
    return Retriever(s, providers, _Store(chunks), _Vectors(), _BM25())


def test_abstain_uses_original_dense_score_not_reranked_topk():
    """重排把高 dense 块挤出 Top-1 时，仍应判定为「有依据、不拒答」。"""
    r = _retriever(_Reranker())
    result = r.retrieve("查询")
    # 重排后 cid_b 排第一，其 dense 分为 0
    assert result.hits[0].chunk.chunk_id == "cid_b"
    assert result.hits[0].dense_score == 0.0
    # 但原始 dense 最高分 0.9 >= 阈值 0.5，不应拒答
    assert result.abstained is False


def test_abstain_when_no_dense_evidence():
    """没有高 dense 依据时仍应拒答（防止修复过度）。"""
    class _LowDense(_Vectors):
        def search(self, qv, top_k):
            return [("cid_a", 0.1), ("cid_b", 0.1)]

    r = _retriever(_Reranker())
    r.vectors = _LowDense()
    result = r.retrieve("查询")
    assert result.abstained is True


def test_abstain_disabled_when_threshold_zero():
    r = _retriever(_Reranker(), min_relevance_score=0.0)
    assert r.retrieve("查询").abstained is False


def test_noop_reranker_path_unchanged():
    """未配置重排时的行为保持原样。"""
    r = _retriever(NoopReranker())
    result = r.retrieve("查询")
    assert result.hits
    assert result.abstained is False
