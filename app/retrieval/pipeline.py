"""检索编排：查询改写 -> 多路并行召回 -> RRF 融合 -> 精排 -> 置信度判定。

这是整个系统技术含量最高的一层，也是消融实验的主要对象：
USE_SPARSE / RRF_K / RERANK_PROVIDER / USE_REWRITE 四个开关都在这里生效。
"""
from __future__ import annotations

import time

from ..config import Settings
from ..index.bm25 import BM25Index
from ..index.store import MetadataStore, VectorIndex
from ..logger import get_logger
from ..providers import Providers
from ..schemas import Hit, RetrievalResult
from .fusion import best_rank_map, reciprocal_rank_fusion
from .rewrite import QueryRewriter

log = get_logger(__name__)


class Retriever:
    def __init__(
        self,
        s: Settings,
        providers: Providers,
        store: MetadataStore | None = None,
        vectors: VectorIndex | None = None,
        bm25: BM25Index | None = None,
    ):
        self.s = s
        self.providers = providers
        self.store = store or MetadataStore(s)
        self.vectors = vectors or VectorIndex(s, providers.embedder.dim)
        self.bm25 = bm25 or BM25Index(s)
        if not self.bm25.model:
            self.bm25.load()
        self.rewriter = QueryRewriter(s, providers.llm)

    def retrieve(
        self,
        question: str,
        history: list[dict] | None = None,
        top_k: int | None = None,
    ) -> RetrievalResult:
        s = self.s
        if not s.use_dense and not s.use_sparse:
            raise ValueError("USE_DENSE 与 USE_SPARSE 不能同时为 false：至少需要一路召回")
        final_k = top_k or s.final_top_k
        stages: dict[str, float] = {}
        t_all = time.perf_counter()

        # ---------- 1. 查询改写 ----------
        t = time.perf_counter()
        queries = self.rewriter.rewrite(question, history)
        stages["rewrite_ms"] = (time.perf_counter() - t) * 1000

        # ---------- 2. 多路召回 ----------
        dense_rankings: list[list[str]] = []
        sparse_rankings: list[list[str]] = []
        dense_scores: dict[str, float] = {}
        sparse_scores: dict[str, float] = {}
        stages["embed_ms"] = stages["dense_ms"] = stages["sparse_ms"] = 0.0

        for q in queries:
            if s.use_dense:
                t = time.perf_counter()
                # BGE 类模型要求查询侧加检索前缀；提供 embed_query 的 Provider 走专用入口，
                # 其余（mock / OpenAI 兼容）仍用统一 embed，保持接口向后兼容。
                embed_query = getattr(self.providers.embedder, "embed_query", None)
                qv = (embed_query or self.providers.embedder.embed)([q])[0]
                stages["embed_ms"] += (time.perf_counter() - t) * 1000

                t = time.perf_counter()
                dense_hits = self.vectors.search(qv, s.dense_top_k)
                stages["dense_ms"] += (time.perf_counter() - t) * 1000
                dense_rankings.append([cid for cid, _ in dense_hits])
                for cid, score in dense_hits:
                    dense_scores[cid] = max(dense_scores.get(cid, 0.0), score)

            if s.use_sparse:
                t = time.perf_counter()
                sparse_hits = self.bm25.search(q, s.sparse_top_k)
                stages["sparse_ms"] += (time.perf_counter() - t) * 1000
                sparse_rankings.append([cid for cid, _ in sparse_hits])
                for cid, score in sparse_hits:
                    sparse_scores[cid] = max(sparse_scores.get(cid, 0.0), score)

        # ---------- 3. RRF 融合 ----------
        t = time.perf_counter()
        rankings = (dense_rankings if s.use_dense else []) + (sparse_rankings if s.use_sparse else [])
        fused = reciprocal_rank_fusion(rankings, k=s.rrf_k)
        dense_best = best_rank_map(dense_rankings)
        sparse_best = best_rank_map(sparse_rankings)
        stages["fusion_ms"] = (time.perf_counter() - t) * 1000

        ordered = sorted(fused.items(), key=lambda kv: -kv[1])
        candidate_ids = [cid for cid, _ in ordered[: s.rerank_candidates]]

        # ---------- 4. Cross-Encoder 精排（失败自动降级，不拖垮主链路）----------
        rerank_scores: dict[str, float] = {}
        t = time.perf_counter()
        reranker = self.providers.reranker
        active_rerank = (
            s.use_rerank and reranker is not None and reranker.name != "none" and bool(candidate_ids)
        )
        if active_rerank:
            chunk_map = self.store.get_chunks(candidate_ids)
            texts = [chunk_map[cid].text if cid in chunk_map else "" for cid in candidate_ids]
            try:
                scores = reranker.rerank(question, texts)
                if len(scores) == len(candidate_ids):
                    rerank_scores = dict(zip(candidate_ids, scores))
                    candidate_ids = sorted(candidate_ids, key=lambda c: -rerank_scores[c])
                else:
                    log.warning("Rerank 返回数量不匹配，已跳过重排")
                    active_rerank = False
            except Exception as exc:
                log.warning("Rerank 调用失败，降级为融合排序：%s", exc)
                active_rerank = False
        stages["rerank_ms"] = (time.perf_counter() - t) * 1000

        # ---------- 5. 组装 Hit ----------
        picked = candidate_ids[:final_k]
        chunks = self.store.get_chunks(picked)
        hits: list[Hit] = []
        for cid in picked:
            chunk = chunks.get(cid)
            if chunk is None:
                continue
            hits.append(
                Hit(
                    chunk=chunk,
                    score=rerank_scores.get(cid, fused.get(cid, 0.0)) if active_rerank else fused.get(cid, 0.0),
                    dense_rank=dense_best.get(cid),
                    sparse_rank=sparse_best.get(cid),
                    dense_score=dense_scores.get(cid, 0.0),
                    sparse_score=sparse_scores.get(cid, 0.0),
                    rerank_score=rerank_scores.get(cid),
                )
            )

        # ---------- 6. 低置信拒答判定 ----------
        # 必须用融合/重排前的原始 dense 分：重排后 Top-K 可能被 BM25 高分但
        # dense 分为 0 的块占据，用 hits 里的 dense_score 会把「有语义依据」
        # 误判成「无依据」。dense_scores 保存全部召回块的原始分，不受重排影响。
        best_dense = max(dense_scores.values(), default=0.0) if s.use_dense else 0.0
        abstained = not hits or (
            s.use_dense and s.enable_abstain and s.min_relevance_score > 0
            and best_dense < s.min_relevance_score
        )
        stages["total_ms"] = (time.perf_counter() - t_all) * 1000

        return RetrievalResult(
            query=question,
            rewritten_queries=queries,
            hits=hits,
            stages_ms={k: round(v, 3) for k, v in stages.items()},
            dense_count=len(dense_rankings),
            sparse_count=len(sparse_rankings),
            abstained=abstained,
        )


def build_retriever(s: Settings, providers: Providers) -> Retriever:
    return Retriever(s, providers)
