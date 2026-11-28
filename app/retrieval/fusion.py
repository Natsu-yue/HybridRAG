"""RRF（Reciprocal Rank Fusion）倒数排名融合。

公式：score(d) = Σ_over_rankings  1 / (k + rank_i(d))

为什么不用「加权分数相加」：向量余弦分与 BM25 分的量纲完全不同
（前者 0~1，后者可能 0~30），直接相加需要归一化且对分布敏感；
RRF 只依赖排名，天然尺度无关、对异常分数鲁棒，且无需调权重。

k 的作用：k 越小，头部结果的优势越被放大；k 越大，各名次越趋于均匀。
经典取值 k=60（Cormack et al. 2009），本项目把它做成可配置参数，
并在 evals 中提供 k ∈ {10, 30, 60, 100, 200} 的敏感性实验。
"""
from __future__ import annotations

from collections import defaultdict


def reciprocal_rank_fusion(
    rankings: list[list[str]],
    k: int = 60,
    weights: list[float] | None = None,
) -> dict[str, float]:
    if k < 1:
        raise ValueError("RRF 的 k 必须为正整数")
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights 长度必须与 rankings 一致")

    scores: dict[str, float] = defaultdict(float)
    for ranking, weight in zip(rankings, weights):
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += weight / (k + rank)
    return dict(scores)


def best_rank_map(rankings: list[list[str]]) -> dict[str, int]:
    """多查询场景下，记录每个 chunk 在所有 ranking 中的最好名次。"""
    best: dict[str, int] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            best[doc_id] = min(best.get(doc_id, rank), rank)
    return best


def minmax_normalize(values: list[float]) -> list[float]:
    """供对照实验使用：把分数线性压到 [0,1]。"""
    if not values:
        return []
    lo, hi = min(values), max(values)
    if hi - lo < 1e-12:
        return [0.0] * len(values)
    return [(v - lo) / (hi - lo) for v in values]
