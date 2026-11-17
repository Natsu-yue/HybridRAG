"""检索与生成评测指标。

相关判定不使用硬编码 chunk_id：切分策略一变 chunk_id 就会失效。
改为「来源文件 + 必须出现的原文关键词」，这样换 chunk_size、换分块算法后
评测集仍然有效，也能顺便衡量多跳问题的关键词覆盖率。
"""
from __future__ import annotations

import math
import statistics
from collections import defaultdict

from ..schemas import Chunk


def is_relevant(chunk: Chunk, item: dict) -> bool:
    sources = item.get("sources") or []
    if sources and chunk.source not in sources:
        return False
    keywords = item.get("must_have") or []
    if not keywords:
        return bool(sources)
    return any(kw in chunk.text for kw in keywords)


def keyword_coverage(chunks: list[Chunk], item: dict) -> float:
    """多跳问题：必须命中的关键事实被 top-k 覆盖的比例。"""
    keywords = item.get("must_have") or []
    if not keywords:
        return 1.0
    text = "\n".join(c.text for c in chunks)
    return sum(1 for kw in keywords if kw in text) / len(keywords)


def evaluate_one(chunks: list[Chunk], item: dict, k: int) -> dict:
    top = chunks[:k]
    flags = [is_relevant(c, item) for c in top]
    first = next((i + 1 for i, ok in enumerate(flags) if ok), None)

    hit = 1.0 if first else 0.0
    mrr = 1.0 / first if first else 0.0
    precision = sum(flags) / max(1, k)
    dcg = sum(1.0 / math.log2(i + 2) for i, ok in enumerate(flags) if ok)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(k))
    ndcg = dcg / idcg if idcg > 0 else 0.0

    return {
        "hit": hit,
        "mrr": mrr,
        "precision": precision,
        "ndcg": ndcg,
        "keyword_coverage": keyword_coverage(top, item),
        "first_relevant_rank": first or 0,
    }


def aggregate(rows: list[dict]) -> dict:
    if not rows:
        return {}
    keys = ["hit", "mrr", "precision", "ndcg", "keyword_coverage"]
    out = {f"{key}@{rows[0].get('k', 5)}": round(statistics.mean(r[key] for r in rows), 4) for key in keys}
    out["count"] = len(rows)
    return out


def group_by_type(rows: list[dict]) -> dict[str, dict]:
    buckets: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        buckets[r.get("type", "unknown")].append(r)
    return {t: aggregate(rs) for t, rs in sorted(buckets.items())}


def latency_stats(values_ms: list[float]) -> dict:
    if not values_ms:
        return {"mean_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    ordered = sorted(values_ms)
    p95 = ordered[min(len(ordered) - 1, int(math.ceil(len(ordered) * 0.95)) - 1)]
    return {
        "mean_ms": round(statistics.mean(values_ms), 2),
        "p95_ms": round(p95, 2),
        "max_ms": round(max(values_ms), 2),
    }


JUDGE_PROMPT = """请判断下面的【答案】是否完全由【资料】支撑，没有引入资料之外的数字、日期、条款或结论。

【资料】
{context}

【答案】
{answer}

只输出一个字符：1 表示完全有依据，0 表示存在编造或超出资料范围。不要输出任何解释。"""


def faithfulness(llm, answer: str, contexts: list[str]) -> float | None:
    """LLM-as-judge 忠实度。离线 mock 模式返回 None（报告中标为 N/A）。"""
    if getattr(llm, "name", "mock") == "mock" or not answer.strip():
        return None
    prompt = JUDGE_PROMPT.format(context="\n---\n".join(contexts)[:6000], answer=answer[:1500])
    try:
        raw = llm.complete([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=8)
        return 1.0 if "1" in raw.strip()[:3] else 0.0
    except Exception:
        return None


def answer_keyword_coverage(answer: str, item: dict) -> float:
    keywords = item.get("must_have") or []
    if not keywords:
        return 1.0
    return sum(1 for kw in keywords if kw in answer) / len(keywords)
